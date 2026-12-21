#!/usr/bin/env python3
"""
CollectZHAireSResults.py
========================
Standalone, cluster-ready collector script (Python 3 stdlib + numpy only; zero
DC3 imports required so you can copy this single file directly to the server).

Scans up to three ZHAireS/AIRES simulation directories:
  - ``--showers-dir``   : particle-only AIRES shower runs (Stage 2)
  - ``--inner-dir``     : radio ZHAireS runs in the 0-10 km hexagon (Stage 5)
  - ``--outskirts-dir`` : radio ZHAireS runs in the 10-20 km outskirts (Stage 5)

Parses ``.sry`` physics & CPU-time metadata, ``antpos.dat`` antenna coordinates,
and raw E-field traces (``a*.trace`` or ``timefresnel-root.dat``, in plain
subdirectories or ``.tgz``/``.tar.gz`` archives) in parallel, and packs
everything into a single compact SQLite database using the DC3 ``TraceCodec``
format (scalar ``t0, dt`` + level-1 ``zlib``-compressed ``float32`` BLOBs).

Usage on the server
-------------------
    python3 CollectZHAireSResults.py \
        --showers-dir   /path/to/Showers \
        --inner-dir     /path/to/Radio_10km \
        --outskirts-dir /path/to/Radio_Outskirts \
        --out-db        DC3.1A_ZHAireS_Results.sqlite \
        --workers       16

    # Re-run later after restarted jobs finish (skips already-complete entries)
    python3 CollectZHAireSResults.py \
        --showers-dir   /path/to/Showers \
        --inner-dir     /path/to/Radio_10km \
        --outskirts-dir /path/to/Radio_Outskirts \
        --out-db        DC3.1A_ZHAireS_Results.sqlite \
        --workers       16 --resume

    # Optional: metadata + peaks only (~50 MB quick-look DB without waveforms)
    python3 CollectZHAireSResults.py ... --no-traces
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import io
import os
from pathlib import Path
import re
import sqlite3
import sys
import tarfile
import time
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# .sry parsing (standalone, matches TriggerComparison/ExtractZHAireSCPUTimeDB)
# ---------------------------------------------------------------------------
ENERGY_TO_GEV = {
    "eV": 1.0e-9,
    "keV": 1.0e-6,
    "MeV": 1.0e-3,
    "GeV": 1.0,
    "TeV": 1.0e3,
    "PeV": 1.0e6,
    "EeV": 1.0e9,
    "ZeV": 1.0e12,
}

CPU_RE = re.compile(
    r"(?:(\d+)\s*day[s]?\s*)?(?:(\d+)\s*hr\s*)?(?:(\d+)\s*min\s*)?([\d.]+)\s*sec"
)


def _parse_cpu_seconds(text: Optional[str]) -> Optional[float]:
    if not text:
        return None
    m = CPU_RE.search(text)
    if not m:
        return None
    days = float(m.group(1) or 0.0)
    hrs = float(m.group(2) or 0.0)
    mins = float(m.group(3) or 0.0)
    secs = float(m.group(4) or 0.0)
    return days * 86400.0 + hrs * 3600.0 + mins * 60.0 + secs


def _search1(pattern: str, text: str) -> Optional[str]:
    m = re.search(pattern, text)
    return m.group(1).strip() if m else None


def _parse_float(pattern: str, text: str) -> Optional[float]:
    val = _search1(pattern, text)
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_energy_gev(text: str) -> Optional[float]:
    m = re.search(r"Primary energy:\s*([\d.Ee+-]+)\s*([a-zA-Z]+)", text)
    if not m:
        return None
    factor = ENERGY_TO_GEV.get(m.group(2))
    return float(m.group(1)) * factor if factor is not None else None


def _parse_ground_alt_m(text: str) -> Optional[float]:
    m = re.search(r"Ground altitude:\s*([\d.Ee+-]+)\s*(km|m)", text)
    if not m:
        return None
    val = float(m.group(1))
    return val * 1000.0 if m.group(2) == "km" else val


def _count_fresnel_antennas(text: str) -> int:
    marker = "Antenna|"
    idx = text.find(marker)
    if idx == -1:
        return 0
    lines = text[idx:].splitlines()[1:]
    count = 0
    row_re = re.compile(r"^\s*\d+\s+\S+\s+[+-]?\d")
    for line in lines:
        if row_re.match(line):
            count += 1
        elif count > 0:
            break
    return count


def parse_sry_text(text: str) -> Dict[str, object]:
    """Extract physics, geometry, completeness, and CPU time from a .sry file."""
    primary = _search1(r"Primary particle:\s*(\S+)", text)
    if primary == "Fe^56":
        primary = "Iron"
    energy_gev = _parse_energy_gev(text)
    zen_deg = _parse_float(r"Primary zenith angle:\s*([\d.Ee+-]+)\s*deg", text)
    az_deg = _parse_float(r"Primary azimuth angle:\s*([\d.Ee+-]+)\s*deg", text)
    xmax_g = _parse_float(r"Sl\.\s*depth of max\.\s*\(g/cm2\):\s*([\d.Ee+-]+)", text)
    if xmax_g is None:
        xmax_g = _parse_float(r"Depth of max\.\s*\(g/cm2\):\s*([\d.Ee+-]+)", text)
    xmax_dist_km = _parse_float(r"Pos\.\s*Max\.:\s*[\d.Ee+-]+\s+([\d.Ee+-]+)", text)
    if xmax_dist_km is None:
        xmax_dist_km = _parse_float(r"Distance to max\.\s*\(km\):\s*([\d.Ee+-]+)", text)
    if xmax_dist_km is None:
        xmax_dist_km = _parse_float(r"Exp Distance To Xmax:\s*([\d.Ee+-]+)\s*km", text)
    ground_alt_m = _parse_ground_alt_m(text)

    total_cpu_s = _parse_cpu_seconds(_search1(r"Total CPU time:\s*(.+)", text))
    if total_cpu_s is None:
        total_cpu_s = _parse_cpu_seconds(_search1(r"Avg\.\s*CPU time per shower:\s*(.+)", text))

    comp_str = _search1(r"Completed showers:\s*(\d+)", text)
    if comp_str is None and total_cpu_s is not None:
        comp_str = _search1(r"Total number of showers:\s*(\d+)", text)
    completed = int(comp_str) if comp_str is not None else 0
    n_ant_sry = _count_fresnel_antennas(text)

    return {
        "PrimaryType": primary,
        "Energy_GeV": energy_gev,
        "Zenith_Deg": zen_deg,
        "Azimuth_Deg": az_deg,
        "Xmax_g_cm2": xmax_g,
        "XmaxDistance_km": xmax_dist_km,
        "GroundAlt_m": ground_alt_m,
        "NAntennas_SRY": n_ant_sry,
        "TotalCPUTime_s": total_cpu_s,
        "CompletedShowers": completed,
    }


# ---------------------------------------------------------------------------
# antpos.dat & trace parsing
# ---------------------------------------------------------------------------
def parse_antpos_text(text: str) -> Dict[int, Tuple[str, float, float, float]]:
    """
    Parse ZHAireS ``antpos.dat`` lines:
        <1-based idx> <AntennaID> <Rel_N> <Rel_W> <Abs_Z>
    Returns dict mapping 0-based antenna index -> (AntennaID, Rel_N, Rel_W, Abs_Z).
    """
    out: Dict[int, Tuple[str, float, float, float]] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            idx_1 = int(parts[0])
            aid = str(parts[1])
            rn, rw, az = float(parts[2]), float(parts[3]), float(parts[4])
            out[idx_1 - 1] = (aid, rn, rw, az)
        except ValueError:
            continue
    return out


def _encode_trace(arr: np.ndarray, zlib_level: int) -> bytes:
    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    return zlib.compress(raw, zlib_level)


def _pack_antenna_array(
    ant_idx: int,
    ant_meta: Tuple[str, float, float, float],
    data: np.ndarray,
    store_traces: bool,
    zlib_level: int,
) -> Tuple[tuple, Optional[tuple]]:
    """Compute summary peak row and optional compressed trace row for one antenna."""
    aid, rn, rw, az = ant_meta
    t = data[:, 0].astype(np.float64, copy=False)
    ex = data[:, 1].astype(np.float32, copy=False)
    ey = data[:, 2].astype(np.float32, copy=False)
    ez = data[:, 3].astype(np.float32, copy=False)

    n_samp = len(t)
    t0 = float(t[0]) if n_samp > 0 else 0.0
    dt = float(t[1] - t[0]) if n_samp > 1 else 0.5

    if n_samp > 0:
        pk_ex_abs = float(np.max(np.abs(ex)))
        pk_ey_abs = float(np.max(np.abs(ey)))
        pk_ez_abs = float(np.max(np.abs(ez)))
        pk_mod = float(np.max(np.sqrt(ex.astype(np.float64) ** 2 + ey.astype(np.float64) ** 2 + ez.astype(np.float64) ** 2)))
        pk_ex_pos = float(np.max(ex))
        pk_ey_pos = float(np.max(ey))
        pk_ez_pos = float(np.max(ez))
    else:
        pk_ex_abs = pk_ey_abs = pk_ez_abs = pk_mod = 0.0
        pk_ex_pos = pk_ey_pos = pk_ez_pos = 0.0

    ant_row = (
        ant_idx, aid, rn, rw, az, n_samp, t0, dt,
        pk_ex_abs, pk_ey_abs, pk_ez_abs, pk_mod,
        pk_ex_pos, pk_ey_pos, pk_ez_pos,
    )
    if store_traces:
        tr_row = (
            ant_idx, aid, t0, dt,
            _encode_trace(ex, zlib_level),
            _encode_trace(ey, zlib_level),
            _encode_trace(ez, zlib_level),
        )
    else:
        tr_row = None
    return ant_row, tr_row


def _parse_timefresnel_dat(
    buf: io.BytesIO,
    antpos: Dict[int, Tuple[str, float, float, float]],
    store_traces: bool,
    zlib_level: int,
) -> Tuple[List[tuple], List[tuple]]:
    """Fallback parser for unsplit ZHAireS ``timefresnel-root.dat``."""
    data = np.loadtxt(buf)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 5:
        return [], []
    # ReducedDATOutput On: col0=ant_id (1-based), col1=time_ns, col2=Ex, col3=Ey, col4=Ez
    ant_ids = data[:, 0].astype(int)
    ant_rows, tr_rows = [], []
    for a1 in np.unique(ant_ids):
        m = ant_ids == a1
        idx0 = int(a1) - 1
        meta = antpos.get(idx0, (str(a1), 0.0, 0.0, 0.0))
        ar, tr = _pack_antenna_array(idx0, meta, data[m, 1:5], store_traces, zlib_level)
        ant_rows.append(ar)
        if tr is not None:
            tr_rows.append(tr)
    return ant_rows, tr_rows


# ---------------------------------------------------------------------------
# Worker functions
# ---------------------------------------------------------------------------
_TRACE_RE = re.compile(r"^a(\d+)\.trace$")


def _derive_shower_name(event_name: str) -> str:
    """Strip trailing '_r<k>' reuse suffix from EventName to recover ShowerName."""
    return re.sub(r"_r\d+$", "", event_name)


def _process_particle_shower(item: Tuple[str, str]) -> Optional[Tuple]:
    """Parse one particle-only AIRES shower (directory, .sry file, or .tgz archive)."""
    sh_name, path = item
    try:
        sry_text = None
        if os.path.isdir(path):
            sry_files = sorted(glob.glob(os.path.join(path, "*.sry")))
            if sry_files:
                with open(sry_files[0], "r", errors="replace") as f:
                    sry_text = f.read()
        elif path.endswith(".sry"):
            with open(path, "r", errors="replace") as f:
                sry_text = f.read()
        elif path.endswith((".tgz", ".tar.gz")):
            with tarfile.open(path, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.endswith(".sry"):
                        sry_text = tf.extractfile(m).read().decode("utf-8", errors="replace")
                        break
        if not sry_text:
            return None
        meta = parse_sry_text(sry_text)
        return (
            sh_name,
            meta["PrimaryType"],
            meta["Energy_GeV"],
            meta["Zenith_Deg"],
            meta["Azimuth_Deg"],
            meta["Xmax_g_cm2"],
            meta["XmaxDistance_km"],
            meta["TotalCPUTime_s"],
            meta["CompletedShowers"],
            path,
        )
    except Exception:
        return None


def _process_radio_event(args_tuple: Tuple[str, str, str, bool, int]) -> Optional[Dict[str, object]]:
    """Parse one Stage 5 ZHAireS radio event (directory or .tgz/.tar.gz archive)."""
    ev_name, ring, path, store_traces, zlib_level = args_tuple
    try:
        sry_text = None
        antpos: Dict[int, Tuple[str, float, float, float]] = {}
        ant_rows: List[tuple] = []
        tr_rows: List[tuple] = []

        if os.path.isdir(path):
            sry_files = sorted(glob.glob(os.path.join(path, "*.sry")))
            if sry_files:
                with open(sry_files[0], "r", errors="replace") as f:
                    sry_text = f.read()

            antpos_file = os.path.join(path, "antpos.dat")
            if os.path.isfile(antpos_file):
                with open(antpos_file, "r", errors="replace") as f:
                    antpos = parse_antpos_text(f.read())

            # Look for raw a<idx>.trace files
            trace_files = []
            for fn in os.listdir(path):
                m = _TRACE_RE.match(fn)
                if m:
                    trace_files.append((int(m.group(1)), os.path.join(path, fn)))
            trace_files.sort()

            if trace_files:
                for idx0, fpath in trace_files:
                    data = np.loadtxt(fpath)
                    if data.ndim != 2 or data.shape[1] < 4:
                        continue
                    meta_a = antpos.get(idx0, (str(idx0 + 1), 0.0, 0.0, 0.0))
                    ar, tr = _pack_antenna_array(idx0, meta_a, data, store_traces, zlib_level)
                    ant_rows.append(ar)
                    if tr is not None:
                        tr_rows.append(tr)
            else:
                dat_file = os.path.join(path, "timefresnel-root.dat")
                if os.path.isfile(dat_file):
                    with open(dat_file, "rb") as f:
                        ant_rows, tr_rows = _parse_timefresnel_dat(
                            io.BytesIO(f.read()), antpos, store_traces, zlib_level
                        )

        elif path.endswith((".tgz", ".tar.gz")):
            with tarfile.open(path, "r:gz") as tf:
                members = [m for m in tf.getmembers() if m.isfile()]
                trace_members = []
                dat_member = None
                for m in members:
                    base = os.path.basename(m.name)
                    if base.endswith(".sry") and sry_text is None:
                        sry_text = tf.extractfile(m).read().decode("utf-8", errors="replace")
                    elif base == "antpos.dat":
                        antpos = parse_antpos_text(tf.extractfile(m).read().decode("utf-8", errors="replace"))
                    elif base == "timefresnel-root.dat":
                        dat_member = m
                    else:
                        mt = _TRACE_RE.match(base)
                        if mt:
                            trace_members.append((int(mt.group(1)), m))
                trace_members.sort(key=lambda x: x[0])

                if trace_members:
                    for idx0, m in trace_members:
                        raw_bytes = tf.extractfile(m).read()
                        data = np.loadtxt(io.BytesIO(raw_bytes))
                        if data.ndim != 2 or data.shape[1] < 4:
                            continue
                        meta_a = antpos.get(idx0, (str(idx0 + 1), 0.0, 0.0, 0.0))
                        ar, tr = _pack_antenna_array(idx0, meta_a, data, store_traces, zlib_level)
                        ant_rows.append(ar)
                        if tr is not None:
                            tr_rows.append(tr)
                elif dat_member is not None:
                    raw_bytes = tf.extractfile(dat_member).read()
                    ant_rows, tr_rows = _parse_timefresnel_dat(
                        io.BytesIO(raw_bytes), antpos, store_traces, zlib_level
                    )

        if sry_text is None and not ant_rows:
            return None

        meta = parse_sry_text(sry_text) if sry_text else {
            "PrimaryType": None, "Energy_GeV": None, "Zenith_Deg": None,
            "Azimuth_Deg": None, "Xmax_g_cm2": None, "XmaxDistance_km": None,
            "GroundAlt_m": None, "NAntennas_SRY": 0, "TotalCPUTime_s": None,
            "CompletedShowers": 0,
        }
        n_sry = int(meta["NAntennas_SRY"] or 0)
        n_tr = len(ant_rows)
        has_all = 1 if (n_tr > 0 and (n_sry == 0 or n_tr >= n_sry)) else 0

        ev_row = (
            ev_name,
            ring,
            _derive_shower_name(ev_name),
            meta["PrimaryType"],
            meta["Energy_GeV"],
            meta["Zenith_Deg"],
            meta["Azimuth_Deg"],
            meta["Xmax_g_cm2"],
            meta["XmaxDistance_km"],
            meta["GroundAlt_m"],
            n_sry,
            n_tr,
            meta["TotalCPUTime_s"],
            int(meta["CompletedShowers"] or 0),
            has_all,
            path,
        )
        return {
            "ev_row": ev_row,
            "ant_rows": [(ev_name, ring, *r) for r in ant_rows],
            "tr_rows": [(ev_name, ring, *r) for r in tr_rows],
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Discovery & SQLite initialization
# ---------------------------------------------------------------------------
def discover_entries(root_dir: str) -> List[Tuple[str, str]]:
    """
    Discover simulation entries in ``root_dir``:
      - subdirectories (<Name>/)
      - .tgz / .tar.gz archives (<Name>.tgz)
      - standalone .sry files (<Name>.sry)
    """
    entries: Dict[str, str] = {}
    for name in sorted(os.listdir(root_dir)):
        full = os.path.join(root_dir, name)
        if os.path.isdir(full):
            entries[name] = full
        elif name.endswith(".tar.gz"):
            entries[name[:-7]] = full
        elif name.endswith(".tgz"):
            entries[name[:-4]] = full
        elif name.endswith(".sry"):
            entries.setdefault(name[:-4], full)
    return sorted(entries.items())


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ParticleShowers (
    ShowerName TEXT PRIMARY KEY,
    PrimaryType TEXT,
    Energy_GeV REAL,
    Zenith_Deg REAL,
    Azimuth_Deg REAL,
    Xmax_g_cm2 REAL,
    XmaxDistance_km REAL,
    TotalCPUTime_s REAL,
    CompletedShowers INTEGER,
    SourcePath TEXT
);

CREATE TABLE IF NOT EXISTS RadioEvents (
    EventName TEXT,
    Ring TEXT,
    ShowerName TEXT,
    PrimaryType TEXT,
    Energy_GeV REAL,
    Zenith_Deg REAL,
    Azimuth_Deg REAL,
    Xmax_g_cm2 REAL,
    XmaxDistance_km REAL,
    GroundAlt_m REAL,
    NAntennas_SRY INTEGER,
    NAntennas_Traces INTEGER,
    TotalCPUTime_s REAL,
    CompletedShowers INTEGER,
    HasAllTraces INTEGER,
    SourcePath TEXT,
    PRIMARY KEY (EventName, Ring)
);

CREATE TABLE IF NOT EXISTS Antennas (
    EventName TEXT,
    Ring TEXT,
    AntennaIdx INTEGER,
    AntennaID TEXT,
    Rel_N REAL,
    Rel_W REAL,
    Abs_Z REAL,
    NSamples INTEGER,
    t0 REAL,
    dt REAL,
    Peak_Ex_abs REAL,
    Peak_Ey_abs REAL,
    Peak_Ez_abs REAL,
    Peak_Mod REAL,
    Peak_Ex_pos REAL,
    Peak_Ey_pos REAL,
    Peak_Ez_pos REAL,
    PRIMARY KEY (EventName, Ring, AntennaIdx)
);

CREATE TABLE IF NOT EXISTS ZHAireSTraces (
    EventName TEXT,
    Ring TEXT,
    AntennaIdx INTEGER,
    AntennaID TEXT,
    t0 REAL,
    dt REAL,
    Ex BLOB,
    Ey BLOB,
    Ez BLOB,
    PRIMARY KEY (EventName, Ring, AntennaIdx)
);

CREATE INDEX IF NOT EXISTS idx_radio_shower ON RadioEvents(ShowerName);
CREATE INDEX IF NOT EXISTS idx_ant_event ON Antennas(EventName, Ring);
CREATE INDEX IF NOT EXISTS idx_tr_event ON ZHAireSTraces(EventName, Ring);
"""


def init_db(db_path: str) -> sqlite3.Connection:
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def collect_particle_dir(conn: sqlite3.Connection, showers_dir: str, workers: int, resume: bool):
    entries = discover_entries(showers_dir)
    if resume:
        done = {
            r[0]
            for r in conn.execute(
                "SELECT ShowerName FROM ParticleShowers WHERE CompletedShowers >= 1"
            ).fetchall()
        }
        entries = [(n, p) for n, p in entries if n not in done]

    print(f"[ParticleShowers] Scanning {len(entries)} entries in {showers_dir} ({workers} workers)...")
    if not entries:
        return

    t0 = time.perf_counter()
    cur = conn.cursor()
    batch = []
    n_ok = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_process_particle_shower, entries, chunksize=32), 1):
            if res is not None:
                batch.append(res)
                n_ok += 1
            if len(batch) >= 500:
                cur.executemany(
                    "INSERT OR REPLACE INTO ParticleShowers VALUES (?,?,?,?,?,?,?,?,?,?)",
                    batch,
                )
                conn.commit()
                batch.clear()
            if i % 2000 == 0 or i == len(entries):
                print(f"  ParticleShowers: {i}/{len(entries)} processed ({n_ok} valid, {time.perf_counter()-t0:.1f}s)")
    if batch:
        cur.executemany(
            "INSERT OR REPLACE INTO ParticleShowers VALUES (?,?,?,?,?,?,?,?,?,?)",
            batch,
        )
        conn.commit()


def collect_radio_dir(
    conn: sqlite3.Connection,
    radio_dir: str,
    ring: str,
    workers: int,
    resume: bool,
    store_traces: bool,
    zlib_level: int,
):
    entries = discover_entries(radio_dir)
    if resume:
        done = {
            r[0]
            for r in conn.execute(
                "SELECT EventName FROM RadioEvents WHERE Ring = ? AND CompletedShowers >= 1 AND HasAllTraces = 1",
                (ring,),
            ).fetchall()
        }
        entries = [(n, p) for n, p in entries if n not in done]

    print(f"[RadioEvents:{ring}] Scanning {len(entries)} entries in {radio_dir} ({workers} workers, traces={store_traces})...")
    if not entries:
        return

    tasks = [(n, ring, p, store_traces, zlib_level) for n, p in entries]
    t0 = time.perf_counter()
    cur = conn.cursor()
    ev_batch, ant_batch, tr_batch = [], [], []
    n_ok, n_complete, n_ant_tot = 0, 0, 0

    def _flush():
        if ev_batch:
            cur.executemany(
                "INSERT OR REPLACE INTO RadioEvents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ev_batch,
            )
            ev_batch.clear()
        if ant_batch:
            cur.executemany(
                "INSERT OR REPLACE INTO Antennas VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ant_batch,
            )
            ant_batch.clear()
        if tr_batch:
            cur.executemany(
                "INSERT OR REPLACE INTO ZHAireSTraces VALUES (?,?,?,?,?,?,?,?,?)",
                tr_batch,
            )
            tr_batch.clear()
        conn.commit()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_process_radio_event, tasks, chunksize=8), 1):
            if res is not None:
                ev_row = res["ev_row"]
                ev_batch.append(ev_row)
                ant_batch.extend(res["ant_rows"])
                tr_batch.extend(res["tr_rows"])
                n_ok += 1
                n_ant_tot += len(res["ant_rows"])
                if ev_row[13] >= 1 and ev_row[14] == 1:
                    n_complete += 1
            if len(ev_batch) >= 100:
                _flush()
            if i % 500 == 0 or i == len(tasks):
                dt = time.perf_counter() - t0
                rate = i / max(dt, 1e-6)
                print(
                    f"  RadioEvents[{ring}]: {i}/{len(tasks)} ({n_complete} complete, "
                    f"{n_ant_tot} antennas, {rate:.1f} ev/s, {dt:.1f}s)"
                )
    _flush()


def main():
    parser = argparse.ArgumentParser(
        description="Collect Stage 2 AIRES particle showers and Stage 5 ZHAireS radio events into one compact SQLite DB."
    )
    parser.add_argument("--showers-dir", default=None, help="Directory of particle-only AIRES shower runs.")
    parser.add_argument("--inner-dir", default=None, help="Directory of Stage 5 ZHAireS runs (0-10 km hexagon).")
    parser.add_argument("--outskirts-dir", default=None, help="Directory of Stage 5 ZHAireS runs (10-20 km outskirts).")
    parser.add_argument("--out-db", required=True, help="Output SQLite database path.")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="Parallel worker processes.")
    parser.add_argument("--resume", action="store_true", help="Skip already-complete entries in existing --out-db.")
    parser.add_argument("--no-traces", action="store_true", help="Store only metadata & peaks (skip ZHAireSTraces BLOBs).")
    parser.add_argument("--zlib-level", type=int, default=1, help="zlib compression level 1-9 (default: 1).")
    args = parser.parse_args()

    if not any([args.showers_dir, args.inner_dir, args.outskirts_dir]):
        parser.error("Provide at least one of --showers-dir, --inner-dir, or --outskirts-dir.")

    t_start = time.perf_counter()
    conn = init_db(args.out_db)

    if args.showers_dir:
        collect_particle_dir(conn, args.showers_dir, args.workers, args.resume)
    if args.inner_dir:
        collect_radio_dir(conn, args.inner_dir, "inner", args.workers, args.resume, not args.no_traces, args.zlib_level)
    if args.outskirts_dir:
        collect_radio_dir(conn, args.outskirts_dir, "outskirts", args.workers, args.resume, not args.no_traces, args.zlib_level)

    # Switch back to DELETE journal mode for clean single-file scp transfer
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("PRAGMA journal_mode=DELETE")
    n_sh = conn.execute("SELECT COUNT(*) FROM ParticleShowers").fetchone()[0]
    n_in = conn.execute("SELECT COUNT(*) FROM RadioEvents WHERE Ring='inner'").fetchone()[0]
    n_out = conn.execute("SELECT COUNT(*) FROM RadioEvents WHERE Ring='outskirts'").fetchone()[0]
    n_tr = conn.execute("SELECT COUNT(*) FROM ZHAireSTraces").fetchone()[0]
    conn.close()

    sz_mb = os.path.getsize(args.out_db) / 1e6
    print(
        f"\nDone in {time.perf_counter()-t_start:.1f}s -> {args.out_db} ({sz_mb:.1f} MB)\n"
        f"  ParticleShowers: {n_sh}\n"
        f"  RadioEvents:     {n_in} inner, {n_out} outskirts\n"
        f"  ZHAireSTraces:   {n_tr} compressed waveforms"
    )


if __name__ == "__main__":
    main()
