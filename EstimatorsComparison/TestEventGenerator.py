#!/usr/bin/env python3
"""
Test Event Generator for DC3 Estimators Comparison.

Given a ZHAireS EventLibrary directory, an interpolator (RM1, RM2, or Arsene),
and an output mode (efield, voltage, or adc), evaluates all antennas of all
events in the EventLibrary (1 core at (0, 0, 0), no trigger threshold) and
writes a TriggeredEvents-compatible SQLite database saving all nonzero traces.

Output filename:
    <out_dir>/<EventLibrary_name>_<interpolator>_<mode>.sqlite
"""

import argparse
import glob
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EG_DIR = _REPO_ROOT / "4-DC3EventGenerator"
_COMMON_DIR = _REPO_ROOT / "DC3Common"
for _p in (str(_EG_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import OutputDatabase
import utils

EVENT_TABLES_SQL = """
    CREATE TABLE IF NOT EXISTS Events (
        EventID INTEGER PRIMARY KEY AUTOINCREMENT,
        EventName TEXT,
        ShowerName TEXT,
        RandomSeed TEXT,
        PrimaryType TEXT,
        Energy_GeV REAL,
        Zenith_Deg REAL,
        Azimuth_Deg REAL,
        Xmax_g_cm2 REAL,
        XmaxAltitude_km REAL,
        XmaxDistance_km REAL,
        EmFraction REAL,
        Core_N REAL,
        Core_W REAL,
        Core_U REAL,
        Xmax_N REAL,
        Xmax_W REAL,
        Xmax_U REAL,
        EventWeight REAL,
        Tries INTEGER,
        Triggers INTEGER,
        NaturalRate_per_yr REAL
    );
    CREATE TABLE IF NOT EXISTS TriggeredAntennas (
        EventID INTEGER,
        AntennaID TEXT,
        Rel_N REAL,
        Rel_W REAL,
        Rel_U REAL,
        Amplitude REAL,
        TriggerTime REAL,
        FOREIGN KEY(EventID) REFERENCES Events(EventID)
    );
    CREATE TABLE IF NOT EXISTS TestedCores (
        EventID INTEGER,
        Core_N REAL,
        Core_W REAL,
        Triggered INTEGER,
        FOREIGN KEY(EventID) REFERENCES Events(EventID)
    );
    CREATE TABLE IF NOT EXISTS AntennaTraces (
        EventID INTEGER,
        AntennaID TEXT,
        Rel_N REAL,
        Rel_W REAL,
        Rel_U REAL,
        Time BLOB,
        Ex BLOB,
        Ey BLOB,
        Ez BLOB,
        FOREIGN KEY(EventID) REFERENCES Events(EventID)
    );
    CREATE INDEX IF NOT EXISTS idx_tested_cores_event ON TestedCores(EventID);
    CREATE INDEX IF NOT EXISTS idx_triggered_ant_event ON TriggeredAntennas(EventID);
    CREATE INDEX IF NOT EXISTS idx_antenna_traces_event ON AntennaTraces(EventID);
"""


def _parse_sry_metadata(sry_path: str) -> Dict[str, float]:
    """Parse primary, energy (GeV), zenith/azimuth (deg), ground alt (m), and Xmax distance (km)."""
    meta: Dict[str, object] = {}
    with open(sry_path, "r") as f:
        for line in f:
            if "Primary particle:" in line:
                meta["primary"] = line.split(":", 1)[1].strip()
            elif "Primary energy:" in line and ("PeV" in line or "EeV" in line or "GeV" in line):
                m = re.search(r"([0-9.eE+-]+)\s*(GeV|PeV|EeV)", line)
                if m:
                    val, unit = float(m.group(1)), m.group(2)
                    scale = {"GeV": 1.0, "PeV": 1e6, "EeV": 1e9}[unit]
                    meta["energy_GeV"] = val * scale
            elif "Primary zenith angle:" in line:
                meta["zenith_deg"] = float(re.search(r"([0-9.+-]+)\s*deg", line).group(1))
            elif "Primary azimuth angle:" in line:
                meta["azimuth_deg"] = float(re.search(r"([0-9.+-]+)\s*deg", line).group(1))
            elif "Ground altitude:" in line:
                meta["alt_m"] = float(re.search(r"([0-9.+-]+)\s*km", line).group(1)) * 1000.0
            elif "Distance To Xmax:" in line:
                meta["xmax_dist_km"] = float(re.search(r"([0-9.+-]+)\s*km", line).group(1))
    required = ("primary", "energy_GeV", "zenith_deg", "azimuth_deg", "alt_m", "xmax_dist_km")
    missing = [k for k in required if k not in meta]
    if missing:
        raise ValueError(f"Missing {missing} in '{sry_path}'")
    return meta  # type: ignore[return-value]


def _load_antpos(antpos_path: str) -> Tuple[List[str], np.ndarray]:
    """Load antenna IDs and (N, 3) ASL coordinates from ZHAireS antpos.dat."""
    ant_ids: List[str] = []
    coords: List[List[float]] = []
    with open(antpos_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            ant_ids.append(str(parts[1]).strip())
            coords.append([float(parts[2]), float(parts[3]), float(parts[4])])
    return ant_ids, np.asarray(coords, dtype=float)


def _lookup_em_fractions(sim_dir: Path) -> Dict[str, float]:
    """Look up EmFraction by ShowerName from sibling DEBUGFluxWithZHAireSXmax.sqlite if present."""
    parent = sim_dir.resolve().parent
    candidates = sorted(parent.glob("*Xmax*.sqlite"))
    for db in candidates:
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rows = conn.execute("SELECT ShowerName, EmFraction FROM Showers WHERE EmFraction IS NOT NULL").fetchall()
            conn.close()
            if rows:
                return {str(name): float(frac) for name, frac in rows}
        except Exception:
            continue
    return {}


def _heitler_em_fraction(primary: str, energy_GeV: float) -> float:
    a_mass = 56.0 if primary.lower().startswith("iron") else 1.0
    return float(np.clip(1.0 - (energy_GeV / (a_mass * 20.0)) ** (-0.15), 0.0, 1.0))


def _canonical_interpolator(name: str) -> Tuple[str, str]:
    key = name.strip().lower()
    if key in ("rm1", "radiomorphing", "radiomorphing1"):
        return "RM1", "RadioMorphing"
    if key in ("rm2", "radiomorphing2"):
        return "RM2", "RadioMorphing2"
    if key in ("arsene", "arseneemulator"):
        return "Arsene", "ArseneEmulator"
    if key in ("farsim", "farsimwaveform"):
        return "FarSim", "FarSim"
    raise ValueError(f"Unknown interpolator '{name}'. Use RM1, RM2, Arsene, or FarSim.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an estimator on all events/antennas in a ZHAireS EventLibrary."
    )
    parser.add_argument("sim_dir", help="Path to ZHAireS EventLibrary directory.")
    parser.add_argument("interpolator", help="Estimator name: RM1, RM2, Arsene, or FarSim.")
    parser.add_argument("mode", choices=["efield", "voltage", "adc"], help="Output mode.")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent),
        help="Output directory for the SQLite file (default: EstimatorsComparison/).",
    )
    parser.add_argument(
        "--python",
        dest="pulse_emulator_python",
        default=None,
        help="Python interpreter for ArseneEmulator (defaults to <repo>/env_312/bin/python if present).",
    )
    parser.add_argument("--t-pre", type=float, default=None, help="Pre-peak window in ns (e.g. 250).")
    parser.add_argument("--t-post", type=float, default=None, help="Post-peak window in ns (e.g. 750).")
    parser.add_argument("--sampling-rate", type=float, default=None, help="Output sampling rate in Hz (e.g. 500e6 or 2e9).")
    parser.add_argument(
        "--rf-chain",
        choices=["arsene", "dc3", "farsim"],
        default="arsene",
        help="RF chain for voltage/adc mode: arsene (ArseneRF, default; alias dc3) or farsim (FarSimRF).",
    )
    parser.add_argument(
        "--template",
        default=None,
        help="Optional FarSim waveform template (e.g. ring_blend_kernel_trace, kernel_trace, asymmetric_tail, bipolar_derivative).",
    )
    args = parser.parse_args()

    sim_dir = Path(args.sim_dir).resolve()
    if not sim_dir.is_dir():
        raise FileNotFoundError(f"EventLibrary directory not found: '{sim_dir}'")

    interp_tag, interp_setting = _canonical_interpolator(args.interpolator)
    mode = args.mode.strip().lower()
    os.makedirs(args.out_dir, exist_ok=True)
    rf_suffix = "_FarSimRF" if (mode in ("voltage", "adc") and args.rf_chain == "farsim") else ""
    tmpl_suffix = f"_{args.template}" if (interp_tag == "FarSim" and args.template) else ""
    out_db = os.path.join(args.out_dir, f"{sim_dir.name}_{interp_tag}{tmpl_suffix}{rf_suffix}_{mode}.sqlite")
    OutputDatabase.delete_old_output(out_db)

    event_dirs = sorted(
        d for d in sim_dir.iterdir() if d.is_dir() and (d / "antpos.dat").is_file()
    )
    if not event_dirs:
        raise RuntimeError(f"No event directories with antpos.dat found in '{sim_dir}'")

    em_map = _lookup_em_fractions(sim_dir)
    rm1_path = str(_EG_DIR / "RadioMorphinInterpolator" / "RadioMorphing")
    rm1_rf_chain = None
    rm2_lib = None
    arsene_em = None
    arsene_mod = None
    farsim_lib = None
    farsim_mod = None
    rmi2 = None
    rmi = None

    use_farsim_rf = mode in ("voltage", "adc") and args.rf_chain == "farsim"
    init_mode = "efield" if use_farsim_rf else mode
    farsim_rf_chain = None
    if use_farsim_rf:
        from FarSimAntennaResponse import init_farsim_antenna_response
        farsim_rf_chain = init_farsim_antenna_response()

    t_init = time.perf_counter()
    if interp_tag == "RM1":
        import RadioMorphinInterpolator.AntennaInterpolator as rmi
        if init_mode in ("voltage", "adc"):
            from AntennaResponse import init_antenna_response
            rm1_rf_chain = init_antenna_response()
    elif interp_tag == "RM2":
        import RadioMorphinInterpolator.AntennaInterpolator2 as rmi2
        rm2_lib = rmi2.InitInterpolator(trace_mode=init_mode)
    elif interp_tag == "FarSim":
        import FarSimInterpolator.AntennaInterpolator2 as farsim_mod
        fs_kwargs = {"trace_mode": init_mode}
        if args.template:
            fs_kwargs["template"] = args.template
        farsim_lib = farsim_mod.InitInterpolator(**fs_kwargs)
    else:
        import ArseneInterpolator.AntennaInterpolator2 as arsene_mod
        py_exec = args.pulse_emulator_python
        if py_exec is None:
            default_venv = _REPO_ROOT / "env_312" / "bin" / "python"
            if default_venv.is_file():
                py_exec = str(default_venv)
        arsene_em = arsene_mod.InitInterpolator(trace_mode=init_mode, python_executable=py_exec)

    print(f"Initialized {interp_tag} (mode='{mode}') in {time.perf_counter() - t_init:.2f} s.")

    conn = sqlite3.connect(out_db)
    cur = conn.cursor()
    cur.executescript(EVENT_TABLES_SQL)
    cur.execute("CREATE TABLE IF NOT EXISTS RunSettings (Name TEXT PRIMARY KEY, Value TEXT)")
    run_settings = {
        "Interpolator": interp_setting,
        "TraceMode": mode,
        "RFChain": "FarSimRF" if (mode in ("voltage", "adc") and args.rf_chain == "farsim") else "ArseneRF",
        "sim_dir": str(sim_dir),
        "save_traces": "nonzero",
    }
    if args.t_pre is not None:
        run_settings["t_pre"] = repr(args.t_pre)
    if args.t_post is not None:
        run_settings["t_post"] = repr(args.t_post)
    if args.sampling_rate is not None:
        run_settings["sampling_rate"] = repr(args.sampling_rate)
    if interp_tag == "FarSim" and args.template:
        run_settings["FarSimTemplate"] = args.template
    cur.executemany(
        "INSERT OR REPLACE INTO RunSettings (Name, Value) VALUES (?, ?)",
        list(run_settings.items()),
    )
    conn.commit()

    t_run = time.perf_counter()
    total_nonzero = 0
    for ev_dir in event_dirs:
        sry_files = sorted(ev_dir.glob("*.sry"))
        if not sry_files:
            continue
        meta = _parse_sry_metadata(str(sry_files[0]))
        ant_ids, ant_pos_asl = _load_antpos(str(ev_dir / "antpos.dat"))
        if len(ant_ids) == 0:
            continue

        ev_name = ev_dir.name
        sh_name = re.sub(r"_r\d+$", "", ev_name)
        primary = str(meta["primary"])
        energy_GeV = float(meta["energy_GeV"])
        energy_EeV = energy_GeV * 1e-9
        zen = float(meta["zenith_deg"])
        az = float(meta["azimuth_deg"])
        alt_m = float(meta["alt_m"])
        xmax_dist_km = float(meta["xmax_dist_km"])
        em_frac = em_map.get(sh_name, _heitler_em_fraction(primary, energy_GeV))
        e_em_GeV = energy_GeV * em_frac

        zen_rad, az_rad = np.radians(zen), np.radians(az)
        k_vec = np.array(
            [np.sin(zen_rad) * np.cos(az_rad), np.sin(zen_rad) * np.sin(az_rad), np.cos(zen_rad)],
            dtype=float,
        )
        xmax_rel = xmax_dist_km * 1000.0 * k_vec

        if interp_tag == "RM1":
            traces = rmi.AntennaInterpolator(
                rm1_path, primary, energy_EeV, zen, az, alt_m, False, ant_pos_asl,
                trace_mode=init_mode, rf_chain=rm1_rf_chain, XmaxDistance_km=xmax_dist_km,
            )
        elif interp_tag == "RM2":
            traces = rmi2.AntennaInterpolator(
                rm2_lib, primary, energy_EeV, zen, az, alt_m, False, ant_pos_asl,
                XmaxDistance_km=xmax_dist_km,
            )
        elif interp_tag == "FarSim":
            traces = farsim_mod.AntennaInterpolator(
                farsim_lib, primary, energy_EeV, zen, az, alt_m, False, ant_pos_asl,
                XmaxDistance_km=xmax_dist_km,
            )
        else:
            traces = arsene_mod.AntennaInterpolator(
                arsene_em, primary, energy_EeV, zen, az, alt_m, False, ant_pos_asl,
                XmaxDistance_km=xmax_dist_km, E_em_GeV=e_em_GeV,
            )

        if use_farsim_rf:
            from FarSimAntennaResponse import apply_farsim_antenna_response
            xmax_abs = np.array([0.0, 0.0, alt_m], dtype=float) + xmax_rel
            t_out, v_out = apply_farsim_antenna_response(
                farsim_rf_chain, traces[:, 1:, :], ant_pos_asl, xmax_abs, mode=mode, t_ns=traces[:, 0, :]
            )
            traces = np.concatenate([t_out[:, None, :], v_out], axis=1)

        if args.t_pre is not None or args.t_post is not None or args.sampling_rate is not None:
            traces = utils.trim_and_resample_traces(
                traces,
                t_pre=args.t_pre,
                t_post=args.t_post,
                sampling_rate_hz=args.sampling_rate,
            )

        cur.execute(
            """
            INSERT INTO Events (
                EventName, ShowerName, RandomSeed, PrimaryType, Energy_GeV, Zenith_Deg, Azimuth_Deg,
                Xmax_g_cm2, XmaxAltitude_km, XmaxDistance_km, EmFraction,
                Core_N, Core_W, Core_U, Xmax_N, Xmax_W, Xmax_U,
                EventWeight, Tries, Triggers, NaturalRate_per_yr
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev_name, sh_name, "0", primary, energy_GeV, zen, az,
                None, None, xmax_dist_km, em_frac,
                0.0, 0.0, 0.0, float(xmax_rel[0]), float(xmax_rel[1]), float(xmax_rel[2]),
                1.0, 1, 1, 1.0,
            ),
        )
        ev_id = cur.lastrowid
        cur.execute(
            "INSERT INTO TestedCores (EventID, Core_N, Core_W, Triggered) VALUES (?, 0.0, 0.0, 1)",
            (ev_id,),
        )

        for i, aid in enumerate(ant_ids):
            t_arr, c0, c1, c2 = traces[i]
            mod = np.sqrt(c0**2 + c1**2 + c2**2)
            peak = float(np.max(mod))
            t_pk = float(t_arr[int(np.argmax(mod))]) if peak > 0 else None
            rel_u = float(ant_pos_asl[i, 2] - alt_m)
            cur.execute(
                """
                INSERT INTO TriggeredAntennas (EventID, AntennaID, Rel_N, Rel_W, Rel_U, Amplitude, TriggerTime)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ev_id, aid, float(ant_pos_asl[i, 0]), float(ant_pos_asl[i, 1]), rel_u, peak, t_pk),
            )
            if peak > 0.0:
                total_nonzero += 1
                cur.execute(
                    """
                    INSERT INTO AntennaTraces (EventID, AntennaID, Rel_N, Rel_W, Rel_U, Time, Ex, Ey, Ez)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev_id, aid,
                        float(ant_pos_asl[i, 0]), float(ant_pos_asl[i, 1]), rel_u,
                        np.asarray(t_arr, dtype=np.float32).tobytes(),
                        np.asarray(c0, dtype=np.float32).tobytes(),
                        np.asarray(c1, dtype=np.float32).tobytes(),
                        np.asarray(c2, dtype=np.float32).tobytes(),
                    ),
                )
        conn.commit()
        print(f"  {ev_name}: {len(ant_ids)} antennas evaluated")

    conn.close()
    if arsene_em is not None:
        arsene_mod.CloseInterpolator(arsene_em)

    print(f"\nSaved {len(event_dirs)} events ({total_nonzero} nonzero traces) to {out_db} in {time.perf_counter() - t_run:.2f} s.")


if __name__ == "__main__":
    main()
