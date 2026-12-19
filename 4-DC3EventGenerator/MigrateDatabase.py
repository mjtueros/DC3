#!/usr/bin/env python3
"""
MigrateDatabase.py
==================
Upgrades legacy DC3 Stage-4 (EventGenerator) SQLite databases in-place to the
current schema:

1. ``AntennaTraces``:
   Migrates legacy ``(Time BLOB, Ex BLOB, Ey BLOB, Ez BLOB)`` uncompressed
   ``float32`` tables to the compact ``(t0 REAL, dt REAL, Ex BLOB, Ey BLOB,
   Ez BLOB)`` schema with ``zlib`` (level 1) compressed ``float32`` BLOBs
   (~7x smaller, lossless, observable-agnostic). Creates the table/index if
   missing.
2. ``TestedCores``:
   Adds ``NthPeakAmplitude REAL`` and ``SortedPeaks BLOB`` columns if missing,
   and ensures ``idx_tested_cores_event`` exists.
3. ``TriggeredAntennas``:
   Ensures ``idx_triggered_ant_event`` exists.
4. ``RunSettings``:
   Creates ``RunSettings`` if missing, normalizes legacy
   ``trigger_mode = 'threshold'`` to ``'absolute_threshold'``, and backfills
   missing ``trigger_mode`` / ``trigger_channel`` defaults on existing
   ``RunSettings`` tables.
5. Runs ``VACUUM`` whenever rows or tables were modified to reclaim disk space.

Non-EventGenerator SQLite files (e.g. Flux, RMStats, TriggerMap, CPU-time DBs)
are detected automatically and skipped untouched.

Usage
-----
    python3 4-DC3EventGenerator/MigrateDatabase.py path/to/db.sqlite
    python3 4-DC3EventGenerator/MigrateDatabase.py .                  # migrate all DBs recursively
    python3 4-DC3EventGenerator/MigrateDatabase.py . --dry-run        # preview only
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
import zlib
from pathlib import Path
from typing import List, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from TraceCodec import DEFAULT_ZLIB_LEVEL, encode_trace_channel, extract_t0_dt

SKIP_DIRS = {".git", "DebugLibraryZHAireS", "DUTriggerSim", "__pycache__"}
_ZLIB_SECOND_BYTES = (0x01, 0x5E, 0x9C, 0xDA)


def _is_zlib_blob(blob: bytes) -> bool:
    if blob is None or len(blob) < 2:
        return False
    raw = bytes(blob)
    if raw[0] == 0x78 and raw[1] in _ZLIB_SECOND_BYTES:
        try:
            zlib.decompress(raw)
            return True
        except zlib.error:
            return False
    return False


def _compress_raw_blob(blob: bytes, level: int = DEFAULT_ZLIB_LEVEL) -> bytes:
    if blob is None or len(blob) == 0:
        return sqlite3.Binary(b"")
    if _is_zlib_blob(blob):
        return sqlite3.Binary(bytes(blob))
    return sqlite3.Binary(zlib.compress(bytes(blob), level))


def is_event_generator_db(conn: sqlite3.Connection) -> bool:
    """Return True if the SQLite DB is a DC3 Stage-4 EventGenerator database."""
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    return "Events" in tables and "TestedCores" in tables


def migrate_database(
    db_path: Path,
    dry_run: bool = False,
    batch_size: int = 5000,
    zlib_level: int = DEFAULT_ZLIB_LEVEL,
) -> Tuple[bool, List[str], int, int]:
    """
    Migrate a single Stage-4 EventGenerator SQLite database in-place.

    Returns
    -------
    (changed, actions, size_before_bytes, size_after_bytes)
    """
    size_before = db_path.stat().st_size
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    if not is_event_generator_db(conn):
        conn.close()
        return False, ["skip (not an EventGenerator DB)"], size_before, size_before

    tables = {
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    actions: List[str] = []
    needs_vacuum = False

    # 1. TestedCores columns
    tc_cols = [r[1] for r in cur.execute("PRAGMA table_info(TestedCores)").fetchall()]
    if "NthPeakAmplitude" not in tc_cols:
        actions.append("TestedCores: +NthPeakAmplitude")
        if not dry_run:
            cur.execute("ALTER TABLE TestedCores ADD COLUMN NthPeakAmplitude REAL")
    if "SortedPeaks" not in tc_cols:
        actions.append("TestedCores: +SortedPeaks")
        if not dry_run:
            cur.execute("ALTER TABLE TestedCores ADD COLUMN SortedPeaks BLOB")

    # 2. AntennaTraces schema & compression
    if "AntennaTraces" not in tables:
        actions.append("AntennaTraces: create compact table")
        if not dry_run:
            cur.execute("""
                CREATE TABLE AntennaTraces (
                    EventID INTEGER,
                    AntennaID TEXT,
                    Rel_N REAL,
                    Rel_W REAL,
                    Rel_U REAL,
                    t0 REAL,
                    dt REAL,
                    Ex BLOB,
                    Ey BLOB,
                    Ez BLOB,
                    FOREIGN KEY(EventID) REFERENCES Events(EventID)
                )
            """)
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_antenna_traces_event ON AntennaTraces(EventID)"
            )
    else:
        at_cols = [r[1] for r in cur.execute("PRAGMA table_info(AntennaTraces)").fetchall()]
        expected_at = ["EventID", "AntennaID", "Rel_N", "Rel_W", "Rel_U", "t0", "dt", "Ex", "Ey", "Ez"]
        if at_cols != expected_at:
            if "Time" not in at_cols:
                conn.close()
                raise RuntimeError(
                    f"Unexpected AntennaTraces columns in {db_path}: {at_cols}"
                )
            n_rows = cur.execute("SELECT COUNT(*) FROM AntennaTraces").fetchone()[0]
            actions.append(f"AntennaTraces: migrate {n_rows} rows (Time->t0,dt + zlib)")
            needs_vacuum = True
            if not dry_run:
                cur.execute("DROP TABLE IF EXISTS AntennaTraces_migrated")
                cur.execute("""
                    CREATE TABLE AntennaTraces_migrated (
                        EventID INTEGER,
                        AntennaID TEXT,
                        Rel_N REAL,
                        Rel_W REAL,
                        Rel_U REAL,
                        t0 REAL,
                        dt REAL,
                        Ex BLOB,
                        Ey BLOB,
                        Ez BLOB,
                        FOREIGN KEY(EventID) REFERENCES Events(EventID)
                    )
                """)
                read_cur = conn.cursor()
                read_cur.execute(
                    "SELECT EventID, AntennaID, Rel_N, Rel_W, Rel_U, Time, Ex, Ey, Ez FROM AntennaTraces"
                )
                while True:
                    batch = read_cur.fetchmany(batch_size)
                    if not batch:
                        break
                    out_batch = []
                    for ev_id, aid, rn, rw, ru, tb, xb, yb, zb in batch:
                        if tb is not None and len(tb) > 0:
                            t_raw = zlib.decompress(tb) if _is_zlib_blob(tb) else tb
                            t_arr = np.frombuffer(t_raw, dtype=np.float32)
                            t0_val, dt_val = extract_t0_dt(t_arr)
                        else:
                            t0_val, dt_val = 0.0, 2.0
                        out_batch.append((
                            ev_id,
                            aid,
                            rn,
                            rw,
                            ru,
                            t0_val,
                            dt_val,
                            _compress_raw_blob(xb, zlib_level),
                            _compress_raw_blob(yb, zlib_level),
                            _compress_raw_blob(zb, zlib_level),
                        ))
                    cur.executemany("""
                        INSERT INTO AntennaTraces_migrated
                            (EventID, AntennaID, Rel_N, Rel_W, Rel_U, t0, dt, Ex, Ey, Ez)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, out_batch)
                cur.execute("DROP TABLE AntennaTraces")
                cur.execute("ALTER TABLE AntennaTraces_migrated RENAME TO AntennaTraces")
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_antenna_traces_event ON AntennaTraces(EventID)"
                )

    # 3. Ensure standard indexes exist
    existing_idx = {
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
    }
    for idx_name, ddl in [
        ("idx_tested_cores_event", "CREATE INDEX IF NOT EXISTS idx_tested_cores_event ON TestedCores(EventID)"),
        ("idx_triggered_ant_event", "CREATE INDEX IF NOT EXISTS idx_triggered_ant_event ON TriggeredAntennas(EventID)"),
        ("idx_antenna_traces_event", "CREATE INDEX IF NOT EXISTS idx_antenna_traces_event ON AntennaTraces(EventID)"),
    ]:
        if idx_name not in existing_idx:
            actions.append(f"Index: +{idx_name}")
            if not dry_run:
                cur.execute(ddl)

    # 4. RunSettings normalization & defaults
    if "RunSettings" not in tables:
        actions.append("RunSettings: create table")
        rs = {}
        if not dry_run:
            cur.execute("CREATE TABLE RunSettings (Name TEXT PRIMARY KEY, Value TEXT)")
    else:
        rs = dict(cur.execute("SELECT Name, Value FROM RunSettings").fetchall())

    if rs.get("trigger_mode") == "threshold":
        actions.append("RunSettings: trigger_mode 'threshold'->'absolute_threshold'")
        if not dry_run:
            cur.execute(
                "UPDATE RunSettings SET Value='absolute_threshold' WHERE Name='trigger_mode'"
            )
    elif rs and "trigger_mode" not in rs:
        actions.append("RunSettings: +trigger_mode='absolute_threshold'")
        if not dry_run:
            cur.execute(
                "INSERT OR REPLACE INTO RunSettings (Name, Value) VALUES ('trigger_mode', 'absolute_threshold')"
            )

    if rs and "trigger_channel" not in rs:
        actions.append("RunSettings: +trigger_channel='modulus'")
        if not dry_run:
            cur.execute(
                "INSERT OR REPLACE INTO RunSettings (Name, Value) VALUES ('trigger_channel', 'modulus')"
            )

    if actions and not dry_run:
        conn.commit()
        if needs_vacuum:
            conn.execute("VACUUM")
    conn.close()

    size_after = db_path.stat().st_size
    return bool(actions), actions, size_before, size_after


def discover_sqlite_files(targets: List[str]) -> List[Path]:
    found: List[Path] = []
    for t in targets:
        p = Path(t)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                for fn in sorted(files):
                    if fn.endswith(".sqlite") or fn.endswith(".db"):
                        found.append(Path(root) / fn)
        else:
            print(f"[WARN] Path not found: {t}", file=sys.stderr)
    return found


def main():
    parser = argparse.ArgumentParser(
        description="Migrate DC3 EventGenerator SQLite databases to the current compact schema."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help="SQLite file(s) or directory/directories to scan recursively.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect databases and print planned changes without modifying files.",
    )
    parser.add_argument(
        "--zlib-level",
        type=int,
        default=DEFAULT_ZLIB_LEVEL,
        help=f"zlib compression level 1-9 (default: {DEFAULT_ZLIB_LEVEL}).",
    )
    args = parser.parse_args()

    dbs = discover_sqlite_files(args.targets)
    print(f"Scanning {len(dbs)} SQLite file(s)...")

    t_start = time.perf_counter()
    migrated = 0
    total_before = 0
    total_after = 0

    for db in dbs:
        t0 = time.perf_counter()
        changed, actions, sz_b, sz_a = migrate_database(
            db, dry_run=args.dry_run, zlib_level=args.zlib_level
        )
        if actions == ["skip (not an EventGenerator DB)"]:
            continue
        dt = time.perf_counter() - t0
        total_before += sz_b
        total_after += sz_a
        if changed:
            migrated += 1
            tag = "DRY-RUN" if args.dry_run else "MIGRATED"
            ratio = (sz_b / sz_a) if sz_a > 0 else 1.0
            print(
                f"[{tag}] {db} ({sz_b/1e6:.1f} -> {sz_a/1e6:.1f} MB, {ratio:.2f}x, {dt:.1f}s): "
                + "; ".join(actions)
            )
        else:
            print(f"[OK]       {db} ({sz_b/1e6:.1f} MB): already up to date")

    elapsed = time.perf_counter() - t_start
    print(
        f"\nDone in {elapsed:.1f}s: {migrated} EventGenerator DB(s) "
        f"{'would be ' if args.dry_run else ''}migrated. "
        f"Total EventGenerator DB size: {total_before/1e6:.1f} MB -> {total_after/1e6:.1f} MB "
        f"({(total_before - total_after)/1e6:.1f} MB saved)."
    )


if __name__ == "__main__":
    main()
