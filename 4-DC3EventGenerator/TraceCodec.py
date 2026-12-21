"""
TraceCodec.py
=============
Encoder/decoder for DC3 SQLite ``AntennaTraces`` tables.

Schema
------
``AntennaTraces`` stores:
  - ``t0 REAL`` : start time of the trace [ns]
  - ``dt REAL`` : uniform sampling interval [ns] (e.g. 2.0 ns at 500 MHz)
  - ``Ex, Ey, Ez BLOB`` : ``zlib``-compressed (level 1) contiguous ``float32``
    byte streams.

Using ``float32`` everywhere keeps the schema identical regardless of the
physical observable (E-field in µV/m, voltage in µV, or quantized ADC counts),
while shrinking ``AntennaTraces`` by ~7x losslessly.

For older databases created with the legacy ``(Time, Ex, Ey, Ez)`` uncompressed
schema, run ``4-DC3EventGenerator/MigrateDatabase.py`` first.
"""

from __future__ import annotations

import sqlite3
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np


DEFAULT_ZLIB_LEVEL = 1


def encode_trace_channel(arr: np.ndarray, level: int = DEFAULT_ZLIB_LEVEL) -> bytes:
    """Encode a 1D waveform channel to a zlib-compressed float32 BLOB."""
    raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    return sqlite3.Binary(zlib.compress(raw, level))


def decode_trace_channel(blob: bytes) -> np.ndarray:
    """Decode a zlib-compressed float32 waveform channel BLOB."""
    if blob is None or len(blob) == 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(zlib.decompress(blob), dtype=np.float32)


def extract_t0_dt(t_arr: np.ndarray, default_dt: float = 2.0) -> Tuple[float, float]:
    """Extract scalar ``(t0, dt)`` from a uniform 1D time array."""
    t = np.asarray(t_arr, dtype=np.float64).ravel()
    if len(t) == 0:
        return 0.0, float(default_dt)
    t0 = float(t[0])
    dt = float(t[1] - t[0]) if len(t) > 1 else float(default_dt)
    return t0, dt


def reconstruct_time(t0: float, dt: float, n_samples: int, dtype=np.float32) -> np.ndarray:
    """Reconstruct a uniform 1D time grid ``t0 + dt * arange(n_samples)``."""
    if n_samples <= 0:
        return np.empty(0, dtype=dtype)
    t = float(t0) + float(dt) * np.arange(n_samples, dtype=np.float64)
    return t.astype(dtype, copy=False)


def fetch_event_traces(
    cursor: sqlite3.Cursor,
    event_id: int,
    antenna_id: Optional[str] = None,
    include_positions: bool = False,
    include_rowid: bool = False,
) -> List[Dict[str, object]]:
    """
    Fetch and decode ``AntennaTraces`` rows for ``event_id`` (optionally filtered
    to a single ``antenna_id``).

    Each returned dict contains:
      - ``AntennaID`` (str)
      - ``Time`` (np.ndarray, float32)
      - ``Ex``, ``Ey``, ``Ez`` (np.ndarray, float32)
      - ``t0``, ``dt`` (float)
      - plus ``Rel_N``, ``Rel_W``, ``Rel_U`` if ``include_positions=True``
      - plus ``rowid`` if ``include_rowid=True``
    """
    cols = []
    if include_rowid:
        cols.append("rowid")
    cols.append("AntennaID")
    if include_positions:
        cols.extend(["Rel_N", "Rel_W", "Rel_U"])
    cols.extend(["t0", "dt", "Ex", "Ey", "Ez"])

    sql = f"SELECT {', '.join(cols)} FROM AntennaTraces WHERE EventID = ?"
    params: List[object] = [event_id]
    if antenna_id is not None:
        sql += " AND AntennaID = ?"
        params.append(antenna_id)

    rows = cursor.execute(sql, params).fetchall()
    out: List[Dict[str, object]] = []
    for row in rows:
        idx = 0
        rec: Dict[str, object] = {}
        if include_rowid:
            rec["rowid"] = row[idx]
            idx += 1
        rec["AntennaID"] = str(row[idx])
        idx += 1
        if include_positions:
            rec["Rel_N"] = float(row[idx])
            rec["Rel_W"] = float(row[idx + 1])
            rec["Rel_U"] = float(row[idx + 2])
            idx += 3
        t0 = float(row[idx])
        dt = float(row[idx + 1])
        ex = decode_trace_channel(row[idx + 2])
        ey = decode_trace_channel(row[idx + 3])
        ez = decode_trace_channel(row[idx + 4])
        rec["t0"] = t0
        rec["dt"] = dt
        rec["Time"] = reconstruct_time(t0, dt, len(ex), dtype=np.float32)
        rec["Ex"] = ex
        rec["Ey"] = ey
        rec["Ez"] = ez
        out.append(rec)
    return out
