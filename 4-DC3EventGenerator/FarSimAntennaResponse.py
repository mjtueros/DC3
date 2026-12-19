"""
Shared FarSim antenna and RF-chain response module for DC3.

Wraps ``farsim_waveform.rfchain_adapter.RFChainLengthNAdapter`` (and optional
post-ADC ``digital_filters.apply_adc_iir_fir``) with a DC3-compatible interface
matching ``AntennaResponse.py`` so it can be applied to electric-field traces
from FarSim, RadioMorphing (RM1/RM2), ArseneEmulator, or ZHAireS.
"""

import argparse
import glob
import os
import re
import sqlite3
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from TraceCodec import (
    encode_trace_channel,
    extract_t0_dt,
    fetch_event_traces,
)

_HERE = Path(__file__).resolve().parent
_FARSIM_ROOT_V1 = _HERE / "FarSimInterpolator" / "FarSim" / "FARSim-array-assessment" / "FARSim"
_FARSIM_ROOT_V12 = _HERE / "FarSimInterpolator" / "FarSim1.2" / "FARSim"

# 14-bit +/- 0.9 V ADC scaling (matches DU_response_computation.voltage_to_adc)
_ADC_FULL_SCALE_UV = 0.9e6
_ADC_HALF_RANGE = 8192.0


def _resolve_farsim_root(farsim_version: str) -> Path:
    v = str(farsim_version).strip().lower().lstrip("v")
    if v in ("1", "1.0", "1.0.1"):
        return _FARSIM_ROOT_V1
    if v in ("1.2", "1.2.0"):
        return _FARSIM_ROOT_V12
    raise ValueError(f"Unknown farsim_version '{farsim_version}'. Use '1' (v1.0.1) or '1.2' (v1.2.0).")


def _ensure_farsim_rfchain_imports(farsim_root: Path):
    py_src = farsim_root / "farsim_py" / "src"
    wf_src = farsim_root / "farsim_waveform_py" / "src"
    for p in (py_src, wf_src):
        sp = str(p)
        if sp in sys.path:
            sys.path.remove(sp)
        if p.is_dir():
            sys.path.insert(0, sp)

    if "numba" not in sys.modules:
        try:
            import numba  # noqa: F401
        except ImportError:
            def _njit_stub(*args, **kwargs):
                if len(args) == 1 and callable(args[0]) and not kwargs:
                    return args[0]
                return lambda fn: fn

            sys.modules["numba"] = types.SimpleNamespace(njit=_njit_stub)

    if "joblib" not in sys.modules:
        try:
            import joblib  # noqa: F401
        except ImportError:
            sys.modules["joblib"] = types.SimpleNamespace()

    from farsim_waveform.digital_filters import apply_adc_iir_fir
    from farsim_waveform.rfchain_adapter import RFChainLengthNAdapter

    return RFChainLengthNAdapter, apply_adc_iir_fir


def init_farsim_antenna_response(
    backend: str = "native",
    farsim_version: str = "1.2",
    noise_galactic: bool = False,
    noise_inner: bool = False,
    apply_digital_filter: bool = False,
    swap_xy: bool = True,
    lst_hour: int = 11,
    lst_minute: int = 0,
    seed: Optional[int] = None,
    input_sampling_freq_hz: float = 2e9,
    out_sampling_freq_hz: float = 5e8,
) -> Dict[str, Any]:
    """
    Initialize FarSim's ``RFChainLengthNAdapter`` into memory once.
    """
    farsim_root = _resolve_farsim_root(farsim_version)
    RFChainLengthNAdapter, apply_adc_iir_fir = _ensure_farsim_rfchain_imports(farsim_root)
    params_dir = farsim_root / "responses" / "default"
    adapter = RFChainLengthNAdapter(
        backend=backend,
        params_dir=params_dir,
        noise_galactic=noise_galactic,
        noise_inner=noise_inner,
        lst_hour=lst_hour,
        lst_minute=lst_minute,
        seed=seed,
    )
    return {
        "adapter": adapter,
        "apply_adc_iir_fir": apply_adc_iir_fir,
        "apply_digital_filter": bool(apply_digital_filter),
        "swap_xy": bool(swap_xy),
        "backend": backend,
        "noise_galactic": bool(noise_galactic),
        "noise_inner": bool(noise_inner),
        "input_sampling_freq": float(input_sampling_freq_hz),
        "out_sampling_freq": float(out_sampling_freq_hz),
    }


def _arrival_theta_phi_deg(
    antenna_pos: np.ndarray,
    xmax_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute arrival (theta_deg, phi_deg) at each antenna from Xmax -> antenna."""
    vec = np.asarray(xmax_pos, dtype=float)[None, :] - np.asarray(antenna_pos, dtype=float)
    r = np.linalg.norm(vec, axis=1)
    r_safe = np.where(r > 0.0, r, 1.0)
    cos_theta = np.clip(vec[:, 2] / r_safe, -1.0, 1.0)
    theta_deg = np.degrees(np.arccos(cos_theta))
    phi_deg = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0
    return theta_deg, phi_deg


def apply_farsim_antenna_response(
    rf_chain: Dict[str, Any],
    efield: np.ndarray,
    antenna_pos: np.ndarray,
    xmax_pos: np.ndarray,
    mode: str = "voltage",
    t_ns: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert 3D E-field traces ``(N, 3, n_samples)`` in uV/m to voltage (uV) or ADC.

    Returns
    -------
    t_out_ns : np.ndarray, shape (N, n_out) or (n_out,)
        Output time axis in ns (1D if ``t_ns`` is 1D/None, 2D if ``t_ns`` is 2D).
    vout : np.ndarray, shape (N, 3, n_out)
        Voltage in uV (``mode="voltage"``) or quantized ADC counts (``mode="adc"``).
    """
    mode_l = mode.strip().lower()
    if mode_l not in ("voltage", "adc"):
        raise ValueError(f"Unsupported mode '{mode}'. Must be 'voltage' or 'adc'.")

    ef_arr = np.asarray(efield, dtype=float)
    n_ants, n_pol, n_samp = ef_arr.shape
    if n_pol != 3:
        raise ValueError(f"Expected (N, 3, n_samples) E-field array, got {ef_arr.shape}.")

    adapter = rf_chain["adapter"]
    apply_digital_filter = rf_chain["apply_digital_filter"]
    apply_adc_iir_fir = rf_chain["apply_adc_iir_fir"]
    dt_in_ns = 1e9 / rf_chain["input_sampling_freq"]

    if t_ns is None:
        t_in_2d = np.broadcast_to(np.arange(n_samp, dtype=float) * dt_in_ns, (n_ants, n_samp))
        t_is_2d = False
    else:
        t_arr = np.asarray(t_ns, dtype=float)
        if t_arr.ndim == 1:
            t_in_2d = np.broadcast_to(t_arr, (n_ants, n_samp))
            t_is_2d = False
        else:
            t_in_2d = t_arr
            t_is_2d = True

    thetas, phis = _arrival_theta_phi_deg(antenna_pos, xmax_pos)

    vout_list = []
    tout_list = []
    for i in range(n_ants):
        tr_e = ef_arr[i].T  # (n_samp, 3)
        if not np.any(tr_e):
            # Preserve shape for zero traces without failing on empty spectra.
            res = adapter.forward_trace(
                t_ns=t_in_2d[i],
                electric_trace_uv_m=tr_e,
                theta_deg=float(thetas[i]),
                phi_deg=float(phis[i]),
            )
            v_i = np.zeros_like(res.vadc_uv.T)
            t_i = res.t_ns
        else:
            res = adapter.forward_trace(
                t_ns=t_in_2d[i],
                electric_trace_uv_m=tr_e,
                theta_deg=float(thetas[i]),
                phi_deg=float(phis[i]),
            )
            v_i = res.vadc_uv.T  # (3, n_out) in uV
            t_i = res.t_ns
            if apply_digital_filter:
                v_i = apply_adc_iir_fir(v_i)
            if rf_chain.get("swap_xy", True):
                v_i = v_i[[1, 0, 2], :]

        if mode_l == "adc":
            v_i = np.round(v_i / _ADC_FULL_SCALE_UV * _ADC_HALF_RANGE)
        vout_list.append(v_i)
        tout_list.append(t_i)

    min_len = min(v.shape[1] for v in vout_list)
    vout = np.stack([v[:, :min_len] for v in vout_list], axis=0)
    tout = np.stack([t[:min_len] for t in tout_list], axis=0) if t_is_2d else tout_list[0][:min_len]
    return tout, vout


def convert_efield_sqlite(
    in_sqlite: str,
    out_sqlite: str,
    rf_chain: Dict[str, Any],
    mode: str = "voltage",
) -> Tuple[int, int]:
    """
    Convert all traces in an ``*_efield.sqlite`` database using FarSim's RF chain
    and write a new TriggeredEvents-compatible SQLite database.
    """
    import shutil

    shutil.copyfile(in_sqlite, out_sqlite)
    conn = sqlite3.connect(out_sqlite)
    cur = conn.cursor()

    cur.execute("INSERT OR REPLACE INTO RunSettings (Name, Value) VALUES (?, ?)", ("TraceMode", mode.lower()))
    cur.execute("INSERT OR REPLACE INTO RunSettings (Name, Value) VALUES (?, ?)", ("RFChain", f"FarSim_{rf_chain['backend']}"))

    events = cur.execute(
        "SELECT EventID, Core_N, Core_W, Core_U, Xmax_N, Xmax_W, Xmax_U FROM Events"
    ).fetchall()

    n_events = 0
    n_traces = 0
    for ev_id, cn, cw, cu, xn, xw, xu in events:
        if None in (xn, xw, xu):
            continue
        xmax_pos = np.array([float(xn), float(xw), float(xu)], dtype=float)
        rows = fetch_event_traces(
            cur, ev_id, include_positions=True, include_rowid=True
        )
        if not rows:
            continue

        ant_pos = np.array([[r["Rel_N"], r["Rel_W"], r["Rel_U"]] for r in rows], dtype=float)
        t_list = [r["Time"].astype(float) for r in rows]
        ef_list = [
            np.vstack([
                r["Ex"].astype(float),
                r["Ey"].astype(float),
                r["Ez"].astype(float),
            ])
            for r in rows
        ]
        # Handle per-event uniform trace length
        ef_arr = np.stack(ef_list, axis=0)
        t_arr = np.stack(t_list, axis=0)
        t_out, v_out = apply_farsim_antenna_response(
            rf_chain, ef_arr, ant_pos, xmax_pos, mode=mode, t_ns=t_arr
        )
        for i, r in enumerate(rows):
            rowid = r["rowid"]
            aid = r["AntennaID"]
            ti = t_out[i].astype(np.float32)
            vx, vy, vz = v_out[i, 0].astype(np.float32), v_out[i, 1].astype(np.float32), v_out[i, 2].astype(np.float32)
            t0_val, dt_val = extract_t0_dt(ti)
            cur.execute(
                "UPDATE AntennaTraces SET t0=?, dt=?, Ex=?, Ey=?, Ez=? WHERE rowid=?",
                (
                    t0_val,
                    dt_val,
                    encode_trace_channel(vx),
                    encode_trace_channel(vy),
                    encode_trace_channel(vz),
                    rowid,
                ),
            )
            mag = np.sqrt(vx.astype(float)**2 + vy.astype(float)**2 + vz.astype(float)**2)
            pk_idx = int(np.argmax(mag))
            cur.execute(
                "UPDATE TriggeredAntennas SET Amplitude=?, TriggerTime=? WHERE EventID=? AND AntennaID=?",
                (float(mag[pk_idx]), float(ti[pk_idx]), ev_id, aid),
            )
            n_traces += 1
        n_events += 1

    conn.commit()
    conn.close()
    return n_events, n_traces


def _parse_zhaires_sry(sry_path: str) -> Tuple[float, float, float, float]:
    """Extract (zenith_deg, azimuth_deg, ground_alt_m, dist_xmax_km) from a ZHAireS .sry file."""
    zen_deg = az_deg = alt_m = dist_km = None
    with open(sry_path, "r") as f:
        for line in f:
            if "Primary zenith angle:" in line:
                zen_deg = float(re.search(r"([0-9.+-]+)\s*deg", line).group(1))
            elif "Primary azimuth angle:" in line:
                az_deg = float(re.search(r"([0-9.+-]+)\s*deg", line).group(1))
            elif "Ground altitude:" in line:
                alt_m = float(re.search(r"([0-9.+-]+)\s*km", line).group(1)) * 1000.0
            elif "Distance To Xmax:" in line:
                dist_km = float(re.search(r"([0-9.+-]+)\s*km", line).group(1))
    if None in (zen_deg, az_deg, alt_m, dist_km):
        raise ValueError(f"Could not parse zenith/azimuth/altitude/Xmax distance from '{sry_path}'")
    return zen_deg, az_deg, alt_m, dist_km


def process_zhaires_event_dir(
    event_dir: str,
    rf_chain: Dict[str, Any],
    write_voltage: bool = True,
    write_adc: bool = True,
    link_arsene: bool = True,
) -> int:
    """
    Convert all ``a*.trace`` files in a ZHAireS event directory to
    ``a*.farsim.voltage.trace`` (uV) and/or ``a*.farsim.adc.trace`` (ADC counts),
    and optionally symlink ``a*.voltage.trace`` -> ``a*.arsene.voltage.trace``.
    """
    sry_files = glob.glob(os.path.join(event_dir, "*.sry"))
    if not sry_files:
        raise FileNotFoundError(f"No .sry file found in '{event_dir}'")
    antpos_file = os.path.join(event_dir, "antpos.dat")
    if not os.path.isfile(antpos_file):
        raise FileNotFoundError(f"No antpos.dat found in '{event_dir}'")

    zen_deg, az_deg, alt_m, dist_km = _parse_zhaires_sry(sry_files[0])
    zen_rad, az_rad = np.radians(zen_deg), np.radians(az_deg)
    k_vec = np.array(
        [np.sin(zen_rad) * np.cos(az_rad), np.sin(zen_rad) * np.sin(az_rad), np.cos(zen_rad)],
        dtype=float,
    )
    xmax_pos = np.array([0.0, 0.0, alt_m], dtype=float) + dist_km * 1000.0 * k_vec

    count = 0
    with open(antpos_file, "r") as f:
        lines = [ln.strip().split() for ln in f if len(ln.strip().split()) >= 5]

    for parts in lines:
        idx0 = int(parts[0]) - 1
        trace_path = os.path.join(event_dir, f"a{idx0}.trace")
        if not os.path.isfile(trace_path):
            continue

        if link_arsene:
            for kind in ("voltage", "adc"):
                src_name = f"a{idx0}.{kind}.trace"
                dst_path = os.path.join(event_dir, f"a{idx0}.arsene.{kind}.trace")
                if os.path.isfile(os.path.join(event_dir, src_name)) and not os.path.lexists(dst_path):
                    os.symlink(src_name, dst_path)

        data = np.loadtxt(trace_path)
        if data.ndim != 2 or data.shape[1] < 4:
            continue

        ant_pos = np.array([[float(parts[2]), float(parts[3]), float(parts[4])]], dtype=float)
        t_in = data[:, 0]
        ef_in = data[:, 1:4].T[None, :, :]
        t_out, vout = apply_farsim_antenna_response(
            rf_chain, ef_in, ant_pos, xmax_pos, mode="voltage", t_ns=t_in
        )
        if write_voltage:
            out_v = os.path.join(event_dir, f"a{idx0}.farsim.voltage.trace")
            np.savetxt(out_v, np.column_stack([t_out, vout[0].T]), fmt="%.6e")
        if write_adc:
            adc = np.round(vout[0] / _ADC_FULL_SCALE_UV * _ADC_HALF_RANGE)
            out_a = os.path.join(event_dir, f"a{idx0}.farsim.adc.trace")
            np.savetxt(out_a, np.column_stack([t_out, adc.T]), fmt=["%.6e", "%.0f", "%.0f", "%.0f"])
        count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply FarSim RFChain to a DC3 *_efield.sqlite database or a ZHAireS EventLibrary."
    )
    parser.add_argument("target", help="Input *_efield.sqlite database OR ZHAireS EventLibrary directory.")
    parser.add_argument("mode", nargs="?", choices=["voltage", "adc"], default="voltage", help="Output trace mode (for SQLite input).")
    parser.add_argument("-o", "--out-sqlite", default=None, help="Output SQLite path (for SQLite input).")
    parser.add_argument("--backend", choices=["native", "lengthn"], default="native")
    parser.add_argument("--farsim-version", default="1.2", help="FarSim version: 1 (v1.0.1) or 1.2 (v1.2.0, default).")
    parser.add_argument("--noise-galactic", action="store_true")
    parser.add_argument("--noise-inner", action="store_true")
    parser.add_argument("--digital-filter", action="store_true")
    parser.add_argument("--no-swap-xy", action="store_true", help="Keep FarSim (X,Y,Z) channel order instead of DC3 (SN,EW,Z).")
    args = parser.parse_args()

    rf_chain = init_farsim_antenna_response(
        backend=args.backend,
        farsim_version=args.farsim_version,
        noise_galactic=args.noise_galactic,
        noise_inner=args.noise_inner,
        apply_digital_filter=args.digital_filter,
        swap_xy=not args.no_swap_xy,
    )

    target_path = Path(args.target)
    if target_path.is_dir():
        event_dirs = sorted(d for d in target_path.iterdir() if d.is_dir() and (d / "antpos.dat").is_file())
        if not event_dirs:
            event_dirs = [target_path] if (target_path / "antpos.dat").is_file() else []
        total = 0
        for ev_dir in event_dirs:
            n = process_zhaires_event_dir(str(ev_dir), rf_chain, write_voltage=True, write_adc=True, link_arsene=True)
            total += n
            print(f"  {ev_dir.name}: {n} antennas -> a*.farsim.voltage.trace / a*.farsim.adc.trace")
        print(f"Processed {len(event_dirs)} events ({total} antennas).")
        return

    in_path = target_path
    if args.out_sqlite is None:
        stem = re.sub(r"_efield$", "", in_path.stem)
        out_path = in_path.with_name(f"{stem}_FarSimRF_{args.mode}.sqlite")
    else:
        out_path = Path(args.out_sqlite)

    n_ev, n_tr = convert_efield_sqlite(str(in_path), str(out_path), rf_chain, mode=args.mode)
    print(f"Converted {n_ev} events ({n_tr} traces) -> {out_path}")


if __name__ == "__main__":
    main()
