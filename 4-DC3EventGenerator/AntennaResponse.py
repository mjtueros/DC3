"""
Shared, grandlib-independent antenna and RF-chain response module for DC3.

Wraps ``ArseneInterpolator/DU_response_computation`` (``RFchain_computation``)
so ``ArseneEmulator``, ``RadioMorphing2``, and standalone ZHAireS event
directories all use the exact same E-field -> Voltage -> ADC conversion.
"""

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_DEFAULT_RF_PARAMS = _HERE / "ArseneInterpolator" / "models" / "antenna" / "RF_params_new_leffs.json"
_DU_RESPONSE_DIR = _HERE / "ArseneInterpolator" / "DU_response_computation"


def _ensure_rfchain_imports():
    if _DU_RESPONSE_DIR.is_dir() and str(_DU_RESPONSE_DIR) not in sys.path:
        sys.path.insert(0, str(_DU_RESPONSE_DIR))
    if "uproot" not in sys.modules:
        try:
            import uproot  # noqa: F401
        except ImportError:
            import types
            sys.modules["uproot"] = types.ModuleType("uproot")
    from apply_rfchain import (
        efield_2_voltage,
        make_full_response_matrix,
        percieved_theta_phi,
        voltage_to_adc,
    )
    from make_input import load_input_params_from_dict

    return {
        "load_input_params_from_dict": load_input_params_from_dict,
        "percieved_theta_phi": percieved_theta_phi,
        "make_full_response_matrix": make_full_response_matrix,
        "efield_2_voltage": efield_2_voltage,
        "voltage_to_adc": voltage_to_adc,
    }


def init_antenna_response(
    rf_params_file: Optional[str] = None,
    input_sampling_freq_hz: float = 2e9,
    out_sampling_freq_hz: float = 5e8,
    duration_s: float = 2.048e-6,
    altitude_m: float = 1231.0,
) -> Dict[str, Any]:
    """
    Load S-parameters and effective-length (leff) tables into memory once.
    """
    mods = _ensure_rfchain_imports()
    params_path = Path(rf_params_file) if rf_params_file else _DEFAULT_RF_PARAMS
    if not params_path.is_file():
        raise FileNotFoundError(f"RF params JSON not found: '{params_path}'")

    with open(params_path, "r") as f:
        params_rf = json.load(f)

    ant_dir = str(params_path.parent.resolve())
    if not os.path.isdir(params_rf.get("source_path", "")):
        params_rf["source_path"] = ant_dir
    if not os.path.isdir(params_rf.get("source_path_leffs", "")):
        params_rf["source_path_leffs"] = ant_dir
    fs_in = float(input_sampling_freq_hz)
    fs_out = float(out_sampling_freq_hz)
    duration = float(duration_s)
    fs_work = min(fs_in, fs_out)

    params_rf["s_parameters_path"] = "./electronics2"
    params_rf["input_sampling_freq"] = fs_work
    params_rf["out_sampling_freq"] = fs_out
    params_rf["duration"] = duration
    params_rf.setdefault("altitude", float(altitude_m))

    loaded = mods["load_input_params_from_dict"](params_rf)
    # load_input_params_from_dict returns 16 items; tf, t_SN, t_EW, t_Z are the last 4.
    tf, t_sn, t_ew, t_z = loaded[-4:]
    n_in = int(round(fs_in * duration))
    n_out = int(round(fs_out * duration))
    n_work = int(round(fs_work * duration))

    return {
        "mods": mods,
        "rf_params_file": str(params_path),
        "input_sampling_freq": fs_in,
        "out_sampling_freq": fs_out,
        "work_sampling_freq": fs_work,
        "duration": duration,
        "n_in": n_in,
        "n_out": n_out,
        "n_work": n_work,
        "tf": tf,
        "t_sn": t_sn,
        "t_ew": t_ew,
        "t_z": t_z,
    }


def apply_antenna_response(
    rf_chain: Dict[str, Any],
    efield: np.ndarray,
    antenna_pos: np.ndarray,
    xmax_pos: np.ndarray,
    mode: str = "voltage",
    is_fourier: bool = False,
    input_sampling_freq_hz: Optional[float] = None,
) -> np.ndarray:
    """
    Convert 3D E-field traces (N, 3, n_samples) in uV/m to voltage (uV) or ADC.

    Parameters
    ----------
    rf_chain : dict
        Preloaded dictionary from ``init_antenna_response``.
    efield : np.ndarray, shape (N, 3, n_samples)
        Time-domain E-field in uV/m (or rfft if ``is_fourier=True``).
    antenna_pos : np.ndarray, shape (N, 3)
        Antenna coordinates (x, y, z ASL) in meters.
    xmax_pos : np.ndarray, shape (3,)
        Shower Xmax position (x, y, z ASL) in meters.
    mode : {"voltage", "adc"}
        Output unit.
    """
    mode = mode.lower()
    if mode not in ("voltage", "adc"):
        raise ValueError(f"Unsupported antenna response mode '{mode}'. Must be 'voltage' or 'adc'.")

    mods = rf_chain["mods"]
    duration = rf_chain["duration"]
    fs_in = float(input_sampling_freq_hz) if input_sampling_freq_hz is not None else rf_chain["input_sampling_freq"]
    n_in = int(round(fs_in * duration)) if input_sampling_freq_hz is not None else rf_chain["n_in"]
    fs_out = rf_chain["out_sampling_freq"]
    fs_work = rf_chain.get("work_sampling_freq", min(fs_in, fs_out))
    n_work = rf_chain.get("n_work", int(round(fs_work * duration)))
    n_work_bins = n_work // 2 + 1

    if is_fourier:
        efield_fft = efield
    else:
        n_ants, n_pol, n_samp = efield.shape
        if n_samp != n_in:
            padded = np.zeros((n_ants, n_pol, n_in), dtype=float)
            n_copy = min(n_samp, n_in)
            padded[:, :, :n_copy] = efield[:, :, :n_copy]
            efield_td = padded
        else:
            efield_td = efield
        efield_fft = np.fft.rfft(efield_td, axis=-1)

    if fs_work < fs_in and efield_fft.shape[-1] > n_work_bins:
        efield_fft = efield_fft[..., :n_work_bins] * (fs_work / fs_in)

    theta_du, phi_du = mods["percieved_theta_phi"](
        np.asarray(antenna_pos, dtype=float), np.asarray(xmax_pos, dtype=float)
    )
    rmat = mods["make_full_response_matrix"](
        rf_chain["t_sn"],
        rf_chain["t_ew"],
        rf_chain["t_z"],
        theta_du,
        phi_du,
        rf_chain["tf"],
        input_sampling_freq=fs_work,
        duration=duration,
    )
    vout, _ = mods["efield_2_voltage"](
        efield_fft,
        rmat,
        current_rate=fs_work,
        target_rate=fs_out,
        compute_td=True,
    )
    if mode == "adc":
        return mods["voltage_to_adc"](vout)
    return vout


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
) -> int:
    """
    Convert all ``a*.trace`` files in a ZHAireS event directory to
    ``a*.voltage.trace`` (uV) and/or ``a*.adc.trace`` (ADC counts).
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

    ant_indices: List[int] = []
    ant_positions: List[List[float]] = []
    t_starts: List[float] = []
    n_orig_list: List[int] = []
    traces_list: List[np.ndarray] = []

    with open(antpos_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            idx0 = int(parts[0]) - 1
            trace_path = os.path.join(event_dir, f"a{idx0}.trace")
            if not os.path.isfile(trace_path):
                continue
            data = np.loadtxt(trace_path)
            if data.ndim != 2 or data.shape[1] < 4:
                continue
            ant_indices.append(idx0)
            ant_positions.append([float(parts[2]), float(parts[3]), float(parts[4])])
            t_starts.append(float(data[0, 0]))
            n_orig_list.append(len(data))
            traces_list.append(data[:, 1:4].T)

    if not traces_list:
        return 0

    n_in = rf_chain["n_in"]
    fs_in = rf_chain["input_sampling_freq"]
    fs_out = rf_chain["out_sampling_freq"]
    dt_out_ns = 1e9 / fs_out

    efield_batch = np.zeros((len(traces_list), 3, n_in), dtype=float)
    for i, tr in enumerate(traces_list):
        n_copy = min(tr.shape[1], n_in)
        efield_batch[i, :, :n_copy] = tr[:, :n_copy]

    ant_pos_arr = np.asarray(ant_positions, dtype=float)
    vout = apply_antenna_response(rf_chain, efield_batch, ant_pos_arr, xmax_pos, mode="voltage")
    adc = rf_chain["mods"]["voltage_to_adc"](vout) if write_adc else None

    for i, idx0 in enumerate(ant_indices):
        n_keep = max(1, min(vout.shape[-1], int(round(n_orig_list[i] * fs_out / fs_in))))
        t_out = t_starts[i] + np.arange(n_keep, dtype=float) * dt_out_ns
        if write_voltage:
            out_arr = np.column_stack([t_out, vout[i, :, :n_keep].T])
            np.savetxt(os.path.join(event_dir, f"a{idx0}.voltage.trace"), out_arr, fmt="%.6e")
        if write_adc and adc is not None:
            out_arr = np.column_stack([t_out, adc[i, :, :n_keep].T])
            np.savetxt(os.path.join(event_dir, f"a{idx0}.adc.trace"), out_arr, fmt="%.6e %d %d %d")

    return len(ant_indices)


def process_zhaires_library(
    sim_dir: str,
    rf_params_file: Optional[str] = None,
    write_voltage: bool = True,
    write_adc: bool = True,
) -> None:
    """Process every ZHAireS event folder inside ``sim_dir``."""
    rf_chain = init_antenna_response(rf_params_file=rf_params_file)
    event_dirs = sorted(
        d for d in glob.glob(os.path.join(sim_dir, "*")) if os.path.isdir(d)
    )
    total_ants = 0
    for ev_dir in event_dirs:
        if not os.path.isfile(os.path.join(ev_dir, "antpos.dat")):
            continue
        n = process_zhaires_event_dir(ev_dir, rf_chain, write_voltage=write_voltage, write_adc=write_adc)
        total_ants += n
        print(f"  {os.path.basename(ev_dir)}: processed {n} antennas")
    print(f"Done. Processed {total_ants} antenna traces across {len(event_dirs)} directories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Apply GRAND RF-chain antenna response to ZHAireS event directories."
    )
    parser.add_argument("sim_dir", help="Path to ZHAireS DEBUGEventLibrary directory.")
    parser.add_argument("--rf-params", default=None, help="Optional RF_params JSON path.")
    parser.add_argument("--no-voltage", action="store_true", help="Skip writing a*.voltage.trace.")
    parser.add_argument("--no-adc", action="store_true", help="Skip writing a*.adc.trace.")
    args = parser.parse_args()
    process_zhaires_library(
        args.sim_dir,
        rf_params_file=args.rf_params,
        write_voltage=not args.no_voltage,
        write_adc=not args.no_adc,
    )
