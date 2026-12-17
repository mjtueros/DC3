"""
In-memory RadioMorphing2 wrapper for DC3 Event Generator.

Replaces the file-based subprocess workflow of ``AntennaInterpolator.py``
with a single initialization step (``InitInterpolator``) and fast in-memory
calls (``AntennaInterpolator``) backed by ``RadioMorphing2``.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, lfilter

try:
    from .RadioMorphing2 import (
        VALID_TRACE_MODES,
        init_radiomorphing,
        run_radiomorphing,
    )
except ImportError:
    from RadioMorphing2 import (
        VALID_TRACE_MODES,
        init_radiomorphing,
        run_radiomorphing,
    )


def InitInterpolator(
    LibraryPath: Optional[str] = None,
    trace_mode: str = "efield",
    rf_params_file: Optional[str] = None,
    sampling_rate_hz: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Load the RadioMorphing2 reference library into memory once.

    Parameters
    ----------
    LibraryPath : str or None, optional
        Path to the reference library root directory containing ``theta_*``
        subdirectories (e.g. ``.../RadioMorphing2/SelectedPlane``).
        If None, defaults to ``RadioMorphing2/SelectedPlane``
        adjacent to this file.
    trace_mode : {"efield", "filtered", "voltage", "adc"}, optional
        Output trace mode (default ``"efield"``).
    rf_params_file : str or None, optional
        Optional RF-chain parameter JSON used when ``trace_mode`` is
        ``"voltage"`` or ``"adc"``.

    Returns
    -------
    rm_library : dict
        Preloaded reference library dictionary to pass to
        ``AntennaInterpolator``.
    """
    trace_mode_l = trace_mode.lower()
    allowed = tuple(set(VALID_TRACE_MODES) | {"voltage", "adc"})
    if trace_mode_l not in allowed:
        raise ValueError(
            f"Invalid trace_mode '{trace_mode}'. Must be one of {allowed}."
        )
    if LibraryPath is None:
        here = os.path.dirname(os.path.abspath(__file__))
        LibraryPath = os.path.join(here, "RadioMorphing2", "SelectedPlane")
    LibraryPath = os.path.expanduser(LibraryPath)

    rm_mode = "efield" if trace_mode_l in ("voltage", "adc") else trace_mode_l
    if trace_mode_l in ("voltage", "adc"):
        # In voltage/adc mode, ArseneRF outputs 500 MHz (0-250 MHz band), so RM2
        # defaults to interpolating directly at 500 MHz unless overridden.
        rm_fs_hz = float(sampling_rate_hz) if sampling_rate_hz is not None else 5e8
    else:
        rm_fs_hz = float(sampling_rate_hz) if sampling_rate_hz is not None else None

    rm_lib = init_radiomorphing(LibraryPath, trace_mode=rm_mode, sampling_rate_hz=rm_fs_hz)
    rm_lib["_dc3_trace_mode"] = trace_mode_l
    if trace_mode_l in ("voltage", "adc"):
        import sys
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        from AntennaResponse import init_antenna_response

        rm_lib["_rf_chain"] = init_antenna_response(
            rf_params_file=rf_params_file,
            input_sampling_freq_hz=rm_fs_hz,
            out_sampling_freq_hz=5e8,
            duration_s=2.048e-6,
        )
    return rm_lib


def AntennaInterpolator(
    rm_library: Dict[str, Any],
    Primary: str,
    Energy: float,
    Zenith: float,
    Azimuth: float,
    Altitude: float,
    Fluctuations: bool,
    AntennaPositions: np.ndarray,
    XmaxDistance_km: Optional[float] = None,
    return_stats: bool = False,
):
    """
    Compute interpolated radio traces at target antenna positions using
    ``RadioMorphing2`` in memory.

    Parameters
    ----------
    rm_library : dict
        Preloaded reference library returned by ``InitInterpolator``.
    Primary : str
        Primary particle type (``"Proton"`` or ``"Iron"``).
    Energy : float
        Primary energy in EeV.
    Zenith : float
        Zenith angle in degrees (cosmic-ray / DC3 convention, converted to
        GRAND frame via ``180 - Zenith``).
    Azimuth : float
        Azimuth angle in degrees (DC3 convention: 0 = propagation towards
        South, converted to GRAND frame via ``(180 + Azimuth) % 360``).
    Altitude : float
        Site ground altitude above sea level in meters.
    Fluctuations : bool
        Enable shower-to-shower Xmax/energy fluctuations.
    AntennaPositions : np.ndarray, shape (N, 3)
        Target antenna positions in meters: ``x, y`` centered on the shower
        core at ground level, and ``z`` in meters ASL.

    Returns
    -------
    traces : np.ndarray, shape (N, 4, ntbins)
        Interpolated traces for each antenna in input order:
        ``traces[i] = [t, Ex, Ey, Ez]`` with time in ``ns`` and field in
        ``uV/m``.
    """
    target_shower = {
        "primary": str(Primary),
        "energy": float(Energy),
        "zenith": 180.0 - float(Zenith),
        "azimuth": (180.0 + float(Azimuth)) % 360.0,
        "injection": 1e6,
        "altitude": float(Altitude),
        "fluctuations": bool(Fluctuations),
        "xmax_distance_km": XmaxDistance_km,
    }
    res = run_radiomorphing(
        rm_library, target_shower, AntennaPositions, return_stats=return_stats
    )
    dc3_mode = rm_library.get("_dc3_trace_mode", "efield")
    if dc3_mode not in ("voltage", "adc"):
        return res

    if return_stats:
        traces_ef, rm_stats = res
    else:
        traces_ef, rm_stats = res, None

    if XmaxDistance_km is None:
        raise ValueError("XmaxDistance_km must be provided for RadioMorphing2 voltage/adc mode.")

    from AntennaResponse import apply_antenna_response

    zen_rad = np.radians(float(Zenith))
    az_rad = np.radians(float(Azimuth))
    k_vec = np.array(
        [np.sin(zen_rad) * np.cos(az_rad), np.sin(zen_rad) * np.sin(az_rad), np.cos(zen_rad)],
        dtype=float,
    )
    xmax_pos = np.array([0.0, 0.0, float(Altitude)], dtype=float) + float(XmaxDistance_km) * 1000.0 * k_vec
    rf_chain = rm_library["_rf_chain"]
    vout = apply_antenna_response(
        rf_chain, traces_ef[:, 1:, :], AntennaPositions, xmax_pos, mode=dc3_mode
    )
    n_keep = vout.shape[-1]
    dt_out_ns = 1e9 / rf_chain["out_sampling_freq"]
    t_out = traces_ef[:, 0, 0:1] + np.arange(n_keep, dtype=float)[None, :] * dt_out_ns
    traces_out = np.concatenate([t_out[:, None, :], vout], axis=1)
    if return_stats:
        return traces_out, rm_stats
    return traces_out


def ButterFilter(
    Trace: np.ndarray,
    Lowcut: float = 30e6,
    Highcut: float = 200e6,
    fs: float = 2e9,
) -> np.ndarray:
    """Apply a 5th-order causal Butterworth bandpass filter to a 1D trace."""
    b, a = butter(5, [Lowcut, Highcut], btype="band", fs=fs)
    return lfilter(b, a, Trace)


def TriggeredAntennas(
    IndividualTraces: np.ndarray,
    AntennaID: List[int],
    Threshold: float = 12.0,
    Filter: bool = False,
    Lowcut: float = 30e6,
    Highcut: float = 80e6,
    fs: float = 2e9,
) -> Tuple[List[int], List[float], List[Optional[float]]]:
    """
    Identify antennas whose peak electric-field magnitude exceeds ``Threshold``.

    Parameters
    ----------
    IndividualTraces : np.ndarray, shape (N, 4, ntbins)
        Output from ``AntennaInterpolator``.
    AntennaID : sequence of int
        Antenna IDs matching the first axis of ``IndividualTraces``.
    Threshold : float, optional
        Trigger threshold in ``uV/m`` (default ``12.0``).
    Filter : bool, optional
        Apply Butterworth bandpass filter before computing peak amplitude.
    Lowcut, Highcut, fs : float, optional
        Filter corner frequencies and sampling frequency in Hz.

    Returns
    -------
    triggered_ids : list of int
    amplitudes : list of float
    trigger_times : list of float
        Time (ns) when ``|E|`` first exceeds ``Threshold`` for each triggered
        antenna.
    """
    triggered = []
    amplitudes = []
    trigger_times = []
    for i in range(len(IndividualTraces)):
        t, ex, ey, ez = IndividualTraces[i]
        if Filter:
            ex = ButterFilter(ex, Lowcut, Highcut, fs)
            ey = ButterFilter(ey, Lowcut, Highcut, fs)
            ez = ButterFilter(ez, Lowcut, Highcut, fs)

        module = np.sqrt(ex**2 + ey**2 + ez**2)
        peak = float(np.max(module))
        if peak > Threshold:
            trig_sample = int(np.argmax(module > Threshold))
            triggered.append(int(AntennaID[i]))
            amplitudes.append(peak)
            trigger_times.append(float(t[trig_sample]))
    return triggered, amplitudes, trigger_times
