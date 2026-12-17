"""
In-memory FarSim waveform wrapper for DC3 Event Generator.

Provides the same interface as ``RadioMorphinInterpolator/AntennaInterpolator2.py``
and ``ArseneInterpolator/AntennaInterpolator2.py``
(``InitInterpolator``, ``AntennaInterpolator``, ``TriggeredAntennas``) backed by
``FARSimWaveformPredictor`` in ``../FarSim/FARSim-array-assessment/FARSim``.
"""

import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, lfilter

_HERE = Path(__file__).resolve().parent
_EG_DIR = _HERE.parent
_FARSIM_ROOT_V1 = _HERE / "FarSim" / "FARSim-array-assessment" / "FARSim"
_FARSIM_ROOT_V12 = _HERE / "FarSim1.2" / "FARSim"

VALID_TRACE_MODES = ("efield", "voltage", "adc")
VALID_CACHE_MODES = ("raw_unfiltered", "50_200MHz")

_C_M_PER_NS = 0.299792458


def _resolve_farsim_root(farsim_version: str) -> Path:
    v = str(farsim_version).strip().lower().lstrip("v")
    if v in ("1", "1.0", "1.0.1"):
        return _FARSIM_ROOT_V1
    if v in ("1.2", "1.2.0"):
        return _FARSIM_ROOT_V12
    raise ValueError(f"Unknown farsim_version '{farsim_version}'. Use '1' (v1.0.1) or '1.2' (v1.2.0).")


def _ensure_farsim_imports(farsim_root: Path):
    """Import FARSimWaveformPredictor, stubbing optional unused deps if absent."""
    py_src = farsim_root / "farsim_py" / "src"
    wf_src = farsim_root / "farsim_waveform_py" / "src"
    # Ensure selected version's src paths sit at the front of sys.path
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

    from farsim_waveform.predictor import FARSimWaveformPredictor

    return FARSimWaveformPredictor


def _normalize_primary(primary: str) -> str:
    p = str(primary).strip().lower()
    if "proton" in p or p in ("p", "h", "h1", "p+"):
        return "Proton"
    if "iron" in p or "fe" in p:
        return "Iron"
    return "Iron"


def _resolve_cache_path(data_root: Path, cache_mode: str) -> Path:
    if cache_mode == "raw_unfiltered":
        return data_root / "position&efield_raw_unfiltered.mat"
    if cache_mode == "50_200MHz":
        return data_root / "farsim_equal_prior_four_arm_50_200MHz.mat"
    p = Path(os.path.expanduser(cache_mode))
    if not p.is_file():
        raise FileNotFoundError(f"FarSim position_efield_cache not found: '{p}'")
    return p


def InitInterpolator(
    LibraryPath: Optional[str] = None,
    trace_mode: str = "efield",
    template: str = "ring_blend_kernel_trace",
    cache_mode: str = "raw_unfiltered",
    farsim_version: str = "1.2",
    reference_mode: str = "Mixed",
    peak_reference: Optional[str] = None,
    rf_params_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load the FarSim waveform predictor (and optional DC3 RF chain) into memory.

    Parameters
    ----------
    LibraryPath : str or None, optional
        Path to FarSim ``data`` directory. Defaults to the selected ``farsim_version``'s ``data`` directory.
    trace_mode : {"efield", "voltage", "adc"}, optional
        Output trace mode (default ``"efield"``).
    template : str, optional
        FarSim waveform template (default ``"ring_blend_kernel_trace"``).
    cache_mode : {"raw_unfiltered", "50_200MHz"} or path, optional
        Peak E-field cache table. ``"raw_unfiltered"`` (default) matches
        broadband ZHAireS E-fields and DC3's ``AntennaResponse``;
        ``"50_200MHz"`` uses FarSim's 50-200 MHz cache.
    farsim_version : {"1", "1.0.1", "1.2", "1.2.0"}, optional
        Which FarSim bundle to use (default ``"1.2"``).
    reference_mode : {"Mixed", "Iron", "Proton", "Auto"}, optional
        FarSim 1.2 reference library mode when ``cache_mode="50_200MHz"``.
        ``"Auto"`` selects ``Iron`` or ``Proton`` per event.
    peak_reference : {None, "full", "50_200"}, optional
        FarSim 1.2 peak normalization mode (auto-detected if None).
    rf_params_file : str or None, optional
        Optional RF-chain parameter JSON used when ``trace_mode`` is
        ``"voltage"`` or ``"adc"``.
    """
    trace_mode_l = trace_mode.strip().lower()
    if trace_mode_l not in VALID_TRACE_MODES:
        raise ValueError(f"Invalid trace_mode '{trace_mode}'. Must be one of {VALID_TRACE_MODES}.")

    farsim_root = _resolve_farsim_root(farsim_version)
    is_v12 = str(farsim_version).strip().lower().lstrip("v") in ("1.2", "1.2.0")
    data_root = farsim_root / "data" if LibraryPath is None else Path(os.path.expanduser(LibraryPath))

    FARSimWaveformPredictor = _ensure_farsim_imports(farsim_root)

    # Use a 2.048 us (4096 x 0.5 ns) window centered with peak at 0 ns so that
    # DC3's AntennaResponse (2 GHz -> 500 MHz, 2.048 us) maps 1:1 to 1024 samples.
    dt_ns = 0.5
    n_samples = 4096
    t_axis_ns = np.arange(n_samples, dtype=float) * dt_ns - 250.0

    def _build_predictor(ref_mode_one: str):
        if is_v12:
            if cache_mode == "raw_unfiltered":
                cache_path = _resolve_cache_path(data_root, cache_mode)
                p = FARSimWaveformPredictor(
                    data_root=data_root,
                    position_efield_cache=cache_path,
                    peak_reference=peak_reference or "full",
                    reference_mode="Mixed",
                    t_axis_ns=t_axis_ns,
                    template=template,
                )
            elif cache_mode == "50_200MHz":
                p = FARSimWaveformPredictor(
                    data_root=data_root,
                    peak_reference=peak_reference or "50_200",
                    reference_mode=ref_mode_one,
                    t_axis_ns=t_axis_ns,
                    template=template,
                )
            else:
                cache_path = _resolve_cache_path(data_root, cache_mode)
                p = FARSimWaveformPredictor(
                    data_root=data_root,
                    position_efield_cache=cache_path,
                    peak_reference=peak_reference,
                    t_axis_ns=t_axis_ns,
                    template=template,
                )
        else:
            cache_path = _resolve_cache_path(data_root, cache_mode)
            p = FARSimWaveformPredictor(
                data_root=data_root,
                position_efield_cache=cache_path,
                t_axis_ns=t_axis_ns,
                template=template,
            )
        p._ensure_library()
        if p.ring_reference == "empirical":
            p._ensure_empirical_ring_table()
        return p

    ref_mode_norm = str(reference_mode).strip()
    if is_v12 and cache_mode == "50_200MHz" and ref_mode_norm.lower() == "auto":
        predictors = {
            "Iron": _build_predictor("Iron"),
            "Proton": _build_predictor("Proton"),
        }
        predictor = predictors["Iron"]
    else:
        predictor = _build_predictor(ref_mode_norm if ref_mode_norm.lower() != "auto" else "Mixed")
        predictors = None

    rf_chain = None
    if trace_mode_l in ("voltage", "adc"):
        if str(_EG_DIR) not in sys.path:
            sys.path.insert(0, str(_EG_DIR))
        from AntennaResponse import init_antenna_response

        rf_chain = init_antenna_response(
            rf_params_file=rf_params_file,
            input_sampling_freq_hz=2e9,
            out_sampling_freq_hz=5e8,
            duration_s=2.048e-6,
        )

    return {
        "predictor": predictor,
        "predictors": predictors,
        "farsim_version": str(farsim_version),
        "reference_mode": ref_mode_norm,
        "trace_mode": trace_mode_l,
        "template": template,
        "cache_mode": cache_mode,
        "t_axis_ns": t_axis_ns,
        "rf_chain": rf_chain,
    }


def _core_relative_peak_times_ns(
    xmax_pos: np.ndarray,
    ant_pos: np.ndarray,
    altitude_m: float,
) -> np.ndarray:
    """Compute core-relative wavefront arrival times in ns using ZHS n_eff."""
    from farsim_py.reconstruction import get_zhs_effective_refractive_index

    core = np.array([0.0, 0.0, float(altitude_m)], dtype=float)
    d_core = float(np.linalg.norm(xmax_pos - core))
    d_ants = np.linalg.norm(ant_pos - xmax_pos[None, :], axis=1)
    n_eff = np.array(
        [
            get_zhs_effective_refractive_index(
                float(xmax_pos[0]), float(xmax_pos[1]), float(xmax_pos[2]),
                float(ax), float(ay), float(az),
            )
            for ax, ay, az in ant_pos
        ],
        dtype=float,
    )
    return (d_ants * n_eff - d_core) / _C_M_PER_NS


def AntennaInterpolator(
    farsim_lib: Dict[str, Any],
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
    Compute FarSim electric-field (or voltage/ADC) traces at target antennas.

    Parameters match ``RadioMorphinInterpolator/AntennaInterpolator2.py``:
    - ``Energy`` in EeV.
    - ``Zenith``, ``Azimuth`` in degrees (DC3 cosmic-ray convention).
    - ``Altitude`` in meters ASL.
    - ``AntennaPositions`` shape ``(N, 3)`` in meters: ``x, y`` centered on core, ``z`` ASL.

    Returns
    -------
    traces : np.ndarray, shape (N, 4, ntbins)
        ``traces[i] = [t, Ex, Ey, Ez]`` with time in ``ns``.
    """
    ant_pos = np.asarray(AntennaPositions, dtype=float)
    n_ants = len(ant_pos)
    t_axis_ns = farsim_lib["t_axis_ns"]
    trace_mode = farsim_lib["trace_mode"]

    particle = _normalize_primary(Primary)
    predictors = farsim_lib.get("predictors")
    predictor = predictors[particle] if predictors else farsim_lib["predictor"]
    theta_deg = float(Zenith)
    theta_index = int(round(theta_deg)) - 45
    library = predictor._ensure_library()
    if theta_index < 0 or theta_index >= library.eg_total.shape[1]:
        # Outside FarSim's 45-89 deg library range: return zero traces.
        n_out = 1024 if trace_mode in ("voltage", "adc") else len(t_axis_ns)
        dt_out = 2.0 if trace_mode in ("voltage", "adc") else 0.5
        traces_zero = np.zeros((n_ants, 4, n_out), dtype=float)
        traces_zero[:, 0, :] = (np.arange(n_out, dtype=float) * dt_out - 250.0)[None, :]
        return (traces_zero, None) if return_stats else traces_zero

    z_rel = float(np.mean(ant_pos[:, 2]) - float(Altitude)) if n_ants > 0 else 0.0

    preds = predictor.predict_fixed_shower_points(
        energy_eev=float(Energy),
        theta_deg=theta_deg,
        phi_deg=float(Azimuth),
        xy_m=ant_pos[:, :2],
        z_m=z_rel,
        particle=particle,
        t_peak_ns=0.0,
    )

    traces_ef = np.zeros((n_ants, 4, len(t_axis_ns)), dtype=float)
    for i, pred in enumerate(preds):
        traces_ef[i, 1:, :] = pred.trace_uv_m.T

    zen_rad = np.radians(theta_deg)
    az_rad = np.radians(float(Azimuth))
    k_vec = np.array(
        [np.sin(zen_rad) * np.cos(az_rad), np.sin(zen_rad) * np.sin(az_rad), np.cos(zen_rad)],
        dtype=float,
    )
    if XmaxDistance_km is not None:
        xmax_dist_m = float(XmaxDistance_km) * 1000.0
    else:
        xmax_dist_m = float(np.linalg.norm(library.xmax_total[theta_index]))
    xmax_pos = np.array([0.0, 0.0, float(Altitude)], dtype=float) + xmax_dist_m * k_vec
    t0_ns = _core_relative_peak_times_ns(xmax_pos, ant_pos, float(Altitude))
    traces_ef[:, 0, :] = t_axis_ns[None, :] + t0_ns[:, None]

    if trace_mode not in ("voltage", "adc"):
        return (traces_ef, None) if return_stats else traces_ef

    if str(_EG_DIR) not in sys.path:
        sys.path.insert(0, str(_EG_DIR))
    from AntennaResponse import apply_antenna_response

    rf_chain = farsim_lib["rf_chain"]
    vout = apply_antenna_response(
        rf_chain, traces_ef[:, 1:, :], ant_pos, xmax_pos, mode=trace_mode
    )
    n_keep = max(
        1,
        min(
            vout.shape[-1],
            int(round(traces_ef.shape[-1] * rf_chain["out_sampling_freq"] / rf_chain["input_sampling_freq"])),
        ),
    )
    dt_out_ns = 1e9 / rf_chain["out_sampling_freq"]
    t_out = traces_ef[:, 0, 0:1] + np.arange(n_keep, dtype=float)[None, :] * dt_out_ns
    traces_out = np.concatenate([t_out[:, None, :], vout[:, :, :n_keep]], axis=1)
    return (traces_out, None) if return_stats else traces_out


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
    """Identify antennas whose peak signal magnitude exceeds ``Threshold``."""
    triggered_ids: List[int] = []
    amplitudes: List[float] = []
    trigger_times: List[Optional[float]] = []

    for i, aid in enumerate(AntennaID):
        tr = IndividualTraces[i]
        t_arr = tr[0]
        comps = tr[1:]
        if Filter:
            comps = np.array([ButterFilter(c, Lowcut, Highcut, fs) for c in comps])
        mag = np.sqrt(np.sum(comps**2, axis=0))
        peak_idx = int(np.argmax(mag))
        peak_amp = float(mag[peak_idx])
        if peak_amp >= Threshold:
            triggered_ids.append(aid)
            amplitudes.append(peak_amp)
            trigger_times.append(float(t_arr[peak_idx]))

    return triggered_ids, amplitudes, trigger_times
