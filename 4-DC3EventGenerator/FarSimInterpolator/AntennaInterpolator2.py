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
    cone_angle_deg: Optional[float] = None,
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
    cone_angle_deg : float or None, optional
        Off-axis cone half-angle cut (in degrees from Xmax relative to the
        shower axis). Antennas outside this cone are zero-filled without
        calling FarSim or the RF chain. Defaults to ``4.0`` for FarSim v1.2
        and ``None`` (disabled) for v1.0.1; pass ``0`` to disable.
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

    if cone_angle_deg is None:
        resolved_cone_deg: Optional[float] = 4.0 if is_v12 else None
    else:
        val = float(cone_angle_deg)
        resolved_cone_deg = val if val > 0.0 else None

    return {
        "predictor": predictor,
        "predictors": predictors,
        "farsim_version": str(farsim_version),
        "reference_mode": ref_mode_norm,
        "trace_mode": trace_mode_l,
        "template": template,
        "cache_mode": cache_mode,
        "cone_angle_deg": resolved_cone_deg,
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
    min_antennas: int = 0,
):
    """
    Compute FarSim electric-field (or voltage/ADC) traces at target antennas.

    Parameters match ``RadioMorphinInterpolator/AntennaInterpolator2.py``:
    - ``Energy`` in EeV.
    - ``Zenith``, ``Azimuth`` in degrees (DC3 cosmic-ray convention).
    - ``Altitude`` in meters ASL.
    - ``AntennaPositions`` shape ``(N, 3)`` in meters: ``x, y`` centered on core, ``z`` ASL.
    - ``min_antennas`` (int, optional): when ``> 0`` and fewer than ``min_antennas``
      antennas lie inside ``farsim_lib["cone_angle_deg"]``, immediately returns zero
      traces without calling FarSim or the RF chain.

    Returns
    -------
    traces : np.ndarray, shape (N, 4, ntbins)
        ``traces[i] = [t, Ex, Ey, Ez]`` with time in ``ns`` (zero-filled outside
        the configured cone cut).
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
    n_out = 1024 if trace_mode in ("voltage", "adc") else len(t_axis_ns)
    dt_out = 2.0 if trace_mode in ("voltage", "adc") else 0.5
    if theta_index < 0 or theta_index >= library.eg_total.shape[1]:
        # Outside FarSim's 45-89 deg library range: return zero traces.
        traces_zero = np.zeros((n_ants, 4, n_out), dtype=float)
        traces_zero[:, 0, :] = (np.arange(n_out, dtype=float) * dt_out - 250.0)[None, :]
        return (traces_zero, None) if return_stats else traces_zero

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

    cone_deg = farsim_lib.get("cone_angle_deg")
    if cone_deg is not None and cone_deg > 0.0 and n_ants > 0:
        vec = ant_pos - xmax_pos[None, :]
        norms = np.linalg.norm(vec, axis=1)
        cos_w = np.sum(vec * (-k_vec)[None, :], axis=1) / np.maximum(norms, 1e-12)
        in_cone_idx = np.flatnonzero(cos_w >= np.cos(np.radians(cone_deg)))
    else:
        in_cone_idx = np.arange(n_ants, dtype=int)

    if len(in_cone_idx) == 0 or (min_antennas > 0 and len(in_cone_idx) < min_antennas):
        traces_zero = np.zeros((n_ants, 4, n_out), dtype=float)
        traces_zero[:, 0, :] = (np.arange(n_out, dtype=float) * dt_out - 250.0)[None, :]
        return (traces_zero, None) if return_stats else traces_zero

    ant_sub = ant_pos[in_cone_idx]
    z_rel = float(np.mean(ant_sub[:, 2]) - float(Altitude))

    preds = predictor.predict_fixed_shower_points(
        energy_eev=float(Energy),
        theta_deg=theta_deg,
        phi_deg=float(Azimuth),
        xy_m=ant_sub[:, :2],
        z_m=z_rel,
        particle=particle,
        t_peak_ns=0.0,
    )

    ef_sub = np.zeros((len(in_cone_idx), 3, len(t_axis_ns)), dtype=float)
    for i, pred in enumerate(preds):
        ef_sub[i, :, :] = pred.trace_uv_m.T

    t0_sub = _core_relative_peak_times_ns(xmax_pos, ant_sub, float(Altitude))

    if trace_mode not in ("voltage", "adc"):
        traces_ef = np.zeros((n_ants, 4, len(t_axis_ns)), dtype=float)
        traces_ef[:, 0, :] = t_axis_ns[None, :]
        traces_ef[in_cone_idx, 0, :] = t_axis_ns[None, :] + t0_sub[:, None]
        traces_ef[in_cone_idx, 1:, :] = ef_sub
        return (traces_ef, None) if return_stats else traces_ef

    if str(_EG_DIR) not in sys.path:
        sys.path.insert(0, str(_EG_DIR))
    from AntennaResponse import apply_antenna_response

    rf_chain = farsim_lib["rf_chain"]
    vout_sub = apply_antenna_response(
        rf_chain, ef_sub, ant_sub, xmax_pos, mode=trace_mode
    )
    n_keep = max(
        1,
        min(
            vout_sub.shape[-1],
            int(round(len(t_axis_ns) * rf_chain["out_sampling_freq"] / rf_chain["input_sampling_freq"])),
        ),
    )
    dt_out_ns = 1e9 / rf_chain["out_sampling_freq"]
    traces_out = np.zeros((n_ants, 4, n_keep), dtype=float)
    traces_out[:, 0, :] = (np.arange(n_keep, dtype=float) * dt_out_ns - 250.0)[None, :]
    t_sub_0 = (t_axis_ns[0] + t0_sub)[:, None]
    traces_out[in_cone_idx, 0, :] = t_sub_0 + np.arange(n_keep, dtype=float)[None, :] * dt_out_ns
    traces_out[in_cone_idx, 1:, :] = vout_sub[:, :, :n_keep]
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
    trigger_mode: str = "absolute_threshold",
    trigger_channel: str = "modulus",
) -> Tuple[List[int], List[float], List[Optional[float]]]:
    """Identify triggered antennas using the shared DC3 TriggerEvaluator."""
    import sys

    _ev_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _ev_dir not in sys.path:
        sys.path.insert(0, _ev_dir)
    from TriggerEvaluator import evaluate_traces_trigger

    return evaluate_traces_trigger(
        IndividualTraces,
        AntennaID,
        threshold=Threshold,
        trigger_mode=trigger_mode,
        trigger_channel=trigger_channel,
        filter_traces=bool(Filter),
        lowcut=Lowcut,
        highcut=Highcut,
        fs=fs,
    )
