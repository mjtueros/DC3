"""
FLT0Interface.py
================
DC3 interface to the external ``DUTriggerSim/commissioning_efficiency``
repository for evaluating the GP65/GP300 hardware filtering chain
(39 MHz IIR notch + 120 MHz Xilinx FIR lowpass) and the offline FLT0
trigger (``offline_FLT0_trigger.trigger_FLT0``).

Key responsibilities
--------------------
1. **Clean, CWD-independent import** of ``commissioning_efficiency`` modules
   (handling the relative ``fir_compiler_lp_120M.xci`` path inside
   ``filters/filters.py``).
2. **Automatic trace conditioning** before filtering and FLT0 evaluation:
   - *Noiseless traces*: prepends and appends zeros so that the pulse sits
     safely past the notch-filter startup cut (``index_T1 > 100`` = 200 ns)
     and the ``Tprev`` quiet window (default 400 ns), while leaving room after
     the trace for the FIR latency shift (60 samples = 120 ns) and the
     ``Tper`` T2-counting window (default 300 ns).
   - *Noisy traces*: embeds the signal trace into a user-supplied noise trace
     (e.g., a 1024-sample GP65 MD noise trace) so the notch transient settles
     in real noise and ``Tprev`` sees stationary noise rather than artificial
     zeros.
3. **Channel & event-level evaluation** matching DC3's ``trigger_channel``
   conventions (``channel_xORy``, ``channel_x``, ``channel_y``, ``channel_z``,
   ``channel_xANDy``, ``any_channel``, ``any_two_channels``, ``all_channels``),
   with optional per-channel ``FLT0Config`` (e.g. different T1/T2 on X vs Y).

Default parameters follow the GP65 Operation Committee configuration deployed
on 9 December 2026 (see ``GP300_log.pdf``):
  - Notch filter: 39 MHz, r = 0.9, fs = 500 MHz
  - FIR filter:   120 MHz lowpass (``fir_compiler_lp_120M.xci``, latency = 60 samples)
  - FLT0:         Tprev = 400 ns, Tper = 300 ns, TCmax = 60 ns,
                  NCmin = 1, NCmax = 15 (exclusive -> valid NC in [2, 14]),
                  channel = channel_xORy
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Locate and safely import commissioning_efficiency modules
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
COMM_EFF_DIR = _THIS_DIR / "commissioning_efficiency"
FILTERS_DIR = COMM_EFF_DIR / "filters"
FLT0_DIR = COMM_EFF_DIR / "FLT0"

# Empirical shift hardcoded in commissioning_efficiency/filters/filters.py:apply_fir_filter
FIR_LATENCY_SAMPLES = 60
# Default Xilinx 120 MHz FIR tap count is 83 -> linear-phase group delay (83-1)//2 = 41 samples
DEFAULT_FIR_GROUP_DELAY_SAMPLES = 41
# Notch startup cut hardcoded in commissioning_efficiency/FLT0/offline_FLT0_trigger.py
NOTCH_STARTUP_CUT_SAMPLES = 100

_filters_mod = None
_flt0_mod = None
_default_fir_coefs: Optional[np.ndarray] = None


def _ensure_imports():
    """Lazily import filters.py and offline_FLT0_trigger.py regardless of CWD."""
    global _filters_mod, _flt0_mod, _default_fir_coefs
    if _filters_mod is not None and _flt0_mod is not None:
        return

    if not COMM_EFF_DIR.is_dir():
        raise FileNotFoundError(
            f"commissioning_efficiency repository not found at '{COMM_EFF_DIR}'. "
            "Clone it into DUTriggerSim/commissioning_efficiency before using FLT0Interface."
        )

    for p in (str(FILTERS_DIR), str(FLT0_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    # filters.py imports `from numba import njit`; provide a transparent no-op
    # fallback if numba is not installed in the active Python environment.
    try:
        import numba  # noqa: F401
    except ModuleNotFoundError:
        import types as _types
        _fake_numba = _types.ModuleType("numba")

        def _noop_njit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda fn: fn

        _fake_numba.njit = _noop_njit  # type: ignore[attr-defined]
        sys.modules["numba"] = _fake_numba

    # filters.py executes get_coefficients_from_xci("fir_compiler_lp_120M.xci")
    # using a relative path at import time, so temporarily chdir to FILTERS_DIR.
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(FILTERS_DIR))
        import filters as _fmod  # type: ignore
        _filters_mod = _fmod
        _default_fir_coefs = np.asarray(_fmod.coef_float, dtype=np.float64)
    finally:
        os.chdir(prev_cwd)

    import offline_FLT0_trigger as _tmod  # type: ignore
    _flt0_mod = _tmod


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------
@dataclass
class FilterConfig:
    """Configuration for the GP65/GP300 digital filter chain."""

    apply_notch: bool = True
    notch_freqs_hz: Tuple[float, ...] = (39e6,)
    notch_r: Union[float, Tuple[float, ...]] = 0.9
    apply_fir: bool = True
    fir_xci_path: Optional[str] = None
    fs_hz: float = 500e6

    def __post_init__(self):
        # Allow passing a single scalar frequency for convenience
        if isinstance(self.notch_freqs_hz, (int, float)):
            self.notch_freqs_hz = (float(self.notch_freqs_hz),)
        else:
            self.notch_freqs_hz = tuple(float(f) for f in self.notch_freqs_hz)

        if isinstance(self.notch_r, (int, float)):
            self._notch_r_tuple = (float(self.notch_r),) * len(self.notch_freqs_hz)
        else:
            self._notch_r_tuple = tuple(float(r) for r in self.notch_r)
            if len(self._notch_r_tuple) != len(self.notch_freqs_hz):
                raise ValueError(
                    f"Length of notch_r ({len(self._notch_r_tuple)}) must match "
                    f"length of notch_freqs_hz ({len(self.notch_freqs_hz)})."
                )

    @property
    def dt_ns(self) -> float:
        return 1e9 / float(self.fs_hz)

    @property
    def notch_pairs(self) -> List[Tuple[float, float]]:
        return list(zip(self.notch_freqs_hz, self._notch_r_tuple))


@dataclass
class FLT0Config:
    """Configuration for the offline FLT0 trigger (GP65 Dec 2026 defaults)."""

    th1: float = 65.0        # T1 threshold [ADC] (GP65 Dec 2026: 6 sigma + mean)
    th2: float = 49.0        # T2 threshold [ADC] (GP65 Dec 2026: 4.5 sigma + mean)
    t_quiet: int = 400       # Tprev [ns] quiet window before T1
    t_period: int = 300      # Tper [ns] window after T1 to count T2 crossings
    t_sepmax: int = 60       # TCmax [ns] max separation between consecutive T2 crossings
    nc_min: int = 1          # NCmin (exclusive: NC > nc_min -> NC >= 2)
    nc_max: int = 15         # NCmax (exclusive: NC < nc_max -> NC <= 14)

    def to_dict(self) -> Dict[str, Union[int, float]]:
        """Return parameter dict in the exact schema expected by trigger_FLT0()."""
        return {
            "th1": self.th1,
            "th2": self.th2,
            "t_quiet": int(self.t_quiet),
            "t_period": int(self.t_period),
            "t_sepmax": int(self.t_sepmax),
            "nc_min": int(self.nc_min),
            "nc_max": int(self.nc_max),
        }


# ---------------------------------------------------------------------------
# Trace conditioning helpers
# ---------------------------------------------------------------------------
def _fir_total_delay_samples(filter_config: FilterConfig) -> int:
    """Total right-shift in samples introduced by apply_fir_filter (group delay + latency)."""
    if not filter_config.apply_fir:
        return 0
    if filter_config.fir_xci_path is None:
        gd = (len(_default_fir_coefs) - 1) // 2 if _default_fir_coefs is not None else DEFAULT_FIR_GROUP_DELAY_SAMPLES
    else:
        coefs = _get_fir_coefs(filter_config.fir_xci_path)
        gd = (len(coefs) - 1) // 2
    return FIR_LATENCY_SAMPLES + gd


def compute_required_padding(
    flt0_config: Optional[FLT0Config] = None,
    filter_config: Optional[FilterConfig] = None,
    extra_pre_samples: int = 20,
    extra_post_samples: int = 20,
) -> Tuple[int, int]:
    """
    Compute the minimum (pad_pre, pad_post) in samples so that filtering and
    FLT0 evaluation never clip the signal or trigger boundary artefacts.

    - ``pad_pre`` guarantees that sample 0 of the input trace lands past both
      ``NOTCH_STARTUP_CUT_SAMPLES`` (100 samples = 200 ns) and ``t_quiet``
      (e.g. 200 samples = 400 ns).
    - ``pad_post`` guarantees that after ``apply_fir_filter`` shifts the trace
      right by its total delay (group delay + ``FIR_LATENCY_SAMPLES`` = 101
      samples = 202 ns for the default 83-tap 120 MHz FIR), the full
      ``t_period`` window (e.g. 150 samples = 300 ns) still fits inside the
      buffer without truncation.
    """
    fcfg = filter_config if filter_config is not None else FilterConfig()
    tcfg = flt0_config if flt0_config is not None else FLT0Config()
    dt_ns = fcfg.dt_ns

    t_quiet_samp = int(math.ceil(tcfg.t_quiet / dt_ns))
    t_period_samp = int(math.ceil(tcfg.t_period / dt_ns))
    fir_shift = _fir_total_delay_samples(fcfg)

    pad_pre = max(NOTCH_STARTUP_CUT_SAMPLES + 1, t_quiet_samp) + int(extra_pre_samples)
    pad_post = fir_shift + t_period_samp + int(extra_post_samples)
    return pad_pre, pad_post


def condition_trace(
    trace: np.ndarray,
    flt0_config: Optional[FLT0Config] = None,
    filter_config: Optional[FilterConfig] = None,
    pad_pre: Optional[int] = None,
    pad_post: Optional[int] = None,
    noise_trace: Optional[np.ndarray] = None,
    embed_offset: Optional[int] = None,
) -> Tuple[np.ndarray, int, int]:
    """
    Condition a 1D input trace for filtering and FLT0 evaluation.

    Modes
    -----
    1. **Zero-padding (``noise_trace is None``)** — exact for noiseless traces:
       prepends ``pad_pre`` zeros and appends ``pad_post`` zeros.
    2. **Noise embedding (``noise_trace is not None``)** — exact for noisy
       evaluation (e.g. GP65 MD noise traces): adds ``trace`` into a copy of
       ``noise_trace`` starting at ``embed_offset`` so that the notch startup
       transient and ``Tprev`` quiet window see real stationary noise instead
       of artificial zeros.

    Returns
    -------
    conditioned : np.ndarray (float64)
        The conditioned 1D trace ready for filtering / FLT0.
    offset_pre : int
        Sample index in ``conditioned`` where ``trace[0]`` begins.
    offset_post : int
        Number of trailing samples after ``trace[-1]`` in ``conditioned``.
    """
    sig = np.asarray(trace, dtype=np.float64).ravel()
    req_pre, req_post = compute_required_padding(flt0_config, filter_config)

    if noise_trace is None:
        n_pre = req_pre if pad_pre is None else int(pad_pre)
        n_post = req_post if pad_post is None else int(pad_post)
        if n_pre < 0 or n_post < 0:
            raise ValueError(f"pad_pre ({n_pre}) and pad_post ({n_post}) must be >= 0.")
        conditioned = np.zeros(n_pre + len(sig) + n_post, dtype=np.float64)
        conditioned[n_pre:n_pre + len(sig)] = sig
        return conditioned, n_pre, n_post

    # Noise-trace embedding mode
    noise = np.asarray(noise_trace, dtype=np.float64).ravel()
    n_noise = len(noise)
    n_sig = len(sig)
    if n_noise < n_sig:
        raise ValueError(
            f"noise_trace length ({n_noise}) must be >= signal trace length ({n_sig})."
        )

    if embed_offset is None:
        # Place signal at req_pre if it fits with req_post margin; otherwise
        # center it while respecting NOTCH_STARTUP_CUT_SAMPLES as much as possible.
        if req_pre + n_sig + req_post <= n_noise:
            offset = req_pre
        else:
            # Best-effort placement keeping at least max(NOTCH_STARTUP_CUT_SAMPLES+1, avail//2)
            avail = n_noise - n_sig
            offset = min(avail, max(NOTCH_STARTUP_CUT_SAMPLES + 1, avail // 2))
    else:
        offset = int(embed_offset)
        if offset < 0 or offset + n_sig > n_noise:
            raise ValueError(
                f"embed_offset={offset} with signal length {n_sig} exceeds "
                f"noise_trace length {n_noise}."
            )

    conditioned = noise.copy()
    conditioned[offset:offset + n_sig] += sig
    n_post = n_noise - (offset + n_sig)
    return conditioned, offset, n_post


# ---------------------------------------------------------------------------
# Filtering wrapper
# ---------------------------------------------------------------------------
_fir_coef_cache: Dict[str, np.ndarray] = {}


def _get_fir_coefs(xci_path: Optional[str]) -> np.ndarray:
    _ensure_imports()
    if xci_path is None:
        assert _default_fir_coefs is not None
        return _default_fir_coefs
    key = str(Path(xci_path).resolve())
    if key not in _fir_coef_cache:
        _fir_coef_cache[key] = np.asarray(
            _filters_mod.get_coefficients_from_xci(key), dtype=np.float64
        )
    return _fir_coef_cache[key]


def apply_filters_raw(
    trace: np.ndarray,
    filter_config: Optional[FilterConfig] = None,
) -> np.ndarray:
    """
    Apply the commissioning_efficiency filter chain (notch -> FIR) directly to
    an already-conditioned 1D trace without adding or removing padding.
    """
    _ensure_imports()
    fcfg = filter_config if filter_config is not None else FilterConfig()
    y = np.asarray(trace, dtype=np.float64).ravel()

    if fcfg.apply_notch:
        for fn, r in fcfg.notch_pairs:
            y = _filters_mod.apply_notch_filter(y, fn=fn, r=r, fs=fcfg.fs_hz)

    if fcfg.apply_fir:
        coefs = _get_fir_coefs(fcfg.fir_xci_path)
        y = _filters_mod.apply_fir_filter(y, coef=coefs).astype(np.float64)

    return y


def filter_trace(
    trace: np.ndarray,
    filter_config: Optional[FilterConfig] = None,
    flt0_config: Optional[FLT0Config] = None,
    pad_pre: Optional[int] = None,
    pad_post: Optional[int] = None,
    noise_trace: Optional[np.ndarray] = None,
    embed_offset: Optional[int] = None,
    trim: bool = False,
    compensate_fir_latency: bool = True,
) -> Union[np.ndarray, Tuple[np.ndarray, int, int]]:
    """
    Condition a 1D trace and apply the GP65/GP300 filter chain.

    Parameters
    ----------
    trace : np.ndarray
        1D input trace (e.g. 513-sample DC3 ADC trace).
    filter_config : FilterConfig, optional
        Notch + FIR parameters. Defaults to GP65 (39 MHz notch r=0.9 + 120 MHz FIR).
    flt0_config : FLT0Config, optional
        Used only to size default padding when ``pad_pre``/``pad_post`` are None.
    trim : bool, default False
        If True, returns only the trimmed 1D filtered trace of the same length
        as ``trace`` (compensating for the 60-sample FIR shift if
        ``compensate_fir_latency=True``).
        If False, returns ``(filtered_conditioned, offset_pre, offset_post)``.
    """
    fcfg = filter_config if filter_config is not None else FilterConfig()
    conditioned, offset_pre, offset_post = condition_trace(
        trace,
        flt0_config=flt0_config,
        filter_config=fcfg,
        pad_pre=pad_pre,
        pad_post=pad_post,
        noise_trace=noise_trace,
        embed_offset=embed_offset,
    )
    filtered = apply_filters_raw(conditioned, fcfg)

    if not trim:
        return filtered, offset_pre, offset_post

    shift = _fir_total_delay_samples(fcfg) if compensate_fir_latency else 0
    start = offset_pre + shift
    end = start + len(trace)
    if end <= len(filtered):
        return filtered[start:end]
    # Fallback if user passed custom pad_post too small for shift
    out = np.zeros(len(trace), dtype=np.float64)
    avail = max(0, len(filtered) - start)
    out[:avail] = filtered[start:start + avail]
    return out


# ---------------------------------------------------------------------------
# FLT0 trigger evaluation (channel, antenna, event)
# ---------------------------------------------------------------------------
VALID_FLT0_CHANNELS = (
    "channel_x",
    "channel_y",
    "channel_z",
    "channel_xORy",
    "channel_xANDy",
    "any_channel",
    "any_two_channels",
    "all_channels",
)

_CHANNEL_TO_INDEX = {"x": 0, "y": 1, "z": 2}


def evaluate_flt0_channel(
    trace: np.ndarray,
    flt0_config: Optional[FLT0Config] = None,
    filter_config: Optional[FilterConfig] = None,
    apply_filters: bool = True,
    noise_trace: Optional[np.ndarray] = None,
    embed_offset: Optional[int] = None,
    pad_pre: Optional[int] = None,
    pad_post: Optional[int] = None,
    return_filtered: bool = False,
) -> Dict[str, object]:
    """
    Condition, optionally filter, and evaluate ``trigger_FLT0`` on a single 1D trace.

    Returns
    -------
    dict with keys:
      - ``triggered`` (bool): True if at least one valid FLT0 trigger fired.
      - ``t1_indices`` (list[int]): T1 crossing indices in the conditioned trace.
      - ``t1_input_indices`` (list[int]): T1 crossing indices mapped back to the
        input trace coordinate (subtracting ``offset_pre`` and FIR latency).
      - ``t1_amplitudes`` (list[float]): ADC value at each valid T1 crossing.
      - ``nc_values`` (list[int]): Number of T2 crossings (NC) for each valid T1.
      - ``peak_positive`` (float): Max positive value of the evaluated trace
        inside the signal region.
      - ``peak_abs`` (float): Max |value| of the evaluated trace inside the
        signal region.
      - ``offset_pre`` (int): Pre-padding / embedding offset in samples.
      - ``filtered_trace`` (np.ndarray, optional): Included if ``return_filtered=True``.
    """
    _ensure_imports()
    tcfg = flt0_config if flt0_config is not None else FLT0Config()
    fcfg = filter_config if filter_config is not None else FilterConfig()

    conditioned, offset_pre, _ = condition_trace(
        trace,
        flt0_config=tcfg,
        filter_config=fcfg if apply_filters else FilterConfig(apply_notch=False, apply_fir=False, fs_hz=fcfg.fs_hz),
        pad_pre=pad_pre,
        pad_post=pad_post,
        noise_trace=noise_trace,
        embed_offset=embed_offset,
    )

    if apply_filters:
        eval_trace = apply_filters_raw(conditioned, fcfg)
        fir_shift = _fir_total_delay_samples(fcfg)
    else:
        eval_trace = conditioned
        fir_shift = 0

    t1_indices, t1_amps, nc_vals = _flt0_mod.trigger_FLT0(eval_trace, tcfg.to_dict())

    # Signal region in eval_trace (aligned with input trace after FIR shift)
    sig_start = offset_pre + fir_shift
    sig_end = min(len(eval_trace), sig_start + len(trace))
    sig_slice = eval_trace[sig_start:sig_end] if sig_start < sig_end else eval_trace

    result: Dict[str, object] = {
        "triggered": len(t1_indices) > 0,
        "t1_indices": [int(i) for i in t1_indices],
        "t1_input_indices": [int(i) - sig_start for i in t1_indices],
        "t1_amplitudes": [float(a) for a in t1_amps],
        "nc_values": [int(nc) for nc in nc_vals],
        "peak_positive": float(np.max(sig_slice)) if len(sig_slice) else 0.0,
        "peak_abs": float(np.max(np.abs(sig_slice))) if len(sig_slice) else 0.0,
        "offset_pre": int(offset_pre),
    }
    if return_filtered:
        result["filtered_trace"] = eval_trace
    return result


def _channels_to_evaluate(channel: str) -> Tuple[str, ...]:
    if channel == "channel_x":
        return ("x",)
    if channel == "channel_y":
        return ("y",)
    if channel == "channel_z":
        return ("z",)
    if channel in ("channel_xORy", "channel_xANDy"):
        return ("x", "y")
    if channel in ("any_channel", "any_two_channels", "all_channels"):
        return ("x", "y", "z")
    raise ValueError(
        f"Unsupported channel mode '{channel}'. Must be one of {VALID_FLT0_CHANNELS}."
    )


def evaluate_flt0_antenna(
    traces_xyz: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]],
    flt0_config: Optional[Union[FLT0Config, Mapping[str, FLT0Config]]] = None,
    filter_config: Optional[FilterConfig] = None,
    channel: str = "channel_xORy",
    apply_filters: bool = True,
    noise_xyz: Optional[Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]]] = None,
    embed_offset: Optional[int] = None,
    pad_pre: Optional[int] = None,
    pad_post: Optional[int] = None,
    return_filtered: bool = False,
) -> Dict[str, object]:
    """
    Evaluate FLT0 on a 3-channel antenna trace using DC3's ``trigger_channel`` logic.

    Parameters
    ----------
    traces_xyz : array-like of shape (3, N) or mapping ``{'x': ..., 'y': ..., 'z': ...}``
        Antenna waveform channels (e.g. Ex, Ey, Ez in ADC counts).
    flt0_config : FLT0Config or dict mapping ``'x'/'y'/'z'`` -> FLT0Config, optional
        Single config shared across channels, or per-channel configs (useful when
        GP65 X and Y channels have different T1/T2 thresholds).
    channel : str, default 'channel_xORy'
        One of ``VALID_FLT0_CHANNELS``. GP65 hardware triggers on ``channel_xORy``.
    """
    needed = _channels_to_evaluate(channel)

    def _get_ch(obj, ch_name: str):
        if obj is None:
            return None
        if isinstance(obj, Mapping):
            return obj[ch_name]
        return obj[_CHANNEL_TO_INDEX[ch_name]]

    ch_results: Dict[str, Dict[str, object]] = {}
    for ch in needed:
        if isinstance(flt0_config, Mapping):
            cfg_ch = flt0_config.get(ch, FLT0Config())
        else:
            cfg_ch = flt0_config
        ch_results[ch] = evaluate_flt0_channel(
            _get_ch(traces_xyz, ch),
            flt0_config=cfg_ch,
            filter_config=filter_config,
            apply_filters=apply_filters,
            noise_trace=_get_ch(noise_xyz, ch),
            embed_offset=embed_offset,
            pad_pre=pad_pre,
            pad_post=pad_post,
            return_filtered=return_filtered,
        )

    trig_chs = [ch for ch, res in ch_results.items() if res["triggered"]]
    n_trig = len(trig_chs)

    if channel in ("channel_x", "channel_y", "channel_z", "channel_xORy", "any_channel"):
        ant_triggered = n_trig >= 1
    elif channel in ("channel_xANDy", "any_two_channels"):
        ant_triggered = n_trig >= 2
    elif channel == "all_channels":
        ant_triggered = n_trig == 3
    else:
        raise ValueError(f"Unhandled channel mode '{channel}'.")

    return {
        "triggered": ant_triggered,
        "triggered_channels": trig_chs,
        "channels": ch_results,
    }


def evaluate_flt0_event(
    antenna_traces: Mapping[str, Union[np.ndarray, Sequence[np.ndarray]]],
    min_antennas: int = 5,
    flt0_config: Optional[Union[FLT0Config, Mapping[str, FLT0Config]]] = None,
    filter_config: Optional[FilterConfig] = None,
    channel: str = "channel_xORy",
    apply_filters: bool = True,
    noise_traces: Optional[Mapping[str, Union[np.ndarray, Sequence[np.ndarray]]]] = None,
    embed_offset: Optional[int] = None,
    pad_pre: Optional[int] = None,
    pad_post: Optional[int] = None,
    return_filtered: bool = False,
) -> Dict[str, object]:
    """
    Evaluate FLT0 across all antennas of an event.

    Parameters
    ----------
    antenna_traces : dict[AntennaID -> (3, N) array]
        Saved traces for one event (e.g. loaded from DC3 ``AntennaTraces``).
    min_antennas : int, default 5
        Minimum number of FLT0-triggered DUs required for an event-level trigger.
    noise_traces : dict[AntennaID -> (3, M) array], optional
        Optional per-antenna noise traces (e.g. GP65 MD noise) to embed signals into.
    """
    ant_results: Dict[str, Dict[str, object]] = {}
    triggered_ids: List[str] = []

    for ant_id, xyz in antenna_traces.items():
        n_xyz = noise_traces.get(ant_id) if noise_traces is not None else None
        res = evaluate_flt0_antenna(
            xyz,
            flt0_config=flt0_config,
            filter_config=filter_config,
            channel=channel,
            apply_filters=apply_filters,
            noise_xyz=n_xyz,
            embed_offset=embed_offset,
            pad_pre=pad_pre,
            pad_post=pad_post,
            return_filtered=return_filtered,
        )
        ant_results[ant_id] = res
        if res["triggered"]:
            triggered_ids.append(ant_id)

    return {
        "triggered": len(triggered_ids) >= int(min_antennas),
        "n_triggered": len(triggered_ids),
        "triggered_antennas": triggered_ids,
        "antennas": ant_results,
    }
