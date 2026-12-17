"""
Shared trigger evaluation module for DC3 Event Generator and all interpolators.

Supports:
  - trigger_mode:
      * "absolute_threshold" : amplitude threshold crossing on |trace| (default; alias: "threshold")
      * "positive_threshold" : amplitude threshold crossing on positive peaks only (trace > threshold)
      * "FLT0"               : reserved hook for the GRAND hardware FLT0 trigger model
  - trigger_channel:
      * "modulus"          : 3D vector norm sqrt(x^2 + y^2 + z^2) > threshold
      * "any_channel"      : at least 1 of (x, y, z) has |v| > threshold
      * "any_two_channels" : at least 2 of (x, y, z) have |v| > threshold
      * "channel_x"        : |x| > threshold
      * "channel_y"        : |y| > threshold
      * "channel_z"        : |z| > threshold
      * "channel_xORy"     : |x| > threshold OR |y| > threshold
      * "channel_xANDy"    : |x| > threshold AND |y| > threshold
      * "all_channels"     : |x|, |y|, and |z| all > threshold

For every threshold channel rule, the returned per-antenna amplitude is the
exact monotone threshold metric M(x, y, z) such that:
    antenna triggers at threshold T  <==>  M(x, y, z) > T.
This guarantees that TestedCores.NthPeakAmplitude and TestedCores.SortedPeaks
remain exact for post-processing threshold rescans at any V1 >= V0.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, lfilter

VALID_TRIGGER_MODES = ("absolute_threshold", "positive_threshold", "FLT0")

VALID_TRIGGER_CHANNELS = (
    "modulus",
    "any_channel",
    "any_two_channels",
    "channel_x",
    "channel_y",
    "channel_z",
    "channel_xORy",
    "channel_xANDy",
    "all_channels",
)

_MODE_LOOKUP = {
    "absolute_threshold": "absolute_threshold",
    "abs_threshold": "absolute_threshold",
    "threshold": "absolute_threshold",
    "positive_threshold": "positive_threshold",
    "pos_threshold": "positive_threshold",
    "flt0": "FLT0",
}

_CHANNEL_LOOKUP = {
    "modulus": "modulus",
    "mod": "modulus",
    "any_channel": "any_channel",
    "any": "any_channel",
    "any_two_channels": "any_two_channels",
    "two_channels": "any_two_channels",
    "at_least_two": "any_two_channels",
    "channel_x": "channel_x",
    "x": "channel_x",
    "channel_y": "channel_y",
    "y": "channel_y",
    "channel_z": "channel_z",
    "z": "channel_z",
    "channel_xory": "channel_xORy",
    "xory": "channel_xORy",
    "channel_xandy": "channel_xANDy",
    "xandy": "channel_xANDy",
    "all_channels": "all_channels",
    "all": "all_channels",
}


def normalize_trigger_mode(mode: Optional[str]) -> str:
    """Validate and canonicalize ``trigger_mode``."""
    raw = "absolute_threshold" if mode is None else str(mode).strip()
    key = raw.lower()
    if key not in _MODE_LOOKUP:
        raise ValueError(
            f"Unknown trigger_mode '{mode}'. Valid options: {', '.join(VALID_TRIGGER_MODES)}."
        )
    return _MODE_LOOKUP[key]


def normalize_trigger_channel(channel: Optional[str]) -> str:
    """Validate and canonicalize ``trigger_channel``."""
    raw = "modulus" if channel is None else str(channel).strip()
    key = raw.lower()
    if key not in _CHANNEL_LOOKUP:
        raise ValueError(
            f"Unknown trigger_channel '{channel}'. Valid options: {', '.join(VALID_TRIGGER_CHANNELS)}."
        )
    return _CHANNEL_LOOKUP[key]


def butter_bandpass_filter(
    trace: np.ndarray,
    lowcut: float = 30e6,
    highcut: float = 80e6,
    fs: float = 500e6,
    order: int = 5,
) -> np.ndarray:
    """Apply a causal Butterworth bandpass filter along the last axis."""
    b, a = butter(order, [lowcut, highcut], btype="band", fs=fs)
    return lfilter(b, a, trace, axis=-1)


def _first_crossing_time(t_arr: np.ndarray, signal: np.ndarray, threshold: float) -> float:
    """Return time at first sample where ``signal > threshold``."""
    idx = int(np.argmax(signal > threshold))
    return float(t_arr[idx])


def _evaluate_flt0(
    traces: np.ndarray,
    antenna_ids: Sequence[int],
    threshold: float,
    trigger_channel: str,
    fs: float,
) -> Tuple[List[int], List[float], List[float]]:
    """Placeholder hook for the future GRAND hardware FLT0 trigger evaluator."""
    raise NotImplementedError(
        "trigger_mode='FLT0' is reserved for the GRAND hardware FLT0 trigger model "
        "and is not yet implemented. Use trigger_mode='absolute_threshold' or 'positive_threshold'."
    )


def evaluate_traces_trigger(
    traces: np.ndarray,
    antenna_ids: Sequence[int],
    threshold: float = 12.0,
    trigger_mode: str = "absolute_threshold",
    trigger_channel: str = "modulus",
    filter_traces: bool = False,
    lowcut: float = 30e6,
    highcut: float = 80e6,
    fs: float = 500e6,
) -> Tuple[List[int], List[float], List[float]]:
    """
    Evaluate per-antenna triggers on a batch of 3D traces.

    Parameters
    ----------
    traces : np.ndarray, shape (N, 4, n_samples)
        ``traces[i] = [t, Ex/Vx, Ey/Vy, Ez/Vz]`` with time in ns.
    antenna_ids : sequence of int, length N
        Antenna identifiers corresponding to axis 0 of ``traces``.
    threshold : float
        Trigger threshold in trace units (uV/m, uV, or ADC).
    trigger_mode : str
        ``"threshold"`` (default) or ``"FLT0"`` (reserved future hook).
    trigger_channel : str
        One of ``VALID_TRIGGER_CHANNELS`` (default ``"modulus"``).
    filter_traces : bool
        If True, apply a 5th-order causal Butterworth bandpass filter before triggering.
    lowcut, highcut, fs : float
        Bandpass edges and sampling rate in Hz (used when ``filter_traces=True``).

    Returns
    -------
    triggered_ids : list of int
    amplitudes : list of float
        Exact monotone trigger metric per triggered antenna.
    trigger_times : list of float
        Trigger crossing time in ns per triggered antenna.
    """
    mode = normalize_trigger_mode(trigger_mode)
    channel = normalize_trigger_channel(trigger_channel)

    traces_arr = np.asarray(traces)
    if traces_arr.size == 0 or len(traces_arr) == 0:
        return [], [], []

    if mode == "FLT0":
        return _evaluate_flt0(traces_arr, antenna_ids, threshold, channel, fs)

    t_all = traces_arr[:, 0, :]
    comps = traces_arr[:, 1:4, :]
    if filter_traces:
        comps = butter_bandpass_filter(comps, lowcut=lowcut, highcut=highcut, fs=fs)

    # Vectorized peak metric per antenna (shape: (N,))
    if channel == "modulus":
        mod = np.sqrt(comps[:, 0, :] ** 2 + comps[:, 1, :] ** 2 + comps[:, 2, :] ** 2)
        metrics = np.max(mod, axis=1)
        hit_indices = np.flatnonzero(metrics > threshold)
        triggered_ids = [int(antenna_ids[i]) for i in hit_indices]
        amplitudes = [float(metrics[i]) for i in hit_indices]
        trigger_times = [_first_crossing_time(t_all[i], mod[i], threshold) for i in hit_indices]
        return triggered_ids, amplitudes, trigger_times

    vals = np.abs(comps) if mode == "absolute_threshold" else comps  # (N, 3, n_samples)
    peaks = np.max(vals, axis=2)  # (N, 3): [px, py, pz]

    if channel == "any_channel":
        metrics = np.max(peaks, axis=1)
    elif channel == "any_two_channels":
        # 2nd largest of (px, py, pz) > threshold <==> at least 2 channels > threshold
        metrics = np.partition(peaks, 1, axis=1)[:, 1]
    elif channel == "channel_x":
        metrics = peaks[:, 0]
    elif channel == "channel_y":
        metrics = peaks[:, 1]
    elif channel == "channel_z":
        metrics = peaks[:, 2]
    elif channel == "channel_xORy":
        metrics = np.maximum(peaks[:, 0], peaks[:, 1])
    elif channel == "channel_xANDy":
        metrics = np.minimum(peaks[:, 0], peaks[:, 1])
    elif channel == "all_channels":
        metrics = np.min(peaks, axis=1)
    else:  # pragma: no cover
        raise ValueError(f"Unhandled trigger_channel: {channel}")

    hit_indices = np.flatnonzero(metrics > threshold)
    triggered_ids: List[int] = []
    amplitudes: List[float] = []
    trigger_times: List[float] = []

    for i in hit_indices:
        ti = t_all[i]
        ai = vals[i]  # (3, n_samples)
        if channel == "any_channel":
            crossed = (ai[0] > threshold) | (ai[1] > threshold) | (ai[2] > threshold)
            t_trig = float(ti[int(np.argmax(crossed))])
        elif channel == "any_two_channels":
            ch_times = [
                float(ti[int(np.argmax(ai[c] > threshold))])
                for c in range(3)
                if peaks[i, c] > threshold
            ]
            ch_times.sort()
            t_trig = ch_times[1]
        elif channel == "channel_x":
            t_trig = _first_crossing_time(ti, ai[0], threshold)
        elif channel == "channel_y":
            t_trig = _first_crossing_time(ti, ai[1], threshold)
        elif channel == "channel_z":
            t_trig = _first_crossing_time(ti, ai[2], threshold)
        elif channel == "channel_xORy":
            crossed = (ai[0] > threshold) | (ai[1] > threshold)
            t_trig = float(ti[int(np.argmax(crossed))])
        elif channel == "channel_xANDy":
            tx = _first_crossing_time(ti, ai[0], threshold)
            ty = _first_crossing_time(ti, ai[1], threshold)
            t_trig = max(tx, ty)
        elif channel == "all_channels":
            t_trig = max(
                _first_crossing_time(ti, ai[0], threshold),
                _first_crossing_time(ti, ai[1], threshold),
                _first_crossing_time(ti, ai[2], threshold),
            )
        else:  # pragma: no cover
            t_trig = float(ti[0])

        triggered_ids.append(int(antenna_ids[i]))
        amplitudes.append(float(metrics[i]))
        trigger_times.append(t_trig)

    return triggered_ids, amplitudes, trigger_times
