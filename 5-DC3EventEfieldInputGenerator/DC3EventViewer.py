#!/usr/bin/env python3
"""
DC3EventViewer.py
=================
Pedagogical example and interactive event viewer for Stage 5 ZHAireS SQLite
databases produced by ``CollectZHAireSResults.py`` (e.g.
``DC3.1A/DC3.1A_ZHAireS_Results.sqlite``).

Designed so that ``main()`` clearly demonstrates how to:
  1. Connect to the SQLite database and loop over completed events in ``RadioEvents``.
  2. Query ``Antennas`` joined with ``ZHAireSTraces`` and loop over each antenna's
     trace, decoding the ``TraceCodec`` (``float32 + zlib``) channels and uniform
     time axis ``t = t0 + np.arange(N) * dt``.
  3. Process the raw 2 GHz ZHAireS E-field traces through an optional RF/filter
     chain:
       - ``arsene``   : shared GP65 ArseneRF chain (``AntennaResponse.py``) -> ADC/voltage
       - ``farsim``   : FarSim 1.2 RF chain (``FarSimAntennaResponse.py``)  -> ADC/voltage
       - ``bandpass`` : 50-250 MHz 5th-order Butterworth bandpass filter on raw E-field
       - ``none``     : raw unfiltered 2 GHz ZHAireS E-field traces
  4. Apply an optional trigger:
       - ``threshold``: ``TriggerEvaluator`` (positive or absolute threshold on chosen channel)
       - ``flt0``     : ``DUTriggerSim/FLT0Interface.py`` (notch + FIR + hardware FLT0)
       - ``none``     : no trigger evaluation
  5. Display the event footprint and interactive 3-component waveforms (with a
     special marker highlighting triggered antennas).

All CLI parsing, RF/trigger plumbing, and Matplotlib UI code are kept in helper
functions below so that ``main()`` stays concise and easy to follow.

Examples
--------
  # Interactive viewer on event 0 with ArseneRF (ADC) and 30 ADC positive X-or-Y trigger:
  python3 5-DC3EventEfieldInputGenerator/DC3EventViewer.py \\
      DC3.1A/DC3.1A_ZHAireS_Results.sqlite --rf arsene --trigger threshold --threshold 30

  # Same event with FarSimRF (ADC) and hardware FLT0 trigger (sigma = 6 ADC):
  python3 5-DC3EventEfieldInputGenerator/DC3EventViewer.py \\
      DC3.1A/DC3.1A_ZHAireS_Results.sqlite --event 0 --rf farsim --trigger flt0 --flt0-sigma 6

  # 50-250 MHz bandpass-filtered E-field with 100 uV/m modulus threshold, saved to PNG:
  python3 5-DC3EventEfieldInputGenerator/DC3EventViewer.py \\
      DC3.1A/DC3.1A_ZHAireS_Results.sqlite --event 0 --rf bandpass \\
      --trigger threshold --threshold 100 --trigger-channel modulus --save event0_bp.png
"""

from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Wire DC3 helper modules (TraceCodec, AntennaResponse, FarSimAntennaResponse,
# TriggerEvaluator, and DUTriggerSim/FLT0Interface)
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "4-DC3EventGenerator"))
sys.path.insert(0, str(_REPO_ROOT / "DUTriggerSim"))

import TraceCodec as tc


# =============================================================================
# 1. COMMAND-LINE INTERFACE
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pedagogical reader & interactive event viewer for CollectZHAireSResults SQLite DBs."
    )
    parser.add_argument("db", help="Path to ZHAireS results SQLite database (from CollectZHAireSResults.py)")
    parser.add_argument("--ring", choices=["all", "inner", "outskirts"], default="all",
                        help="Filter RadioEvents by ring (default: all)")
    parser.add_argument("--event", default=None,
                        help="Select a specific event by 0-based index (e.g. '0') or EventName substring")
    parser.add_argument("--max-events", type=int, default=0,
                        help="Maximum number of events to loop over (0 = all events; default: 0)")

    # RF / Filter chain options
    parser.add_argument("--rf", choices=["arsene", "farsim", "both", "bandpass", "none"], default="arsene",
                        help="RF/filter processing: arsene, farsim, both (ArseneRF + FarSimRF + E-field), bandpass (50-250 MHz), or none (default: arsene)")
    parser.add_argument("--rf-mode", choices=["adc", "voltage"], default="adc",
                        help="Output observable for --rf arsene/farsim/both (default: adc)")
    parser.add_argument("--show-efield", action="store_true",
                        help="Overlay the raw E-field [uV/m] on a secondary y-axis alongside the RF response (enabled automatically for --rf both)")
    parser.add_argument("--bp-low-mhz", type=float, default=50.0,
                        help="Lowcut frequency [MHz] for --rf bandpass (default: 50)")
    parser.add_argument("--bp-high-mhz", type=float, default=250.0,
                        help="Highcut frequency [MHz] for --rf bandpass (default: 250)")

    # Trigger options
    parser.add_argument("--trigger", choices=["none", "threshold", "flt0"], default="threshold",
                        help="Trigger algorithm to apply to processed traces (default: threshold)")
    parser.add_argument("--threshold", type=float, default=30.0,
                        help="Trigger threshold for --trigger threshold (in active units, default: 30.0)")
    parser.add_argument("--trigger-mode", choices=["positive_threshold", "absolute_threshold"],
                        default="positive_threshold",
                        help="Threshold mode for --trigger threshold (default: positive_threshold)")
    parser.add_argument("--trigger-channel", default="channel_xORy",
                        help="Channel rule: modulus, channel_xORy, channel_x, channel_y, any_channel, etc.")
    parser.add_argument("--flt0-sigma", type=float, default=6.0,
                        help="Noise sigma [ADC] for FLT0 (T1=6*sigma, T2=4.5*sigma; default: 6.0)")
    parser.add_argument("--flt0-no-filters", action="store_true",
                        help="Disable 39 MHz notch + 120 MHz FIR pre-filtering inside FLT0")

    # Display / Export options
    parser.add_argument("--antennas-csv", default=None,
                        help="Optional array antenna positions CSV (e.g. GRAND_GP65_RTK_positions_Corrected.csv) to plot the full array for context")
    parser.add_argument("--save", default=None,
                        help="Save a static summary PNG to this path instead of opening interactive windows")
    return parser.parse_args()


def load_array_positions(csv_path: Optional[str]) -> Optional[Dict[str, Tuple[float, float]]]:
    """
    Load full-array antenna positions (ID -> (North_m, West_m)) from a DC3 CSV
    file (e.g. ``4-DC3EventGenerator/GRAND_GP65_RTK_positions_Corrected.csv``).
    """
    if not csv_path:
        return None
    if not os.path.isfile(csv_path):
        print(f"[Warning] Antenna positions file not found: {csv_path}")
        return None

    positions: Dict[str, Tuple[float, float]] = {}
    with open(csv_path, "r", newline="") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    for row in reader:
        aid = str(row.get("ID", row.get("AntennaID", ""))).strip()
        if not aid:
            continue
        try:
            north = float(row["CS_X_North_m"]) if "CS_X_North_m" in row else float(row["North_m"])
            if "CS_Y_West_m" in row:
                west = float(row["CS_Y_West_m"])
            elif "CS_Y_East_m" in row:
                west = -float(row["CS_Y_East_m"])
            else:
                west = float(row["West_m"])
            positions[aid] = (north, west)
        except (KeyError, ValueError):
            continue
    print(f"[Array] Loaded {len(positions)} array antenna positions from {csv_path}")
    return positions if positions else None


# =============================================================================
# 2. RF CHAIN & BANDPASS FILTER HELPERS
# =============================================================================
def init_rf_processor(rf_choice: str, rf_mode: str, bp_low_mhz: float, bp_high_mhz: float) -> Dict[str, Any]:
    """
    Initialize the chosen RF/filter processor(s) once before looping over events.

    Gracefully degrades if an optional RF-chain repository (``DU_response_computation``
    or ``FarSim1.2``) or its antenna response files are not installed:
      - ``both`` falls back to whichever single RF chain is available, or ``bandpass``.
      - ``arsene`` / ``farsim`` fall back to ``bandpass`` (50-250 MHz) with an informative warning.
    """
    def _fallback_bandpass(reason: str) -> Dict[str, Any]:
        print(f"[Warning] {reason}")
        print(f"[RF] Falling back to {bp_low_mhz:.0f}–{bp_high_mhz:.0f} MHz bandpass filter on raw E-field.")
        return {"kind": "bandpass", "mode": "efield", "low_hz": bp_low_mhz * 1e6, "high_hz": bp_high_mhz * 1e6}

    if rf_choice == "both":
        p_ars = None
        p_fs = None
        try:
            import AntennaResponse as ar
            print(f"[RF] Initializing ArseneRF ({rf_mode}, 2 GHz -> 500 MHz)...")
            chain = ar.init_antenna_response(
                input_sampling_freq_hz=2e9, out_sampling_freq_hz=5e8,
                duration_s=2.048e-6, altitude_m=1231.0,
            )
            p_ars = {"kind": "arsene", "mode": rf_mode, "chain": chain, "module": ar}
        except Exception as exc:
            print(f"[Warning] ArseneRF unavailable ({type(exc).__name__}: {exc}).")
        try:
            import FarSimAntennaResponse as far
            print(f"[RF] Initializing FarSimRF v1.2 ({rf_mode}, 2 GHz -> 500 MHz)...")
            chain = far.init_farsim_antenna_response(
                farsim_version="1.2", noise_galactic=False, noise_inner=False,
                input_sampling_freq_hz=2e9, out_sampling_freq_hz=5e8,
            )
            p_fs = {"kind": "farsim", "mode": rf_mode, "chain": chain, "module": far}
        except Exception as exc:
            print(f"[Warning] FarSimRF unavailable ({type(exc).__name__}: {exc}).")

        if p_ars is not None and p_fs is not None:
            return {"kind": "both", "mode": rf_mode, "arsene": p_ars, "farsim": p_fs}
        if p_ars is not None:
            print("[RF] Continuing with ArseneRF only (FarSimRF not installed).")
            return p_ars
        if p_fs is not None:
            print("[RF] Continuing with FarSimRF only (ArseneRF not installed).")
            return p_fs
        return _fallback_bandpass("Neither ArseneRF nor FarSimRF is installed.")

    if rf_choice == "arsene":
        try:
            import AntennaResponse as ar
            print(f"[RF] Initializing ArseneRF ({rf_mode}, 2 GHz -> 500 MHz)...")
            chain = ar.init_antenna_response(
                input_sampling_freq_hz=2e9,
                out_sampling_freq_hz=5e8,
                duration_s=2.048e-6,
                altitude_m=1231.0,
            )
            return {"kind": "arsene", "mode": rf_mode, "chain": chain, "module": ar}
        except Exception as exc:
            return _fallback_bandpass(
                f"ArseneRF (DU_response_computation / antenna response files) unavailable: {exc}"
            )

    if rf_choice == "farsim":
        try:
            import FarSimAntennaResponse as far
            print(f"[RF] Initializing FarSimRF v1.2 ({rf_mode}, 2 GHz -> 500 MHz)...")
            chain = far.init_farsim_antenna_response(
                farsim_version="1.2",
                noise_galactic=False,
                noise_inner=False,
                input_sampling_freq_hz=2e9,
                out_sampling_freq_hz=5e8,
            )
            return {"kind": "farsim", "mode": rf_mode, "chain": chain, "module": far}
        except Exception as exc:
            return _fallback_bandpass(
                f"FarSimRF (FarSim1.2 / response files) unavailable: {exc}"
            )

    if rf_choice == "bandpass":
        print(f"[RF] Using {bp_low_mhz:.0f}–{bp_high_mhz:.0f} MHz Butterworth bandpass filter on raw E-field.")
        return {"kind": "bandpass", "mode": "efield", "low_hz": bp_low_mhz * 1e6, "high_hz": bp_high_mhz * 1e6}

    print("[RF] No RF chain or filter applied (raw 2 GHz ZHAireS E-field).")
    return {"kind": "none", "mode": "efield"}


def _xmax_position_nwu(zen_deg: float, az_deg: float, xmax_dist_km: float, ground_alt_m: float) -> np.ndarray:
    """Compute Xmax position in core-centered (N, W, Abs_Z) meters."""
    zen_rad = np.radians(zen_deg)
    az_rad = np.radians(az_deg)
    k_vec = np.array([
        np.sin(zen_rad) * np.cos(az_rad),
        np.sin(zen_rad) * np.sin(az_rad),
        np.cos(zen_rad),
    ], dtype=float)
    return np.array([0.0, 0.0, ground_alt_m], dtype=float) + xmax_dist_km * 1000.0 * k_vec


def process_event_traces(
    event: Dict[str, Any],
    antennas: List[Dict[str, Any]],
    rf_proc: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], str, Tuple[str, str, str]]:
    """
    Apply the selected RF chain or bandpass filter to all raw E-field traces of one event.

    Returns
    -------
    processed : list of dict
        One dict per antenna with keys ``AntennaID, Rel_N, Rel_W, Abs_Z, t, c0, c1, c2, fs_hz``.
    units : str
        Physical units of the processed traces (``"ADC"``, ``"uV"``, or ``"uV/m"``).
    pol_labels : tuple of 3 str
        Axis labels for the three polarization channels.
    """
    kind = rf_proc["kind"]
    mode = rf_proc["mode"]
    if kind == "both":
        proc_ars, units, labels = process_event_traces(event, antennas, rf_proc["arsene"])
        proc_fs, _, _ = process_event_traces(event, antennas, rf_proc["farsim"])
        fs_by_id = {a["AntennaID"]: a for a in proc_fs}
        for a in proc_ars:
            b = fs_by_id[a["AntennaID"]]
            a["alt_label"] = "FarSimRF"
            a["alt_t"] = b["t"]
            a["alt_c0"], a["alt_c1"], a["alt_c2"] = b["c0"], b["c1"], b["c2"]
            a["rf_label"] = "ArseneRF"
        return proc_ars, units, labels

    n_ant = len(antennas)
    ant_pos = np.array([[a["Rel_N"], a["Rel_W"], a["Abs_Z"]] for a in antennas], dtype=float)
    xmax_pos = _xmax_position_nwu(
        event["Zenith_Deg"], event["Azimuth_Deg"], event["XmaxDistance_km"], event["GroundAlt_m"]
    )

    if kind == "arsene":
        chain = rf_proc["chain"]
        n_in = chain["n_in"]
        ef_batch = np.zeros((n_ant, 3, n_in), dtype=float)
        for i, a in enumerate(antennas):
            n_copy = min(len(a["Ex"]), n_in)
            ef_batch[i, 0, :n_copy] = a["Ex"][:n_copy]
            ef_batch[i, 1, :n_copy] = a["Ey"][:n_copy]
            ef_batch[i, 2, :n_copy] = a["Ez"][:n_copy]
        out_batch = rf_proc["module"].apply_antenna_response(chain, ef_batch, ant_pos, xmax_pos, mode=mode)
        dt_out_ns = 1e9 / chain["out_sampling_freq"]
        fs_out = chain["out_sampling_freq"]
        processed = []
        for i, a in enumerate(antennas):
            t_out = a["t"][0] + np.arange(out_batch.shape[-1], dtype=float) * dt_out_ns
            processed.append({
                "AntennaID": a["AntennaID"], "Rel_N": a["Rel_N"], "Rel_W": a["Rel_W"], "Abs_Z": a["Abs_Z"],
                "t": t_out, "c0": out_batch[i, 0], "c1": out_batch[i, 1], "c2": out_batch[i, 2], "fs_hz": fs_out,
            })
        units = "ADC" if mode == "adc" else "uV"
        labels = ("ADC_X (SN)", "ADC_Y (EW)", "ADC_Z") if mode == "adc" else ("V_X (SN)", "V_Y (EW)", "V_Z")
        return processed, units, labels

    if kind == "farsim":
        n_in = max(len(a["Ex"]) for a in antennas)
        ef_batch = np.zeros((n_ant, 3, n_in), dtype=float)
        t_in = np.zeros((n_ant, n_in), dtype=float)
        for i, a in enumerate(antennas):
            n_copy = len(a["Ex"])
            ef_batch[i, 0, :n_copy] = a["Ex"]
            ef_batch[i, 1, :n_copy] = a["Ey"]
            ef_batch[i, 2, :n_copy] = a["Ez"]
            dt_i = a["t"][1] - a["t"][0] if len(a["t"]) > 1 else 0.5
            t_in[i] = a["t"][0] + np.arange(n_in, dtype=float) * dt_i
        t_out_2d, out_batch = rf_proc["module"].apply_farsim_antenna_response(
            rf_proc["chain"], ef_batch, ant_pos, xmax_pos, mode=mode, t_ns=t_in
        )
        fs_out = rf_proc["chain"]["out_sampling_freq"]
        processed = []
        for i, a in enumerate(antennas):
            t_out = t_out_2d[i] if t_out_2d.ndim == 2 else t_out_2d
            processed.append({
                "AntennaID": a["AntennaID"], "Rel_N": a["Rel_N"], "Rel_W": a["Rel_W"], "Abs_Z": a["Abs_Z"],
                "t": t_out, "c0": out_batch[i, 0], "c1": out_batch[i, 1], "c2": out_batch[i, 2], "fs_hz": fs_out,
            })
        units = "ADC" if mode == "adc" else "uV"
        labels = ("ADC_X (SN)", "ADC_Y (EW)", "ADC_Z") if mode == "adc" else ("V_X (SN)", "V_Y (EW)", "V_Z")
        return processed, units, labels

    # Raw E-field or 50-250 MHz Butterworth bandpass filter
    use_bp = kind == "bandpass"
    if use_bp:
        try:
            from scipy.signal import butter, filtfilt
        except ImportError:
            print("[Warning] scipy is not installed; skipping bandpass filter and showing raw E-field.")
            use_bp = False

    processed = []
    for a in antennas:
        dt_ns = float(a["t"][1] - a["t"][0]) if len(a["t"]) > 1 else 0.5
        fs_hz = 1e9 / dt_ns
        c0, c1, c2 = a["Ex"].copy(), a["Ey"].copy(), a["Ez"].copy()
        if use_bp:
            b, a_coef = butter(5, [rf_proc["low_hz"], rf_proc["high_hz"]], btype="band", fs=fs_hz)
            c0 = filtfilt(b, a_coef, c0)
            c1 = filtfilt(b, a_coef, c1)
            c2 = filtfilt(b, a_coef, c2)
        processed.append({
            "AntennaID": a["AntennaID"], "Rel_N": a["Rel_N"], "Rel_W": a["Rel_W"], "Abs_Z": a["Abs_Z"],
            "t": a["t"], "c0": c0, "c1": c1, "c2": c2, "fs_hz": fs_hz,
        })
    return processed, "uV/m", ("Ex (SN)", "Ey (EW)", "Ez (Up)")


# =============================================================================
# 3. TRIGGER EVALUATION HELPERS
# =============================================================================
def evaluate_event_trigger(
    processed: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Evaluate the requested trigger (none, threshold, or FLT0) on all antennas of one event.

    Returns
    -------
    trig_map : dict[AntennaID -> dict]
        Keys: ``triggered`` (bool), ``amplitude`` (float), ``trigger_time`` (float|None),
        ``info`` (str).
    trig_meta : dict
        Summary metadata for plotting threshold lines and titles.
    """
    trig_map: Dict[str, Dict[str, Any]] = {}

    if args.trigger == "none":
        for a in processed:
            pk = float(np.max(np.sqrt(a["c0"] ** 2 + a["c1"] ** 2 + a["c2"] ** 2)))
            trig_map[a["AntennaID"]] = {"triggered": False, "amplitude": pk, "trigger_time": None, "info": "no trigger"}
        return trig_map, {"label": "No trigger", "hlines": []}

    if args.trigger == "threshold":
        import TriggerEvaluator as te

        # Stack into (N, 4, L) expected by TriggerEvaluator
        n_ant = len(processed)
        min_len = min(len(a["t"]) for a in processed)
        traces_arr = np.empty((n_ant, 4, min_len), dtype=float)
        ant_ids = [a["AntennaID"] for a in processed]
        for i, a in enumerate(processed):
            traces_arr[i, 0] = a["t"][:min_len]
            traces_arr[i, 1] = a["c0"][:min_len]
            traces_arr[i, 2] = a["c1"][:min_len]
            traces_arr[i, 3] = a["c2"][:min_len]

        # First evaluate with threshold=-1e30 to get the exact channel metric for ALL antennas
        all_ids, all_amps, _ = te.evaluate_traces_trigger(
            traces_arr,
            ant_ids,
            threshold=-1e30,
            trigger_mode=args.trigger_mode,
            trigger_channel=args.trigger_channel,
            filter_traces=False,
        )
        # Then evaluate at the requested threshold to get exact crossing times for passing antennas
        trig_ids, _, trig_times = te.evaluate_traces_trigger(
            traces_arr,
            ant_ids,
            threshold=args.threshold,
            trigger_mode=args.trigger_mode,
            trigger_channel=args.trigger_channel,
            filter_traces=False,
        )
        t_by_id = {str(aid): tt for aid, tt in zip(trig_ids, trig_times)}
        amp_by_id = {str(aid): float(amp) for aid, amp in zip(all_ids, all_amps)}
        for aid in ant_ids:
            passed = aid in t_by_id
            tt = t_by_id.get(aid)
            trig_map[aid] = {
                "triggered": passed,
                "amplitude": amp_by_id.get(aid, 0.0),
                "trigger_time": float(tt) if (passed and tt is not None) else None,
                "info": f"{args.trigger_mode} ({args.trigger_channel})",
            }
        hlines = [(args.threshold, f"Threshold = {args.threshold:g}", "#d62728", "--")]
        if args.trigger_mode == "absolute_threshold":
            hlines.append((-args.threshold, None, "#d62728", "--"))
        return trig_map, {
            "label": f"Threshold > {args.threshold:g} ({args.trigger_mode}, {args.trigger_channel})",
            "hlines": hlines,
        }

    # Hardware FLT0 trigger (DUTriggerSim/FLT0Interface.py, Dec 2026 OC defaults)
    try:
        import FLT0Interface as flt0
        flt0._ensure_imports()
    except Exception as exc:
        print(f"[Warning] FLT0 trigger unavailable ({exc}).")
        print("  Clone commissioning_efficiency into DUTriggerSim/commissioning_efficiency:")
        print("  git clone https://github.com/icokeDuanbh/commissioning_efficiency.git DUTriggerSim/commissioning_efficiency")
        for a in processed:
            pk = float(np.max(np.sqrt(a["c0"] ** 2 + a["c1"] ** 2 + a["c2"] ** 2)))
            trig_map[a["AntennaID"]] = {"triggered": False, "amplitude": pk, "trigger_time": None, "info": "FLT0 unavailable"}
        return trig_map, {"label": "FLT0 unavailable (no trigger)", "hlines": []}

    if args.rf not in ("arsene", "farsim", "both") or args.rf_mode != "adc":
        print("[Warning] FLT0 expects 500 MHz ADC traces; results on non-ADC traces are only illustrative.")

    sigma = float(args.flt0_sigma)
    tcfg = flt0.FLT0Config(
        th1=6.0 * sigma, th2=4.5 * sigma,
        t_quiet=400, t_period=300, t_sepmax=60,
        nc_min=1, nc_max=15,
    )
    fcfg = flt0.FilterConfig(
        apply_notch=not args.flt0_no_filters,
        notch_freqs_hz=(39e6,),
        notch_r=0.9,
        apply_fir=not args.flt0_no_filters,
        fs_hz=500e6,
    )
    for a in processed:
        res = flt0.evaluate_flt0_antenna(
            (a["c0"], a["c1"], a["c2"]),
            flt0_config=tcfg,
            filter_config=fcfg,
            channel=args.trigger_channel,
            apply_filters=not args.flt0_no_filters,
        )
        t_trig = None
        if res["triggered"]:
            for ch_name in ("x", "y", "z"):
                ch_res = res["channels"].get(ch_name)
                if ch_res and ch_res["triggered"] and ch_res["t1_input_indices"]:
                    idx0 = ch_res["t1_input_indices"][0]
                    if 0 <= idx0 < len(a["t"]):
                        t_trig = float(a["t"][idx0])
                        break
        pk = max(float(np.max(a["c0"])), float(np.max(a["c1"])))
        trig_map[a["AntennaID"]] = {
            "triggered": bool(res["triggered"]),
            "amplitude": pk,
            "trigger_time": t_trig,
            "info": f"FLT0 (T1={tcfg.th1:.1f}, T2={tcfg.th2:.1f})",
        }
    hlines = [
        (tcfg.th1, f"FLT0 T1 = {tcfg.th1:.1f} ADC", "#d62728", "--"),
        (tcfg.th2, f"FLT0 T2 = {tcfg.th2:.1f} ADC", "#ff7f0e", ":"),
    ]
    filt_tag = "notch39+FIR120" if not args.flt0_no_filters else "unfiltered"
    return trig_map, {
        "label": f"FLT0 ({filt_tag}, T1={tcfg.th1:.1f}, T2={tcfg.th2:.1f}, {args.trigger_channel})",
        "hlines": hlines,
    }


# =============================================================================
# 4. INTERACTIVE EVENT DISPLAY & STATIC EXPORT
# =============================================================================
def _ensure_matplotlib_backend(save_path: Optional[str]) -> Optional[str]:
    """
    Lock in and record the Matplotlib backend BEFORE importing optional RF chains.
    (FarSim's internal ``farsim_py.physics`` calls ``matplotlib.use('Agg')`` on
    import, which would otherwise force-switch away from the user's GUI backend
    and make ``plt.show()`` non-blocking.)
    """
    import matplotlib
    if save_path:
        matplotlib.use("Agg")
        return "Agg"
    import matplotlib.pyplot  # noqa: F401
    return matplotlib.get_backend()


def _restore_matplotlib_backend(orig_backend: Optional[str], save_path: Optional[str]) -> None:
    """Restore the user's interactive GUI backend if an imported module forced 'Agg'."""
    if save_path or not orig_backend:
        return
    import matplotlib
    import matplotlib.pyplot as plt
    if matplotlib.get_backend().lower() != orig_backend.lower():
        try:
            plt.switch_backend(orig_backend)
        except Exception:
            pass


def _draw_footprint(ax, event, processed, trig_map, units, trig_meta, selected_ids, array_positions=None):
    ax.clear()
    rel_n = np.array([a["Rel_N"] for a in processed], dtype=float)
    rel_w = np.array([a["Rel_W"] for a in processed], dtype=float)
    amps = np.array([trig_map[a["AntennaID"]]["amplitude"] for a in processed], dtype=float)
    is_trig = np.array([trig_map[a["AntennaID"]]["triggered"] for a in processed], dtype=bool)
    aids = [a["AntennaID"] for a in processed]

    # Optional full-array context (aligned automatically to core-relative coordinates via matched AntennaIDs)
    if array_positions:
        dn_list, dw_list = [], []
        for a in processed:
            pos = array_positions.get(a["AntennaID"])
            if pos is not None:
                dn_list.append(pos[0] - a["Rel_N"])
                dw_list.append(pos[1] - a["Rel_W"])
        if dn_list:
            core_n = float(np.median(dn_list))
            core_w = float(np.median(dw_list))
            arr_n = np.array([p[0] - core_n for p in array_positions.values()], dtype=float)
            arr_w = np.array([p[1] - core_w for p in array_positions.values()], dtype=float)
            ax.scatter(
                arr_w, arr_n, marker="^", s=34, c="0.80", edgecolors="0.55",
                linewidths=0.6, zorder=2, label=f"Full array ({len(array_positions)} DUs)",
            )

    # Non-triggered antennas (circles colored by amplitude)
    sc = ax.scatter(
        rel_w, rel_n, c=amps, cmap="viridis", s=55,
        edgecolors="0.35", linewidths=0.7, zorder=3, label="Simulated antennas",
    )

    # Special marker for antennas passing the trigger (prominent red-ringed diamond/star halo)
    if np.any(is_trig):
        ax.scatter(
            rel_w[is_trig], rel_n[is_trig],
            s=175, facecolors="none", edgecolors="#d62728", linewidths=2.0,
            marker="o", zorder=4, label=f"Triggered ({int(np.sum(is_trig))}/{len(processed)})",
        )

    # Highlight currently selected antennas for trace inspection
    sel_mask = np.array([aid in selected_ids for aid in aids], dtype=bool)
    if np.any(sel_mask):
        ax.scatter(
            rel_w[sel_mask], rel_n[sel_mask],
            s=260, facecolors="none", edgecolors="#00b4d8", linewidths=2.2,
            marker="s", zorder=5, label="Selected for traces",
        )

    # Shower core at (0, 0) and incoming direction arrow
    ax.scatter([0.0], [0.0], marker="*", s=220, c="#e63946", edgecolors="black", linewidths=0.8, zorder=6, label="Core (0, 0)")
    az_rad = np.radians(event["Azimuth_Deg"])
    span = max(float(np.ptp(rel_w)), float(np.ptp(rel_n)), 1000.0)
    arrow_len = 0.22 * span
    ax.annotate(
        "", xy=(0.0, 0.0),
        xytext=(arrow_len * np.sin(az_rad), arrow_len * np.cos(az_rad)),
        arrowprops=dict(arrowstyle="->", color="#e63946", lw=2.0), zorder=5,
    )

    for i, aid in enumerate(aids):
        if is_trig[i] or sel_mask[i]:
            ax.annotate(aid, (rel_w[i], rel_n[i]), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color="black")

    ax.set_xlabel("Core-relative West [m]")
    ax.set_ylabel("Core-relative North [m]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    ax.set_title(
        f"{event['EventName']} ({event['Ring']})\n"
        f"{event['PrimaryType']} | E={event['Energy_GeV']*1e-9:.3f} EeV | "
        f"θ={event['Zenith_Deg']:.1f}°, φ={event['Azimuth_Deg']:.1f}° | {trig_meta['label']}",
        fontsize=9.5,
    )
    return sc


def _draw_traces(
    axes,
    twin_axes,
    processed_by_id,
    raw_by_id,
    trig_map,
    units,
    pol_labels,
    trig_meta,
    selected_ids,
    show_efield: bool = False,
):
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    ef_labels = ("Ex [uV/m]", "Ey [uV/m]", "Ez [uV/m]")

    for ch_idx, ax in enumerate(axes):
        ax.clear()
        ax2 = twin_axes[ch_idx] if twin_axes is not None else None
        if ax2 is not None:
            ax2.clear()
            ax2.set_visible(show_efield)

        for k, aid in enumerate(selected_ids):
            a = processed_by_id[aid]
            col = colors[k % len(colors)]
            y = (a["c0"], a["c1"], a["c2"])[ch_idx]
            rf_name = a.get("rf_label", "")
            prefix = f"{rf_name} " if rf_name else ""
            tag = f"{prefix}DU {aid} ({'TRIG' if trig_map[aid]['triggered'] else 'sub'}, pk={trig_map[aid]['amplitude']:.1f})"
            ax.plot(a["t"], y, color=col, lw=1.3, label=tag if ch_idx == 0 else None)

            # Optional second RF chain (when --rf both is selected)
            if "alt_c0" in a:
                y_alt = (a["alt_c0"], a["alt_c1"], a["alt_c2"])[ch_idx]
                alt_col = colors[(k + 1) % len(colors)]
                alt_tag = f"{a['alt_label']} DU {aid}" if ch_idx == 0 else None
                ax.plot(a["alt_t"], y_alt, color=alt_col, lw=1.2, ls="--", alpha=0.9, label=alt_tag)

            # Optional raw E-field overlay on secondary y-axis
            if show_efield and ax2 is not None and raw_by_id is not None and aid in raw_by_id:
                r = raw_by_id[aid]
                y_ef = (r["Ex"], r["Ey"], r["Ez"])[ch_idx]
                ef_tag = f"E-field DU {aid} [uV/m]" if ch_idx == 0 else None
                ax2.plot(r["t"], y_ef, color="0.35", lw=0.9, ls=":", alpha=0.8, label=ef_tag)

            tt = trig_map[aid]["trigger_time"]
            if tt is not None:
                ax.axvline(tt, color=col, ls=":", lw=1.1, alpha=0.8)

        for val, lbl, col, ls in trig_meta["hlines"]:
            ax.axhline(val, color=col, ls=ls, lw=1.0, alpha=0.85, label=lbl if ch_idx == 0 else None)
        ax.set_ylabel(f"{pol_labels[ch_idx]} [{units}]", fontsize=9)
        ax.grid(True, alpha=0.3)

        if show_efield and ax2 is not None:
            ax2.set_ylabel(ef_labels[ch_idx], fontsize=8.5, color="0.35")
            ax2.tick_params(axis="y", labelcolor="0.35", labelsize=8)
            ef_lim = max(abs(ax2.get_ylim()[0]), abs(ax2.get_ylim()[1]), 1.0)
            ax2.set_ylim(-ef_lim, ef_lim)

    if show_efield and twin_axes is not None:
        h1, l1 = axes[0].get_legend_handles_labels()
        h2, l2 = twin_axes[0].get_legend_handles_labels()
        axes[0].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5)
    else:
        axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time [ns]")


def launch_event_display(
    event: Dict[str, Any],
    processed: List[Dict[str, Any]],
    trig_map: Dict[str, Dict[str, Any]],
    units: str,
    pol_labels: Tuple[str, str, str],
    trig_meta: Dict[str, Any],
    raw_antennas: Optional[List[Dict[str, Any]]] = None,
    show_efield: bool = False,
    array_positions: Optional[Dict[str, Tuple[float, float]]] = None,
    save_path: Optional[str] = None,
) -> str:
    """
    Open an interactive footprint + waveform viewer (or save a static PNG if --save is set).

    Returns ``"next"``, ``"prev"``, or ``"quit"`` to control event cycling in ``main()``.
    """
    import matplotlib
    if save_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    processed_by_id = {a["AntennaID"]: a for a in processed}
    raw_by_id = {a["AntennaID"]: a for a in raw_antennas} if raw_antennas is not None else None
    # Default selection: highest-amplitude antenna
    top_ant = max(processed, key=lambda a: trig_map[a["AntennaID"]]["amplitude"])
    selected_ids: List[str] = [top_ant["AntennaID"]]

    if save_path:
        fig = plt.figure(figsize=(16.0, 6.8))
        gs = fig.add_gridspec(3, 2, width_ratios=[1.12, 1.28], wspace=0.30, hspace=0.18)
        ax_map = fig.add_subplot(gs[:, 0])
        ax_tr = [fig.add_subplot(gs[i, 1]) for i in range(3)]
        for i in range(2):
            ax_tr[i].sharex(ax_tr[2])
        twin_tr = [ax.twinx() for ax in ax_tr]
        sc = _draw_footprint(ax_map, event, processed, trig_map, units, trig_meta, selected_ids, array_positions=array_positions)
        fig.colorbar(sc, ax=ax_map, label=f"Peak amplitude [{units}]", fraction=0.046, pad=0.04)
        _draw_traces(ax_tr, twin_tr, processed_by_id, raw_by_id, trig_map, units, pol_labels, trig_meta, selected_ids, show_efield=show_efield)
        ax_tr[0].set_title(f"Processed Traces ({units})" + (" + E-field [uV/m]" if show_efield else "") + " — Top Antenna Selected", fontsize=10)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Display] Saved event display PNG -> {save_path}")
        return "quit"

    # Guard against non-interactive backends (e.g. headless SSH or hijacked Agg)
    backend_l = matplotlib.get_backend().lower()
    if "agg" in backend_l and not any(gui in backend_l for gui in ("tk", "qt", "gtk", "wx", "macosx", "web")):
        print(f"[Warning] Non-interactive Matplotlib backend '{matplotlib.get_backend()}' detected; cannot open GUI windows.")
        print("  Use --save <out.png> for headless export, or set MPLBACKEND=TkAgg / Qt5Agg.")
        return "quit"

    # Interactive mode: create Trace window FIRST and Map window SECOND so the
    # antenna footprint map starts on top (not hidden behind the trace window).
    fig_tr, ax_tr = plt.subplots(3, 1, figsize=(9.6, 7.0), sharex=True)
    twin_tr = [ax.twinx() for ax in ax_tr]
    fig_tr.suptitle("Selected Antenna Traces (click map to toggle | 'n'/Right: next | 'p'/Left: prev | 'q': quit)", fontsize=9.5)

    fig_map, ax_map = plt.subplots(figsize=(8.0, 7.2))

    rel_w = np.array([a["Rel_W"] for a in processed], dtype=float)
    rel_n = np.array([a["Rel_N"] for a in processed], dtype=float)
    aids = [a["AntennaID"] for a in processed]

    sc = _draw_footprint(ax_map, event, processed, trig_map, units, trig_meta, selected_ids, array_positions=array_positions)
    fig_map.colorbar(sc, ax=ax_map, label=f"Peak amplitude [{units}]", fraction=0.046, pad=0.04)
    _draw_traces(ax_tr, twin_tr, processed_by_id, raw_by_id, trig_map, units, pol_labels, trig_meta, selected_ids, show_efield=show_efield)
    fig_tr.tight_layout()

    state = {"action": "next"}

    def on_click(ev_click):
        if ev_click.inaxes != ax_map or ev_click.button != 1:
            return
        dists = np.hypot(rel_w - ev_click.xdata, rel_n - ev_click.ydata)
        nearest = int(np.argmin(dists))
        tol = 0.05 * max(ax_map.get_xlim()[1] - ax_map.get_xlim()[0], 100.0)
        if dists[nearest] > tol:
            return
        aid = aids[nearest]
        if aid in selected_ids:
            if len(selected_ids) > 1:
                selected_ids.remove(aid)
        else:
            selected_ids.append(aid)
        _draw_footprint(ax_map, event, processed, trig_map, units, trig_meta, selected_ids, array_positions=array_positions)
        _draw_traces(ax_tr, twin_tr, processed_by_id, raw_by_id, trig_map, units, pol_labels, trig_meta, selected_ids, show_efield=show_efield)
        fig_map.canvas.draw_idle()
        fig_tr.canvas.draw_idle()

    def on_key(ev_key):
        if ev_key.key in ("n", "right", "enter", " "):
            state["action"] = "next"
            plt.close(fig_map)
            plt.close(fig_tr)
        elif ev_key.key in ("p", "left", "backspace"):
            state["action"] = "prev"
            plt.close(fig_map)
            plt.close(fig_tr)
        elif ev_key.key in ("q", "escape"):
            state["action"] = "quit"
            plt.close(fig_map)
            plt.close(fig_tr)

    fig_map.canvas.mpl_connect("button_press_event", on_click)
    fig_map.canvas.mpl_connect("key_press_event", on_key)
    fig_tr.canvas.mpl_connect("key_press_event", on_key)
    print("  [Controls] Click antennas to toggle traces | 'n'/Right/Enter: next | 'p'/Left/Backspace: prev | 'q'/Esc: quit")
    plt.show()
    return state["action"]


# =============================================================================
# 5. MAIN — PEDAGOGICAL DATABASE ACCESS & PROCESSING LOOP
# =============================================================================
def main():
    args = parse_args()

    # Step 1: Record Matplotlib backend before optional RF imports (FarSim forces 'Agg' on import)
    orig_backend = _ensure_matplotlib_backend(args.save)
    rf_proc = init_rf_processor(args.rf, args.rf_mode, args.bp_low_mhz, args.bp_high_mhz)
    _restore_matplotlib_backend(orig_backend, args.save)
    array_positions = load_array_positions(args.antennas_csv)

    # Step 2: Connect to the SQLite database created by CollectZHAireSResults.py
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row  # Allows accessing columns by name: row["Energy_GeV"]
    cur = conn.cursor()

    # Query completed radio events from the RadioEvents table
    sql = """
        SELECT EventName, Ring, PrimaryType, Energy_GeV, Zenith_Deg, Azimuth_Deg,
               Xmax_g_cm2, XmaxDistance_km, GroundAlt_m, NAntennas_Traces
        FROM RadioEvents
        WHERE CompletedShowers >= 1 AND HasAllTraces = 1
    """
    params: List[Any] = []
    if args.ring != "all":
        sql += " AND Ring = ?"
        params.append(args.ring)
    sql += " ORDER BY Ring, EventName"
    all_events = cur.execute(sql, params).fetchall()

    # Select either the requested event or the first --max-events events (0 = all)
    if not all_events:
        print(f"[Error] No completed events with traces found in {args.db} (ring={args.ring}).")
        conn.close()
        return

    if args.event is not None:
        if args.event.isdigit():
            start_i = int(args.event)
            if start_i < 0 or start_i >= len(all_events):
                print(f"[Error] --event index {start_i} out of range (0..{len(all_events) - 1}).")
                conn.close()
                return
            events_to_visit = all_events[start_i:]
            if args.max_events > 0:
                events_to_visit = events_to_visit[: args.max_events]
        else:
            events_to_visit = [e for e in all_events if args.event in e["EventName"]]
            if args.max_events > 0:
                events_to_visit = events_to_visit[: args.max_events]
            if not events_to_visit:
                print(f"[Error] No event matching '{args.event}' found in {args.db}.")
                conn.close()
                return
    else:
        events_to_visit = all_events[: args.max_events] if args.max_events > 0 else all_events

    # Step 3: Loop over events in the database (supporting forward & backward navigation)
    eff_rf = rf_proc["kind"]
    show_efield = bool(args.show_efield or eff_rf == "both") and (eff_rf != "none")
    ev_idx = 0
    while 0 <= ev_idx < len(events_to_visit):
        event = dict(events_to_visit[ev_idx])
        event["GroundAlt_m"] = float(event["GroundAlt_m"] or 1231.0)
        print(
            f"\n[{ev_idx + 1}/{len(events_to_visit)}] Event: {event['EventName']} ({event['Ring']}) | "
            f"{event['PrimaryType']} | E={event['Energy_GeV']*1e-9:.3f} EeV | "
            f"θ={event['Zenith_Deg']:.1f}° | Antennas={event['NAntennas_Traces']}"
        )

        # Step 4: Query and loop over all antennas & raw E-field traces in this event
        trace_rows = cur.execute(
            """
            SELECT a.AntennaID, a.Rel_N, a.Rel_W, a.Abs_Z,
                   t.t0, t.dt, t.Ex, t.Ey, t.Ez
            FROM Antennas a
            JOIN ZHAireSTraces t
              ON a.EventName = t.EventName
             AND a.Ring      = t.Ring
             AND a.AntennaIdx = t.AntennaIdx
            WHERE a.EventName = ? AND a.Ring = ?
            ORDER BY a.AntennaIdx
            """,
            (event["EventName"], event["Ring"]),
        ).fetchall()

        antennas = []
        for row in trace_rows:
            # Decode each zlib-compressed float32 E-field channel with TraceCodec
            ex = tc.decode_trace_channel(row["Ex"])
            ey = tc.decode_trace_channel(row["Ey"])
            ez = tc.decode_trace_channel(row["Ez"])
            # Reconstruct the uniform time axis [ns] from scalar (t0, dt)
            t_ns = float(row["t0"]) + np.arange(len(ex), dtype=float) * float(row["dt"])
            antennas.append({
                "AntennaID": str(row["AntennaID"]),
                "Rel_N": float(row["Rel_N"]),
                "Rel_W": float(row["Rel_W"]),
                "Abs_Z": float(row["Abs_Z"]),
                "t": t_ns, "Ex": ex, "Ey": ey, "Ez": ez,
            })

        # Step 5: Apply the chosen RF chain (ArseneRF / FarSimRF) or 50-250 MHz bandpass filter
        processed, units, pol_labels = process_event_traces(event, antennas, rf_proc)

        # Step 6: Evaluate the optional trigger (threshold / FLT0 / none)
        trig_map, trig_meta = evaluate_event_trigger(processed, args)
        n_trig = sum(1 for v in trig_map.values() if v["triggered"])
        print(f"  -> RF={args.rf} ({units}) | {trig_meta['label']} | Triggered antennas: {n_trig}/{len(processed)}")

        # Step 7: Show the interactive event display ('next', 'prev', or 'quit')
        action = launch_event_display(
            event, processed, trig_map, units, pol_labels, trig_meta,
            raw_antennas=antennas, show_efield=show_efield,
            array_positions=array_positions, save_path=args.save,
        )
        if action == "quit":
            break
        elif action == "prev":
            ev_idx = max(0, ev_idx - 1)
        else:
            ev_idx += 1

    conn.close()


if __name__ == "__main__":
    main()
