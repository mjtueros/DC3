# DUTriggerSim — DC3 Interface to `commissioning_efficiency`

This directory contains `FLT0Interface.py`, the DC3 Python interface to the external GRAND `commissioning_efficiency` repository (`DUTriggerSim/commissioning_efficiency/`) for evaluating the GP65/GP300 digital filter chain and offline FLT0 hardware trigger on DC3 antenna traces.

## Installation (`commissioning_efficiency` Repository)

The external `commissioning_efficiency` repository is git-ignored and must be cloned once into `DUTriggerSim/commissioning_efficiency/` from [https://github.com/icokeDuanbh/commissioning_efficiency](https://github.com/icokeDuanbh/commissioning_efficiency):

```bash
git clone https://github.com/icokeDuanbh/commissioning_efficiency.git DUTriggerSim/commissioning_efficiency
```

## Components

- **`FLT0Interface.py`**: CWD-independent wrapper around:
  - `commissioning_efficiency/filters/filters.py` (`apply_notch_filter`, `apply_fir_filter`, `fir_compiler_lp_120M.xci`)
  - `commissioning_efficiency/FLT0/offline_FLT0_trigger.py` (`trigger_FLT0`)
  - Includes a transparent fallback if `numba` is not installed in the active Python environment (while using real `numba.njit` automatically when available).

## Trace Conditioning

Saved DC3 traces (e.g., 513 samples = `1024 ns` at `500 MHz`) are conditioned automatically before filtering and FLT0 evaluation:

1. **Noiseless mode (`noise_trace=None`, default):**
   Prepends `pad_pre` zeros (clearing both the 100-sample notch startup cut and `Tprev`) and appends `pad_post` zeros (clearing the 101-sample total FIR delay = 41-sample group delay + 60-sample latency shift, plus the `Tper` T2-counting window).
2. **Noise-embedding mode (`noise_trace` provided):**
   Embeds the signal trace into a longer noise trace (e.g., a 1024-sample GP65 MD noise trace) so that the notch startup transient settles in real noise and the `Tprev` quiet window sees stationary noise rather than artificial zeros.

## Default GP65 Parameters (Dec 9, 2026 OC Configuration)

- **Filter chain (`FilterConfig`):** 1 notch filter at `39 MHz` (`r = 0.9`, `fs = 500 MHz`) + Xilinx 120 MHz FIR lowpass (`fir_compiler_lp_120M.xci`).
- **FLT0 (`FLT0Config`):** `th1 = 65 ADC`, `th2 = 49 ADC`, `t_quiet = 400 ns` (`Tprev`), `t_period = 300 ns` (`Tper`), `t_sepmax = 60 ns` (`TCmax`), `nc_min = 1`, `nc_max = 15` (exclusive bounds → valid `NC` in `2–14`), `channel = "channel_xORy"`.

## Quick Example

```python
import sys
sys.path.insert(0, "DUTriggerSim")
import FLT0Interface as flt0

# Single channel (noiseless, zero-padded automatically)
res = flt0.evaluate_flt0_channel(
    trace_x,
    flt0_config=flt0.FLT0Config(th1=65, th2=49),
    filter_config=flt0.FilterConfig(),
)

# 3-channel antenna with per-channel thresholds (GP65 X vs Y)
res_ant = flt0.evaluate_flt0_antenna(
    traces_xyz,  # shape (3, N)
    flt0_config={"x": flt0.FLT0Config(th1=63, th2=46), "y": flt0.FLT0Config(th1=72, th2=54)},
    channel="channel_xORy",
    noise_xyz=md_noise_1024_xyz,  # optional 1024-sample MD noise
)

# Full event (dict[AntennaID -> (3, N)])
res_ev = flt0.evaluate_flt0_event(antenna_traces, min_antennas=5, channel="channel_xORy")
```
