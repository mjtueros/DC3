# FarSim Interpolator & RF Chain for DC3 Event Generator

This module integrates **FARSim** (`FARSim-array-assessment` v1.0.1) into the DC3 Event Generator as both an electric-field waveform estimator (`FarSimInterpolator/AntennaInterpolator2.py`) and a standalone antenna/RF-chain wrapper (`../FarSimAntennaResponse.py`).

## Overview

- **`FarSim/FARSim-array-assessment/`** (External repository [`JuliusErv1ng/FARSim-array-assessment`](https://github.com/JuliusErv1ng/FARSim-array-assessment), gitignored by DC3): Core `farsim_py` lateral peak-field library, `farsim_waveform_py` (`FARSimWaveformPredictor`), and `native_rfchain` (`batch_forward_rfchain_save_mat.py`).
- **`FarSim/release/02_阵列特性评估/FARSim/`** (gitignored by DC3): Release bundle providing the `.mat` peak-field caches, `.npz` kernel waveform models, and `responses/default/` (`EFL_data.mat`, `.s2p`, `Z_ant_3.2m.csv`), symlinked into `FarSim/FARSim-array-assessment/FARSim/`.
- **`AntennaInterpolator2.py`** (DC3): In-memory wrapper (`InitInterpolator`, `AntennaInterpolator`, `TriggeredAntennas`) matching `RadioMorphing2` and `ArseneEmulator`.
- **`../FarSimAntennaResponse.py`** (DC3): Standalone wrapper around `RFChainLengthNAdapter` (`native` backend) that converts `(N, 3, n_samples)` E-fields (from FarSim, RM1, RM2, Arsene, or ZHAireS `a*.trace`) into `voltage` (µV) or `adc` counts.

## Installing FarSim (External to DC3)

`FarSim/` is ignored by DC3's `.gitignore` so the upstream repository and large data/model files remain outside DC3 version control.

1. **Create `FarSim/` and clone the upstream repository**:
   ```bash
   mkdir -p 4-DC3EventGenerator/FarSimInterpolator/FarSim
   cd 4-DC3EventGenerator/FarSimInterpolator/FarSim
   git clone https://github.com/JuliusErv1ng/FARSim-array-assessment.git
   ```

2. **Download and unpack the release bundle** from [FARSim Releases](https://github.com/JuliusErv1ng/FARSim-array-assessment/releases) into `4-DC3EventGenerator/FarSimInterpolator/FarSim/release/` (so `release/02_阵列特性评估/FARSim/` exists).

3. **Symlink the data, models, and RF-chain responses** into `FARSim-array-assessment/FARSim/` (so upstream FarSim code stays unmodified):
   ```bash
   cd 4-DC3EventGenerator/FarSimInterpolator/FarSim/FARSim-array-assessment/FARSim
   ln -sfn ../../../release/02_阵列特性评估/FARSim/data/farsim_equal_prior_four_arm_50_200MHz.mat data/farsim_equal_prior_four_arm_50_200MHz.mat
   ln -sfn ../../../release/02_阵列特性评估/FARSim/data/Flux.xlsx data/Flux.xlsx
   ln -sfn ../../../release/02_阵列特性评估/FARSim/data/position\&efield_raw_unfiltered.mat data/position\&efield_raw_unfiltered.mat
   ln -sfn ../../../release/02_阵列特性评估/FARSim/data/pulse_width_metrics_raw.csv data/pulse_width_metrics_raw.csv
   ln -sfn ../../../release/02_阵列特性评估/FARSim/data/xmax2energy.mat data/xmax2energy.mat
   mkdir -p farsim_waveform_py/models
   ln -sfn ../../../../release/02_阵列特性评估/FARSim/farsim_waveform_py/models/kernel_trace_template_model_raw_full2500_1999x05ns.npz farsim_waveform_py/models/kernel_trace_template_model_raw_1999x05ns.npz
   ln -sfn ../../../../release/02_阵列特性评估/FARSim/farsim_waveform_py/models/kernel_trace_template_model_ring_focused_full2500_1999x05ns.npz farsim_waveform_py/models/kernel_trace_template_model_ring_focused_1999x05ns.npz
   ln -sfn ../../release/02_阵列特性评估/FARSim/responses responses
   ```

   *(Note: `AntennaInterpolator2.py` and `FarSimAntennaResponse.py` provide lightweight stubs for `numba` and `joblib` if absent, so FarSim runs directly in DC3's system Python 3 alongside `numpy`, `scipy`, `pandas`, `h5py`, and `openpyxl`.)*

## Native Trace Windows & Sampling Rates

- **E-field (`FarSim`)**: The underlying `.npz` kernel template spans `1999` samples (`[-249.5, +749.5] ns`, `dt = 0.50 ns` / `2000 MHz`). The DC3 wrapper evaluates `FARSimWaveformPredictor` on a `4096`-sample (`2.048 µs`) `2 GHz` window (`t_pre = 250.0 ns`, `t_post = 1797.5 ns`) so that DC3's `AntennaResponse.py` (`2 GHz -> 500 MHz`, `2.048 µs`) maps 1:1 to `1024` output samples.
- **Voltage / ADC with DC3 RF Chain (`AntennaResponse.py`)**: `1024` samples at `500 MHz` (`dt = 2.00 ns`), `t_pre ≈ 306 ns`, `t_post ≈ 1740 ns`.
- **Voltage / ADC with FarSim RF Chain (`FarSimAntennaResponse.py`)**:
  - `native_rfchain` applies a frequency-domain bandpass taper (`one_sided_band_taper`), decimates `2 GHz` inputs by an integer factor of `3` to **`666.7 MHz`** (`dt = 1.50 ns`, `1365` samples for `4096`-sample FarSim E-fields, or `666`–`667` samples for `1999`-sample ZHAireS/RM E-fields), multiplies by `EFL_data.mat` + S-parameters at the native FFT bins, and transforms back via `irfft`.
  - For `500 MHz` inputs (e.g. `ArseneEmulator`), no decimation is needed (`fs_ds = 500.0 MHz`, `dt = 2.00 ns`, `1024` samples).
  - By default (`swap_xy=True`), `FarSimAntennaResponse.py` swaps FarSim's `(X, Y, Z)` port order to `(SN, EW, Z)` to match DC3/ZHAireS conventions.
  - Use `t_pre`, `t_post`, and `sampling_rate` in `[EventGenerator]` (or `--t-pre`, `--t-post`, `--sampling-rate` in `TestEventGenerator.py`) to standardize windows and sampling rates across estimators.

## Configuration in DC3

```ini
[EventGenerator]
Interpolator = FarSim
FarSimTraceMode = efield
FarSimTemplate = ring_blend_kernel_trace
FarSimCacheMode = raw_unfiltered
# Optional window/rate standardization:
# t_pre = 250
# t_post = 750
# sampling_rate = 500e6
```

- `FarSimCacheMode`: `"raw_unfiltered"` (default, uses `position&efield_raw_unfiltered.mat` to match broadband ZHAireS E-fields and `AntennaResponse.py`) or `"50_200MHz"` (uses `farsim_equal_prior_four_arm_50_200MHz.mat`).
- **Zenith coverage**: `45°–89°` (events outside this range return zero traces).
