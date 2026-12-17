# FarSim Interpolator & RF Chain for DC3 Event Generator

This module integrates **FARSim** (`v1.2.0` by default, with `v1.0.1` selectable via `FarSimVersion`) into the DC3 Event Generator as both an electric-field waveform estimator (`FarSimInterpolator/AntennaInterpolator2.py`) and a standalone antenna/RF-chain wrapper (`../FarSimAntennaResponse.py`).

## Overview

- **`FarSim1.2/FARSim/`** (v1.2.0 release bundle, gitignored by DC3): Default self-contained FARSim installation with `cKDTree` acceleration, shared `Delaunay` ground triangulation, per-primary reference libraries (`Iron`, `Proton`, `Mixed`), `50_200` in-band peak scaling, and `responses/default/`.
- **`FarSim/FARSim-array-assessment/`** & **`FarSim/release/`** (v1.0.1, gitignored by DC3): Legacy v1.0.1 installation (selectable with `FarSimVersion = 1`).
- **`AntennaInterpolator2.py`** (DC3): In-memory wrapper (`InitInterpolator`, `AntennaInterpolator`, `TriggeredAntennas`) matching `RadioMorphing2` and `ArseneEmulator`.
- **`../FarSimAntennaResponse.py`** (DC3): Standalone wrapper around `RFChainLengthNAdapter` (`native` backend) that converts `(N, 3, n_samples)` E-fields (from FarSim, RM1, RM2, Arsene, or ZHAireS `a*.trace`) into `voltage` (µV) or `adc` counts.

## Installing FarSim (External to DC3)

Both `FarSim/` and `FarSim1.2/` are ignored by DC3's `.gitignore` so the external packages and large data/model files remain outside DC3 version control.

- **v1.2.0 (Recommended, Default)**: Download `FARSim-array-assessment-v1.2.0.zip` from [FARSim Releases](https://github.com/JuliusErv1ng/FARSim-array-assessment/releases) and unpack it into `4-DC3EventGenerator/FarSimInterpolator/FarSim1.2/` so `FarSim1.2/FARSim/` exists (no symlinks required).
- **v1.0.1 (Optional, for `FarSimVersion = 1`)**: Clone `FARSim-array-assessment` into `FarSim/` and symlink the v1.0.0 release `data/`, `models/`, and `responses/` into `FarSim/FARSim-array-assessment/FARSim/`.

## Native Trace Windows & Sampling Rates

- **E-field (`FarSim`)**: The underlying `.npz` kernel template spans `1999` samples (`[-249.5, +749.5] ns`, `dt = 0.50 ns` / `2000 MHz`). The DC3 wrapper evaluates `FARSimWaveformPredictor` on a `4096`-sample (`2.048 µs`) `2 GHz` window (`t_pre = 250.0 ns`, `t_post = 1797.5 ns`) so that DC3's `AntennaResponse.py` (`2 GHz -> 500 MHz`, `2.048 µs`) maps 1:1 to `1024` output samples.
- **Voltage / ADC with DC3 RF Chain (`AntennaResponse.py`)**: `1024` samples at `500 MHz` (`dt = 2.00 ns`), `t_pre ≈ 306 ns`, `t_post ≈ 1740 ns`.
- **Voltage / ADC with FarSim RF Chain (`FarSimAntennaResponse.py`)**:
  - `native_rfchain` applies a frequency-domain bandpass taper (`one_sided_band_taper`), decimates `2 GHz` inputs by an integer factor of `3` to **`666.7 MHz`** (`dt = 1.50 ns`, `1365` samples for `4096`-sample FarSim E-fields, or `666`–`667` samples for `1999`-sample ZHAireS/RM E-fields), multiplies by `EFL_data.mat` + S-parameters at the native FFT bins, and transforms back via `irfft`.
  - For `500 MHz` inputs (e.g. `ArseneEmulator`), no decimation is needed (`fs_ds = 500.0 MHz`, `dt = 2.00 ns`, `1024` samples).
  - By default (`swap_xy=True`), `FarSimAntennaResponse.py` swaps FarSim's `(X, Y, Z)` port order to `(SN, EW, Z)` to match DC3/ZHAireS conventions.
  - Use `t_pre`, `t_post`, and `sampling_rate` in `[EventGenerator]` to standardize windows and sampling rates across estimators.

## Configuration in DC3

```ini
[EventGenerator]
Interpolator = FarSim
FarSimVersion = 1.2
FarSimTraceMode = efield
FarSimTemplate = ring_blend_kernel_trace
FarSimCacheMode = raw_unfiltered
FarSimReferenceMode = Mixed
FarSimConeAngle = 4.0
n_workers = 8
# Optional window/rate standardization:
# t_pre = 250
# t_post = 750
# sampling_rate = 500e6
```

- `FarSimVersion`: `"1.2"` (default, v1.2.0) or `"1"` (v1.0.1).
- `FarSimCacheMode`: `"raw_unfiltered"` (default, uses `position&efield_raw_unfiltered.mat` with `peak_reference="full"`) or `"50_200MHz"` (uses FarSim's 50–200 MHz cache with `peak_reference="50_200"` in v1.2).
- `FarSimReferenceMode` (v1.2 with `50_200MHz`): `"Mixed"` (default), `"Iron"`, `"Proton"`, or `"Auto"` (selects `Iron`/`Proton` per event).
- `FarSimConeAngle`: Off-axis cone half-angle cut in degrees from $X_{\max}$ (defaults to `4.0` for `FarSimVersion = 1.2`, disabled for `v1`; set to `0` to disable). Antennas outside the cone are zero-filled without invoking FarSim or `AntennaResponse`, and core drops with fewer than `min_trigger` in-cone antennas are skipped immediately.
- `n_workers`: Number of forked worker processes (`>= 1`) supported for both `FarSimVersion = 1` and `1.2` in `SimpleDC3EventGenerator.py` (shares the loaded predictor via Linux `fork` copy-on-write with single-threaded BLAS).
- **Zenith coverage**: `45°–89°` (events outside this range return zero traces).
