# DC3 Estimators Comparison Suite

Standalone test suite for evaluating and comparing DC3 radio-signal estimators (`RM1`, `RM2`, `ArseneEmulator`, and `FarSim`) directly against a reference ZHAireS `EventLibrary` across `efield`, `voltage`, and `adc` modes, as well as comparing the DC3/Arsene and FarSim RF chains.

## Scripts

- **`TestEventGenerator.py`**: Evaluates all antennas of all events in a ZHAireS `EventLibrary` (using 1 core at `(0, 0, 0)`, no trigger threshold cut, saving all nonzero traces) and writes `<EventLibrary>_<interpolator>[_<template>][_<rf_suffix>]_<mode>.sqlite`. Supports `--t-pre`, `--t-post`, `--sampling-rate`, `--rf-chain {arsene,farsim}`, and `--template`.
  ```bash
  python3 EstimatorsComparison/TestEventGenerator.py \
    DebugLibraryZHAireS/DEBUGEventLibrary FarSim voltage --rf-chain farsim
  ```
- **`CompareEstimatedvsZHAireS.py`**: Compares an output SQLite database against the ZHAireS `EventLibrary` (`efield`: `a*.trace`, `voltage`/`adc`: `a*.arsene.{voltage,adc}.trace` / `a*.{voltage,adc}.trace` or `a*.farsim.{voltage,adc}.trace`), auto-detecting `TraceMode`, `RFChain`, and `Interpolator` from `RunSettings` and saving plots into `<sqlite_stem>/`.
  ```bash
  python3 EstimatorsComparison/CompareEstimatedvsZHAireS.py \
    EstimatorsComparison/DEBUGEventLibrary_RM2_voltage.sqlite \
    DebugLibraryZHAireS/DEBUGEventLibrary
  ```
  Generates `peaks_vs_*`, `peaks_rm_vs_zhaires{,_loglog}.png`, `threshold_efficiency_vs_threshold{,_loglog}.png`, `{,event_}misclassification_vs_threshold.png`, `time_differences.png`, `rel_diff_vs_signal_strength{,_above_thresh}.png`, `rel_diff_vs_omega{,_above_thresh}.png`, and `fwhm_vs_omega_norm{,_above_thresh}.png` (normalized to the local Cherenkov angle $\omega_{\mathrm{Ch}}$; above-threshold cuts: `100 µV/m`, `6591.8 µV`, `60 ADC`).
- **`CompareEstimators.py`**: Compares two or more `TriggeredEvents` SQLite databases against ZHAireS truth and each other, saving overlaid histograms, pairwise scatter, binned residuals (including `rel_diff_vs_omega_norm*.png`), and `fwhm_vs_omega_norm{,_above_thresh}.png` to `--out-dir`.
  ```bash
  python3 EstimatorsComparison/CompareEstimators.py \
    EstimatorsComparison/DEBUGEventLibrary_RM2_voltage.sqlite \
    EstimatorsComparison/DEBUGEventLibrary_Arsene_voltage.sqlite \
    --sim-dir DebugLibraryZHAireS/DEBUGEventLibrary \
    --out-dir EstimatorsComparison/Compare_RM2_vs_Arsene_voltage \
    --label1 RM2 --label2 Arsene
  ```
- **`CompareRFChains.py`**: Compares `a*.arsene.{voltage,adc}.trace` (DC3 `DU_response_computation`) against `a*.farsim.{voltage,adc}.trace` (FarSim `native_rfchain`) directly on a ZHAireS `EventLibrary`, producing peak scatter, spectrum, and timing plots.
  ```bash
  python3 EstimatorsComparison/CompareRFChains.py --mode voltage
  ```

## Results on `DebugLibraryZHAireS/DEBUGEventLibrary` (`16/16` events)

| Estimator | Mode | Pairs | Peak TOT Med | Peak TOT Mean | Peak TOT Std | `dt` Med | `dt` Std |
|---|---|---:|---:|---:|---:|---:|---:|
| `RM2` | `efield` | 212 | `+3.21%` | `+2.05%` | `12.12%` | `-0.53 ns` | `0.68 ns` |
| `RM2` | `voltage` | 212 | `+5.83%` | `+10.29%` | `27.03%` | `-0.36 ns` | `6.42 ns` |
| `RM2` | `adc` | 212 | `+4.70%` | `+9.87%` | `26.91%` | `-0.38 ns` | `7.22 ns` |
| `Arsene` | `efield` | 191 | `+2.18%` | `-5.14%` | `21.99%` | `+1.29 ns` | `1.13 ns` |
| `Arsene` | `voltage` | 191 | `+3.42%` | `+5.10%` | `12.51%` | `+1.32 ns` | `4.37 ns` |
| `Arsene` | `adc` | 191 | `+3.31%` | `+5.08%` | `12.61%` | `+1.33 ns` | `4.48 ns` |
| `RM1` | `efield` | 212 | `-6.34%` | `-7.15%` | `12.31%` | `-29675.95 ns` | `17781.00 ns` |
| `RM1` | `voltage` | 212 | `-7.03%` | `-3.77%` | `17.90%` | `-29677.29 ns` | `17782.45 ns` |
| `RM1` | `adc` | 212 | `-7.16%` | `-3.96%` | `18.17%` | `-29678.44 ns` | `17782.45 ns` |
| `FarSim` | `efield` | 212 | `-8.36%` | `-8.80%` | `14.17%` | `+1.45 ns` | `1.61 ns` |
| `FarSim` | `voltage` (DC3 RF) | 212 | `+8.76%` | `+41.46%` | `85.26%` | `+1.46 ns` | `5.57 ns` |
| `FarSim` | `adc` (DC3 RF) | 212 | `+8.15%` | `+40.29%` | `83.37%` | `+1.49 ns` | `6.01 ns` |
| `FarSim` | `voltage` (FarSimRF) | 212 | `+17.75%` | `+48.74%` | `84.91%` | `+1.35 ns` | `3.90 ns` |
| `FarSim` | `adc` (FarSimRF) | 212 | `+18.25%` | `+50.06%` | `91.53%` | `+1.44 ns` | `5.25 ns` |
| `RM2` | `voltage` (FarSimRF) | 212 | `+6.19%` | `+9.92%` | `23.69%` | `-0.49 ns` | `4.59 ns` |
