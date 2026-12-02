# DC3 Estimators Comparison Suite

Standalone test suite for evaluating and comparing DC3 radio-signal estimators (`RM1`, `RM2`, and `ArseneEmulator`) directly against a reference ZHAireS `EventLibrary` across `efield`, `voltage`, and `adc` modes.

## Scripts

- **`TestEventGenerator.py`**: Evaluates all antennas of all events in a ZHAireS `EventLibrary` (using 1 core at `(0, 0, 0)`, no trigger threshold cut, saving all nonzero traces) and writes `<EventLibrary>_<interpolator>_<mode>.sqlite`.
  ```bash
  python3 EstimatorsComparison/TestEventGenerator.py \
    DebugLibraryZHAireS/DEBUGEventLibrary RM2 voltage
  ```
- **`CompareEstimatedvsZHAireS.py`**: Compares an output SQLite database against the ZHAireS `EventLibrary` (`efield`: `a*.trace`, `voltage`: `a*.voltage.trace`, `adc`: `a*.adc.trace`), auto-detecting `TraceMode` and `Interpolator` from `RunSettings` and saving plots into `<sqlite_stem>/`.
  ```bash
  python3 EstimatorsComparison/CompareEstimatedvsZHAireS.py \
    EstimatorsComparison/DEBUGEventLibrary_RM2_voltage.sqlite \
    DebugLibraryZHAireS/DEBUGEventLibrary
  ```
  Generates `peaks_vs_*`, `peaks_rm_vs_zhaires{,_loglog}.png`, `threshold_efficiency_vs_threshold{,_loglog}.png`, `{,event_}misclassification_vs_threshold.png`, `time_differences.png`, `rel_diff_vs_signal_strength{,_above_thresh}.png`, and `rel_diff_vs_omega{,_above_thresh}.png` (above-threshold cuts: `100 µV/m`, `6591.8 µV`, `60 ADC`).
- **`CompareEstimators.py`**: Compares any two `TriggeredEvents` SQLite databases against ZHAireS truth and each other, saving overlaid histograms, direct scatter, and binned comparisons to `--out-dir`.
  ```bash
  python3 EstimatorsComparison/CompareEstimators.py \
    EstimatorsComparison/DEBUGEventLibrary_RM2_voltage.sqlite \
    EstimatorsComparison/DEBUGEventLibrary_Arsene_voltage.sqlite \
    --sim-dir DebugLibraryZHAireS/DEBUGEventLibrary \
    --out-dir EstimatorsComparison/Compare_RM2_vs_Arsene_voltage \
    --label1 RM2 --label2 Arsene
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
