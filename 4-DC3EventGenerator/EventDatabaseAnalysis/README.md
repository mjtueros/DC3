# Event Database Analysis

Analysis scripts for `TriggeredEvents.sqlite` databases produced by `SimpleDC3EventGenerator.py` (and `CombineHexRings.py`).

## Tools

- **`AnalyzeCoreTriggerEfficiency.py`**:
  Computes unweighted and flux-weighted trigger efficiency, 2D Wilson-score uncertainty maps, polar/shower-aligned efficiency maps, and effective area $A_{\mathrm{eff}}(E)$ with core-sampling + shower-to-shower variance decomposition.
  ```bash
  python3 AnalyzeCoreTriggerEfficiency.py --db <TriggeredEvents.sqlite> --out-dir <plots_dir>
  ```

- **`TriggerProbabilityMap.py`**:
  Builds a 2D spatial (`MapCells`) and 1D hexagonal-radius (`RadialProfile`) trigger probability map SQLite database (`*_TriggerMap.sqlite`) from `TestedCores` (including area-weighted `CombineHexRings.py` libraries) and generates PNG maps/profiles.
  ```bash
  python3 TriggerProbabilityMap.py <TriggeredEvents.sqlite> --zenith 50,70,80,90 --log-energy 7.5,8.5,9.5 --plots Maps
  ```

- **`CompareEstimatedvsZHAireS.py` & `CompareEstimators.py`** (moved to `EstimatorsComparison/`):
  Compares estimated traces in `TriggeredEvents.sqlite` (`AntennaTraces`) against ZHAireS reference simulations (`efield`, `voltage`, or `adc`).
  ```bash
  python3 ../../EstimatorsComparison/CompareEstimatedvsZHAireS.py <TriggeredEvents.sqlite> <EventLibrary>
  ```
