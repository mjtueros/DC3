# RadioMorphing Interpolator for DC3 Event Generator

This module provides the interface between the DC3 Event Generator and **RadioMorphing2 (`RM2`)**, allowing triggered antennas to be determined from fast, in-memory Fourier-domain interpolated radio traces instead of the simplified geometric Cherenkov-cone model.

## Overview

- **`RadioMorphing2/`** (External repository [`mjtueros/RadioMorphing2`](https://github.com/mjtueros/RadioMorphing2), **Recommended**): Fast, in-memory Fourier-domain RadioMorphing engine with `fork` multiprocessing support and a self-contained `SelectedPlane/` (`*_fft.hdf5`) library:
  - `PrecomputeFFTs.py`: Offline `rfft` precomputation (`*_fft.hdf5` companions) and starshape vs. random antenna indexing (`initial_shape`).
  - `LibraryLoader.py`: Loads precomputed `SelectedPlane/theta_*/*_fft.hdf5` into memory once via `init_radiomorphing()`.
  - `PlaneSelection.py`: Selects closest reference zenith/azimuth/plane (`d_sim`) and 4-antenna bracketing quartets (with Ring 0 guard and incomplete-plane cascade).
  - `Scaling.py`: Scales and rotates reference spectra (`kE`, geomagnetic `kgeo`, air-density `krho_geo`/`krho_ce`, and Cherenkov cone `kstretch`) via a single 3×3 matrix.
  - `Interpolation.py`: 2D angular `(Phi, Omega)` amplitude + circular phase interpolation, $1/R$ distance scaling, and `irfft` back to time domain.
  - `XmaxAndAtmosphere.py`: $X_{\max}$ parameterization (Proton/Iron), Linsley atmosphere, and ZHAireS effective refractive index.
  - `RadioMorphing2.py`: Main `run_radiomorphing()` entry point (with optional `return_stats=True`).
- **`AntennaInterpolator2.py`** (DC3): Interface wrapper (`InitInterpolator`, `AntennaInterpolator`, `TriggeredAntennas`) for `RadioMorphing2`.
- **Analysis & Validation Tools** (DC3):
  - `AnalyzeRMStats.py`: Summarizes and plots `*_RMStats.sqlite` (`save_RM_stats = True`) — interpolated trace counts, inner-ring exceptions, reference library file usage, and peak amplitude distributions.
  - `InternalConsistencyRM2.py`: Evaluates `RadioMorphing2` internal consistency against the extra random antennas (`A160+` / `A176+`) in the reference planes.
- **`AntennaInterpolator.py`** (DC3, **Legacy — Not Recommended**): File-based subprocess wrapper for an external RM1 installation (see [Legacy RadioMorphing (RM1)](#legacy-radiomorphing-rm1--deprecated--not-recommended) at the end).

## Installing `RadioMorphing2` (Recommended)

`RadioMorphing2` is distributed in its own repository ([`https://github.com/mjtueros/RadioMorphing2`](https://github.com/mjtueros/RadioMorphing2)). Clone it directly inside `4-DC3EventGenerator/RadioMorphinInterpolator/`:

```bash
cd 4-DC3EventGenerator/RadioMorphinInterpolator
git clone https://github.com/mjtueros/RadioMorphing2.git
```

It ships with its precomputed `RadioMorphing2/SelectedPlane/theta_*/*_fft.hdf5` library and runs out of the box without raw `.hdf5` files or an external RM1 installation.

### Requirements

- Python 3
- NumPy
- SciPy
- h5py
- Matplotlib (for plotting/analysis scripts)

## Configuration and Usage (`RadioMorphing2`)

Enable `RadioMorphing2` in the `[EventGenerator]` section of your DC3 `.ini` configuration file:

```ini
[EventGenerator]

Interpolator = RadioMorphing2
# Optional: defaults to RadioMorphing2/SelectedPlane/
PathToRadioMorphing2Library = ../4-DC3EventGenerator/RadioMorphinInterpolator/RadioMorphing2/SelectedPlane
RadioMorphing2TraceMode = efield
n_workers = 8
threshold = 110
save_traces = triggered
save_RM_stats = True
```

### Parameters

| Parameter | Description |
|------------|-------------|
| `Interpolator` | Set to `RadioMorphing2` (recommended). |
| `PathToRadioMorphing2Library` | Optional path to `SelectedPlane/` (defaults to `RadioMorphing2/SelectedPlane/`). |
| `TraceMode` | Output mode: `efield` (default, µV/m), `filtered`, `voltage` (µV via `AntennaResponse.py`), or `adc` (ADC counts). |
| `sampling_rate` | Optional native target sampling rate in Hz (`sampling_rate_hz` in `LibraryLoader.py`, supporting both downsampling and upsampling in FFT space). Defaults to `2 GHz` in `efield`/`filtered` mode and `500 MHz` natively in `voltage`/`adc` mode (`~4×` less RAM, `1999 → 2000` load-time alignment). |
| `n_workers` | Number of forked worker processes (`>= 1`). Shares loaded spectra via OS copy-on-write on Linux. |
| `threshold` | Trigger threshold (µV/m) applied to the peak electric-field magnitude. |
| `save_traces` | `False`, `triggered`, `nonzero`, or `all`. |
| `save_RM_stats` | If `True`, records per-call RM2 diagnostics to `<out_db>_RMStats.sqlite`. |

### Precomputing FFTs for New Reference Planes

`RadioMorphing2/SelectedPlane/` ships with precomputed `*_fft.hdf5` files. When adding new raw `.hdf5` reference planes, precompute their `*_fft.hdf5` companions with:

```bash
python3 RadioMorphing2/PrecomputeFFTs.py RadioMorphing2/SelectedPlane
```

### Analysis Commands

```bash
# Analyze RadioMorphing2 statistics (requires save_RM_stats = True)
python3 AnalyzeRMStats.py --stats-db <TriggeredEvents_RMStats.sqlite> --threshold 110
```

## Workflow, Trigger Definition, and Output Format

For each tested shower core position:

1. Target antenna coordinates are shifted to core-centered `(x, y)` with `z` in meters ASL.
2. `RadioMorphing2` selects the closest reference zenith/azimuth/plane (`d_sim`), scales spectra in the frequency domain, interpolates amplitude and circular phase in `(Phi, Omega)`, applies $1/R$ distance scaling and `irfft`, and aligns arrival times `t0`.
3. For each antenna, the electric-field magnitude is computed as:
   ```text
   |E| = sqrt(Ex² + Ey² + Ez²)
   ```
   An antenna triggers when $\max |E|$ exceeds `threshold` (µV/m).
4. Interpolated traces are returned as `[t, Ex, Ey, Ez]` (`t` in ns, `Ex, Ey, Ez` in µV/m) and stored in `TriggeredEvents.sqlite` according to `save_traces`.

### Native Trace Windows & Sampling Rates

| Mode / RF Chain | Length | Sampling Rate (`dt`) | `t_pre` | `t_post` |
| :--- | :--- | :--- | :--- | :--- |
| `RM1` `efield` | `1999` | `2000.0 MHz` (`0.50 ns`) | `~247.0 ns` | `~752.0 ns` |
| `RM1` `voltage` / `adc` (DC3 `AntennaResponse.py`) | `1024` | `500.0 MHz` (`2.00 ns`) | `~292–312 ns` | `~1734–1754 ns` |
| `RM1` `voltage` / `adc` (`FarSimAntennaResponse.py`) | `667` | `666.7 MHz` (`1.50 ns`) | `~303.0 ns` | `~696.0 ns` |
| `RM2` `efield` | `1999` | `2000.0 MHz` (`0.50 ns`) | `~247.5 ns` | `~751.5 ns` |
| `RM2` `voltage` / `adc` (DC3 `AntennaResponse.py`) | `1024` | `500.0 MHz` (`2.00 ns`) | `~292–312 ns` | `~1734–1754 ns` |
| `RM2` `voltage` / `adc` (`FarSimAntennaResponse.py`) | `666` | `666.7 MHz` (`1.50 ns`) | `~303.0 ns` | `~694.5 ns` |

For `2 GHz` inputs, DC3's `AntennaResponse.py` zero-pads to `4096` samples (`2.048 µs`), truncates the `rfft` to `fs_work = min(fs_in, fs_out)` (`513` bins up to `250 MHz`), and evaluates the RF chain at `500 MHz` (`1024` samples, matching `ArseneEmulator` and `FarSim`). In `voltage`/`adc` mode, `RM2` defaults directly to native `500 MHz` interpolation (`~321 MB` RAM instead of `~1.3 GB`), while `FarSimAntennaResponse.py` applies an FFT bandpass taper and decimates by `3` in the time domain to `666.7 MHz` (`666` samples for `1999`-sample inputs). Use `t_pre`, `t_post`, and `sampling_rate` in `[EventGenerator]` to standardize saved traces.

---

## Legacy RadioMorphing (RM1 — Deprecated / Not Recommended)

> **Warning**: The legacy `RadioMorphing` (`RM1`) backend via `AntennaInterpolator.py` is **deprecated and not recommended**. It spawns external subprocesses with temporary file I/O per call, is orders of magnitude slower than `RadioMorphing2`, lacks multiprocessing support and `save_RM_stats`, and is retained only for backwards compatibility.

If you explicitly need to run legacy RM1 (`Interpolator = RadioMorphing`):

1. Clone the legacy fork adapted for DC3 into `4-DC3EventGenerator/RadioMorphinInterpolator/RadioMorphing`:
   ```bash
   git clone https://github.com/mjtueros/RadioMorphing.git
   ```
   *(Requires `NumPy`, `SciPy`, `Matplotlib`, `Astropy`, and `h5py`.)*
2. Configure `[EventGenerator]` with:
   ```ini
   Interpolator = RadioMorphing
   PathToRadioMorphingInstallation = /path/to/RadioMorphing
   threshold = 110
   ```
