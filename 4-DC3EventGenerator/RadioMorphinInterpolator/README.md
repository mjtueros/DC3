# RadioMorphing Interpolator for DC3 Event Generator

This module provides an interface between the DC3 Event Generator and
RadioMorphing, allowing triggered antennas to be determined from
interpolated radio traces instead of the simplified geometric
Cherenkov-cone model.

## Overview

This directory provides two RadioMorphing backends and their validation/analysis tools:

- **`RadioMorphing2/`** (External repository [`mjtueros/RadioMorphing2`](https://github.com/mjtueros/RadioMorphing2), Recommended): Fast, in-memory Fourier-domain RadioMorphing engine with `fork` multiprocessing support and a self-contained `SelectedPlane/` (`*_fft.hdf5`) library:
  - `PrecomputeFFTs.py`: Offline `rfft` precomputation (`*_fft.hdf5` companions) and starshape vs. random antenna indexing (`initial_shape`).
  - `LibraryLoader.py`: Loads precomputed `SelectedPlane/theta_*/*_fft.hdf5` into memory once via `InitInterpolator()`.
  - `PlaneSelection.py`: Selects closest reference zenith/azimuth/plane (`d_sim`) and 4-antenna bracketing quartets (with Ring 0 guard and incomplete-plane cascade).
  - `Scaling.py`: Scales and rotates reference spectra (`kE`, geomagnetic `kgeo`, air-density `krho_geo`/`krho_ce`, and Cherenkov cone `kstretch`).
  - `Interpolation.py`: 2D angular `(Phi, Omega)` amplitude + circular phase interpolation, $1/R$ distance scaling, and `irfft` back to time domain.
  - `XmaxAndAtmosphere.py`: $X_{\max}$ parameterization (Proton/Iron), Linsley atmosphere, and ZHAireS effective refractive index.
  - `RadioMorphing2.py`: Main `run_radiomorphing()` entry point (with optional `return_stats=True`).
- **`AntennaInterpolator2.py`** (DC3): Interface wrapper (`InitInterpolator`, `AntennaInterpolator`, `TriggeredAntennas`) for `RadioMorphing2`.
- **`AntennaInterpolator.py`** (DC3): Legacy file-based subprocess interface wrapper for an external `RadioMorphing` installation.
- **Analysis & Validation Tools**:
  - `AnalyzeRMStats.py` (DC3): Summarizes and plots `*_RMStats.sqlite` (`save_RM_stats = True`) — interpolated trace counts, inner-ring exceptions, reference library file usage, and peak amplitude distributions.
  - `../EventDatabaseAnalysis/CompareEstimatedvsZHAireS.py` (DC3): Compares `TriggeredEvents.sqlite` (`AntennaTraces`) against ZHAireS simulations (peak residuals, trigger efficiency, and misclassification vs. threshold).
  - `../InternalConsistencyRM2.py` (DC3): Evaluates `RadioMorphing2` internal consistency against the extra random antennas (`A160+` / `A176+`) in the reference planes.

## Prerequisites

- **`RadioMorphing2`** is distributed in its own repository ([`https://github.com/mjtueros/RadioMorphing2`](https://github.com/mjtueros/RadioMorphing2)). Clone it into `4-DC3EventGenerator/RadioMorphinInterpolator/RadioMorphing2`:
  ```bash
  git clone https://github.com/mjtueros/RadioMorphing2.git
  ```
  It ships with its precomputed `RadioMorphing2/SelectedPlane/theta_*/*_fft.hdf5` library and does **not** require an external `RadioMorphing` installation.
- **`RadioMorphing` (Legacy)** requires a separate local installation of RadioMorphing (`PathToRadioMorphingInstallation`).

## Requirements

- Python 3
- NumPy
- SciPy
- Matplotlib
- A working local installation of RadioMorphing

## Installing RadioMorphing

Clone the RadioMorphing repository (use the fork adapted for DC3):

```bash
git clone https://github.com/mjtueros/RadioMorphing.git
```

> **Note**: This fork (`mjtueros/RadioMorphing`, forked from `simonchiche/RadioMorphing`) contains improvements required by DC3:
> - Geometric 4-antenna surrounding selection (`SelectAntennasForInterpolationIA`) and inner ring handling.
> - Full Proton primary $X_{\max}$ parameterization in addition to Iron.
> - Robust handling of zero-padded traces and clean multi-event execution.

The RadioMorphing installation used during development relied on:

- NumPy
- SciPy
- Matplotlib
- Astropy
- h5py

Additional packages may be required depending on the RadioMorphing version being used.

## Configuration and usage

Enable the RadioMorphing backend in the DC3 configuration file:

```ini
[EventGenerator]

Interpolator = RadioMorphing2
# Optional: defaults to RadioMorphing2/SelectedPlane/
PathToRadioMorphing2Library = ../4-DC3EventGenerator/RadioMorphinInterpolator/RadioMorphing2/SelectedPlane
n_workers = 8
threshold = 110
save_traces = triggered
save_RM_stats = True
```

### Precomputing FFTs for `RadioMorphing2`

`RadioMorphing2/SelectedPlane` ships with precomputed `*_fft.hdf5` files and runs without raw `.hdf5` files. When adding new raw `.hdf5` reference planes, precompute their `*_fft.hdf5` companions with:

```bash
python3 RadioMorphing2/PrecomputeFFTs.py RadioMorphing2/SelectedPlane
```

### Analysis Commands

```bash
# Compare estimated waveforms/peaks in TriggeredEvents.sqlite against ZHAireS
python3 ../EventDatabaseAnalysis/CompareEstimatedvsZHAireS.py --db <TriggeredEvents.sqlite> --sim-dir <EventLibrary> --out-dir <plots_dir>

# Analyze RadioMorphing2 statistics (requires save_RM_stats = True)
python3 AnalyzeRMStats.py --stats-db <TriggeredEvents_RMStats.sqlite> --threshold 110
```

### Parameters

| Parameter | Description |
|------------|-------------|
| `Interpolator` | Interpolation method to use. Must be set to `RadioMorphing`. |
| `PathToRadioMorphingInstallation` | Path to the local RadioMorphing installation. |
| `threshold` | Trigger threshold (µV/m) applied to the interpolated electric field traces. |

## Workflow

For each tested shower core position:

1. Antenna coordinates are transformed to the coordinate system expected by RadioMorphing.
2. Shower and antenna configuration files are generated.
3. RadioMorphing is executed.
4. Interpolated electric-field traces are loaded.
5. Traces are rescaled to the target primary-particle energy.
6. Trigger conditions are evaluated.
7. Triggered antennas are returned to the DC3 event generator.

## Trigger Definition

For each antenna, the electric-field magnitude is computed as

```text
|E| = sqrt(Ex² + Ey² + Ez²)
```

An antenna is considered triggered when the maximum field amplitude exceeds the configured threshold.

Optional filtering utilities are also included and can be applied before trigger evaluation.

## Output Format

The interpolated traces are returned as

```python
[t, Ex, Ey, Ez]
```

where:

- `t` is the time vector (ns),
- `Ex`, `Ey`, and `Ez` are the electric-field components (µV/m).

The resulting trigger information is stored using the standard DC3 data structures to maintain compatibility with existing workflows.

## Limitations

This package does **not** implement RadioMorphing itself.

Instead, it acts as an interface between DC3 and an existing RadioMorphing installation by:

- preparing the required input files,
- executing RadioMorphing,
- retrieving interpolated traces,
- applying trigger logic,
- returning results in the DC3 format.

Any issues related to the RadioMorphing calculations themselves should be investigated within the corresponding RadioMorphing installation.
