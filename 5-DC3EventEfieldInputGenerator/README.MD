# ZHAireS Event E-Field Input Generator

Reads the SQLite database containing successfully triggered events and combines that geometric data with a ZHAireS skeleton template to produce ready-to-run `.inp` files for radio simulations.

## Usage

Run the generator by passing the path to the `.ini` configuration file:

```bash
python3 SimpleDC3ZHAireSEventEfieldInputGenerator.py <config.ini>
```

**Example from repository root:**
```bash
python3 5-DC3EventEfieldInputGenerator/SimpleDC3ZHAireSEventEfieldInputGenerator.py Example_dc3_config.ini
```

## Configuration

All configurable parameters (input database of triggered events, base ZHAireS skeleton file, output directory, optional SRY cross-validation directory, and optional `Tmin`/`Tmax` antenna time window bounds in ns, defaulting to `-250` and `750`) are specified and explained under the `[EventEfieldInputGenerator]` section of the `.ini` file.

## Generated `.inp` Format

The generated files are named `{EventName}.inp` and are structured as follows:

```text
################################################################################
# ZHAireS Input File generated from SQLite Trigger Database
# ShowerName        : Xi_Sib_Iron_0.0321_67.5_2.575_84
# EventName         : Xi_Sib_Iron_0.0321_67.5_2.575_84_r0
# EventWeight       : 2.500000e-02
# NaturalRate_per_yr: 1.234567e+00
# CorePosition_NWU  : 1450.23 -213.44 0.00
# XmaxPosition_NWU  : -8450.11 3120.45 15400.20
# XmaxDistance_km   : 21.54
################################################################################
... [Aires Header Variables (Energy, Zenith, Seed, etc)] ...
... [AddAntenna List (Relative to core)] ...
####################################################################################
# Expected amplitude at each antenna, from the EventGenerator (RM2, uV/m),
# for reference: AntennaID Amplitude
# 14 1.420053e-03
# 29 1.371383e-03
####################################################################################
... [Smart Time Window] ...
#Skeleton ##############################################################
... [Your Skeleton File Contents] ...
```

The expected amplitudes are the `Amplitude` column of `TriggeredAntennas`, one comment line per antenna in the order of the `AddAntenna` lines. They are not read by ZHAireS; they are kept for reference, e.g. to compare with the simulated signals.

---

## Collecting Completed ZHAireS Simulations (`CollectZHAireSResults.py`)

Once Stage 2 (particle-only AIRES) and Stage 5 (radio ZHAireS) simulations finish on an HPC cluster, copying hundreds of thousands of small ASCII `.sry`, `antpos.dat`, and `a*.trace` files locally is slow and space-intensive. **`CollectZHAireSResults.py`** is a standalone script (Python 3 stdlib + `numpy` only — zero DC3 imports) that you can copy directly to the server to pack all results into a single compact SQLite database using the DC3 `TraceCodec.py` format (`t0, dt` + level-1 `zlib`-compressed `float32` BLOBs).

### Usage on the Server

```bash
python3 CollectZHAireSResults.py \
    --showers-dir   /path/to/Showers \
    --inner-dir     /path/to/Radio_10km \
    --outskirts-dir /path/to/Radio_Outskirts \
    --out-db        DC3.1A_ZHAireS_Results.sqlite \
    --workers       16
```

### Options
- `--showers-dir`: Directory of Stage 2 particle-only AIRES runs (subdirectories, `.tgz`/`.tar.gz`, or `.sry` files).
- `--inner-dir`: Directory of Stage 5 ZHAireS radio runs in the inner hexagon (`Ring = 'inner'`).
- `--outskirts-dir`: Directory of Stage 5 ZHAireS radio runs in the outskirts ring (`Ring = 'outskirts'`).
- `--out-db`: Output SQLite database path (required).
- `--workers`: Number of parallel worker processes (default: `min(16, cpu_count)`).
- `--resume`: Incrementally ingest newly completed runs (skips entries already marked `CompletedShowers >= 1` and `HasAllTraces = 1`).
- `--no-traces`: Store only `.sry` metadata, `antpos.dat`, and precomputed E-field peaks without waveform BLOBs (~50 MB quick-look DB).
- `--zlib-level`: `zlib` compression level `1–9` (default: `1`).

### Output Database Schema
- **`ParticleShowers`**: `ShowerName`, primary, energy, zenith, azimuth, `Xmax_g_cm2`, `XmaxDistance_km`, `TotalCPUTime_s`, `CompletedShowers`, `SourcePath`.
- **`RadioEvents`**: `EventName`, `Ring` (`'inner'`/`'outskirts'`), `ShowerName` join key, `.sry` physics/CPU metadata, `GroundAlt_m`, `NAntennas_SRY`, `NAntennas_Traces`, `HasAllTraces`.
- **`Antennas`**: `antpos.dat` coordinates (`AntennaID`, `Rel_N`, `Rel_W`, `Abs_Z`), `NSamples`, `t0`, `dt`, and precomputed E-field peaks (`Peak_Ex/Ey/Ez_abs`, `Peak_Mod`, `Peak_Ex/Ey/Ez_pos`).
- **`ZHAireSTraces`**: `t0`, `dt`, and `zlib`-compressed `float32` raw E-field BLOBs (`Ex`, `Ey`, `Ez`), directly decodable locally with `4-DC3EventGenerator/TraceCodec.py`. Automatically parses both split `a*.trace` files and unsplit `timefresnel-root.dat`.
