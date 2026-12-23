# ZHAireS Event E-Field Input Generator & Stage 5 Tools

This directory contains the complete Stage 5 workflow for generating, collecting, and inspecting ZHAireS radio simulations:

- **`SimpleDC3ZHAireSEventEfieldInputGenerator.py`**: Reads the Stage 4 SQLite database of triggered events and combines that geometric data with a ZHAireS skeleton template to produce ready-to-run `.inp` files for radio simulations.
- **`CollectZHAireSResults.py`**: Standalone server-side collector that packs completed Stage 2 particle-only showers and Stage 5 ZHAireS radio runs (`.sry`, `antpos.dat`, `a*.trace`) into a single compact `TraceCodec`-compressed SQLite database.
- **`DC3EventViewer.py`**: Pedagogical database reader and interactive event display showing how to iterate over `CollectZHAireSResults.py` databases, decode traces, apply `ArseneRF` / `FarSimRF` / 50–250 MHz bandpass filtering, evaluate threshold or FLT0 triggers, and inspect waveforms.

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

---

## Pedagogical Database Reader & Interactive Event Viewer (`DC3EventViewer.py`)

**`DC3EventViewer.py`** is a pedagogical example and interactive event display showing how to open the SQLite database produced by `CollectZHAireSResults.py`, loop over events in `RadioEvents`, decode the `TraceCodec`-compressed raw E-field traces in `ZHAireSTraces`, apply an optional RF chain or bandpass filter, evaluate an optional trigger, and visualize the event footprint and 3-component waveforms.

All CLI parsing, RF/trigger plumbing, and Matplotlib UI code are isolated into helper functions so that `main()` serves as a clean template for writing custom downstream analyses.

### Usage Examples

```bash
# Interactive viewer with ArseneRF (ADC) and 30 ADC positive X-or-Y trigger:
python3 5-DC3EventEfieldInputGenerator/DC3EventViewer.py \
    DC3.1A/DC3.1A_ZHAireS_Results.sqlite --event 0 \
    --rf arsene --rf-mode adc --trigger threshold --threshold 30

# FarSim 1.2 RF chain (ADC) with hardware FLT0 trigger (notch39 + FIR120, sigma=6 ADC):
python3 5-DC3EventEfieldInputGenerator/DC3EventViewer.py \
    DC3.1A/DC3.1A_ZHAireS_Results.sqlite --event 0 \
    --rf farsim --trigger flt0 --flt0-sigma 6

# Compare BOTH RF chains (ArseneRF + FarSimRF + raw E-field on secondary y-axis) with full GP65 array context:
python3 5-DC3EventEfieldInputGenerator/DC3EventViewer.py \
    DC3.1A/DC3.1A_ZHAireS_Results.sqlite --event 0 \
    --rf both --rf-mode adc --trigger threshold --threshold 30 \
    --antennas-csv 4-DC3EventGenerator/GRAND_GP65_RTK_positions_Corrected.csv

# 50-250 MHz Butterworth bandpass on raw E-field with 100 uV/m modulus trigger (export PNG):
python3 5-DC3EventEfieldInputGenerator/DC3EventViewer.py \
    DC3.1A/DC3.1A_ZHAireS_Results.sqlite --event 0 \
    --rf bandpass --trigger threshold --threshold 100 \
    --trigger-channel modulus --save event0_bp.png
```

### Key Options
- `--ring {all,inner,outskirts}`, `--event <index|name_substr>`, `--max-events <N>`: Select which event(s) to iterate over.
- `--rf {arsene,farsim,both,bandpass,none}`, `--rf-mode {adc,voltage}`, `--show-efield`: Apply `ArseneRF` (`AntennaResponse.py`), `FarSimRF v1.2` (`FarSimAntennaResponse.py`), **both** RF chains simultaneously (`--rf both`, overlaying `ArseneRF` solid, `FarSimRF` dashed, and raw E-field on the secondary y-axis), a 50–250 MHz Butterworth bandpass filter (`--bp-low-mhz`, `--bp-high-mhz`), or keep raw 2 GHz E-field traces. Pass `--show-efield` with any single RF/filter mode to overlay the raw E-field `[uV/m]` on the secondary y-axis.
- `--trigger {none,threshold,flt0}`: Apply `TriggerEvaluator` (`--threshold`, `--trigger-mode`, `--trigger-channel`), hardware FLT0 via `DUTriggerSim/FLT0Interface.py` (`--flt0-sigma`, `--flt0-no-filters`), or no trigger.
- `--antennas-csv <path.csv>`: Optional full-array antenna positions CSV (e.g. `4-DC3EventGenerator/GRAND_GP65_RTK_positions_Corrected.csv`) to plot all array DUs in context around the shower core and triggered footprint.
- `--save <path.png>`: Export a static side-by-side footprint + waveform summary PNG instead of opening interactive windows. In interactive mode, the antenna footprint map opens on top of the trace window (computing signals on demand one event at a time): **left-click** antennas to toggle their waveforms, press **`n` / `Right` / `Enter` / `Space`** (or close the windows) for the next event, **`p` / `Left` / `Backspace`** for the previous event, and **`q` / `Esc`** to quit.
- **Graceful fallbacks:** If optional external repositories (`DU_response_computation`, `FarSim1.2`, or `DUTriggerSim/commissioning_efficiency`) or `--antennas-csv` are missing in a minimal DC3 installation, the viewer prints a clear warning and falls back cleanly (e.g., to 50–250 MHz bandpass filtering or no trigger) without crashing.
