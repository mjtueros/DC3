# Arsene Pulse Emulator Interpolator for DC3 Event Generator

This module provides the interface between the DC3 Event Generator and Arsène Ferrière's neural-network **pulse emulator** ([`arsenefer/pulse_emulator`](https://github.com/arsenefer/pulse_emulator)), allowing triggered antennas and electric-field traces to be computed in memory using the same interface as `RadioMorphing2`.

## Overview

- **`pulse_emulator/`** (External repository [`arsenefer/pulse_emulator`](https://github.com/arsenefer/pulse_emulator), gitignored by DC3): Neural-network surrogate (MLP + HistGradientBoosting classifier) predicting radio electric-field traces at target antenna positions.
- **`AntennaInterpolator2.py`** (DC3): In-memory interface wrapper (`InitInterpolator`, `AntennaInterpolator`, `TriggeredAntennas`) matching [`RadioMorphinInterpolator/AntennaInterpolator2.py`](../RadioMorphinInterpolator/AntennaInterpolator2.py). Returns `(N, 4, 1024)` traces `[t, Ex, Ey, Ez]` with time in `ns` and electric field in `µV/m`.
- **`models/`** (DC3): Trained model weights and configuration (`models/moriond/model_last.pth`, `hist_gbdt.joblib`, `config.json`) and RF-chain config template (`models/antenna/RF_params_new_leffs.json`).

---

## 1. Installing the `pulse_emulator` Repository

`pulse_emulator` is hosted in its own git repository and is ignored by DC3's `.gitignore`. Clone it directly inside `4-DC3EventGenerator/ArseneInterpolator/`:

```bash
cd 4-DC3EventGenerator/ArseneInterpolator
git clone https://github.com/arsenefer/pulse_emulator.git
```

No modifications to `pulse_emulator` are required for E-field mode; `AntennaInterpolator2.py` adds `pulse_emulator/src` to `sys.path` automatically.

---

## 2. Installing Python Packages (Ubuntu / Linux Mint)

Modern Ubuntu-based systems (Ubuntu 24.04+ / Linux Mint 22+, Python 3.12) enforce PEP 668 (`externally-managed-environment`), so packages should be installed inside a virtual environment. `env_311/` and `env_312/` at the DC3 repository root are already in `.gitignore`.

1. **Install system venv support** (if not already installed):
   ```bash
   sudo apt update
   sudo apt install -y python3.12-venv python3-pip
   ```

2. **Create the virtual environment and install dependencies** from the DC3 root (no need to keep it activated when running DC3, as long as `pulse_emulator_python` points to it):
   ```bash
   python3 -m venv env_312
   env_312/bin/python -m pip install --upgrade pip
   env_312/bin/pip install "numpy>=1.26,<2.0" "scipy>=1.11" "pandas>=2.0,<3.0" matplotlib "joblib>=1.3" "scikit-learn==1.3.2"
   env_312/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
   > [!NOTE]
   > `scikit-learn==1.3.2` is pinned in `pulse_emulator/pyproject.toml` to match the serialized `hist_gbdt.joblib` classifier. CPU-only PyTorch is recommended since the 3-layer MLP (`hidden_size=450`) runs in ~1–2 ms on CPU and avoids downloading ~2+ GB of CUDA libraries.

   *(Optional)* If you want to install `pulse_emulator` as an editable package with all its extras (for standalone scripts/training):
   ```bash
   pip install -e 4-DC3EventGenerator/ArseneInterpolator/pulse_emulator
   ```

---

## 3. Configuration and Usage in DC3

Enable `ArseneEmulator` in the `[EventGenerator]` section of your DC3 `.ini` file (see [`DebugLibraryArsene/DEBUG_dc3_config_Arsene.ini`](../../DebugLibraryArsene/DEBUG_dc3_config_Arsene.ini) for a working example):

```ini
[EventGenerator]

Interpolator = ArseneEmulator
# Optional: Python interpreter of the venv with torch & scikit-learn==1.3.2 (defaults to the Python running DC3)
pulse_emulator_python = ../env_312/bin/python
# Optional: defaults to 4-DC3EventGenerator/ArseneInterpolator/models
#PathToArseneModel = ../4-DC3EventGenerator/ArseneInterpolator/models
#ArseneModelSubdir = moriond
threshold = 110
save_traces = triggered
n_workers = 1
```

Run the Event Generator from the DC3 root using your normal system Python (if `pulse_emulator_python` is set, DC3 spawns a single persistent worker in that venv so the model is still loaded only once):
```bash
python3 4-DC3EventGenerator/SimpleDC3EventGenerator.py DebugLibraryArsene/DEBUG_dc3_config_Arsene.ini
```

### Parameters

| Parameter | Description |
|------------|-------------|
| `Interpolator` | Set to `ArseneEmulator` (or `Arsene`). |
| `pulse_emulator_python` | Optional path to the venv Python interpreter (relative to the `.ini` file or absolute). Defaults to `sys.executable`. |
| `PathToArseneModel` | Optional path to the models root directory (defaults to `ArseneInterpolator/models/`). |
| `ArseneModelSubdir` | Model subdirectory inside `PathToArseneModel` (default: `moriond`). |
| `ArseneTraceMode` | Output mode: `efield` (default, µV/m), `voltage` (µV), or `adc` (ADC counts). |
| `threshold` | Trigger threshold (µV/m, µV, or ADC depending on `ArseneTraceMode`). |
| `save_traces` | `False`, `triggered`, `nonzero`, or `all`. |

### Native Trace Windows & Sampling Rates

- **E-field (`ArseneEmulator`)**: `1024` samples at `500 MHz` (`dt = 2.00 ns`, `2.048 µs` window), band-limited to `[30, 250] MHz`, with `t_pre ≈ 550.0 ns` and `t_post ≈ 1496.0 ns` around the pulse peak.
- **Voltage / ADC (`DU_response_computation`)**:
  - When `ArseneEmulator` runs in `voltage`/`adc` mode, it evaluates `predict_voltage` directly at `500 MHz` (`1024` samples, `dt = 2.00 ns`, `t_pre ≈ 614.0 ns`, `t_post ≈ 1432.0 ns`).
  - When `AntennaResponse.py` processes a **`2 GHz` (`0.50 ns`)** (or any `fs_in >= 500 MHz`) ZHAireS/RM/FarSim E-field, it zero-pads the input to `n_in = round(fs_in * 2.048 µs)`, computes `rfft`, truncates to `fs_work = min(fs_in, fs_out)` (`513` bins up to `250 MHz` for `500 MHz` output, scaled by `fs_work / fs_in`), multiplies by the `[30, 250] MHz` antenna+electronics response at `fs_work`, and takes `irfft` to `1024` samples at `500 MHz` (`dt = 2.00 ns`, bit-for-bit identical to full-rate multiplication and `~2.35×` faster).
  - When `FarSimAntennaResponse.py` processes `ArseneEmulator`'s `500 MHz` E-field, it keeps `fs_ds = 500.0 MHz` (`1024` samples, `t_pre ≈ 606.0 ns`, `t_post ≈ 1440.0 ns`).

---

## 4. Server Files (E-field vs. Voltage / ADC Mode)

- **E-field mode (`trace_mode = "efield"`, default)**: **No files from CC-IN2P3 are required.** The trained `moriond` model files are already included under `models/moriond/`. Training datasets (`BASE_DATA_PATH`), ROOT files (`BASE_ROOT`), and galactic noise maps (`LFMAP_DIR`) are not needed.
- **Voltage / ADC mode (optional, for RF-chain conversion)**: `RFchain_computation` is pure Python (`numpy`/`scipy`) and **does not require `grandlib`**. It needs:
  1. [`RFchain_computation`](https://github.com/arsenefer/RFchain_computation) cloned into `4-DC3EventGenerator/ArseneInterpolator/DU_response_computation` (already ignored by DC3's `.gitignore`):
     ```bash
     cd 4-DC3EventGenerator/ArseneInterpolator
     git clone https://github.com/arsenefer/RFchain_computation DU_response_computation
     ```
  2. **S-parameter & antenna impedance files** from CC-IN2P3 (`/pbs/home/a/aferrier/WorkingDir/DU_response_computation/files/electronics2`):
     `balun_in_nut.s2p`, `MatchingNetworkX.s2p`, `MatchingNetworkY.s2p`, `MatchingNetworkZ.s2p`, `LNA-X.s2p`, `LNA-Y.s2p`, `LNA-Z.s2p`, `cable+Connector.s2p`, `feb+amfitler+biast.s2p`, `balun_before_ad.s2p`, `S_balun_AD.s1p`, `Z_ant_3.2m.csv`
  3. **Antenna effective-length (`leff`) maps** from CC-IN2P3 (`/sps/grand/snonis/antenna_leff_sim_nec5_2026`):
     `Light_GP300Antenna_EWarm_leff.npz`, `Light_GP300Antenna_SNarm_leff.npz`, `Light_GP300Antenna_Zarm_leff.npz`

  Copy only the required files from `cca.in2p3.fr` into `4-DC3EventGenerator/ArseneInterpolator/models/antenna/` (also gitignored in DC3), and install `uproot` in `env_312` (`pip install uproot`, imported by `DU_response_computation/apply_rfchain.py`):
  ```bash
  mkdir -p 4-DC3EventGenerator/ArseneInterpolator/models/antenna/electronics2
  scp <cc_user>@cca.in2p3.fr:/pbs/home/a/aferrier/WorkingDir/DU_response_computation/files/electronics2/{balun_in_nut.s2p,MatchingNetworkX.s2p,MatchingNetworkY.s2p,MatchingNetworkZ.s2p,LNA-X.s2p,LNA-Y.s2p,LNA-Z.s2p,cable+Connector.s2p,feb+amfitler+biast.s2p,balun_before_ad.s2p,S_balun_AD.s1p,Z_ant_3.2m.csv} \
    4-DC3EventGenerator/ArseneInterpolator/models/antenna/electronics2/
  scp <cc_user>@cca.in2p3.fr:/sps/grand/snonis/antenna_leff_sim_nec5_2026/Light_GP300Antenna_{EW,SN,Z}arm_leff.npz \
    4-DC3EventGenerator/ArseneInterpolator/models/antenna/
  ```

  Then update `source_path`, `source_path_leffs`, and `s_parameters_path` in [`models/antenna/RF_params_new_leffs.json`](models/antenna/RF_params_new_leffs.json) to point to your local `models/antenna` directory:
  ```json
  "source_path": "/path/to/DC3/4-DC3EventGenerator/ArseneInterpolator/models/antenna",
  "source_path_leffs": "/path/to/DC3/4-DC3EventGenerator/ArseneInterpolator/models/antenna",
  "s_parameters_path": "./electronics2",
  ```
