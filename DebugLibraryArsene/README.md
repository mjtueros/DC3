# DC3 Arsene Emulator Debug Library

Debug library for testing `ArseneEmulator` (`4-DC3EventGenerator/ArseneInterpolator`) on the 8-shower / 16-event DC3 debug set across `Efield`, `Voltage`, and `ADC` modes.

## Prerequisites

See [`4-DC3EventGenerator/ArseneInterpolator/README.md`](../4-DC3EventGenerator/ArseneInterpolator/README.md) for setting up `pulse_emulator`, `DU_response_computation`, `env_312`, and the `models/antenna/` files.

## Running Event Generation

From inside `DebugLibraryArsene/` (or passing the path from the DC3 root):

```bash
# E-field mode (threshold = 110 uV/m)
python3 ../4-DC3EventGenerator/SimpleDC3EventGenerator.py DEBUG_dc3_config_Arsene.ini

# Voltage mode (threshold = 7141.11 uV, equivalent to 65 ADC counts)
python3 ../4-DC3EventGenerator/SimpleDC3EventGenerator.py DEBUG_dc3_config_Arsene_Voltage.ini

# ADC mode (threshold = 65 ADC counts)
python3 ../4-DC3EventGenerator/SimpleDC3EventGenerator.py DEBUG_dc3_config_Arsene_ADC.ini
```

## ZHAireS Voltage / ADC Reference Traces

To convert the ZHAireS `a*.trace` files in `DEBUGEventLibrary/` into `a*.voltage.trace` and `a*.adc.trace`:

```bash
python3 ../4-DC3EventGenerator/AntennaResponse.py ./DEBUGEventLibrary
```

## Interactive Viewing and Plots

- View events and overlay `ArseneEmulator` vs. ZHAireS traces:
  ```bash
  python3 ../4-DC3EventGenerator/SimpleEventTraceViewer.py DEBUGTriggeredEvents.sqlite ./DEBUGEventLibrary
  ```
- Generate comparison plots against ZHAireS:
  ```bash
  python3 ../EstimatorsComparison/CompareEstimatedvsZHAireS.py DEBUGTriggeredEvents.sqlite ./DEBUGEventLibrary
  ```
