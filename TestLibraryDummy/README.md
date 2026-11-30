# DC3 Dummy Test Library

This directory contains a Dummy implementation of the DC3 Test Library.
Test libraries have **1,000 events** and are intended for testing the pipeline, sizing, and analysis tools.

Because `LibraryType = Dummy` is set in `Test_dc3_config_ZHAireS.ini`, Stage 2 (ZHAireS shower simulation) is skipped and Stage 3 computes parameterized $X_{\max}$ and `EmFraction` values before Stage 4 (`RadioMorphing2`).

## Usage

1. `python3 ../1-DC3FluxGenerator/SimpleFluxGenerator.py Test_dc3_config_ZHAireS.ini`
2. `python3 ../3-DC3XmaxGetter/SimpleXmaxGetter.py Test_dc3_config_ZHAireS.ini`
3. `python3 ../4-DC3EventGenerator/SimpleDC3EventGenerator.py Test_dc3_config_ZHAireS.ini`