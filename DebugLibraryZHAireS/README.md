# DC3 ZHAireS Debug Library

This directory contains a ZHAireS implementation of the DC3 Debug Library. 
It is intended to be used with the DC3 framework to test the shower input generator.

Its only 8 events in the shower library and 16 in the event library (reuse is set to 2 on purpose to test this functionality)

## Usage

The outputs are already provided in the repo. Should you want to generate your own, you can:

1 Create a new directory
2 Copy the ini file there
3 Adapt the ini file accordingly
4 Run the DC3 chain with it

python ../1-DC3FluxGenerator/SimpleFluxGenerator.py DEBUG_dc3_config_ZHAireS.ini

python ../2-DC3ShowerInputGenerator/SimpleAiresShowerInputGenerator.py DEBUG_dc3_config_ZHAireS.ini

python ../3-DC3XmaxGetter/SimpleXmaxGetter.py DEBUG_dc3_config_ZHAireS.ini 

python ../4-DC3EventGenerator/SimpleDC3EventGenerator.py DEBUG_dc3_config_ZHAireS.ini

python ../5-DC3EventEfieldInputGenerator/SimpleDC3ZHAireSEventEfieldInputGenerator.py DEBUG_dc3_config_ZHAireS.ini


To regenerate the Showers and their input files, you will have to have ZHAireS properly installed in your system, of course.


For your comfort, if you want to copy only the sry files needed for step 3, you can do 

```bash
rsync -avm --include="*/" --include="*.sry" --exclude="*" /path/to/source_library/ /path/to/destination/
rsync -avm --include="*/" --include="*.sry" --exclude="*" /home/mjtueros/GRAND/DC3/DEBUGLibrary/Outbox/ ./DEBUGShowerLibrary/
```

## Voltage and ADC Traces (Antenna + RF-Chain Response)

To generate simulated voltage (`a*.voltage.trace`, in $\mu\mathrm{V}$) and ADC (`a*.adc.trace`, in ADC counts) files from the ZHAireS E-field traces in `DEBUGEventLibrary/`:

```bash
python3 ../4-DC3EventGenerator/AntennaResponse.py ./DEBUGEventLibrary
```

You can then run `SimpleDC3EventGenerator.py` in `Voltage` or `ADC` mode using the dedicated configs (`threshold = 7141.11` $\mu\mathrm{V}$ is the voltage equivalent of `65` ADC counts for $\pm 0.9\,\mathrm{V}$ / 8192):

```bash
python3 ../4-DC3EventGenerator/SimpleDC3EventGenerator.py DEBUG_dc3_config_ZHAireS_Voltage.ini
python3 ../4-DC3EventGenerator/SimpleDC3EventGenerator.py DEBUG_dc3_config_ZHAireS_ADC.ini
```

Both `SimpleEventTraceViewer.py` and `SimpleEventViewer.py` automatically detect `TraceMode` from `RunSettings` and load `a*.trace`, `a*.voltage.trace`, or `a*.adc.trace` accordingly.


