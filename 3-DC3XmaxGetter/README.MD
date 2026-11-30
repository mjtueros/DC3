# DC3 Xmax Getter

Computes the shower maximum depth ($X_{\max}$), line-of-sight geometric distance to $X_{\max}$, and altitude above sea level for each shower in the flux database, writing the augmented dataset to an SQLite database.

## Usage

Run the script by passing the path to the `.ini` configuration file:

```bash
python3 SimpleXmaxGetter.py <config.ini>
```

**Example from repository root:**
```bash
python3 3-DC3XmaxGetter/SimpleXmaxGetter.py Example_dc3_config.ini
```

## Configuration

All configurable parameters (input SQLite database, output SQLite database, detector altitude, and plot display) are specified and explained under the `[XmaxGetter]` section of the `.ini` file.

If `OutputFile` already exists, the XmaxGetter asks before computing anything:

- `o` overwrites it. The old file is deleted once the input has been read.
- `a` appends to it the showers that are not in it yet (by `ShowerName`); the showers already there are kept as they are. It is only offered when the database was written with the same `InputFile`, `LibraryType`, `LibraryDir` (ZHAireS) and `detector_alt_km` (Dummy), which the XmaxGetter records in a `RunSettings` table (`Name`, `Value`). A flux database keeps its `ShowerNumber`s, so new showers whose number is already taken come from another flux database: the run then stops before writing anything.
- `e` exits without touching it.

The answer is read from the standard input, so it can also be piped in; with nothing to read (e.g. a batch job without input) the XmaxGetter exits.

## Plots

With `show_plots = True`, `SimpleXmaxGetter.py` displays the $X_{\max}$ distance/altitude vs.\ zenith plot (in `Dummy` mode) before processing, and the binned $X_{\max}$ vs.\ energy and non-electromagnetic fraction vs.\ energy plots after processing. Once processing succeeds (for both `show_plots = True` and `show_plots = False`), it saves the plots to the `figures/` subdirectory next to `OutputFile` with a `3-` prefix:

- `3-XmaxDistanceVsZenith.png` (`Dummy` mode)
- `3-XmaxVsEnergy.png`
- `3-NonEmFractionVsEnergy.png`

You can also regenerate `3-XmaxVsEnergy.png` from any database with `Xmax_g_cm2` using `SimpleXmaxPlot.py`:

```bash
python3 3-DC3XmaxGetter/SimpleXmaxPlot.py <DatabaseWithXmax.sqlite> [output.png]
```

---

## Core Physics Concepts

### 1. The Elongation Rate & Xmax (Dummy Mode)
In `Dummy` mode, slant depth of shower maximum ($X_{\max}$) uses the RadioMorphing2 / Sibyll 2.3 parameterization (Chiche et al., *Astropart. Phys.* 184 (2027) 103291, `XmaxAndAtmosphere.xmax_param`):
* **Proton**: $\langle X_{\max}\rangle = 57.4 \log_{10}(E_{\mathrm{TeV}}) + 421.9\;\mathrm{g/cm^2}$, with Gaussian fluctuations $\sigma = 66.5 + 2.84\,E_{\mathrm{EeV}}^{-0.48}\;\mathrm{g/cm^2}$ (when `fluctuations = True`, default).
* **Iron**: $\langle X_{\max}\rangle = 65.2 \log_{10}(E_{\mathrm{TeV}}) + 270.6\;\mathrm{g/cm^2}$, with Gaussian fluctuations $\sigma = 20.9 + 3.67\,E_{\mathrm{EeV}}^{-0.21}\;\mathrm{g/cm^2}$ (when `fluctuations = True`, default).

The electromagnetic energy fraction (`EmFraction`) in `Dummy` mode is estimated from the Heitler-Matthews model (Matthews, *Astropart. Phys.* 22 (2005) 387–397): $f_{\mathrm{EM}} = 1 - (E / (A \cdot 20\,\mathrm{GeV}))^{-0.15}$ ($A = 1$ for Proton, $56$ for Iron), with empirical Gaussian fluctuations ($\sigma = 0.035$ for Proton, $\sigma = 0.012$ for Iron, clipped to $[0, 1]$) controlled by `fluctuations` (and reproducible via `XmaxSeed`).

### 2. The Linsley 5-Layer Atmosphere
To model atmospheric density along the track, the tool uses the standard Linsley parameterization. It models the atmosphere as 5 piecewise shells (Troposphere, Stratosphere, etc.), each with a distinct scale height and density profile.

### 3. Curved-Earth Propagation & Brent's Method
For highly inclined showers ($>70^\circ$), flat-earth approximations fail. The script integrates Linsley atmospheric density along the geometrical chord over a spherical Earth until the accumulated slant depth matches the physical $X_{\max}$ target, using 1D root-finding (Brent's method).
