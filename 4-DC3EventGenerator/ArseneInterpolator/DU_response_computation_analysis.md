# `DU_response_computation` Analysis & Improvement Notes

Analysis of the external RF chain package at `4-DC3EventGenerator/ArseneInterpolator/DU_response_computation/` (cloned from `arsenefer/RFchain_computation`), primarily [`apply_rfchain.py`](DU_response_computation/apply_rfchain.py) and [`make_input.py`](DU_response_computation/make_input.py).

---

## 1. Consistency & Core Physics

The core signal-chain math is internally consistent:

- **Angle & `leff` axis ordering**: Both `open_gp300` (`make_input.py:98-147`) and `open_horizon` (`make_input.py:39-95`) store `leff_theta_reim` and `leff_phi_reim` with shape `(freq, phi, theta)`. `get_leff` (`apply_rfchain.py:225-289`) calls `.swapaxes(0, 2)` to reorder to `(theta, phi, freq)`, matching the `(t.theta, t.phi)` grid passed to `scipy.interpolate.interpn`, and then interpolates along `axis=1` (`freq`).
- **Spherical-to-Cartesian projection**: `get_leff` (`apply_rfchain.py:280-288`) uses standard orthonormal spherical unit vectors matching `cart2sph` / `sph2cart` (`apply_rfchain.py:21-38`).
- **RF chain ABCD cascade**: `s_file_2_abcd` (`apply_rfchain.py:343-412`), `total_abcd_matrix` (`apply_rfchain.py:415-421`), and `abcd_2_tf` (`apply_rfchain.py:424-428`) correctly denormalize 50 Ω S-parameters, cascade the 2-port matrices, compute `Z_in` terminated by `Z_load`, apply the antenna voltage divider $Z_{\text{in}} / (Z_{\text{ant}} + Z_{\text{in}})$, and invert the ABCD matrix to obtain $V_{\text{out}} / V_{\text{oc}}$.
- **Spectral resampling in `efield_2_voltage`** (`apply_rfchain.py:502-533`): Computing `m = int((vout_f.shape[-1] - 1) * 2 * ratio)` and returning `sp.fft.irfft(vout_f, m) * ratio` properly preserves time-domain voltage amplitude when downsampling (e.g. 2 GHz → 500 MHz), provided `tf` is band-limited below `target_rate / 2` and the input trace has an even number of samples.

---

## 2. Bugs, Inconsistencies & Edge Cases (Upstream Candidates)

1. **Unconditional & duplicate `import uproot`** (`apply_rfchain.py:2, 7`)
   - `uproot` is imported twice at module top level even though it is only used in `open_event_root` (`apply_rfchain.py:69`). Environments running E-field → voltage → ADC conversion without ROOT dependencies fail on import unless `uproot` is stubbed.
2. **Mandatory unused `params_RF['altitude']`** (`make_input.py:151`)
   - `load_input_params_from_dict` raises `KeyError: 'altitude'` on parameter dictionaries (such as `RF_params_new_leffs.json`) that omit `altitude`, even though `altitude` is never used inside the function (only returned in the 16-tuple).
3. **`interpol_at_new_x` docstring vs. behavior mismatch** (`apply_rfchain.py:292-308`)
   - Docstring states values outside `a_x` are set to zero, whereas `np.interp` clamps to endpoint values (intentional to avoid `0/0` in `s2abcd`, as noted in the inline comment).
4. **S-parameter interpolation in `Re/Im` instead of magnitude / unwrapped phase** (`apply_rfchain.py:371-382`)
   - `s_from_mag_angle` and `s_from_DB_angle` convert to `Re + j*Im` before calling `np.interp`. For components with rapid phase rotation (e.g., cables), linear interpolation in Cartesian `Re/Im` between sparse frequency points causes chord-shortening attenuation and phase error.
   - Lines `386-404` also cast real magnitude and angle columns to `np.complex128` unnecessarily before `np.cos`/`np.sin`.
5. **No periodic wrap on `phi` in `get_leff`** (`apply_rfchain.py:254-271`)
   - GP300 `.npz` files cover `phi = 0..360°`, so `phi % (2*pi)` works. If a horizon table ends at e.g. `355°` without a `360°` row, `interpn(..., bounds_error=False, fill_value=0)` silently zeros out azimuths in `(355°, 360°)`.
6. **Odd `N_samples` assumption in `efield_2_voltage`** (`apply_rfchain.py:529`)
   - `m = int((vout_f.shape[-1] - 1) * 2 * ratio)` assumes `N_samples` is even; for odd-length input traces `m` is off by 1 sample.
7. **ADC upper saturation boundary in `voltage_to_adc`** (`apply_rfchain.py:546-553`)
   - Clipping to `[-0.9, 0.9]` with `adc_bins = 0.9 / 8192` maps `+0.9 V` to `+8192`, which fits in `np.int16` (`[-32768, 32767]`) but exceeds a signed 14-bit ADC maximum (`+8191`) by 1 LSB.
8. **Minor cleanups & typos**
   - `percieved_theta_phi` typo in function and variable names (`apply_rfchain.py:203`).
   - Pre-computed `tf` uses `interp1d(..., fill_value=0.0)` (`make_input.py:176`) while `smap_2_tf` clamps via `np.interp`.
   - Dead/redundant statements (`xy_denorm_factor = xy_denorm_factor`, `Z_load = Z_load`, unused `nb_freqs`).

---

## 3. Performance & DC3 Step $\delta$ Optimization Opportunities

1. **Eliminate redundant `(theta, phi)` & frequency interpolation in `get_leff`**
   - **Plane-wave deduplication**: Under DC3's plane-wave approximation, all antennas in an event share the same `(theta_du, phi_du)`. Calling `make_full_response_matrix` once per event `(1, 3, 3, n_freqs)` instead of once per antenna avoids repeating `interpn` + `interp1d` across every antenna.
   - **Direct bilinear lookup on uniform `1° × 1°` grid**: Replacing `scipy.interpolate.interpn` with direct integer-index bilinear interpolation (`floor`, fractional weights, 4-corner gather) removes `interpn` setup/validation overhead.
   - **Pre-interpolate `leff` onto `in_freqs` once at initialization**: Avoids running `interp1d` along frequency on every call when `duration` and `input_sampling_freq` are fixed.
2. **Speed up `.npz` loading in `open_gp300`** (`make_input.py:119-135`)
   - `open_gp300` computes `np.abs(...)` and `np.angle(..., deg=True)` on all three `(221, 361, 91)` complex arrays even though `get_leff` never reads `leff_theta`, `leff_phi`, `phase_theta`, or `phase_phi`.
   - Caching the `leff` tables as uncompressed `.npy` (memory-mappable with `mmap_mode="r"`) or `complex64` restricted to the active `[30, 250] MHz` band would cut multi-second `.npz` decompression at startup.
3. **Restrict `einsum` in `efield_2_voltage` to the active passband** (`apply_rfchain.py:524-531`)
   - When downsampling to `target_rate = 500 MHz`, `irfft(vout_f, m)` only uses frequency bins `0 .. m//2` (up to 250 MHz), and `tf` is zero outside `[30, 250] MHz`. Running `np.einsum` only on the active `[f_min_idx : f_max_idx]` slice reduces the complex matrix-vector work by ~4–5×.
