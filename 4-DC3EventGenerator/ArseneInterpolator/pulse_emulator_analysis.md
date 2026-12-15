# `pulse_emulator` Analysis & Improvement Notes

Analysis of the external E-field surrogate package at `4-DC3EventGenerator/ArseneInterpolator/pulse_emulator/`, focusing on the DC3 inference/generation path in [`surrogate/inference.py`](pulse_emulator/src/pulse_emulator/surrogate/inference.py), [`surrogate/models.py`](pulse_emulator/src/pulse_emulator/surrogate/models.py), [`data/input_formating.py`](pulse_emulator/src/pulse_emulator/data/input_formating.py), [`utils.py`](pulse_emulator/src/pulse_emulator/utils.py), and [`_rfchain.py`](pulse_emulator/src/pulse_emulator/_rfchain.py).

---

## 1. Architecture & Consistency

- **Clean optional RF-chain bridge**: `_rfchain.py:1-41` isolates the external `apply_rfchain` dependency with lazy error stubs so E-field emulation works standalone without `apply_rfchain`.
- **Coordinate & polarization conventions**:
  - `make_input_array` (`data/input_formating.py:124-131`) computes `k = -sph2cart(zenith, azimuth)` and `kxB, kxkxB` via `compute_kxB_kxkxB`, then `omega, eta, l` via `compute_l_omega_eta(Xa, Xs, k, kxB, kxkxB)`.
  - `predict_voltage` (`surrogate/inference.py:381-411`) predicts the scalar $E_{\mathbf{k}\times\mathbf{B}}$ trace via `pred_trace_kxB` and projects it onto 3D Cartesian E-field using `kxB` (`efield_fft = pred_kxB_fft * kxB`). This is consistent with the single-polarization $\mathbf{k}\times\mathbf{B}$ surrogate formulation.
- **Batched posterior contraction**: `to_voltage_batched` (`surrogate/inference.py:449-478`) builds `full_response` once for all `M` posterior samples and contracts `(n_ant, M, 3, n_freq)` against `(n_ant, 3, 3, n_freq)` in one `einsum`.
- **Sampling-rate invariant `irfft` scaling**: `pred_trace_kxB` (`surrogate/inference.py:355-356`) multiplies the spectrum by `(fs / 2e3)` before `np.fft.irfft(..., n=n_time)`, compensating for `irfft`'s `1 / n_time` normalization relative to the 2 GHz training rate.

---

## 2. Bugs, Inconsistencies & Edge Cases

1. **Missing `torch.no_grad()` and `model.eval()` during inference** (`surrogate/inference.py:233-241`, `utils.py:616`)
   - `get_preds_abc` calls `model(params)` without `with torch.no_grad():`, so PyTorch builds an autograd graph during inference unless the caller wraps it. `load_model` also does not call `model.eval()`.
2. **`n_eff` / `omega_cr` in `make_input_array` hardcodes `Xs[0]`** (`data/input_formating.py:162-166`)
   - `Xs_row = np.array([values['xmax_pos_x'][0], values['xmax_pos_y'][0], values['xmax_pos_z'][0]])` uses only the first row's `Xmax` for `ZHSEffectiveRefractionIndexvect(Xs_row, Xa)`, whereas `omega, eta, l` (`lines 137-138`) use the full per-row `Xs` array. Multi-event batches with differing `Xmax` will silently get the wrong `n_eff` and `omega_cr`.
3. **`np.clip` on `torch.Tensor` in `compute_l_omega_eta`** (`data/input_formating.py:69`)
   - `omega = met.arccos(np.clip((k * ka).sum(axis=-1), -1.0, 1.0))` calls `np.clip` even when `Xa` is a `torch.Tensor` (`met = torch`), which breaks on GPU tensors.
4. **Dead `predict_gated` check in `get_preds_abc`** (`surrogate/inference.py:221-222`)
   - Checks `if hasattr(model, "predict_gated"): return model.predict_gated(params)`, but `MLPClassifierGated` (`surrogate/models.py:797-874`) defines `postprocess_outputs`, not `predict_gated`.
5. **`MLPClassifierGated.__init__` ignores `proba_eps`** (`surrogate/models.py:814, 832`)
   - Accepts `proba_eps: float = 1e-4` as an argument, then overwrites it with `self.proba_eps = 0`.
6. **Gated-out antennas still run full FFT/RF-chain work** (`surrogate/models.py:873`, `surrogate/inference.py:353-422`)
   - Low-probability antennas (`proba < 0.2`) have `a, b, c` set to `-np.inf`, which clips `exponant` to `-700` (`exp(-700) ≈ 1e-304`, not exact `0.0`) and still runs `irfft`, `make_full_response_matrix`, `einsum`, and `irfft` on all gated-out antennas.
7. **Unneeded `irfft` in `pred_trace_kxB` when called from `predict_voltage`** (`surrogate/inference.py:356, 381-406`)
   - `predict_voltage` discards the time-domain E-field (`_, pred_kxB_fft = kxB_result`), yet `pred_trace_kxB` unconditionally computes `np.fft.irfft(fourrier_signal, n=n_time)` for every antenna.
8. **Hardcoded site constants in `utils.py`** (`utils.py:24, 32-34`)
   - `altitude = 1264`, `B_dec = 0.`, and `B_inc = np.pi/2. + 1.0609856522873529` are module-level GP300/Dunhuang constants.
9. **Example script loads `model_last.pth` instead of `model_best.pth`** (`scripts/generation_example.py:121`)
   - `utils.py:554-556` explicitly warns that `model_last.pth` can drift on NLL-trained models and defaults `load_model(..., checkpoint='best')`, whereas `generation_example.py` loads `model_last.pth`.

---

## 3. Concrete Improvements

1. **Inference correctness & speed**:
   - Wrap `model(params)` / `ts(params)` in `with torch.no_grad():` in `get_preds_abc` and call `model.eval()` in `load_model`.
   - Add `compute_td=True` to `pred_trace_kxB` and pass `compute_td=False` from `predict_voltage` to skip the unused E-field `irfft`.
   - Short-circuit gated-out antennas (`proba < 0.2`) before `pred_trace_kxB` spectral synthesis and `to_voltage`, returning exact `0.0` for those antennas.
2. **Multi-event & tensor safety**:
   - Use per-row `Xs` (or check `np.allclose` like `zenith`) for `n_eff` in `make_input_array`.
   - Replace `np.clip` with `met.clip` / `torch.clamp` in `compute_l_omega_eta`.
   - Honor `self.proba_eps = proba_eps` in `MLPClassifierGated.__init__`.
