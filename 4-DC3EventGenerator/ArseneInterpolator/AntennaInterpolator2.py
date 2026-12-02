"""
In-memory Arsene pulse_emulator wrapper for DC3 Event Generator.

Provides the same interface as ``RadioMorphinInterpolator/AntennaInterpolator2.py``
(``InitInterpolator``, ``AntennaInterpolator``, ``TriggeredAntennas``) backed by
the ``pulse_emulator`` neural surrogate in ``./pulse_emulator``.

Supports running either in-process (when ``python_executable`` is ``None`` or
matches ``sys.executable``) or via a persistent worker subprocess in a dedicated
virtual environment (e.g. ``env_312/bin/python``) so ``torch`` and
``scikit-learn==1.3.2`` stay isolated from the system Python.
"""

import atexit
import json
import os
import pickle
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, lfilter

_HERE = Path(__file__).resolve().parent
_PULSE_EMULATOR_SRC = _HERE / "pulse_emulator" / "src"
_DU_RESPONSE_DIR = _HERE / "DU_response_computation"

VALID_TRACE_MODES = ("efield", "voltage", "adc")

# Loss names that imply an uncertainty head (see pulse_emulator/scripts/train/train_models.py).
_COVAR_HEAD_LOSSES = {"hetero_nll_cov", "covariance_nll"}
_VAR_HEAD_LOSSES = {"hetero_nll", "heteroscedastic_nll"}

# Features that make_input_array derives itself from the raw event/antenna quantities.
_DERIVED_FEATURES = {
    "omega",
    "eta",
    "l",
    "sin_eta",
    "cos_eta",
    "sin_azimuth",
    "cos_azimuth",
    "n_eff",
    "omega_cr",
    "El",
}

_ENTRY_KEYS = {
    "zenith": "theta",
    "azimuth": "phi",
    "energy_em": "eem",
    "energy_primary": "energy_primary",
    "xmax_pos_x": "xmax_pos_x",
    "xmax_pos_y": "xmax_pos_y",
    "xmax_pos_z": "xmax_pos_z",
}


def _ensure_pulse_emulator_imports(need_rfchain: bool = False):
    """Lazy-import torch, joblib, and pulse_emulator (only needed in the runtime Python)."""
    if _PULSE_EMULATOR_SRC.is_dir() and str(_PULSE_EMULATOR_SRC) not in sys.path:
        sys.path.insert(0, str(_PULSE_EMULATOR_SRC))
    if need_rfchain and _DU_RESPONSE_DIR.is_dir() and str(_DU_RESPONSE_DIR) not in sys.path:
        sys.path.insert(0, str(_DU_RESPONSE_DIR))

    import joblib
    import torch
    from pulse_emulator.data.input_formating import event_swf_time, make_input_array
    from pulse_emulator.surrogate.inference import pred_trace_kxB, predict_voltage
    from pulse_emulator.surrogate.models import (
        COVAR_PARAM_DEFAULT,
        MLP_metamodel,
        MLPClassifierGated,
        infer_head_arch,
        remap_legacy_head_keys,
    )

    mods = {
        "joblib": joblib,
        "torch": torch,
        "event_swf_time": event_swf_time,
        "make_input_array": make_input_array,
        "pred_trace_kxB": pred_trace_kxB,
        "predict_voltage": predict_voltage,
        "COVAR_PARAM_DEFAULT": COVAR_PARAM_DEFAULT,
        "MLP_metamodel": MLP_metamodel,
        "MLPClassifierGated": MLPClassifierGated,
        "infer_head_arch": infer_head_arch,
        "remap_legacy_head_keys": remap_legacy_head_keys,
    }
    if need_rfchain:
        from make_input import load_input_params_from_dict
        mods["load_input_params_from_dict"] = load_input_params_from_dict
    return mods


def _infer_archi_from_state_dict(state_dict: Dict[str, Any], infer_head_arch) -> Dict[str, Any]:
    """Infer MLP architecture parameters from checkpoint weight shapes."""
    head_arch = infer_head_arch(state_dict)
    n_outputs = int(state_dict["fout.weight"].shape[0])
    inferred: Dict[str, Any] = {
        "input_size": int(state_dict["fc1.weight"].shape[1]),
        "hidden_size": int(state_dict["fc1.weight"].shape[0]),
        "n_layers": len({k.split(".")[1] for k in state_dict if k.startswith("hidden.")}),
        "output_size": n_outputs,
        "var_head": False,
        "covar_head": False,
    }
    if head_arch is not None:
        head_out, head_hidden, head_layer_norm = head_arch
        inferred["covar_head"] = head_out == n_outputs * (n_outputs + 1) // 2
        inferred["var_head"] = not inferred["covar_head"]
        inferred["var_head_hidden"] = head_hidden
        inferred["var_head_layer_norm"] = head_layer_norm
    return inferred


def _build_model(model_cfg: Dict[str, Any], state_dict: Dict[str, Any], mods: Dict[str, Any]):
    """Construct ``MLP_metamodel`` from model config with state-dict fallbacks."""
    cfg_model = model_cfg["model"]
    cfg_data = model_cfg["data"]
    loss = model_cfg.get("training", {}).get("loss")
    inferred = _infer_archi_from_state_dict(state_dict, mods["infer_head_arch"])

    def pick(present: bool, val: Any, name: str, default: Any = None) -> Any:
        return val if present else inferred.get(name, default)

    inputs = cfg_data.get("inputs", [])
    output_size = (
        len(cfg_data["outputs"])
        if "outputs" in cfg_data
        else pick(False, None, "output_size")
    )

    if loss in _COVAR_HEAD_LOSSES:
        covar_head, var_head = True, False
    elif loss in _VAR_HEAD_LOSSES:
        covar_head, var_head = False, True
    else:
        covar_head = pick(False, None, "covar_head")
        var_head = pick(False, None, "var_head")

    activation = pick("activation" in cfg_model, cfg_model.get("activation"), "activation", "relu")
    return mods["MLP_metamodel"](
        inputs=inputs,
        var_head=var_head,
        covar_head=covar_head,
        n_layers=pick("n_layers" in cfg_model, cfg_model.get("n_layers"), "n_layers"),
        skip_connection=pick("skip_connection" in cfg_model, cfg_model.get("skip_connection"), "skip_connection", 0),
        hidden_size=pick("hidden_size" in cfg_model, cfg_model.get("hidden_size"), "hidden_size"),
        activation=activation,
        dropout=pick("dropout" in cfg_model, cfg_model.get("dropout"), "dropout", 0.0),
        input_size=len(inputs) if inputs else inferred["input_size"],
        output_size=output_size,
        covar_param=pick("covar_param" in cfg_model, cfg_model.get("covar_param"), "covar_param", mods["COVAR_PARAM_DEFAULT"]),
        var_head_hidden=pick("var_head_hidden" in cfg_model, cfg_model.get("var_head_hidden"), "var_head_hidden", None),
        var_head_activation=pick("var_head_activation" in cfg_model, cfg_model.get("var_head_activation"), "var_head_activation", activation),
        var_head_dropout=pick("var_head_dropout" in cfg_model, cfg_model.get("var_head_dropout"), "var_head_dropout", 0.0),
        var_head_layer_norm=pick("var_head_layer_norm" in cfg_model, cfg_model.get("var_head_layer_norm"), "var_head_layer_norm", False),
    )


def _build_model_entries(
    entries: Dict[str, float],
    antenna_pos: np.ndarray,
    config_inputs: List[str],
) -> Dict[str, np.ndarray]:
    """Build the per-antenna ``values`` dict expected by ``make_input_array``."""
    n_ants = antenna_pos.shape[0]
    per_ant = lambda v: np.full(n_ants, v, dtype=float)

    values: Dict[str, np.ndarray] = {
        "zenith": per_ant(entries["theta"]),
        "azimuth": per_ant(entries["phi"]),
        "xmax_pos_x": per_ant(entries["xmax_pos_x"]),
        "xmax_pos_y": per_ant(entries["xmax_pos_y"]),
        "xmax_pos_z": per_ant(entries["xmax_pos_z"]),
        "du_pos_x": antenna_pos[:, 0],
        "du_pos_y": antenna_pos[:, 1],
        "du_pos_z": antenna_pos[:, 2],
    }
    needed = set(config_inputs)
    if "El" in needed:
        needed.add("energy_primary")
    for feature in needed - _DERIVED_FEATURES:
        if feature in values:
            continue
        if feature not in _ENTRY_KEYS:
            raise ValueError(f"Model input '{feature}' is not supported by ArseneEmulator.")
        key = _ENTRY_KEYS[feature]
        if key not in entries:
            raise ValueError(f"Model input '{feature}' requires entries['{key}'], which was not provided.")
        values[feature] = per_ant(entries[key])
    return values


def _send_msg(stream, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=4)
    stream.write(struct.pack(">Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _recv_msg(stream) -> Any:
    header = stream.read(8)
    if not header or len(header) < 8:
        raise EOFError("ArseneEmulator worker stream closed unexpectedly.")
    (length,) = struct.unpack(">Q", header)
    data = stream.read(length)
    if len(data) < length:
        raise EOFError("ArseneEmulator worker stream truncated.")
    return pickle.loads(data)


def _init_inprocess(
    model_root: Path,
    model_subdir: str,
    trace_mode: str,
) -> Dict[str, Any]:
    need_rfchain = trace_mode in ("voltage", "adc")
    mods = _ensure_pulse_emulator_imports(need_rfchain=need_rfchain)
    torch = mods["torch"]
    joblib = mods["joblib"]
    if os.environ.get("OMP_NUM_THREADS") == "1":
        torch.set_num_threads(1)

    model_dir = model_root / model_subdir
    if not model_dir.is_dir():
        raise FileNotFoundError(f"ArseneEmulator model directory not found: '{model_dir}'")

    state_dict = torch.load(model_dir / "model_last.pth", map_location=torch.device("cpu"))
    with open(model_dir / "config.json", "r") as f:
        model_cfg = json.load(f)

    state_dict, _ = mods["remap_legacy_head_keys"](state_dict)
    state_dict.pop("skip_connection", None)

    model = _build_model(model_cfg, state_dict, mods)
    model.load_state_dict(state_dict)
    model.to("cpu")
    model.device = "cpu"
    model.eval()

    clsf = joblib.load(model_dir / "hist_gbdt.joblib")
    if clsf.__class__.__name__ == "HistGradientBoostingClassifier" and not hasattr(clsf, "_preprocessor"):
        clsf._preprocessor = None

    rf_chain = None
    if need_rfchain:
        rf_params_file = model_root / "antenna" / "RF_params_new_leffs.json"
        if not rf_params_file.is_file():
            raise FileNotFoundError(f"RF params file not found: '{rf_params_file}'")
        with open(rf_params_file, "r") as f:
            params_rf = json.load(f)
        ant_dir = str(rf_params_file.parent)
        if not os.path.isdir(params_rf.get("source_path", "")):
            params_rf["source_path"] = ant_dir
        if not os.path.isdir(params_rf.get("source_path_leffs", "")):
            params_rf["source_path_leffs"] = ant_dir
        params_rf["s_parameters_path"] = "./electronics2"
        params_rf["input_sampling_freq"] = params_rf["out_sampling_freq"]
        params_rf.setdefault("altitude", 1231)
        rf_loaded = mods["load_input_params_from_dict"](params_rf)
        tf, t_sn, t_ew, t_z = rf_loaded[-4:]
        rf_chain = {
            "tf": tf,
            "t_sn": t_sn,
            "t_ew": t_ew,
            "t_z": t_z,
        }

    return {
        "mode": "inprocess",
        "model": mods["MLPClassifierGated"](model, clsf),
        "config": model_cfg,
        "mods": mods,
        "rf_chain": rf_chain,
        "model_dir": str(model_dir),
        "trace_mode": trace_mode,
        "fs_mhz": 500.0,
        "duration_us": 2.048,
    }


def _run_inprocess(
    emulator: Dict[str, Any],
    entries: Dict[str, float],
    AntennaPositions: np.ndarray,
) -> np.ndarray:
    model = emulator["model"]
    model_cfg = emulator["config"]
    mods = emulator["mods"]
    fs_mhz = emulator["fs_mhz"]
    duration_us = emulator["duration_us"]
    n_time = int(fs_mhz * duration_us)
    dt_ns = 1000.0 / fs_mhz
    t_ns = np.arange(n_time, dtype=float) * dt_ns

    n_ants = len(AntennaPositions)
    traces = np.zeros((n_ants, 4, n_time), dtype=float)

    # Align local [0, 2046] ns window (pulse peak at 550 ns) to core-relative ZHAireS time:
    # the shower core travels at c (n=1), while the radio wavefront travels at c / n_eff.
    xs = np.array([entries["xmax_pos_x"], entries["xmax_pos_y"], entries["xmax_pos_z"]], dtype=float)
    x_core = np.array([0.0, 0.0, entries["altitude"]], dtype=float)
    t_core_us = float(np.linalg.norm(xs - x_core)) / 299.792458
    t0_ns = (mods["event_swf_time"](xs, AntennaPositions) - t_core_us) * 1000.0
    traces[:, 0, :] = t_ns[None, :] + (t0_ns[:, None] - 550.0)

    values = _build_model_entries(entries, AntennaPositions, model_cfg["data"]["inputs"])
    input_arr, (_, kxB, _) = mods["make_input_array"](values, model_cfg["data"]["inputs"])

    valid = model.classifier.predict_proba(input_arr)
    mask = valid[:, 1] > 0.2

    if np.any(mask):
        trace_mode = emulator["trace_mode"]
        if trace_mode in ("voltage", "adc"):
            rf = emulator["rf_chain"]
            v_valid = mods["predict_voltage"](
                input_arr[mask],
                kxB,
                AntennaPositions[mask],
                xs,
                model.mlp_model,
                fs_mhz,
                rf["t_sn"],
                rf["t_ew"],
                rf["t_z"],
                rf["tf"],
                muV=True,
            )
            if trace_mode == "adc":
                v_valid = np.round(v_valid / (0.9 * 1e6) * 8192)
            traces[mask, 1:, :] = v_valid
        else:
            pred_kxB_valid, _ = mods["pred_trace_kxB"](
                model.mlp_model, input_arr[mask], fs=fs_mhz, duration=duration_us
            )
            if kxB.ndim == 1:
                preds_3d_valid = pred_kxB_valid[:, None, :] * kxB[None, :, None]
            else:
                preds_3d_valid = pred_kxB_valid[:, None, :] * kxB[mask][:, :, None]
            traces[mask, 1:, :] = np.real(preds_3d_valid)

    return traces


def CloseInterpolator(emulator: Optional[Dict[str, Any]]) -> None:
    """Shut down the persistent worker subprocess if one was started."""
    if not emulator or emulator.get("mode") != "worker":
        return
    proc = emulator.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            _send_msg(proc.stdin, None)
            proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    emulator["proc"] = None


def InitInterpolator(
    ModelPath: Optional[str] = None,
    model_subdir: str = "moriond",
    trace_mode: str = "efield",
    python_executable: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load the ``pulse_emulator`` neural surrogate and classifier into memory once.

    If ``python_executable`` is provided and differs from ``sys.executable``,
    starts a persistent worker process under that interpreter so the model is
    still loaded only once for the entire DC3 run.
    """
    if trace_mode not in VALID_TRACE_MODES:
        raise ValueError(f"Invalid trace_mode '{trace_mode}'. Must be one of {VALID_TRACE_MODES}.")

    model_root = _HERE / "models" if ModelPath is None else Path(os.path.expanduser(ModelPath))

    use_worker = (
        python_executable is not None
        and os.path.abspath(python_executable) != os.path.abspath(sys.executable)
    )
    if not use_worker:
        return _init_inprocess(model_root, model_subdir, trace_mode)

    if not os.path.isfile(python_executable):
        raise FileNotFoundError(f"pulse_emulator_python not found: '{python_executable}'")

    proc = subprocess.Popen(
        [str(python_executable), __file__, "--worker", str(model_root), model_subdir, trace_mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        ready = _recv_msg(proc.stdout)
    except EOFError as exc:
        proc.wait()
        raise RuntimeError(
            f"ArseneEmulator worker failed to start with '{python_executable}' (exit {proc.returncode})."
        ) from exc

    if ready.get("status") != "ok":
        proc.kill()
        raise RuntimeError(f"ArseneEmulator worker error: {ready.get('error')}")

    emulator = {
        "mode": "worker",
        "proc": proc,
        "model_dir": ready["model_dir"],
        "trace_mode": trace_mode,
    }
    atexit.register(CloseInterpolator, emulator)
    return emulator


def AntennaInterpolator(
    emulator: Dict[str, Any],
    Primary: str,
    Energy: float,
    Zenith: float,
    Azimuth: float,
    Altitude: float,
    Fluctuations: bool,
    AntennaPositions: np.ndarray,
    XmaxDistance_km: Optional[float] = None,
    E_em_GeV: Optional[float] = None,
    return_stats: bool = False,
):
    """
    Compute emulated electric-field traces at target antenna positions in memory.

    Parameters match ``RadioMorphinInterpolator/AntennaInterpolator2.py``:
    - ``Energy`` in EeV (or pass ``E_em_GeV`` directly; otherwise ``Energy * 1e9`` is used).
    - ``Zenith``, ``Azimuth`` in degrees (DC3 cosmic-ray convention).
    - ``Altitude`` in meters ASL.
    - ``AntennaPositions`` shape ``(N, 3)`` in meters: ``x, y`` centered on core, ``z`` ASL.

    Returns
    -------
    traces : np.ndarray, shape (N, 4, ntbins)
        ``traces[i] = [t, Ex, Ey, Ez]`` with time in ``ns`` and field in ``uV/m``.
    """
    if XmaxDistance_km is None:
        raise ValueError("XmaxDistance_km must be provided for ArseneEmulator.")

    theta_rad = float(np.radians(Zenith))
    phi_rad = float(np.radians(Azimuth))
    k_vec = np.array(
        [
            np.sin(theta_rad) * np.cos(phi_rad),
            np.sin(theta_rad) * np.sin(phi_rad),
            np.cos(theta_rad),
        ],
        dtype=float,
    )
    xmax_pos = np.array([0.0, 0.0, float(Altitude)], dtype=float) + float(XmaxDistance_km) * 1000.0 * k_vec
    eem_gev = float(E_em_GeV) if E_em_GeV is not None else float(Energy) * 1e9

    entries = {
        "theta": theta_rad,
        "phi": phi_rad,
        "eem": eem_gev,
        "energy_primary": float(Energy) * 1e9,
        "altitude": float(Altitude),
        "xmax_pos_x": float(xmax_pos[0]),
        "xmax_pos_y": float(xmax_pos[1]),
        "xmax_pos_z": float(xmax_pos[2]),
    }

    if emulator.get("mode") == "worker":
        proc = emulator["proc"]
        _send_msg(proc.stdin, (entries, np.asarray(AntennaPositions, dtype=float)))
        resp = _recv_msg(proc.stdout)
        if resp.get("status") != "ok":
            raise RuntimeError(f"ArseneEmulator worker error: {resp.get('error')}")
        traces = resp["traces"]
    else:
        traces = _run_inprocess(emulator, entries, np.asarray(AntennaPositions, dtype=float))

    if return_stats:
        return traces, None
    return traces


def ButterFilter(
    Trace: np.ndarray,
    Lowcut: float = 30e6,
    Highcut: float = 200e6,
    fs: float = 500e6,
) -> np.ndarray:
    """Apply a 5th-order causal Butterworth bandpass filter to a 1D trace."""
    b, a = butter(5, [Lowcut, Highcut], btype="band", fs=fs)
    return lfilter(b, a, Trace)


def TriggeredAntennas(
    IndividualTraces: np.ndarray,
    AntennaID: List[int],
    Threshold: float = 12.0,
    Filter: bool = False,
    Lowcut: float = 30e6,
    Highcut: float = 80e6,
    fs: float = 500e6,
) -> Tuple[List[int], List[float], List[float]]:
    """
    Identify antennas whose peak electric-field magnitude exceeds ``Threshold``.

    Matches ``RadioMorphinInterpolator/AntennaInterpolator2.py:TriggeredAntennas``.
    """
    triggered: List[int] = []
    amplitudes: List[float] = []
    trigger_times: List[float] = []
    for i in range(len(IndividualTraces)):
        t, ex, ey, ez = IndividualTraces[i]
        if Filter:
            ex = ButterFilter(ex, Lowcut, Highcut, fs)
            ey = ButterFilter(ey, Lowcut, Highcut, fs)
            ez = ButterFilter(ez, Lowcut, Highcut, fs)

        module = np.sqrt(ex**2 + ey**2 + ez**2)
        peak = float(np.max(module))
        if peak > Threshold:
            trig_sample = int(np.argmax(module > Threshold))
            triggered.append(int(AntennaID[i]))
            amplitudes.append(peak)
            trigger_times.append(float(t[trig_sample]))
    return triggered, amplitudes, trigger_times


def _worker_main(model_root_str: str, model_subdir: str, trace_mode: str) -> None:
    # Reserve fd 1 for binary IPC and send any accidental stdout prints to stderr.
    ipc_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    ipc_in = sys.stdin.buffer

    try:
        emulator = _init_inprocess(Path(model_root_str), model_subdir, trace_mode)
        _send_msg(ipc_out, {"status": "ok", "model_dir": emulator["model_dir"]})
    except Exception as exc:
        _send_msg(ipc_out, {"status": "error", "error": repr(exc)})
        return

    while True:
        try:
            req = _recv_msg(ipc_in)
        except EOFError:
            break
        if req is None:
            break
        entries, ant_pos = req
        try:
            traces = _run_inprocess(emulator, entries, ant_pos)
            _send_msg(ipc_out, {"status": "ok", "traces": traces})
        except Exception as exc:
            _send_msg(ipc_out, {"status": "error", "error": repr(exc)})


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2], sys.argv[3], sys.argv[4])
