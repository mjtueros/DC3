import os
import sys
import configparser
import time
import select

# ----------------------------------------------------------------------------- #
# ---------------------- PATH RESOLUTION & CONFIGURATION ---------------------- #
# ----------------------------------------------------------------------------- #

def resolve_ini_path(config_file_path, path_str):
    """
    Resolves a path from the INI file. If relative, it is strictly resolved
    relative to the directory containing the INI file.
    """
    if not path_str or not path_str.strip():
        return ""
    path_str = path_str.strip()
    if os.path.isabs(path_str):
        return path_str
    config_dir = os.path.dirname(os.path.abspath(config_file_path))
    return os.path.abspath(os.path.join(config_dir, path_str))

def parse_config_argv(argv):
    """
    Parses command line arguments and returns the configuration file path.
    Exits with an error message if the arguments are invalid.
    """
    if len(argv) != 2:
        print(f"Usage: python3 {os.path.basename(argv[0])} <config.ini>")
        sys.exit(1)

    config_file = os.path.abspath(argv[1])
    if not os.path.isfile(config_file):
        print(f"ERROR: Configuration file '{config_file}' not found.")
        sys.exit(1)

    config = configparser.ConfigParser()
    config.read(config_file)
    return config_file, config

# ----------------------------------------------------------------------------- #
# ---------------------------- IO HELPER FUNCTIONS ---------------------------- #
# ----------------------------------------------------------------------------- #

def pause_for_review(timeout=5.0):
    """
    Pauses for `timeout` seconds to let the user review configuration.
    If a key is pressed during the countdown, execution pauses until another
    key is pressed, then resumes.
    """
    print(f"Proceeding in {int(timeout)} seconds. Press any key to pause and review...")
    if not sys.stdin.isatty():
        time.sleep(timeout)
        return

    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if rlist:
            _ = sys.stdin.read(1)
            print("\n[PAUSED] Configuration review paused. Press any key to resume...")
            _ = sys.stdin.read(1)
            print("Resuming execution...\n")
        else:
            print("Continuing...\n")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

# ----------------------------------------------------------------------------- #
# ------------------------ RESOLVE ZHAIRES UTILS PATHS ------------------------ #
# ----------------------------------------------------------------------------- #

def get_zhairestools_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))

    candidate_dirs = [
        os.environ.get("ZHAIRESPYTHON", ""),
        os.path.join(repo_root, "ZHAireSPython"),
        os.path.join(os.getcwd(), "ZHAireSPython"),
        os.getcwd(),
        script_dir,
    ]

    zhaires_path = None
    for cdir in candidate_dirs:
        if cdir and os.path.isfile(os.path.join(cdir, "AiresInfoFunctions.py")) and os.path.isfile(os.path.join(cdir, "AiresInpFunctions.py")):
            zhaires_path = cdir
            break

    if zhaires_path is None:
        print("Error: Could not locate AiresInfoFunctions.py and AiresInpFunctions.py.")
        print("Please set the ZHAIRESPYTHON environment variable to the directory containing them.")
        sys.exit(1)

    sys.path.insert(0, os.path.abspath(zhaires_path))

    try:
        import AiresInfoFunctions as AiresInfo
        import AiresInpFunctions as AiresInp
    except ImportError as e:
        print(f"Error: Could not import AiresInfoFunctions or AiresInpFunctions from '{zhaires_path}': {e}")
        sys.exit(1)

    return AiresInfo, AiresInp


def trim_and_resample_traces(traces, t_pre=None, t_post=None, sampling_rate_hz=None):
    """
    Trim and/or resample ``(N, 4, n_samples)`` traces around each trace's peak.

    Parameters
    ----------
    traces : np.ndarray, shape (N, 4, n_samples)
        ``traces[i] = [t_ns, c0, c1, c2]``.
    t_pre : float or None
        Time window before peak in ns (positive or negative; ``abs(t_pre)`` is used).
    t_post : float or None
        Time window after peak in ns.
    sampling_rate_hz : float or None
        Target sampling rate in Hz (e.g. ``500e6`` or ``2e9``).
    """
    if t_pre is None and t_post is None and sampling_rate_hz is None:
        return traces

    import numpy as np

    n_ants, n_cols, _ = traces.shape
    if n_ants == 0:
        return traces

    t0_ref = traces[0, 0]
    dt_in = float(np.median(np.diff(t0_ref)))
    dt_out = 1e9 / float(sampling_rate_hz) if sampling_rate_hz is not None else dt_in

    if t_pre is not None and t_post is not None:
        n_out = max(1, int(round((float(t_post) + abs(float(t_pre))) / dt_out)) + 1)
    else:
        # Compute length from first antenna
        t_in0 = traces[0, 0]
        comps0 = traces[0, 1:]
        tp0 = float(t_in0[int(np.argmax(np.sum(comps0**2, axis=0)))]) if np.any(comps0) else float(0.5 * (t_in0[0] + t_in0[-1]))
        ts0 = tp0 - abs(float(t_pre)) if t_pre is not None else float(t_in0[0])
        te0 = tp0 + float(t_post) if t_post is not None else float(t_in0[-1])
        n_out = max(1, int(round((te0 - ts0) / dt_out)) + 1)

    out = np.zeros((n_ants, n_cols, n_out), dtype=float)
    downsample = sampling_rate_hz is not None and dt_out > dt_in * (1.0 + 1e-6)
    if downsample:
        freqs_in = np.fft.rfftfreq(traces.shape[2], d=dt_in * 1e-9)
        lpf_mask = freqs_in <= 0.45 * float(sampling_rate_hz)

    for i in range(n_ants):
        t_in = traces[i, 0]
        comps = traces[i, 1:]
        has_sig = bool(np.any(comps))
        if has_sig:
            t_peak = float(t_in[int(np.argmax(np.sum(comps**2, axis=0)))])
        else:
            t_peak = float(0.5 * (t_in[0] + t_in[-1]))

        t_start = t_peak - abs(float(t_pre)) if t_pre is not None else float(t_in[0])
        t_out = t_start + np.arange(n_out, dtype=float) * dt_out
        out[i, 0, :] = t_out

        if not has_sig:
            continue

        src = comps
        if downsample:
            spec = np.fft.rfft(comps, axis=1)
            spec[:, ~lpf_mask] = 0.0
            src = np.fft.irfft(spec, n=traces.shape[2], axis=1)

        for k in range(3):
            out[i, k + 1, :] = np.interp(t_out, t_in, src[k], left=0.0, right=0.0)

    return out
