"""
Compare peak electric-field amplitudes between estimated traces (SQLite AntennaTraces,
e.g. from RadioMorphing) and ZHAireS reference simulations across all matched events
and antennas.

Produces three 4-panel figures (Ex, Ey, Ez, and Total |E|):
1. Peak amplitude vs. core distance (m)
2. Peak amplitude vs. zenith angle (deg)
3. Peak amplitude vs. azimuth angle (deg)
"""

import argparse
import os
import sqlite3
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "4-DC3EventGenerator"))
from SimpleEventTraceViewer import load_simulated_trace


def read_run_settings(db_path: str) -> Dict[str, str]:
    """Read RunSettings key/value pairs from an EventGenerator SQLite database."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = conn.execute("SELECT Name, Value FROM RunSettings").fetchall()
        conn.close()
        return {str(k): str(v) for k, v in rows}
    except Exception:
        return {}


def _cherenkov_angle_deg(xmax_rel: np.ndarray, site_alt_m: float = 1231.0) -> float:
    """Compute local Cherenkov angle (deg) from ZHS effective refractive index along Xmax -> core."""
    z_core = float(site_alt_m)
    z_xmax = float(xmax_rel[2]) + z_core
    r_hor = float(np.hypot(xmax_rel[0], xmax_rel[1]))
    d_total = float(np.sqrt(r_hor**2 + (z_xmax - z_core) ** 2))
    if d_total <= 0.0:
        return 1.0
    n_seg = max(1, int(np.ceil(d_total / 20000.0)))
    s = (np.arange(n_seg, dtype=float) + 0.5) / n_seg
    # Curved-Earth height above sea level along straight line from core to Xmax
    r_earth = 6370949.0
    x_s = s * r_hor
    z_s = z_core + s * (z_xmax - z_core)
    h_km = (np.sqrt(x_s**2 + (r_earth + z_s) ** 2) - r_earth) * 1e-3
    n_eff = 1.0 + 325.0e-6 * float(np.mean(np.exp(-0.1218 * h_km)))
    return float(np.degrees(np.arccos(np.clip(1.0 / n_eff, -1.0, 1.0))))


def _estimate_fwhm_ns(
    t_ns: np.ndarray, c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, use_envelope: bool = False
) -> float:
    """Estimate FWHM (ns) of the main pulse around its peak with linear-interpolated crossings."""
    if len(t_ns) < 3:
        return np.nan
    if use_envelope:
        from scipy.signal import hilbert
        env = np.sqrt(
            np.abs(hilbert(c0.astype(np.float64))) ** 2
            + np.abs(hilbert(c1.astype(np.float64))) ** 2
            + np.abs(hilbert(c2.astype(np.float64))) ** 2
        )
    else:
        env = np.sqrt(c0.astype(np.float64) ** 2 + c1.astype(np.float64) ** 2 + c2.astype(np.float64) ** 2)

    pk = float(np.max(env))
    if pk <= 0.0 or not np.isfinite(pk):
        return np.nan
    half = 0.5 * pk
    i_pk = int(np.argmax(env))

    t_left = float(t_ns[0])
    for j in range(i_pk, 0, -1):
        if env[j - 1] < half <= env[j]:
            denom = env[j] - env[j - 1]
            frac = (half - env[j - 1]) / denom if denom > 0 else 0.5
            t_left = float(t_ns[j - 1] + frac * (t_ns[j] - t_ns[j - 1]))
            break

    t_right = float(t_ns[-1])
    for j in range(i_pk, len(env) - 1):
        if env[j] >= half > env[j + 1]:
            denom = env[j] - env[j + 1]
            frac = (env[j] - half) / denom if denom > 0 else 0.5
            t_right = float(t_ns[j] + frac * (t_ns[j + 1] - t_ns[j]))
            break

    return max(0.0, t_right - t_left)


def collect_peak_comparisons(
    db_path: str, sim_dir: str, trace_mode: str = "efield", rf_chain: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    Match interpolated traces in ``db_path`` against ZHAireS traces in ``sim_dir``
    and extract peak amplitudes for Ex, Ey, Ez, and total |E|.
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"SQLite database not found: '{db_path}'")
    if not os.path.isdir(sim_dir):
        raise FileNotFoundError(f"ZHAireS simulation directory not found: '{sim_dir}'")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    events = cur.execute(
        "SELECT EventID, EventName, ShowerName, Zenith_Deg, Azimuth_Deg, "
        "Core_N, Core_W, Core_U, Xmax_N, Xmax_W, Xmax_U FROM Events ORDER BY EventID"
    ).fetchall()

    records: List[Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float]] = []
    matched_events = 0
    missing_events: List[str] = []
    missing_antennas = 0

    for ev in events:
        ev_id = ev["EventID"]
        ev_name = ev["EventName"]
        sh_name = ev["ShowerName"]
        zen = float(ev["Zenith_Deg"])
        az = float(ev["Azimuth_Deg"])
        core_pos = np.array([ev["Core_N"], ev["Core_W"], ev["Core_U"]], dtype=np.float64)
        xmax_pos = np.array([ev["Xmax_N"], ev["Xmax_W"], ev["Xmax_U"]], dtype=np.float64)
        v_axis = core_pos - xmax_pos
        uv_axis = v_axis / np.linalg.norm(v_axis)
        omega_ch_deg = _cherenkov_angle_deg(xmax_pos - core_pos)

        trace_rows = cur.execute(
            "SELECT AntennaID, Rel_N, Rel_W, Rel_U, Time, Ex, Ey, Ez FROM AntennaTraces WHERE EventID=?",
            (ev_id,),
        ).fetchall()

        ev_matched = False
        for row in trace_rows:
            ant_id = row["AntennaID"]
            sim = load_simulated_trace(sim_dir, ev_name, sh_name, ant_id, trace_mode=trace_mode, rf_chain=rf_chain)
            if sim is None:
                missing_antennas += 1
                continue
            ev_matched = True

            t_s, ex_s, ey_s, ez_s = sim
            t_r = np.frombuffer(row["Time"], dtype=np.float32)
            ex_r = np.frombuffer(row["Ex"], dtype=np.float32)
            ey_r = np.frombuffer(row["Ey"], dtype=np.float32)
            ez_r = np.frombuffer(row["Ez"], dtype=np.float32)

            rel_pos = np.array([row["Rel_N"], row["Rel_W"], row["Rel_U"]], dtype=np.float64)
            r_core = float(np.linalg.norm(rel_pos))
            v_ant = (core_pos + rel_pos) - xmax_pos
            u_ant = v_ant / np.linalg.norm(v_ant)
            omega_deg = float(np.degrees(np.arccos(np.clip(np.dot(u_ant, uv_axis), -1.0, 1.0))))

            mod_r = np.sqrt(ex_r**2 + ey_r**2 + ez_r**2)
            p_ex_r = float(np.max(np.abs(ex_r)))
            p_ey_r = float(np.max(np.abs(ey_r)))
            p_ez_r = float(np.max(np.abs(ez_r)))
            p_tot_r = float(np.max(mod_r))
            t_pk_r = float(t_r[int(np.argmax(mod_r))]) if p_tot_r > 0.0 else np.nan

            mod_s = np.sqrt(ex_s**2 + ey_s**2 + ez_s**2)
            p_ex_s = float(np.max(np.abs(ex_s)))
            p_ey_s = float(np.max(np.abs(ey_s)))
            p_ez_s = float(np.max(np.abs(ez_s)))
            p_tot_s = float(np.max(mod_s))
            t_pk_s = float(t_s[int(np.argmax(mod_s))]) if p_tot_s > 0.0 else np.nan
            use_env = trace_mode in ("voltage", "adc")
            fwhm_r = _estimate_fwhm_ns(t_r, ex_r, ey_r, ez_r, use_envelope=use_env)
            fwhm_s = _estimate_fwhm_ns(t_s, ex_s, ey_s, ez_s, use_envelope=use_env)
            omega_norm = omega_deg / omega_ch_deg if omega_ch_deg > 0 else np.nan

            records.append(
                (float(ev_id), r_core, omega_deg, zen, az, p_ex_r, p_ey_r, p_ez_r, p_tot_r, p_ex_s, p_ey_s, p_ez_s, p_tot_s, t_pk_r, t_pk_s, omega_norm, fwhm_r, fwhm_s)
            )

        if ev_matched:
            matched_events += 1
        else:
            missing_events.append(ev_name)

    conn.close()

    if not records:
        raise RuntimeError("No matching (event, antenna) pairs found between SQLite DB and ZHAireS sims.")

    arr = np.asarray(records, dtype=np.float64)
    print(f"Matched events: {matched_events}/{len(events)} (missing sims: {missing_events})")
    print(f"Matched antenna pairs: {len(arr)} (skipped missing antenna traces: {missing_antennas})")

    return {
        "event_id": arr[:, 0].astype(np.int64),
        "r_core": arr[:, 1],
        "omega": arr[:, 2],
        "zenith": arr[:, 3],
        "azimuth": arr[:, 4],
        "rm_ex": arr[:, 5],
        "rm_ey": arr[:, 6],
        "rm_ez": arr[:, 7],
        "rm_tot": arr[:, 8],
        "sim_ex": arr[:, 9],
        "sim_ey": arr[:, 10],
        "sim_ez": arr[:, 11],
        "sim_tot": arr[:, 12],
        "t_pk_rm": arr[:, 13],
        "t_pk_sim": arr[:, 14],
        "omega_norm": arr[:, 15],
        "fwhm_rm": arr[:, 16],
        "fwhm_sim": arr[:, 17],
    }


def _plot_vs_x(
    data: Dict[str, np.ndarray],
    x_key: str,
    xlabel: str,
    title: str,
    out_path: str,
    est_label: str = "RadioMorphing2",
) -> None:
    """Create a 2x2 plot of estimated vs ZHAireS peak amplitudes (Ex, Ey, Ez, Total) vs x_key."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |E|", "rm_tot", "sim_tot"),
    ]
    x = data[x_key]

    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        ax.scatter(x, data[k_sim], s=22, alpha=0.75, label="ZHAireS (sim)", color="tab:orange", marker="o")
        ax.scatter(x, data[k_rm], s=22, alpha=0.75, label=est_label, color="tab:blue", marker="x")
        ax.set_ylabel(f"Peak {label} (µV/m)")
        ax.set_title(label)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=9)

    axes[1, 0].set_xlabel(xlabel)
    axes[1, 1].set_xlabel(xlabel)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_rm_vs_sim(
    data: Dict[str, np.ndarray], out_path: str, loglog: bool = False, est_label: str = "RadioMorphing2"
) -> None:
    """Create a 2x2 scatter plot of RM2 peak amplitude vs ZHAireS peak amplitude."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |E|", "rm_tot", "sim_tot"),
    ]
    bands = [
        (0.05, ":", "tab:green", "±5%"),
        (0.10, "-.", "tab:orange", "±10%"),
        (0.20, "--", "tab:red", "±20%"),
    ]
    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        x = data[k_sim]
        y = data[k_rm]
        lim = max(float(np.max(x)), float(np.max(y))) * 1.05
        if loglog:
            mask = (x > 0) & (y > 0)
            x_p, y_p = x[mask], y[mask]
            min_lim = min(float(np.min(x_p)), float(np.min(y_p))) * 0.8
            xs = np.geomspace(min_lim, lim, 100)
            ax.loglog(x_p, y_p, "o", markersize=4, alpha=0.75, color="tab:blue", zorder=3)
            ax.loglog(xs, xs, "k-", lw=1.2, label="y = x", zorder=2)
            for frac, ls, col, lbl in bands:
                ax.loglog(xs, xs * (1.0 + frac), linestyle=ls, color=col, lw=1.0, label=lbl, zorder=1)
                ax.loglog(xs, xs * (1.0 - frac), linestyle=ls, color=col, lw=1.0, zorder=1)
            ax.set_xlim(min_lim, lim)
            ax.set_ylim(min_lim, lim)
        else:
            xs = np.array([0.0, lim])
            ax.scatter(x, y, s=22, alpha=0.75, color="tab:blue", zorder=3)
            ax.plot(xs, xs, "k-", lw=1.2, label="y = x", zorder=2)
            for frac, ls, col, lbl in bands:
                ax.plot(xs, xs * (1.0 + frac), linestyle=ls, color=col, lw=1.0, label=lbl, zorder=1)
                ax.plot(xs, xs * (1.0 - frac), linestyle=ls, color=col, lw=1.0, zorder=1)
            ax.set_xlim(0.0, lim)
            ax.set_ylim(0.0, lim)

        ax.set_xlabel(f"ZHAireS Peak {label} (µV/m)")
        ax.set_ylabel(f"{est_label} Peak {label} (µV/m)")
        ax.set_title(label)
        ax.grid(True, which="both" if loglog else "major", linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8)

    scale_tag = " (Log-Log)" if loglog else ""
    fig.suptitle(f"Peak E-field Amplitude{scale_tag}: {est_label} vs. ZHAireS", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_threshold_efficiency(
    data: Dict[str, np.ndarray], out_path: str, loglog: bool = False, est_label: str = "RadioMorphing2"
) -> None:
    """Plot percentage of antennas passing threshold vs threshold for RM2 and ZHAireS."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |E|", "rm_tot", "sim_tot"),
    ]
    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        sim_vals = data[k_sim]
        rm_vals = data[k_rm]
        max_thr = max(float(np.max(sim_vals)), float(np.max(rm_vals)))
        if loglog:
            pos_vals = np.concatenate([sim_vals[sim_vals > 0], rm_vals[rm_vals > 0]])
            min_thr = max(1.0, float(np.min(pos_vals))) if len(pos_vals) else 1.0
            thresholds = np.geomspace(min_thr, max_thr, 250)
        else:
            thresholds = np.linspace(0.0, max_thr, 250)

        pct_sim = np.array([100.0 * np.mean(sim_vals >= thr) for thr in thresholds])
        pct_rm = np.array([100.0 * np.mean(rm_vals >= thr) for thr in thresholds])

        if loglog:
            m_s = pct_sim > 0
            m_r = pct_rm > 0
            ax.loglog(thresholds[m_s], pct_sim[m_s], lw=2.0, color="tab:orange", label="ZHAireS (sim)")
            ax.loglog(thresholds[m_r], pct_rm[m_r], lw=2.0, linestyle="--", color="tab:blue", label=est_label)
            ax.set_ylim(0.3, 120.0)
        else:
            ax.plot(thresholds, pct_sim, lw=2.0, color="tab:orange", label="ZHAireS (sim)")
            ax.plot(thresholds, pct_rm, lw=2.0, linestyle="--", color="tab:blue", label=est_label)
            ax.set_ylim(-2.0, 105.0)

        ax.set_xlabel(f"{label} Threshold (µV/m)")
        ax.set_ylabel("Antennas Passing (%)")
        ax.set_title(label)
        ax.grid(True, which="both" if loglog else "major", linestyle="--", alpha=0.4)
        ax.legend(loc="lower left" if loglog else "upper right", fontsize=9)

    scale_tag = " (Log-Log)" if loglog else ""
    fig.suptitle(f"Antenna Trigger Efficiency vs. Threshold{scale_tag}: {est_label} vs. ZHAireS", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_misclassification(data: Dict[str, np.ndarray], out_path: str) -> None:
    """
    Plot relative percentage of misclassified antennas vs threshold:
    - Missed (triggered in ZHAireS, not in RM2)
    - Over-triggered (triggered in RM2, not in ZHAireS)
    - Total misclassified
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |E|", "rm_tot", "sim_tot"),
    ]
    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        sim_vals = data[k_sim]
        rm_vals = data[k_rm]
        max_thr = max(float(np.max(sim_vals)), float(np.max(rm_vals)))
        pos_vals = np.concatenate([sim_vals[sim_vals > 0], rm_vals[rm_vals > 0]])
        min_thr = max(1.0, float(np.min(pos_vals))) if len(pos_vals) else 1.0
        thresholds = np.geomspace(min_thr, max_thr, 250)

        fn_pct = [100.0 * np.mean((sim_vals >= thr) & (rm_vals < thr)) for thr in thresholds]
        fp_pct = [100.0 * np.mean((rm_vals >= thr) & (sim_vals < thr)) for thr in thresholds]
        tot_pct = [100.0 * np.mean((sim_vals >= thr) != (rm_vals >= thr)) for thr in thresholds]

        ax.semilogx(thresholds, fn_pct, lw=1.8, color="tab:red", label="Missed (Sim >= thr, RM2 < thr)")
        ax.semilogx(thresholds, fp_pct, lw=1.8, color="tab:blue", label="False Trigger (RM2 >= thr, Sim < thr)")
        ax.semilogx(thresholds, tot_pct, lw=1.5, linestyle="--", color="black", label="Total Misclassified")
        ax.set_xlabel(f"{label} Threshold (µV/m)")
        ax.set_ylabel("Misclassified Antennas (%)")
        ax.set_title(label)
        ax.set_ylim(-0.5, max(5.0, float(np.max(tot_pct)) * 1.1))
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Antenna Trigger Misclassification vs. Threshold (RM2 vs. ZHAireS)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_event_misclassification(
    data: Dict[str, np.ndarray], min_trigger: int, out_path: str
) -> None:
    """
    Plot percentage of misclassified events (>= min_trigger antennas) vs threshold:
    - Missed Event (triggered in ZHAireS, not in RM2)
    - False Trigger Event (triggered in RM2, not in ZHAireS)
    - Total Misclassified Events
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |E|", "rm_tot", "sim_tot"),
    ]
    event_ids = data["event_id"]
    unique_events = np.unique(event_ids)
    event_masks = [event_ids == eid for eid in unique_events]

    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        sim_vals = data[k_sim]
        rm_vals = data[k_rm]
        max_thr = max(float(np.max(sim_vals)), float(np.max(rm_vals)))
        pos_vals = np.concatenate([sim_vals[sim_vals > 0], rm_vals[rm_vals > 0]])
        min_thr = max(1.0, float(np.min(pos_vals))) if len(pos_vals) else 1.0
        thresholds = np.geomspace(min_thr, max_thr, 250)

        fn_pct, fp_pct, tot_pct = [], [], []
        for thr in thresholds:
            sim_trig = np.array([np.sum(sim_vals[m] >= thr) >= min_trigger for m in event_masks])
            rm_trig = np.array([np.sum(rm_vals[m] >= thr) >= min_trigger for m in event_masks])
            fn_pct.append(100.0 * np.mean(sim_trig & ~rm_trig))
            fp_pct.append(100.0 * np.mean(rm_trig & ~sim_trig))
            tot_pct.append(100.0 * np.mean(sim_trig != rm_trig))

        ax.semilogx(thresholds, fn_pct, lw=1.8, color="tab:red", label="Missed Event (Sim trig, RM2 not)")
        ax.semilogx(thresholds, fp_pct, lw=1.8, color="tab:blue", label="False Event (RM2 trig, Sim not)")
        ax.semilogx(thresholds, tot_pct, lw=1.5, linestyle="--", color="black", label="Total Misclassified")
        ax.set_xlabel(f"{label} Threshold (µV/m)")
        ax.set_ylabel("Misclassified Events (%)")
        ax.set_title(label)
        ax.set_ylim(-1.0, max(10.0, float(np.max(tot_pct)) * 1.1))
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Event-Level Trigger Misclassification vs. Threshold (min_trigger={min_trigger}, N={len(unique_events)} events)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_time_differences(
    data: Dict[str, np.ndarray],
    out_path: str,
    est_label: str = "RadioMorphing2",
    max_dt_ns: float = 500.0,
) -> None:
    """Plot peak arrival-time difference histogram and trends vs core distance, zenith, and omega."""
    dt = data["t_pk_rm"] - data["t_pk_sim"]
    finite = np.isfinite(dt)
    if not np.any(finite):
        return

    valid = finite & (np.abs(dt) <= max_dt_ns)
    n_excluded = int(np.sum(finite & ~valid))
    if not np.any(valid):
        valid = finite
        n_excluded = 0

    dt_v = dt[valid]
    med = float(np.median(dt_v))
    mean = float(np.mean(dt_v))
    std = float(np.std(dt_v))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Histogram of peak time differences
    ax = axes[0, 0]
    ax.hist(dt_v, bins=30, color="tab:blue", alpha=0.75, edgecolor="black", linewidth=0.5)
    ax.axvline(0.0, color="black", linestyle=":", lw=1.2, label="0 ns")
    ax.axvline(med, color="tab:red", linestyle="--", lw=1.5, label=f"Median: {med:+.2f} ns")
    ax.set_xlabel(f"Δt = t_peak({est_label}) - t_peak(ZHAireS) (ns)")
    ax.set_ylabel("Antenna Count")
    ax.set_title(f"Peak Time Difference (mean={mean:+.2f} ns, std={std:.2f} ns)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=9)

    # 2-4. Trends vs core distance, zenith, and omega
    trend_specs = [
        (axes[0, 1], "r_core", "Core Distance (m)", "Δt vs. Core Distance"),
        (axes[1, 0], "zenith", "Zenith Angle (deg)", "Δt vs. Zenith Angle"),
        (axes[1, 1], "omega", "Omega Angle from Xmax (deg)", "Δt vs. Omega"),
    ]
    for ax_t, x_key, xlabel, title in trend_specs:
        xv = data[x_key][valid]
        ax_t.scatter(xv, dt_v, s=22, alpha=0.7, color="tab:blue")
        ax_t.axhline(0.0, color="black", linestyle=":", lw=1.1)
        ax_t.axhline(med, color="tab:red", linestyle="--", lw=1.1)
        ax_t.set_xlabel(xlabel)
        ax_t.set_ylabel("Δt (ns)")
        ax_t.set_title(title)
        ax_t.grid(True, linestyle="--", alpha=0.4)

    excl_note = f", {n_excluded} outliers > {max_dt_ns:.0f} ns excluded" if n_excluded else ""
    fig.suptitle(f"Peak Arrival Time Alignment: {est_label} vs. ZHAireS (N={len(dt_v)}{excl_note})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


DEFAULT_MODE_THRESHOLDS = {
    "efield": (100.0, "µV/m"),
    "voltage": (60.0 * 0.9e6 / 8192.0, "µV"),
    "adc": (60.0, "ADC"),
}


def _plot_binned_rel_diff(
    data: Dict[str, np.ndarray],
    x_mode: str,
    out_path: str,
    est_label: str = "RadioMorphing2",
    n_bins: int = 8,
    min_sim_tot: Optional[float] = None,
    unit_label: str = "",
) -> None:
    """
    Plot binned mean relative difference (%) with +/- 1 std error bars and
    95% central percentile shaded band (2.5th-97.5th) vs signal strength or omega.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |Vec|", "rm_tot", "sim_tot"),
    ]

    tot_mask = np.ones(len(data["sim_tot"]), dtype=bool)
    if min_sim_tot is not None:
        tot_mask = data["sim_tot"] >= min_sim_tot

    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        sim = data[k_sim]
        rm = data[k_rm]
        x_all = sim if x_mode == "signal" else data["omega"]
        valid = tot_mask & (sim > 0) & np.isfinite(rm) & np.isfinite(x_all)
        if x_mode == "signal":
            valid &= x_all > 0
        if np.sum(valid) < 2:
            continue

        xv = x_all[valid]
        rel_pct = (rm[valid] - sim[valid]) / sim[valid] * 100.0

        if x_mode == "signal":
            edges = np.geomspace(xv.min(), xv.max(), n_bins + 1)
            centers = np.sqrt(edges[:-1] * edges[1:])
        else:
            edges = np.linspace(xv.min(), xv.max(), n_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])

        bx, b_mean, b_std, b_p025, b_p975 = [], [], [], [], []
        for b in range(n_bins):
            if b < n_bins - 1:
                m = (xv >= edges[b]) & (xv < edges[b + 1])
            else:
                m = (xv >= edges[b]) & (xv <= edges[b + 1])
            if np.sum(m) < 2:
                continue
            vals = rel_pct[m]
            bx.append(centers[b])
            b_mean.append(float(np.mean(vals)))
            b_std.append(float(np.std(vals)))
            p025, p975 = np.percentile(vals, [2.5, 97.5])
            b_p025.append(float(p025))
            b_p975.append(float(p975))

        if bx:
            bx_a = np.asarray(bx)
            mean_a = np.asarray(b_mean)
            std_a = np.asarray(b_std)
            ax.fill_between(bx_a, b_p025, b_p975, color="tab:blue", alpha=0.2, label="95% percentile (2.5–97.5%)")
            ax.errorbar(bx_a, mean_a, yerr=std_a, fmt="o-", color="tab:blue", capsize=4, lw=1.6, label="Mean ± Std")

        ax.axhline(0.0, color="black", linestyle=":", lw=1.1)
        if x_mode == "signal":
            ax.set_xscale("log")
            ax.set_xlabel(f"ZHAireS Peak {label}")
        else:
            ax.set_xlabel("Off-axis Angle ω (deg)")
        ax.set_ylabel("Relative Diff. (%)")
        ax.set_title(label)
        ax.grid(True, which="both" if x_mode == "signal" else "major", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=8)

    x_title = "ZHAireS Signal Strength" if x_mode == "signal" else "Off-axis Angle ω"
    thr_note = f" (|Vec| ≥ {min_sim_tot:.1f} {unit_label})" if min_sim_tot is not None else ""
    fig.suptitle(f"Relative Difference vs. {x_title}{thr_note}: {est_label} vs. ZHAireS", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    """CLI entry point for comparing estimated peak fields against ZHAireS."""
    repo_root = _REPO_ROOT
    parser = argparse.ArgumentParser(
        description="Compare estimated peak amplitudes against ZHAireS simulations."
    )
    parser.add_argument("sqlite_file", nargs="?", default=None, help="Path to TriggeredEvents SQLite database.")
    parser.add_argument("sim_dir_pos", nargs="?", default=None, help="Path to ZHAireS EventLibrary directory.")
    parser.add_argument(
        "--db",
        default=None,
        help="Path to TriggeredEvents.sqlite database.",
    )
    parser.add_argument(
        "--sim-dir",
        default=None,
        help="Path to ZHAireS DEBUGEventLibrary directory.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory to write output comparison plots (defaults to <sqlite_file_stem>/).",
    )
    parser.add_argument(
        "--min-trigger",
        type=int,
        default=5,
        help="Minimum number of triggered antennas required for an event trigger (default: 5).",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Display label for the estimator (defaults to Interpolator from RunSettings).",
    )
    parser.add_argument(
        "--trace-mode",
        default=None,
        choices=["efield", "voltage", "adc"],
        help="Trace mode to compare (defaults to TraceMode from RunSettings or efield).",
    )
    parser.add_argument(
        "--rf-chain",
        default=None,
        help="RF chain to match ZHAireS traces (e.g. arsene or farsim; defaults to RFChain from RunSettings).",
    )
    args = parser.parse_args()

    db_path = args.db or args.sqlite_file or os.path.join(repo_root, "DebugLibraryZHAireS", "DEBUGTriggeredEvents.sqlite")
    sim_dir = args.sim_dir or args.sim_dir_pos or os.path.join(repo_root, "DebugLibraryZHAireS", "DEBUGEventLibrary")
    out_dir = args.out_dir or os.path.splitext(db_path)[0]
    args.out_dir = out_dir

    rs = read_run_settings(db_path)
    trace_mode = args.trace_mode or (
        rs.get("TraceMode") or rs.get("RadioMorphing2TraceMode") or rs.get("ArseneTraceMode") or "efield"
    ).strip().lower()
    if trace_mode not in ("efield", "voltage", "adc"):
        trace_mode = "efield"
    est_label = args.label or rs.get("Interpolator") or "RadioMorphing2"
    if est_label == "ArseneEmulator":
        est_label = "ArseneInt"
    rf_chain = args.rf_chain or rs.get("RFChain")
    if rf_chain and trace_mode in ("voltage", "adc") and not args.label:
        rf_tag = "FarSimRF" if "farsim" in rf_chain.lower() else "ArseneRF"
        est_label = f"{est_label} ({rf_tag})"

    os.makedirs(out_dir, exist_ok=True)
    data = collect_peak_comparisons(db_path, sim_dir, trace_mode=trace_mode, rf_chain=rf_chain)

    for comp in ("ex", "ey", "ez", "tot"):
        rm = data[f"rm_{comp}"]
        sim = data[f"sim_{comp}"]
        mask = sim > 0
        rel_diff = (rm[mask] - sim[mask]) / sim[mask]
        print(
            f"Peak {comp.upper():>3s}: median rel diff = {np.median(rel_diff)*100:+.2f}%, "
            f"mean = {np.mean(rel_diff)*100:+.2f}%, std = {np.std(rel_diff)*100:.2f}%"
        )

    _plot_vs_x(
        data,
        "r_core",
        "Core Distance (m)",
        f"Peak E-field Amplitude: {est_label} vs. ZHAireS (vs. Core Distance)",
        os.path.join(args.out_dir, "peaks_vs_core_distance.png"),
        est_label=est_label,
    )
    _plot_vs_x(
        data,
        "zenith",
        "Zenith Angle (deg)",
        f"Peak E-field Amplitude: {est_label} vs. ZHAireS (vs. Zenith)",
        os.path.join(args.out_dir, "peaks_vs_zenith.png"),
        est_label=est_label,
    )
    _plot_vs_x(
        data,
        "azimuth",
        "Azimuth Angle (deg)",
        f"Peak E-field Amplitude: {est_label} vs. ZHAireS (vs. Azimuth)",
        os.path.join(args.out_dir, "peaks_vs_azimuth.png"),
        est_label=est_label,
    )

    _plot_vs_x(
        data,
        "omega",
        "Omega Angle from Xmax (deg)",
        f"Peak E-field Amplitude: {est_label} vs. ZHAireS (vs. Omega)",
        os.path.join(args.out_dir, "peaks_vs_omega.png"),
        est_label=est_label,
    )
    _plot_rm_vs_sim(
        data,
        os.path.join(args.out_dir, "peaks_rm_vs_zhaires.png"),
        loglog=False,
        est_label=est_label,
    )
    _plot_rm_vs_sim(
        data,
        os.path.join(args.out_dir, "peaks_rm_vs_zhaires_loglog.png"),
        loglog=True,
        est_label=est_label,
    )
    _plot_threshold_efficiency(
        data,
        os.path.join(args.out_dir, "threshold_efficiency_vs_threshold.png"),
        loglog=False,
        est_label=est_label,
    )
    _plot_threshold_efficiency(
        data,
        os.path.join(args.out_dir, "threshold_efficiency_vs_threshold_loglog.png"),
        loglog=True,
        est_label=est_label,
    )
    _plot_misclassification(
        data,
        os.path.join(args.out_dir, "misclassification_vs_threshold.png"),
    )
    _plot_event_misclassification(
        data,
        args.min_trigger,
        os.path.join(args.out_dir, "event_misclassification_vs_threshold.png"),
    )
    dt_valid = data["t_pk_rm"] - data["t_pk_sim"]
    dt_valid = dt_valid[np.isfinite(dt_valid)]
    if len(dt_valid) > 0:
        print(
            f"Peak Time Diff: median = {np.median(dt_valid):+.2f} ns, "
            f"mean = {np.mean(dt_valid):+.2f} ns, std = {np.std(dt_valid):.2f} ns"
        )
    _plot_time_differences(
        data,
        os.path.join(args.out_dir, "time_differences.png"),
        est_label=est_label,
    )
    _plot_binned_rel_diff(
        data,
        "signal",
        os.path.join(args.out_dir, "rel_diff_vs_signal_strength.png"),
        est_label=est_label,
    )
    _plot_binned_rel_diff(
        data,
        "omega",
        os.path.join(args.out_dir, "rel_diff_vs_omega.png"),
        est_label=est_label,
    )
    thr_val, thr_unit = DEFAULT_MODE_THRESHOLDS[trace_mode]
    _plot_binned_rel_diff(
        data,
        "signal",
        os.path.join(args.out_dir, "rel_diff_vs_signal_strength_above_thresh.png"),
        est_label=est_label,
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )
    _plot_binned_rel_diff(
        data,
        "omega",
        os.path.join(args.out_dir, "rel_diff_vs_omega_above_thresh.png"),
        est_label=est_label,
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )
    _plot_fwhm_vs_omega_norm(
        data,
        os.path.join(args.out_dir, "fwhm_vs_omega_norm.png"),
        est_label=est_label,
    )
    _plot_fwhm_vs_omega_norm(
        data,
        os.path.join(args.out_dir, "fwhm_vs_omega_norm_above_thresh.png"),
        est_label=est_label,
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )


def _plot_fwhm_vs_omega_norm(
    data: Dict[str, np.ndarray],
    out_path: str,
    est_label: str = "RadioMorphing2",
    n_bins: int = 10,
    min_sim_tot: Optional[float] = None,
    unit_label: str = "",
) -> None:
    """Plot binned pulse FWHM (ns) vs omega / omega_Cherenkov for estimator vs ZHAireS."""
    x = data["omega_norm"]
    f_rm = data["fwhm_rm"]
    f_sim = data["fwhm_sim"]
    valid = np.isfinite(x) & np.isfinite(f_rm) & np.isfinite(f_sim) & (x > 0)
    if min_sim_tot is not None:
        valid &= data["sim_tot"] >= min_sim_tot
    if np.sum(valid) < 2:
        return

    xv = x[valid]
    edges = np.linspace(xv.min(), xv.max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(8, 5))
    for lbl, vals_all, col, shift in (
        ("ZHAireS", f_sim[valid], "black", -0.01),
        (est_label, f_rm[valid], "tab:blue", +0.01),
    ):
        bx, bm, bs = [], [], []
        for b in range(n_bins):
            m = (xv >= edges[b]) & (xv < edges[b + 1]) if b < n_bins - 1 else (xv >= edges[b]) & (xv <= edges[b + 1])
            if np.sum(m) < 2:
                continue
            bx.append(centers[b] + shift * (edges[-1] - edges[0]))
            bm.append(float(np.mean(vals_all[m])))
            bs.append(float(np.std(vals_all[m])))
        if bx:
            ax.errorbar(bx, bm, yerr=bs, fmt="o-", color=col, capsize=4, lw=1.6, label=f"{lbl} Mean ± Std")

    ax.axvline(1.0, color="crimson", linestyle="--", lw=1.2, label="Cherenkov cone (ω / ω_Ch = 1)")
    thr_note = f" (|Vec| ≥ {min_sim_tot:.1f} {unit_label})" if min_sim_tot is not None else ""
    ax.set_xlabel("Normalized Off-axis Angle ω / ω_Cherenkov")
    ax.set_ylabel("Pulse FWHM (ns)")
    ax.set_title(f"Pulse Width vs. Normalized Off-axis Angle: {est_label} vs. ZHAireS{thr_note}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
