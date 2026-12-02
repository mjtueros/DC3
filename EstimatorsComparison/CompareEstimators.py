#!/usr/bin/env python3
"""
Compare any two TriggeredEvents SQLite databases against ZHAireS reference
simulations (and directly against each other).
"""

import argparse
import os
import sqlite3
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from CompareEstimatedvsZHAireS import DEFAULT_MODE_THRESHOLDS, collect_peak_comparisons, read_run_settings


def _summarize(data: Dict[str, np.ndarray]):
    sim = data["sim_tot"]
    est = data["rm_tot"]
    m = sim > 0
    rel = (est[m] - sim[m]) / sim[m] * 100.0
    dt = data["t_pk_rm"] - data["t_pk_sim"]
    dt = dt[np.isfinite(dt)]
    dt_clean = dt[np.abs(dt) <= 500.0]
    return {
        "n_pairs": int(len(sim)),
        "rel_pct": rel,
        "rel_med": float(np.median(rel)),
        "rel_mean": float(np.mean(rel)),
        "rel_std": float(np.std(rel)),
        "dt_ns": dt_clean,
        "dt_med": float(np.median(dt_clean)) if len(dt_clean) else np.nan,
        "dt_std": float(np.std(dt_clean)) if len(dt_clean) else np.nan,
    }


def _collect_direct_peaks(db_path: str) -> Dict[Tuple[str, str], float]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT e.EventName, a.AntennaID, a.Ex, a.Ey, a.Ez
        FROM AntennaTraces a
        JOIN Events e ON a.EventID = e.EventID
        """
    ).fetchall()
    conn.close()
    peaks: Dict[Tuple[str, str], float] = {}
    for ev_name, ant_id, bx, by, bz in rows:
        ex = np.frombuffer(bx, dtype=np.float32)
        ey = np.frombuffer(by, dtype=np.float32)
        ez = np.frombuffer(bz, dtype=np.float32)
        peaks[(str(ev_name), str(ant_id))] = float(np.max(np.sqrt(ex**2 + ey**2 + ez**2)))
    return peaks


def _plot_binned_comparison(
    d1: Dict[str, np.ndarray],
    d2: Dict[str, np.ndarray],
    label1: str,
    label2: str,
    mode: str,
    x_mode: str,
    out_path: str,
    n_bins: int = 8,
    min_sim_tot: float = None,
    unit_label: str = "",
) -> None:
    """
    Overlay binned mean +/- std error bars and 95% central percentile shaded bands
    for both estimators vs ZHAireS signal strength or off-axis angle omega.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |Vec|", "rm_tot", "sim_tot"),
    ]

    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        # Shared bin edges across both datasets
        x_pool = []
        for d in (d1, d2):
            xv = d[k_sim] if x_mode == "signal" else d["omega"]
            m = (d[k_sim] > 0) & np.isfinite(d[k_rm]) & np.isfinite(xv)
            if min_sim_tot is not None:
                m &= d["sim_tot"] >= min_sim_tot
            if x_mode == "signal":
                m &= xv > 0
            if np.any(m):
                x_pool.append(xv[m])
        if not x_pool:
            continue
        x_cat = np.concatenate(x_pool)
        if x_mode == "signal":
            edges = np.geomspace(x_cat.min(), x_cat.max(), n_bins + 1)
            centers = np.sqrt(edges[:-1] * edges[1:])
        else:
            edges = np.linspace(x_cat.min(), x_cat.max(), n_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])

        for idx_est, (d, lbl, col, factor) in enumerate(
            ((d1, label1, "tab:blue", 0.97), (d2, label2, "tab:orange", 1.03))
        ):
            sim = d[k_sim]
            rm = d[k_rm]
            xv = sim if x_mode == "signal" else d["omega"]
            valid = (sim > 0) & np.isfinite(rm) & np.isfinite(xv)
            if min_sim_tot is not None:
                valid &= d["sim_tot"] >= min_sim_tot
            if x_mode == "signal":
                valid &= xv > 0
            if np.sum(valid) < 2:
                continue
            xv_v = xv[valid]
            rel_pct = (rm[valid] - sim[valid]) / sim[valid] * 100.0

            bx, b_mean, b_std, b_p025, b_p975 = [], [], [], [], []
            for b in range(n_bins):
                if b < n_bins - 1:
                    m = (xv_v >= edges[b]) & (xv_v < edges[b + 1])
                else:
                    m = (xv_v >= edges[b]) & (xv_v <= edges[b + 1])
                if np.sum(m) < 2:
                    continue
                vals = rel_pct[m]
                cx = centers[b] * factor if x_mode == "signal" else centers[b] + (idx_est - 0.5) * 0.02 * (edges[-1] - edges[0])
                bx.append(cx)
                b_mean.append(float(np.mean(vals)))
                b_std.append(float(np.std(vals)))
                p025, p975 = np.percentile(vals, [2.5, 97.5])
                b_p025.append(float(p025))
                b_p975.append(float(p975))

            if bx:
                bx_a = np.asarray(bx)
                ax.fill_between(bx_a, b_p025, b_p975, color=col, alpha=0.16, label=f"{lbl} 95% pct")
                ax.errorbar(bx_a, b_mean, yerr=b_std, fmt="o-", color=col, capsize=4, lw=1.6, label=f"{lbl} Mean ± Std")

        ax.axhline(0.0, color="black", linestyle=":", lw=1.1)
        if x_mode == "signal":
            ax.set_xscale("log")
            ax.set_xlabel(f"ZHAireS Peak {label}")
        else:
            ax.set_xlabel("Off-axis Angle ω (deg)")
        ax.set_ylabel("Relative Diff. (%)")
        ax.set_title(label)
        ax.grid(True, which="both" if x_mode == "signal" else "major", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=7.5)

    x_title = "ZHAireS Signal Strength" if x_mode == "signal" else "Off-axis Angle ω"
    thr_note = f" (|Vec| ≥ {min_sim_tot:.1f} {unit_label})" if min_sim_tot is not None else ""
    fig.suptitle(f"{label1} vs. {label2} ({mode}): Relative Diff. vs. {x_title}{thr_note}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare any two TriggeredEvents SQLite databases against ZHAireS and each other."
    )
    parser.add_argument("db1", help="First TriggeredEvents SQLite database.")
    parser.add_argument("db2", help="Second TriggeredEvents SQLite database.")
    parser.add_argument("--sim-dir", required=True, help="ZHAireS EventLibrary directory for db1 (and db2 if --sim-dir2 omitted).")
    parser.add_argument("--sim-dir2", default=None, help="Optional separate ZHAireS EventLibrary directory for db2.")
    parser.add_argument("--out-dir", required=True, help="Directory to save comparison plots.")
    parser.add_argument("--label1", default=None, help="Label for db1 (defaults to Interpolator from RunSettings).")
    parser.add_argument("--label2", default=None, help="Label for db2 (defaults to Interpolator from RunSettings).")
    parser.add_argument("--trace-mode", default=None, choices=["efield", "voltage", "adc"], help="Override TraceMode.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sim_dir2 = args.sim_dir2 or args.sim_dir

    rs1 = read_run_settings(args.db1)
    rs2 = read_run_settings(args.db2)
    mode1 = args.trace_mode or (rs1.get("TraceMode") or "efield").strip().lower()
    mode2 = args.trace_mode or (rs2.get("TraceMode") or "efield").strip().lower()
    label1 = args.label1 or rs1.get("Interpolator") or os.path.splitext(os.path.basename(args.db1))[0]
    label2 = args.label2 or rs2.get("Interpolator") or os.path.splitext(os.path.basename(args.db2))[0]

    d1 = collect_peak_comparisons(args.db1, args.sim_dir, trace_mode=mode1)
    d2 = collect_peak_comparisons(args.db2, sim_dir2, trace_mode=mode2)
    s1 = _summarize(d1)
    s2 = _summarize(d2)

    print(f"\n=== {label1} ({mode1}) vs {label2} ({mode2}) against ZHAireS ===")
    print(f"{'Estimator':20s} | {'Pairs':>5s} | {'TOT Med':>8s} | {'TOT Mean':>9s} | {'TOT Std':>8s} | {'dt Med':>9s} | {'dt Std':>8s}")
    print("-" * 78)
    for lbl, s in ((label1, s1), (label2, s2)):
        print(
            f"{lbl:20s} | {s['n_pairs']:5d} | "
            f"{s['rel_med']:+7.2f}% | {s['rel_mean']:+8.2f}% | {s['rel_std']:7.2f}% | "
            f"{s['dt_med']:+7.2f}ns | {s['dt_std']:6.2f}ns"
        )

    # 1. Overlaid relative amplitude & arrival-time histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rel_bins = np.linspace(-100, 100, 35)
    dt_bins = np.linspace(-50, 50, 35)

    axes[0].hist(np.clip(s1["rel_pct"], -100, 100), bins=rel_bins, alpha=0.55, color="tab:blue",
                 label=f"{label1} (med={s1['rel_med']:+.1f}%, std={s1['rel_std']:.1f}%)")
    axes[0].hist(np.clip(s2["rel_pct"], -100, 100), bins=rel_bins, alpha=0.55, color="tab:orange",
                 label=f"{label2} (med={s2['rel_med']:+.1f}%, std={s2['rel_std']:.1f}%)")
    axes[0].axvline(0, color="black", linestyle=":", lw=1.0)
    axes[0].set_title(f"Peak |Vec| Rel. Diff. ({mode1})")
    axes[0].set_xlabel("(Est - ZHAireS) / ZHAireS (%)")
    axes[0].set_ylabel("Antennas")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].hist(np.clip(s1["dt_ns"], -50, 50), bins=dt_bins, alpha=0.55, color="tab:blue",
                 label=f"{label1} (med={s1['dt_med']:+.1f}ns, std={s1['dt_std']:.1f}ns)")
    axes[1].hist(np.clip(s2["dt_ns"], -50, 50), bins=dt_bins, alpha=0.55, color="tab:orange",
                 label=f"{label2} (med={s2['dt_med']:+.1f}ns, std={s2['dt_std']:.1f}ns)")
    axes[1].axvline(0, color="black", linestyle=":", lw=1.0)
    axes[1].set_title(f"Peak Arrival Time Diff. ({mode1})")
    axes[1].set_xlabel("t_peak(Est) - t_peak(ZHAireS) (ns)")
    axes[1].set_ylabel("Antennas")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"{label1} vs. {label2} (Relative to ZHAireS)", fontsize=13)
    fig.tight_layout()
    out_hist = os.path.join(args.out_dir, "estimator_comparison_histograms.png")
    fig.savefig(out_hist, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_hist}")

    # 2. Direct antenna-by-antenna scatter between db1 and db2
    p1 = _collect_direct_peaks(args.db1)
    p2 = _collect_direct_peaks(args.db2)
    common = sorted(set(p1.keys()) & set(p2.keys()))
    if common:
        x = np.array([p1[k] for k in common], dtype=float)
        y = np.array([p2[k] for k in common], dtype=float)
        pos = (x > 0) & (y > 0)
        if np.any(pos):
            xv, yv = x[pos], y[pos]
            lo, hi = float(np.min([xv.min(), yv.min()])) * 0.85, float(np.max([xv.max(), yv.max()])) * 1.15
            xs = np.logspace(np.log10(lo), np.log10(hi), 200)
            fig, ax = plt.subplots(figsize=(6.5, 6))
            ax.loglog(xs, xs, "k-", lw=1.2, label="y = x")
            ax.loglog(xs, xs * 1.1, "C1-.", lw=1.0, label="±10%")
            ax.loglog(xs, xs * 0.9, "C1-.", lw=1.0)
            ax.loglog(xs, xs * 1.2, "C3--", lw=1.0, label="±20%")
            ax.loglog(xs, xs * 0.8, "C3--", lw=1.0)
            ax.scatter(xv, yv, s=20, alpha=0.75, color="tab:blue")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_xlabel(f"{label1} Peak |Vec|")
            ax.set_ylabel(f"{label2} Peak |Vec|")
            ax.set_title(f"{label1} vs. {label2} ({mode1}, N={len(xv)})")
            ax.grid(True, which="both", linestyle="--", alpha=0.4)
            ax.legend(fontsize=8)
            fig.tight_layout()
            out_sc = os.path.join(args.out_dir, "estimator_comparison_scatter.png")
            fig.savefig(out_sc, dpi=150)
            plt.close(fig)
            print(f"Saved: {out_sc}")

    _plot_binned_comparison(
        d1, d2, label1, label2, mode1, "signal",
        os.path.join(args.out_dir, "rel_diff_vs_signal_strength.png"),
    )
    _plot_binned_comparison(
        d1, d2, label1, label2, mode1, "omega",
        os.path.join(args.out_dir, "rel_diff_vs_omega.png"),
    )
    thr_val, thr_unit = DEFAULT_MODE_THRESHOLDS[mode1]
    _plot_binned_comparison(
        d1, d2, label1, label2, mode1, "signal",
        os.path.join(args.out_dir, "rel_diff_vs_signal_strength_above_thresh.png"),
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )
    _plot_binned_comparison(
        d1, d2, label1, label2, mode1, "omega",
        os.path.join(args.out_dir, "rel_diff_vs_omega_above_thresh.png"),
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )


if __name__ == "__main__":
    main()
