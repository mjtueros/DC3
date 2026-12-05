#!/usr/bin/env python3
"""
Compare two or more TriggeredEvents SQLite databases against ZHAireS reference
simulations (and directly against each other).
"""

import argparse
import os
import sqlite3
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from CompareEstimatedvsZHAireS import DEFAULT_MODE_THRESHOLDS, collect_peak_comparisons, read_run_settings

_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]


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
    datasets: Sequence[Dict[str, np.ndarray]],
    labels: Sequence[str],
    mode: str,
    x_mode: str,
    out_path: str,
    n_bins: int = 8,
    min_sim_tot: Optional[float] = None,
    unit_label: str = "",
) -> None:
    """
    Overlay binned mean +/- std error bars and 95% central percentile shaded bands
    for all estimators vs ZHAireS signal strength or off-axis angle omega.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    panels = [
        ("Ex", "rm_ex", "sim_ex"),
        ("Ey", "rm_ey", "sim_ey"),
        ("Ez", "rm_ez", "sim_ez"),
        ("Total |Vec|", "rm_tot", "sim_tot"),
    ]
    n_est = len(datasets)

    for ax, (label, k_rm, k_sim) in zip(axes.flat, panels):
        x_pool = []
        for d in datasets:
            xv = d[k_sim] if x_mode == "signal" else (d["omega_norm"] if x_mode == "omega_norm" else d["omega"])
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

        for idx_est, (d, lbl) in enumerate(zip(datasets, labels)):
            col = _COLORS[idx_est % len(_COLORS)]
            offset_idx = idx_est - 0.5 * (n_est - 1)
            factor = 1.0 + 0.03 * offset_idx

            sim = d[k_sim]
            rm = d[k_rm]
            xv = sim if x_mode == "signal" else (d["omega_norm"] if x_mode == "omega_norm" else d["omega"])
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
                cx = centers[b] * factor if x_mode == "signal" else centers[b] + offset_idx * 0.015 * (edges[-1] - edges[0])
                bx.append(cx)
                b_mean.append(float(np.mean(vals)))
                b_std.append(float(np.std(vals)))
                p025, p975 = np.percentile(vals, [2.5, 97.5])
                b_p025.append(float(p025))
                b_p975.append(float(p975))

            if bx:
                bx_a = np.asarray(bx)
                ax.fill_between(bx_a, b_p025, b_p975, color=col, alpha=0.14, label=f"{lbl} 95% pct")
                ax.errorbar(bx_a, b_mean, yerr=b_std, fmt="o-", color=col, capsize=4, lw=1.6, label=f"{lbl} Mean ± Std")

        ax.axhline(0.0, color="black", linestyle=":", lw=1.1)
        if x_mode == "signal":
            ax.set_xscale("log")
            ax.set_xlabel(f"ZHAireS Peak {label}")
        elif x_mode == "omega_norm":
            ax.axvline(1.0, color="crimson", linestyle="--", lw=1.0)
            ax.set_xlabel("Normalized Off-axis Angle ω / ω_Cherenkov")
        else:
            ax.set_xlabel("Off-axis Angle ω (deg)")
        ax.set_ylabel("Relative Diff. (%)")
        ax.set_title(label)
        ax.grid(True, which="both" if x_mode == "signal" else "major", linestyle="--", alpha=0.4)
        ax.legend(loc="best", fontsize=7.0)

    x_title = "ZHAireS Signal Strength" if x_mode == "signal" else ("Normalized Off-axis Angle ω / ω_Ch" if x_mode == "omega_norm" else "Off-axis Angle ω")
    thr_note = f" (|Vec| ≥ {min_sim_tot:.1f} {unit_label})" if min_sim_tot is not None else ""
    title_str = " vs. ".join(labels)
    fig.suptitle(f"{title_str} ({mode}): Relative Diff. vs. {x_title}{thr_note}", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two or more TriggeredEvents SQLite databases against ZHAireS and each other."
    )
    parser.add_argument("dbs", nargs="+", help="Two or more TriggeredEvents SQLite databases.")
    parser.add_argument("--sim-dir", required=True, help="ZHAireS EventLibrary directory.")
    parser.add_argument("--sim-dir2", default=None, help="Optional separate ZHAireS EventLibrary directory for db2.")
    parser.add_argument("--out-dir", required=True, help="Directory to save comparison plots.")
    parser.add_argument("--labels", nargs="+", default=None, help="Display labels matching the input DBs.")
    parser.add_argument("--label1", default=None, help="Label for db1 (backwards compatible).")
    parser.add_argument("--label2", default=None, help="Label for db2 (backwards compatible).")
    parser.add_argument("--label3", default=None, help="Label for db3.")
    parser.add_argument("--trace-mode", default=None, choices=["efield", "voltage", "adc"], help="Override TraceMode.")
    args = parser.parse_args()

    if len(args.dbs) < 2:
        parser.error("Provide at least two SQLite databases to compare.")

    os.makedirs(args.out_dir, exist_ok=True)
    legacy_labels = [args.label1, args.label2, args.label3]

    datasets: List[Dict[str, np.ndarray]] = []
    summaries: List[Dict[str, object]] = []
    labels: List[str] = []
    modes: List[str] = []

    for idx, db_path in enumerate(args.dbs):
        sim_d = args.sim_dir2 if (idx == 1 and args.sim_dir2) else args.sim_dir
        rs = read_run_settings(db_path)
        mode = args.trace_mode or (
            rs.get("TraceMode") or rs.get("RadioMorphing2TraceMode") or rs.get("ArseneTraceMode") or "efield"
        ).strip().lower()
        rf_chain = rs.get("RFChain")
        if args.labels and idx < len(args.labels):
            lbl = args.labels[idx]
        elif idx < len(legacy_labels) and legacy_labels[idx]:
            lbl = legacy_labels[idx]
        else:
            lbl = rs.get("Interpolator") or os.path.splitext(os.path.basename(db_path))[0]
            if lbl == "ArseneEmulator":
                lbl = "ArseneInt"
            if mode in ("voltage", "adc"):
                rf_tag = "FarSimRF" if (rf_chain and "farsim" in rf_chain.lower()) else "ArseneRF"
                lbl = f"{lbl} ({rf_tag})"

        d = collect_peak_comparisons(db_path, sim_d, trace_mode=mode, rf_chain=rf_chain)
        datasets.append(d)
        summaries.append(_summarize(d))
        labels.append(lbl)
        modes.append(mode)

    mode0 = modes[0]
    title_str = " vs ".join(f"{l} ({m})" for l, m in zip(labels, modes))
    print(f"\n=== {title_str} against ZHAireS ===")
    print(f"{'Estimator':24s} | {'Pairs':>5s} | {'TOT Med':>8s} | {'TOT Mean':>9s} | {'TOT Std':>8s} | {'dt Med':>9s} | {'dt Std':>8s}")
    print("-" * 82)
    for lbl, s in zip(labels, summaries):
        print(
            f"{lbl:24s} | {s['n_pairs']:5d} | "
            f"{s['rel_med']:+7.2f}% | {s['rel_mean']:+8.2f}% | {s['rel_std']:7.2f}% | "
            f"{s['dt_med']:+7.2f}ns | {s['dt_std']:6.2f}ns"
        )

    # 1. Overlaid relative amplitude & arrival-time histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rel_bins = np.linspace(-100, 100, 35)
    dt_bins = np.linspace(-50, 50, 35)

    for idx, (lbl, s) in enumerate(zip(labels, summaries)):
        col = _COLORS[idx % len(_COLORS)]
        axes[0].hist(np.clip(s["rel_pct"], -100, 100), bins=rel_bins, alpha=0.45, color=col,
                     label=f"{lbl} (med={s['rel_med']:+.1f}%, std={s['rel_std']:.1f}%)")
        axes[1].hist(np.clip(s["dt_ns"], -50, 50), bins=dt_bins, alpha=0.45, color=col,
                     label=f"{lbl} (med={s['dt_med']:+.1f}ns, std={s['dt_std']:.1f}ns)")

    axes[0].axvline(0, color="black", linestyle=":", lw=1.0)
    axes[0].set_title(f"Peak |Vec| Rel. Diff. ({mode0})")
    axes[0].set_xlabel("(Est - ZHAireS) / ZHAireS (%)")
    axes[0].set_ylabel("Antennas")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].axvline(0, color="black", linestyle=":", lw=1.0)
    axes[1].set_title(f"Peak Arrival Time Diff. ({mode0})")
    axes[1].set_xlabel("t_peak(Est) - t_peak(ZHAireS) (ns)")
    axes[1].set_ylabel("Antennas")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"{' vs. '.join(labels)} (Relative to ZHAireS)", fontsize=13)
    fig.tight_layout()
    out_hist = os.path.join(args.out_dir, "estimator_comparison_histograms.png")
    fig.savefig(out_hist, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_hist}")

    # 2. Direct antenna-by-antenna pairwise scatter plots
    peak_maps = [_collect_direct_peaks(p) for p in args.dbs]
    pairs = [(i, j) for i in range(len(args.dbs)) for j in range(i + 1, len(args.dbs))]
    fig, axes_sc = plt.subplots(1, len(pairs), figsize=(6.0 * len(pairs), 5.5), squeeze=False)
    any_scatter = False
    for ax, (i, j) in zip(axes_sc.flat, pairs):
        common = sorted(set(peak_maps[i].keys()) & set(peak_maps[j].keys()))
        if not common:
            continue
        x = np.array([peak_maps[i][k] for k in common], dtype=float)
        y = np.array([peak_maps[j][k] for k in common], dtype=float)
        pos = (x > 0) & (y > 0)
        if not np.any(pos):
            continue
        any_scatter = True
        xv, yv = x[pos], y[pos]
        lo, hi = float(np.min([xv.min(), yv.min()])) * 0.85, float(np.max([xv.max(), yv.max()])) * 1.15
        xs = np.logspace(np.log10(lo), np.log10(hi), 200)
        ax.loglog(xs, xs, "k-", lw=1.2, label="y = x")
        ax.loglog(xs, xs * 1.1, "C1-.", lw=1.0, label="±10%")
        ax.loglog(xs, xs * 0.9, "C1-.", lw=1.0)
        ax.loglog(xs, xs * 1.2, "C3--", lw=1.0, label="±20%")
        ax.loglog(xs, xs * 0.8, "C3--", lw=1.0)
        ax.scatter(xv, yv, s=20, alpha=0.75, color="tab:blue")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{labels[i]} Peak |Vec|")
        ax.set_ylabel(f"{labels[j]} Peak |Vec|")
        ax.set_title(f"{labels[i]} vs. {labels[j]} (N={len(xv)})")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    if any_scatter:
        fig.tight_layout()
        out_sc = os.path.join(args.out_dir, "estimator_comparison_scatter.png")
        fig.savefig(out_sc, dpi=150)
        print(f"Saved: {out_sc}")
    plt.close(fig)

    _plot_binned_comparison(
        datasets, labels, mode0, "signal",
        os.path.join(args.out_dir, "rel_diff_vs_signal_strength.png"),
    )
    _plot_binned_comparison(
        datasets, labels, mode0, "omega",
        os.path.join(args.out_dir, "rel_diff_vs_omega.png"),
    )
    thr_val, thr_unit = DEFAULT_MODE_THRESHOLDS[mode0]
    _plot_binned_comparison(
        datasets, labels, mode0, "signal",
        os.path.join(args.out_dir, "rel_diff_vs_signal_strength_above_thresh.png"),
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )
    _plot_binned_comparison(
        datasets, labels, mode0, "omega",
        os.path.join(args.out_dir, "rel_diff_vs_omega_above_thresh.png"),
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )
    _plot_binned_comparison(
        datasets, labels, mode0, "omega_norm",
        os.path.join(args.out_dir, "rel_diff_vs_omega_norm.png"),
    )
    _plot_binned_comparison(
        datasets, labels, mode0, "omega_norm",
        os.path.join(args.out_dir, "rel_diff_vs_omega_norm_above_thresh.png"),
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )
    _plot_fwhm_comparison(
        datasets, labels, mode0,
        os.path.join(args.out_dir, "fwhm_vs_omega_norm.png"),
    )
    _plot_fwhm_comparison(
        datasets, labels, mode0,
        os.path.join(args.out_dir, "fwhm_vs_omega_norm_above_thresh.png"),
        min_sim_tot=thr_val,
        unit_label=thr_unit,
    )


def _plot_fwhm_comparison(
    datasets: Sequence[Dict[str, np.ndarray]],
    labels: Sequence[str],
    mode: str,
    out_path: str,
    n_bins: int = 10,
    min_sim_tot: Optional[float] = None,
    unit_label: str = "",
) -> None:
    """Overlay pulse FWHM (ns) vs omega / omega_Cherenkov for ZHAireS and all estimators."""
    x_pool = []
    for d in datasets:
        m = np.isfinite(d["omega_norm"]) & np.isfinite(d["fwhm_sim"]) & (d["omega_norm"] > 0)
        if min_sim_tot is not None:
            m &= d["sim_tot"] >= min_sim_tot
        if np.any(m):
            x_pool.append(d["omega_norm"][m])
    if not x_pool:
        return
    x_cat = np.concatenate(x_pool)
    edges = np.linspace(x_cat.min(), x_cat.max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    # Plot ZHAireS reference from first dataset
    d0 = datasets[0]
    m0 = np.isfinite(d0["omega_norm"]) & np.isfinite(d0["fwhm_sim"]) & (d0["omega_norm"] > 0)
    if min_sim_tot is not None:
        m0 &= d0["sim_tot"] >= min_sim_tot
    xv0, yv0 = d0["omega_norm"][m0], d0["fwhm_sim"][m0]
    bx0, bm0, bs0 = [], [], []
    for b in range(n_bins):
        mb = (xv0 >= edges[b]) & (xv0 < edges[b + 1]) if b < n_bins - 1 else (xv0 >= edges[b]) & (xv0 <= edges[b + 1])
        if np.sum(mb) < 2:
            continue
        bx0.append(centers[b] - 0.012 * (edges[-1] - edges[0]))
        bm0.append(float(np.mean(yv0[mb])))
        bs0.append(float(np.std(yv0[mb])))
    if bx0:
        ax.errorbar(bx0, bm0, yerr=bs0, fmt="s-", color="black", capsize=4, lw=1.8, label="ZHAireS Mean ± Std")

    n_est = len(datasets)
    for idx_est, (d, lbl) in enumerate(zip(datasets, labels)):
        col = _COLORS[idx_est % len(_COLORS)]
        shift = (idx_est + 0.5 - 0.5 * n_est) * 0.012 * (edges[-1] - edges[0])
        m = np.isfinite(d["omega_norm"]) & np.isfinite(d["fwhm_rm"]) & (d["omega_norm"] > 0)
        if min_sim_tot is not None:
            m &= d["sim_tot"] >= min_sim_tot
        xv, yv = d["omega_norm"][m], d["fwhm_rm"][m]
        bx, bm, bs = [], [], []
        for b in range(n_bins):
            mb = (xv >= edges[b]) & (xv < edges[b + 1]) if b < n_bins - 1 else (xv >= edges[b]) & (xv <= edges[b + 1])
            if np.sum(mb) < 2:
                continue
            bx.append(centers[b] + shift)
            bm.append(float(np.mean(yv[mb])))
            bs.append(float(np.std(yv[mb])))
        if bx:
            ax.errorbar(bx, bm, yerr=bs, fmt="o-", color=col, capsize=4, lw=1.6, label=f"{lbl} Mean ± Std")

    ax.axvline(1.0, color="crimson", linestyle="--", lw=1.2, label="Cherenkov cone (ω / ω_Ch = 1)")
    thr_note = f" (|Vec| ≥ {min_sim_tot:.1f} {unit_label})" if min_sim_tot is not None else ""
    ax.set_xlabel("Normalized Off-axis Angle ω / ω_Cherenkov")
    ax.set_ylabel("Pulse FWHM (ns)")
    ax.set_title(f"Pulse Width vs. Normalized Off-axis Angle ({mode}){thr_note}")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
