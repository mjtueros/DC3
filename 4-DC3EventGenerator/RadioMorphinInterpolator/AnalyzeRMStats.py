#!/usr/bin/env python3
"""
Analyze RadioMorphing2 statistics recorded in a *_RMStats.sqlite database.

Prints summary metrics (interpolated traces, inner-ring exceptions, unused
reference library files, sub-threshold amplitude fractions) and generates plots:
  - rm_library_file_usage.png
  - rm_amplitude_histogram.png
  - rm_call_summary.png
"""

import argparse
import os
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_stats(db_path: str):
    """Load all raw RadioMorphing2 statistics tables from SQLite."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"RMStats database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT lf.Filename, lf.ThetaRef, lf.AzRef, lf.DSim,
               COALESCE(SUM(pu.NAntennas), 0) AS TotalUses
        FROM LibraryFiles lf
        LEFT JOIN PlaneUsage pu ON lf.Filename = pu.Filename
        GROUP BY lf.Filename, lf.ThetaRef, lf.AzRef, lf.DSim
        ORDER BY lf.ThetaRef ASC, lf.AzRef ASC, lf.DSim DESC
        """
    )
    library_usage = cur.fetchall()

    cur.execute(
        """
        SELECT CallID, ShowerName, EventName, CoreIdx, PrimaryType,
               Energy_EeV, Zenith_Deg, Azimuth_Deg,
               NAntTotal, NInterpolated, NInnerRing, NTriggered
        FROM CallStats
        ORDER BY CallID ASC
        """
    )
    calls = cur.fetchall()

    cur.execute("SELECT Amplitude FROM InterpolatedAmplitudes")
    amplitudes = np.array([row[0] for row in cur.fetchall()], dtype=np.float64)

    conn.close()
    return library_usage, calls, amplitudes


def print_summary(library_usage, calls, amplitudes, threshold):
    """Print textual summary of RadioMorphing2 statistics."""
    n_calls = len(calls)
    n_events = len({row[2] for row in calls})
    n_showers = len({row[1] for row in calls})

    total_ant = sum(row[8] for row in calls)
    total_interp = sum(row[9] for row in calls)
    total_inner = sum(row[10] for row in calls)
    total_trig = sum(row[11] for row in calls)

    inner_pct = (100.0 * total_inner / total_interp) if total_interp > 0 else 0.0
    interp_pct = (100.0 * total_interp / total_ant) if total_ant > 0 else 0.0

    print("=" * 72)
    print("RadioMorphing2 Statistics Summary")
    print("=" * 72)
    print(f"Showers processed              : {n_showers}")
    print(f"Events (shower+core attempts)  : {n_events}")
    print(f"Total RM2 calls (cores tested) : {n_calls}  (equiv. ZHAireS sims saved)")
    print(f"Total antennas across calls    : {total_ant}")
    print(f"Total interpolated traces      : {total_interp} ({interp_pct:.2f}% of antennas)")
    print(f"Total inner-ring exceptions    : {total_inner} ({inner_pct:.2f}% of interpolated)")
    print(f"Total triggered antennas       : {total_trig}")

    n_files = len(library_usage)
    unused = [row for row in library_usage if row[4] == 0]
    used = [row for row in library_usage if row[4] > 0]
    print("-" * 72)
    print(f"Reference library files        : {n_files} total | {len(used)} used | {len(unused)} unused (0 uses)")
    if unused:
        print("Unused library files:")
        for fname, theta_ref, az_ref, d_sim, _ in unused:
            print(f"  - {fname} (theta={theta_ref}, az={az_ref}, d={d_sim:.0f})")

    if len(amplitudes) > 0:
        print("-" * 72)
        print(f"Interpolated peak |E| (uV/m)   : N={len(amplitudes)}")
        print(
            f"  min={np.min(amplitudes):.2f}, median={np.median(amplitudes):.2f}, "
            f"mean={np.mean(amplitudes):.2f}, max={np.max(amplitudes):.2f}"
        )
        if threshold is not None:
            n_above = int(np.sum(amplitudes >= threshold))
            n_below = int(np.sum(amplitudes < threshold))
            pct_below = 100.0 * n_below / len(amplitudes)
            print(
                f"  threshold={threshold:.2f} uV/m -> above: {n_above}, "
                f"sub-threshold: {n_below} ({pct_below:.2f}%)"
            )
    print("=" * 72)


def plot_library_usage(library_usage, out_dir):
    """Plot bar chart of how many times each reference library file was used."""
    if not library_usage:
        return

    labels = [
        f"th{r[1]:.1f}_az{r[2]:.0f}_d{r[3]:.0f}"
        for r in library_usage
    ]
    counts = np.array([r[4] for r in library_usage], dtype=np.int64)
    colors = ["#d62728" if c == 0 else "#1f77b4" for c in counts]

    fig_height = max(6.0, 0.24 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, counts, color=colors, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Number of interpolated antennas using file")
    ax.set_title(
        f"Reference Library File Usage ({int(np.sum(counts == 0))} unused of {len(counts)} files, red = 0 uses)"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for i, c in enumerate(counts):
        ax.text(c, i, f" {c}", va="center", fontsize=6.5)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "RM-library_file_usage.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_amplitude_histogram(amplitudes, out_dir, threshold):
    """Plot log-y histogram of maximum interpolated trace amplitudes."""
    if len(amplitudes) == 0:
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    pos_amps = amplitudes[amplitudes > 0]
    if len(pos_amps) == 0:
        ax.hist(amplitudes, bins=30, color="#2ca02c", edgecolor="black", alpha=0.8)
    else:
        max_val = float(np.max(pos_amps))
        min_val = max(1e-2, float(np.min(pos_amps)))
        bins = np.logspace(np.log10(min_val), np.log10(max_val * 1.05), 50)
        ax.hist(pos_amps, bins=bins, color="#2ca02c", edgecolor="black", alpha=0.8)
        ax.set_xscale("log")

    ax.set_yscale("log")
    ax.set_xlabel("Peak interpolated |E| amplitude (uV/m)")
    ax.set_ylabel("Number of interpolated traces")
    ax.set_title("Peak Interpolated Trace Amplitude Distribution")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)

    if threshold is not None:
        ax.axvline(threshold, color="#d62728", linestyle="--", linewidth=2.0,
                   label=f"Threshold = {threshold:.1f} uV/m")
        n_below = int(np.sum(amplitudes < threshold))
        pct_below = 100.0 * n_below / len(amplitudes)
        ax.legend(title=f"Sub-threshold: {n_below}/{len(amplitudes)} ({pct_below:.1f}%)")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "RM-amplitude_histogram.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_call_summary(calls, out_dir):
    """Plot per-call distributions of interpolated traces and inner-ring exceptions."""
    if not calls:
        return

    n_interp = np.array([row[9] for row in calls], dtype=np.int64)
    n_inner = np.array([row[10] for row in calls], dtype=np.int64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.hist(n_interp, bins=30, color="#1f77b4", edgecolor="black", alpha=0.8)
    ax1.set_xlabel("Interpolated traces per RM2 call")
    ax1.set_ylabel("Number of calls")
    ax1.set_title(f"Interpolated Traces / Call (total={int(np.sum(n_interp))})")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.hist(n_inner, bins=max(10, min(30, int(np.max(n_inner)) + 1)),
             color="#ff7f0e", edgecolor="black", alpha=0.8)
    ax2.set_xlabel("Inner-ring exceptions per RM2 call")
    ax2.set_ylabel("Number of calls")
    ax2.set_title(f"Inner-Ring Exceptions / Call (total={int(np.sum(n_inner))})")
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "RM-call_summary.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    """CLI entry point for summarizing and plotting *_RMStats.sqlite."""
    parser = argparse.ArgumentParser(
        description="Analyze RadioMorphing2 statistics from a *_RMStats.sqlite database."
    )
    parser.add_argument(
        "--stats-db",
        required=True,
        help="Path to the *_RMStats.sqlite database.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory for output plots (defaults to the 'figures' subdirectory next to --stats-db).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional trigger threshold in uV/m to mark sub-threshold traces on the amplitude histogram.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.stats_db)), "figures")
    os.makedirs(out_dir, exist_ok=True)

    library_usage, calls, amplitudes = load_stats(args.stats_db)
    print_summary(library_usage, calls, amplitudes, args.threshold)
    plot_library_usage(library_usage, out_dir)
    plot_amplitude_histogram(amplitudes, out_dir, args.threshold)
    plot_call_summary(calls, out_dir)


if __name__ == "__main__":
    main()
