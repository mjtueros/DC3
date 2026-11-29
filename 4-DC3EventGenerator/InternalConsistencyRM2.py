#!/usr/bin/env python3
"""
Internal Consistency Test for RadioMorphing2.

Uses the extra/random antennas (indices >= 176, i.e. A176..A192) stored in the
193-antenna reference simulations as ground truth, predicts them with
RadioMorphing2 from the 176 starshape antennas (A0..A175), and generates
diagnostic plots of relative amplitude error and peak-time difference vs.
opening angle (omega), zenith, shower-plane azimuth (phi), d_sim, and amplitude.

Supports both:
  - Default in-plane mode: tests 2D angular starshape interpolation on each plane.
  - --leave-one-out mode: removes the target plane from the library before calling
    RadioMorphing2, testing both radial (1/R) scaling and 2D interpolation.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RMI_DIR = os.path.join(THIS_DIR, "RadioMorphinInterpolator")
sys.path.insert(0, RMI_DIR)

import AntennaInterpolator2 as rmi2
from RadioMorphing2.PlaneSelection import get_antenna_angles
from RadioMorphing2.RadioMorphing2 import run_radiomorphing


def run_internal_consistency(rm_library, leave_one_out: bool = False, max_planes: int = None):
    """Evaluate RadioMorphing2 on all valid random antennas (index >= 176)."""
    records = []
    n_planes_tested = 0
    n_outside = 0

    for (theta_ref, az_ref), planes_list in sorted(rm_library["planes"].items()):
        for idx_in_list, plane in enumerate(list(planes_list)):
            if max_planes is not None and n_planes_tested >= max_planes:
                break
            n_ant = len(plane["positions"])
            init_shape = int(plane["initial_shape"])
            if n_ant <= init_shape:
                continue

            valid_rand_indices = [
                i for i in range(init_shape, n_ant) if plane["valid_trace"][i]
            ]
            if not valid_rand_indices:
                continue

            n_planes_tested += 1
            target_positions = plane["positions"][valid_rand_indices]
            target_shower = {
                "primary": "Iron",
                "energy": float(plane["energy"]),
                "zenith": float(plane["zenith"]),
                "azimuth": float(plane["azimuth"]),
                "injection": float(plane["injection"]),
                "altitude": float(plane["glevel"]),
                "fluctuations": False,
                "xmax_distance_km": float(plane["xmax_dist"]) / 1000.0,
            }

            if leave_one_out:
                orig_list = rm_library["planes"][(theta_ref, az_ref)]
                if len(orig_list) <= 1:
                    continue
                rm_library["planes"][(theta_ref, az_ref)] = [
                    p for j, p in enumerate(orig_list) if j != idx_in_list
                ]
                try:
                    traces_pred = run_radiomorphing(
                        rm_library, target_shower, target_positions
                    )
                finally:
                    rm_library["planes"][(theta_ref, az_ref)] = orig_list
            else:
                traces_pred = run_radiomorphing(
                    rm_library, target_shower, target_positions
                )

            # Compute (phi, omega) for each random antenna relative to the shower
            _, des_angles, _ = get_antenna_angles(
                float(plane["zenith"]),
                float(plane["azimuth"]),
                plane["xmax_pos"],
                plane["positions"][:init_shape],
                target_positions,
                float(plane["glevel"]),
                float(plane["inclination"]),
            )

            ntbins = int(plane["ntbins"])
            dt = float(plane["dt"])
            t_min = float(plane["t_min"])
            t_true_axis = np.linspace(t_min, t_min + (ntbins - 1) * dt, ntbins)

            for j, ant_idx in enumerate(valid_rand_indices):
                e_pred = traces_pred[j, 1:, :]  # (3, ntbins)
                pred_tot_trace = np.sqrt(np.sum(e_pred**2, axis=0))
                pk_pred_tot = float(np.max(pred_tot_trace))
                if pk_pred_tot <= 0.0:
                    n_outside += 1
                    continue

                e_true = np.fft.irfft(
                    plane["rfft_E"][ant_idx], n=ntbins, axis=0
                ).T  # (3, ntbins)
                true_tot_trace = np.sqrt(np.sum(e_true**2, axis=0))
                pk_true_tot = float(np.max(true_tot_trace))
                if pk_true_tot <= 0.0:
                    continue

                pk_pred_xyz = np.max(np.abs(e_pred), axis=1)
                pk_true_xyz = np.max(np.abs(e_true), axis=1)

                t_pk_pred = float(traces_pred[j, 0, np.argmax(pred_tot_trace)])
                t_pk_true = float(t_true_axis[np.argmax(true_tot_trace)])

                records.append(
                    {
                        "theta_ref": float(theta_ref),
                        "az_ref": float(az_ref),
                        "d_km": float(plane["d_sim"]) / 1000.0,
                        "phi": float(des_angles[j, 1]),
                        "omega": float(des_angles[j, 2]),
                        "z_m": float(target_positions[j, 2]),
                        "pred_tot": pk_pred_tot,
                        "true_tot": pk_true_tot,
                        "rel_tot": 100.0 * (pk_pred_tot - pk_true_tot) / pk_true_tot,
                        "rel_ex": 100.0 * (pk_pred_xyz[0] - pk_true_xyz[0]) / pk_true_xyz[0]
                        if pk_true_xyz[0] > 0
                        else np.nan,
                        "rel_ey": 100.0 * (pk_pred_xyz[1] - pk_true_xyz[1]) / pk_true_xyz[1]
                        if pk_true_xyz[1] > 0
                        else np.nan,
                        "rel_ez": 100.0 * (pk_pred_xyz[2] - pk_true_xyz[2]) / pk_true_xyz[2]
                        if pk_true_xyz[2] > 0
                        else np.nan,
                        "dt_peak": t_pk_pred - t_pk_true,
                    }
                )
        if max_planes is not None and n_planes_tested >= max_planes:
            break

    return records, n_planes_tested, n_outside


def print_summary(records, n_planes, n_outside, leave_one_out):
    """Print numerical summary of internal consistency metrics."""
    mode_str = "leave-one-plane-out" if leave_one_out else "in-plane (2D angular)"
    print("=" * 72)
    print(f"RadioMorphing2 Internal Consistency Test ({mode_str})")
    print("=" * 72)
    print(f"Planes tested          : {n_planes}")
    print(f"Matched random antennas: {len(records)}")
    print(f"Outside starshape      : {n_outside}")
    if not records:
        return

    for label, key in [
        ("Peak TOT rel diff (%)", "rel_tot"),
        ("Peak EX  rel diff (%)", "rel_ex"),
        ("Peak EY  rel diff (%)", "rel_ey"),
        ("Peak EZ  rel diff (%)", "rel_ez"),
    ]:
        arr = np.array([r[key] for r in records], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        p16, p50, p84 = np.percentile(arr, [16, 50, 84])
        print(
            f"{label:22s}: median={p50:+6.2f}%, mean={np.mean(arr):+6.2f}%, "
            f"std={np.std(arr):6.2f}% (16-84%: [{p16:+.2f}%, {p84:+.2f}%])"
        )

    dt_arr = np.array([r["dt_peak"] for r in records], dtype=np.float64)
    print(
        f"{'dt_peak (ns)':22s}: median={np.median(dt_arr):+6.2f}, "
        f"mean={np.mean(dt_arr):+6.2f}, std={np.std(dt_arr):6.2f}"
    )
    print("=" * 72)


def _binned_stats(x, y, edges):
    """Return bin centers, medians, p16, p84 for x-bins."""
    cx, med, lo, hi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b) & np.isfinite(y)
        if np.sum(m) >= 3:
            cx.append(0.5 * (a + b))
            p16, p50, p84 = np.percentile(y[m], [16, 50, 84])
            med.append(p50)
            lo.append(p50 - p16)
            hi.append(p84 - p50)
    return np.array(cx), np.array(med), np.array(lo), np.array(hi)


def make_plots(records, out_dir):
    """Generate diagnostic plots from internal consistency records."""
    if not records:
        return
    os.makedirs(out_dir, exist_ok=True)

    theta = np.array([r["theta_ref"] for r in records])
    d_km = np.array([r["d_km"] for r in records])
    phi = np.array([r["phi"] for r in records])
    omega = np.array([r["omega"] for r in records])
    pred_tot = np.array([r["pred_tot"] for r in records])
    true_tot = np.array([r["true_tot"] for r in records])
    rel_tot = np.array([r["rel_tot"] for r in records])
    dt_peak = np.array([r["dt_peak"] for r in records])

    # 1. RM2 vs Truth peak |E|
    fig, ax = plt.subplots(figsize=(7, 6.5))
    sc = ax.scatter(true_tot, pred_tot, c=omega, cmap="viridis", s=10, alpha=0.65)
    lims = [max(1.0, min(true_tot.min(), pred_tot.min())), max(true_tot.max(), pred_tot.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="1:1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True Peak |E| (uV/m)")
    ax.set_ylabel("RM2 Predicted Peak |E| (uV/m)")
    ax.set_title("Internal Consistency: RM2 vs. True Peak |E|")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend()
    plt.colorbar(sc, ax=ax, label="Opening angle omega (deg)")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ic_peaks_rm_vs_truth.png"), dpi=150)
    plt.close(fig)

    # 2. Relative error vs omega
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(omega, rel_tot, s=8, alpha=0.35, color="#1f77b4")
    edges = np.linspace(0.0, float(np.percentile(omega, 99.5)), 22)
    cx, med, lo, hi = _binned_stats(omega, rel_tot, edges)
    if len(cx):
        ax.errorbar(cx, med, yerr=[lo, hi], fmt="o-", color="#d62728", linewidth=1.8, capsize=3, label="Median & 16-84%")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Opening angle omega (deg)")
    ax.set_ylabel("Peak |E| relative diff: (RM2 - True)/True (%)")
    ax.set_title("Internal Consistency: Relative Error vs. Opening Angle (omega)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ic_rel_diff_vs_omega.png"), dpi=150)
    plt.close(fig)

    # 3. Relative error vs zenith
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(theta, rel_tot, s=8, alpha=0.35, color="#1f77b4")
    u_zen = np.unique(theta)
    meds, los, his, z_ok = [], [], [], []
    for z in u_zen:
        m = theta == z
        if np.sum(m) >= 3:
            p16, p50, p84 = np.percentile(rel_tot[m], [16, 50, 84])
            z_ok.append(z)
            meds.append(p50)
            los.append(p50 - p16)
            his.append(p84 - p50)
    if z_ok:
        ax.errorbar(z_ok, meds, yerr=[los, his], fmt="o-", color="#d62728", linewidth=1.8, capsize=3, label="Median & 16-84%")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Reference zenith angle (deg)")
    ax.set_ylabel("Peak |E| relative diff (%)")
    ax.set_title("Internal Consistency: Relative Error vs. Zenith Angle")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ic_rel_diff_vs_zenith.png"), dpi=150)
    plt.close(fig)

    # 4. Relative error vs shower-plane azimuth phi
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(phi, rel_tot, s=8, alpha=0.35, color="#2ca02c")
    edges_phi = np.linspace(-180.0, 180.0, 25)
    cx, med, lo, hi = _binned_stats(phi, rel_tot, edges_phi)
    if len(cx):
        ax.errorbar(cx, med, yerr=[lo, hi], fmt="o-", color="#d62728", linewidth=1.8, capsize=3, label="Median & 16-84%")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Shower-plane azimuth phi (deg)")
    ax.set_ylabel("Peak |E| relative diff (%)")
    ax.set_title("Internal Consistency: Relative Error vs. Shower-Plane Azimuth (phi)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ic_rel_diff_vs_phi.png"), dpi=150)
    plt.close(fig)

    # 5. Relative error vs d_sim
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(d_km, rel_tot, s=8, alpha=0.35, color="#9467bd")
    edges_d = np.linspace(float(np.min(d_km)), float(np.max(d_km)) + 1.0, 20)
    cx, med, lo, hi = _binned_stats(d_km, rel_tot, edges_d)
    if len(cx):
        ax.errorbar(cx, med, yerr=[lo, hi], fmt="o-", color="#d62728", linewidth=1.8, capsize=3, label="Median & 16-84%")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Plane distance d_sim (km)")
    ax.set_ylabel("Peak |E| relative diff (%)")
    ax.set_title("Internal Consistency: Relative Error vs. d_sim")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ic_rel_diff_vs_dsim.png"), dpi=150)
    plt.close(fig)

    # 6. Histograms of relative error and dt_peak
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    clipped = np.clip(rel_tot, -100, 100)
    ax1.hist(clipped, bins=60, color="#1f77b4", edgecolor="black", alpha=0.8)
    ax1.axvline(0.0, color="black", linestyle="--")
    ax1.axvline(float(np.median(rel_tot)), color="#d62728", linestyle="-", label=f"Median = {np.median(rel_tot):+.2f}%")
    ax1.set_xlabel("Peak |E| relative diff (%)")
    ax1.set_ylabel("Antennas")
    ax1.set_title("Peak |E| Relative Error Distribution")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.hist(np.clip(dt_peak, -20, 20), bins=50, color="#ff7f0e", edgecolor="black", alpha=0.8)
    ax2.axvline(0.0, color="black", linestyle="--")
    ax2.axvline(float(np.median(dt_peak)), color="#d62728", linestyle="-", label=f"Median = {np.median(dt_peak):+.2f} ns")
    ax2.set_xlabel("Peak time diff: t_RM2 - t_True (ns)")
    ax2.set_ylabel("Antennas")
    ax2.set_title("Peak Arrival Time Residual Distribution")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ic_error_distributions.png"), dpi=150)
    plt.close(fig)
    print(f"Saved 6 diagnostic plots to {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Internal consistency test of RadioMorphing2 on reference random antennas (A176..A192)."
    )
    parser.add_argument(
        "--library",
        default=None,
        help="Path to SelectedPlane directory (defaults to built-in RM2 library).",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(THIS_DIR, "RM2_InternalConsistencyPlots"),
        help="Output directory for diagnostic plots.",
    )
    parser.add_argument(
        "--leave-one-out",
        action="store_true",
        help="Remove each target plane from the library before predicting its random antennas.",
    )
    parser.add_argument(
        "--max-planes",
        type=int,
        default=None,
        help="Optional cap on number of planes to test (for quick runs).",
    )
    args = parser.parse_args()

    rm_library = rmi2.InitInterpolator(LibraryPath=args.library, trace_mode="efield")
    records, n_planes, n_outside = run_internal_consistency(
        rm_library, leave_one_out=args.leave_one_out, max_planes=args.max_planes
    )
    print_summary(records, n_planes, n_outside, args.leave_one_out)
    make_plots(records, args.out_dir)


if __name__ == "__main__":
    main()
