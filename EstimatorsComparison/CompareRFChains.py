#!/usr/bin/env python3
"""
Compare Arsene (DU_response_computation) vs. FarSim RF-chain responses on a ZHAireS EventLibrary.

Reads ``a{idx}.arsene.{mode}.trace`` (falling back to ``a{idx}.{mode}.trace``)
and ``a{idx}.farsim.{mode}.trace`` from each event directory in ``sim_dir`` and
produces summary statistics and diagnostic plots.
"""

import argparse
import glob
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _parse_sry(sry_path: str) -> Tuple[float, float, float, float]:
    zen = az = alt_m = xmax_km = None
    with open(sry_path, "r") as f:
        for line in f:
            if "Primary zenith angle:" in line:
                zen = float(re.search(r"([0-9.+-]+)\s*deg", line).group(1))
            elif "Primary azimuth angle:" in line:
                az = float(re.search(r"([0-9.+-]+)\s*deg", line).group(1))
            elif "Ground altitude:" in line:
                alt_m = float(re.search(r"([0-9.+-]+)\s*km", line).group(1)) * 1000.0
            elif "Distance To Xmax:" in line:
                xmax_km = float(re.search(r"([0-9.+-]+)\s*km", line).group(1))
    if None in (zen, az, alt_m, xmax_km):
        raise ValueError(f"Missing geometry fields in '{sry_path}'")
    return zen, az, alt_m, xmax_km


def collect_rfchain_pairs(sim_dir: str, mode: str = "voltage") -> Dict[str, np.ndarray]:
    sim_path = Path(sim_dir)
    event_dirs = sorted(d for d in sim_path.iterdir() if d.is_dir() and (d / "antpos.dat").is_file())
    if not event_dirs:
        raise RuntimeError(f"No event directories with antpos.dat found in '{sim_dir}'")

    records: List[Tuple[float, ...]] = []
    f_grid = np.linspace(0.0, 300.0, 151)  # MHz
    spec_arsene_sum = np.zeros((len(f_grid), 4), dtype=float)  # SN, EW, Z, TOT
    spec_farsim_sum = np.zeros((len(f_grid), 4), dtype=float)
    n_spec = 0

    for ev_dir in event_dirs:
        sry_files = sorted(ev_dir.glob("*.sry"))
        if not sry_files:
            continue
        zen, az, alt_m, xmax_km = _parse_sry(str(sry_files[0]))
        zen_r, az_r = np.radians(zen), np.radians(az)
        k_vec = np.array([np.sin(zen_r) * np.cos(az_r), np.sin(zen_r) * np.sin(az_r), np.cos(zen_r)], dtype=float)
        core = np.array([0.0, 0.0, alt_m], dtype=float)
        xmax_pos = core + xmax_km * 1000.0 * k_vec
        uv_axis = (core - xmax_pos) / np.linalg.norm(core - xmax_pos)

        with open(ev_dir / "antpos.dat", "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                idx0 = int(parts[0]) - 1
                arsene_file = ev_dir / f"a{idx0}.arsene.{mode}.trace"
                if not arsene_file.is_file():
                    arsene_file = ev_dir / f"a{idx0}.{mode}.trace"
                farsim_file = ev_dir / f"a{idx0}.farsim.{mode}.trace"
                if not (arsene_file.is_file() and farsim_file.is_file()):
                    continue

                da = np.loadtxt(arsene_file)
                df = np.loadtxt(farsim_file)
                if da.ndim != 2 or df.ndim != 2 or da.shape[1] < 4 or df.shape[1] < 4:
                    continue

                ant_pos = np.array([float(parts[2]), float(parts[3]), float(parts[4])], dtype=float)
                r_core = float(np.linalg.norm(ant_pos - core))
                v_ant = ant_pos - xmax_pos
                omega_deg = float(np.degrees(np.arccos(np.clip(np.dot(v_ant / np.linalg.norm(v_ant), uv_axis), -1.0, 1.0))))

                ta, ca = da[:, 0], da[:, 1:4]
                tf, cf = df[:, 0], df[:, 1:4]
                mod_a = np.linalg.norm(ca, axis=1)
                mod_f = np.linalg.norm(cf, axis=1)

                pa_sn, pa_ew, pa_z = np.max(np.abs(ca), axis=0)
                pf_sn, pf_ew, pf_z = np.max(np.abs(cf), axis=0)
                pa_tot = float(np.max(mod_a))
                pf_tot = float(np.max(mod_f))
                ta_pk = float(ta[int(np.argmax(mod_a))]) if pa_tot > 0 else np.nan
                tf_pk = float(tf[int(np.argmax(mod_f))]) if pf_tot > 0 else np.nan

                records.append((r_core, omega_deg, zen, pa_sn, pa_ew, pa_z, pa_tot, pf_sn, pf_ew, pf_z, pf_tot, ta_pk, tf_pk))

                # Accumulate amplitude spectra per polarization (SN, EW, Z) and Total, normalized by dt
                dta_s = float(np.median(np.diff(ta))) * 1e-9
                dtf_s = float(np.median(np.diff(tf))) * 1e-9
                fa = np.fft.rfftfreq(len(ta), d=dta_s) / 1e6
                ff = np.fft.rfftfreq(len(tf), d=dtf_s) / 1e6
                sa_pol = np.abs(np.fft.rfft(ca, axis=0) * dta_s)  # (n_f, 3)
                sf_pol = np.abs(np.fft.rfft(cf, axis=0) * dtf_s)
                sa_tot = np.sqrt(np.sum(sa_pol ** 2, axis=1))
                sf_tot = np.sqrt(np.sum(sf_pol ** 2, axis=1))
                for k in range(3):
                    spec_arsene_sum[:, k] += np.interp(f_grid, fa, sa_pol[:, k], left=0.0, right=0.0)
                    spec_farsim_sum[:, k] += np.interp(f_grid, ff, sf_pol[:, k], left=0.0, right=0.0)
                spec_arsene_sum[:, 3] += np.interp(f_grid, fa, sa_tot, left=0.0, right=0.0)
                spec_farsim_sum[:, 3] += np.interp(f_grid, ff, sf_tot, left=0.0, right=0.0)
                n_spec += 1

    if not records:
        raise RuntimeError(f"No matched (arsene, farsim) {mode} trace pairs found in '{sim_dir}'.")

    arr = np.asarray(records, dtype=np.float64)
    return {
        "r_core": arr[:, 0],
        "omega": arr[:, 1],
        "zenith": arr[:, 2],
        "a_sn": arr[:, 3],
        "a_ew": arr[:, 4],
        "a_z": arr[:, 5],
        "a_tot": arr[:, 6],
        "f_sn": arr[:, 7],
        "f_ew": arr[:, 8],
        "f_z": arr[:, 9],
        "f_tot": arr[:, 10],
        "t_a": arr[:, 11],
        "t_f": arr[:, 12],
        "freq_mhz": f_grid,
        "spec_arsene": spec_arsene_sum / max(1, n_spec),
        "spec_farsim": spec_farsim_sum / max(1, n_spec),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Arsene RFChain vs FarSim RFChain on an EventLibrary.")
    parser.add_argument(
        "sim_dir",
        nargs="?",
        default=str(Path(__file__).resolve().parent.parent / "DebugLibraryZHAireS" / "DEBUGEventLibrary"),
        help="Path to ZHAireS EventLibrary directory.",
    )
    parser.add_argument("--mode", choices=["voltage", "adc"], default="voltage")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or str(Path(__file__).resolve().parent / f"CompareRFChains_{args.mode}")
    os.makedirs(out_dir, exist_ok=True)
    unit = "µV" if args.mode == "voltage" else "ADC"

    data = collect_rfchain_pairs(args.sim_dir, mode=args.mode)
    print(f"Matched antenna pairs ({args.mode}): {len(data['a_tot'])}")
    for comp, label in (("sn", "SN (ch0)"), ("ew", "EW (ch1)"), ("z", "Z (ch2)"), ("tot", "TOT")):
        a = data[f"a_{comp}"]
        f = data[f"f_{comp}"]
        m = a > 0
        rel = (f[m] - a[m]) / a[m]
        print(f"  {label:8s}: median rel diff = {np.median(rel)*100:+.2f}%, mean = {np.mean(rel)*100:+.2f}%, std = {np.std(rel)*100:.2f}%, median ratio = {np.median(f[m]/a[m]):.3f}")

    dt = data["t_f"] - data["t_a"]
    dt = dt[np.isfinite(dt)]
    print(f"  Peak Time Diff (FarSimRF - ArseneRF): median = {np.median(dt):+.2f} ns, mean = {np.mean(dt):+.2f} ns, std = {np.std(dt):.2f} ns")

    # 1. 2x2 Scatter plot
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (comp, title) in zip(axes.ravel(), [("sn", "SN (ch0)"), ("ew", "EW (ch1)"), ("z", "Z (ch2)"), ("tot", "Total |V|")]):
        a = data[f"a_{comp}"]
        f = data[f"f_{comp}"]
        m = (a > 0) & (f > 0)
        ax.loglog(a[m], f[m], ".", alpha=0.65, ms=6)
        lo = min(a[m].min(), f[m].min()) * 0.8
        hi = max(a[m].max(), f[m].max()) * 1.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="1:1")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Arsene RFChain [{unit}]")
        ax.set_ylabel(f"FarSim RFChain [{unit}]")
        ax.set_title(f"{title} (med ratio {np.median(f[m]/a[m]):.2f})")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle(f"FarSim RFChain vs. Arsene RFChain ({args.mode})", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "rfchain_peaks_scatter.png"), dpi=150)
    plt.close(fig)

    # 2. Mean Spectrum comparison per polarization (SN, EW, Z, Total)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
    for k, (ax, title) in enumerate(zip(axes.ravel(), ["SN (ch0)", "EW (ch1)", "Z (ch2)", "Total"])):
        ax.plot(data["freq_mhz"], data["spec_arsene"][:, k], lw=1.8, label="ArseneRF (DU_response)")
        ax.plot(data["freq_mhz"], data["spec_farsim"][:, k], lw=1.8, label="FarSimRF (native)")
        ax.set_title(title)
        ax.set_ylabel("Mean |FFT| * dt [arb.]")
        ax.set_xlim(0, 300)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Frequency [MHz]")
    fig.suptitle(f"Mean RF-Chain Output Spectrum by Polarization ({args.mode})", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "rfchain_spectra_comparison.png"), dpi=150)
    plt.close(fig)

    # 3. Time difference histogram
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(dt, bins=30, alpha=0.8, edgecolor="black")
    ax.axvline(np.median(dt), color="red", ls="--", label=f"Median {np.median(dt):+.2f} ns")
    ax.set_xlabel("t_peak(FarSimRF) - t_peak(ArseneRF) [ns]")
    ax.set_ylabel("Antennas")
    ax.set_title(f"Peak Time Difference ({args.mode})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "rfchain_time_differences.png"), dpi=150)
    plt.close(fig)

    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
