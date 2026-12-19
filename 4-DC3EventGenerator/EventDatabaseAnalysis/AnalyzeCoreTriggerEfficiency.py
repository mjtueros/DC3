"""
Analyze spatial trigger efficiency over the sampled core area from a DC3
TriggeredEvents.sqlite database.

Generates:
1. Overall 2D trigger efficiency map across all tested cores.
2. 4x4 grid of 2D trigger efficiency maps binned by zenith (4 bins) and energy
   (4 bins), using a shared 0-100% color scale.
"""

import argparse
import csv
import math
import os
import sqlite3
import sys
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "DC3Common"))
import Hexagon


def load_antenna_positions(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load antenna (Westing, Northing) positions in meters from RTK CSV."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Antennas CSV not found: '{csv_path}'")
    ant_n, ant_w = [], []
    with open(csv_path, "r", newline="") as f:
        lines = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(lines)
        for row in reader:
            ant_n.append(float(row["CS_X_North_m"]))
            ant_w.append(float(row["CS_Y_West_m"]))
    return np.asarray(ant_w, dtype=np.float64), np.asarray(ant_n, dtype=np.float64)


def load_tested_cores(
    db_path: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Load all tested core positions, parent shower parameters, and weights from ``db_path``.

    Returns
    -------
    core_n, core_w : np.ndarray
        Core coordinates in meters.
    triggered : np.ndarray (bool)
        Whether each core triggered.
    energy_eev : np.ndarray
        Shower energy in EeV.
    zenith_deg : np.ndarray
        Shower zenith angle in degrees.
    azimuth_deg : np.ndarray
        Shower azimuth angle in degrees.
    shower_weight : np.ndarray
        Pre-trigger shower weight (``ShowerWeight``).
    event_id : np.ndarray (int)
        EventID for grouping cores by shower.
    area_km2 : float
        Sampled hexagon/ring area in km^2 from ``RunSettings``.
    """
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"SQLite database not found: '{db_path}'")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT t.Core_N, t.Core_W, t.Triggered,
               e.Energy_GeV / 1e9 AS Energy_EeV, e.Zenith_Deg, e.Azimuth_Deg,
               e.ShowerWeight, e.EventID
        FROM TestedCores t
        JOIN Events e ON t.EventID = e.EventID
        """
    ).fetchall()
    rs_map = dict(conn.execute("SELECT Name, Value FROM RunSettings").fetchall())
    conn.close()

    if not rows:
        raise RuntimeError(f"No rows found in TestedCores joined with Events in '{db_path}'.")

    hex_size = float(rs_map.get("hex_size", 7000.0))
    hex_inner = float(rs_map.get("hex_inner", 0.0))
    area_km2 = 1.5 * math.sqrt(3.0) * ((hex_size / 1000.0) ** 2 - (hex_inner / 1000.0) ** 2)

    arr = np.asarray(rows, dtype=np.float64)
    return (
        arr[:, 0],
        arr[:, 1],
        arr[:, 2].astype(bool),
        arr[:, 3],
        arr[:, 4],
        arr[:, 5],
        arr[:, 6],
        arr[:, 7].astype(np.int64),
        area_km2,
    )


def load_event_rates(db_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (energy_eev, zenith_deg, natural_rate_yr) for triggered events."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT Energy_GeV / 1e9, Zenith_Deg, NaturalRate_per_yr
        FROM Events
        WHERE Triggers > 0 AND NaturalRate_per_yr IS NOT NULL
        """
    ).fetchall()
    conn.close()
    if not rows:
        return np.array([]), np.array([]), np.array([])
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def load_hex_and_natural_cores(db_path: str):
    """Load tested cores with hexagonal radius, ShowerWeight, NaturalWeight, NaturalRate_per_yr, EventID, and RunSettings."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT t.Core_N, t.Core_W, t.Triggered,
               e.ShowerWeight, e.NaturalRate_per_yr, e.Triggers, e.EventID, e.Zenith_Deg,
               e.ShowerName, e.Tries
        FROM TestedCores t
        JOIN Events e ON t.EventID = e.EventID
        """
    ).fetchall()
    rs_map = dict(conn.execute("SELECT Name, Value FROM RunSettings").fetchall())
    conn.close()

    arr = np.asarray([r[:8] for r in rows], dtype=np.float64)
    center_n = float(rs_map.get("center_n", 0.0))
    center_w = float(rs_map.get("center_w", 0.0))
    hex_size_km = float(rs_map.get("hex_size", 7000.0)) / 1000.0
    hex_inner_km = float(rs_map.get("hex_inner", 0.0)) / 1000.0
    reuse = float(rs_map.get("reuse", 1.0))
    area_km2 = Hexagon.area_km2(hex_size_km * 1000.0, hex_inner_km * 1000.0)
    hex_r_km = Hexagon.hex_radius(arr[:, 0] - center_n, arr[:, 1] - center_w) / 1000.0

    # Load pre-trigger NaturalWeight from showers_db if reachable (needed for flux-weighted exposure)
    nat_weights_map = {}
    showers_db_rel = rs_map.get("showers_db")
    if showers_db_rel:
        cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(db_path)), showers_db_rel))
        if os.path.isfile(cand):
            sconn = sqlite3.connect(f"file:{cand}?mode=ro", uri=True)
            try:
                nat_weights_map = dict(sconn.execute("SELECT ShowerName, NaturalWeight FROM Showers").fetchall())
            except sqlite3.OperationalError:
                pass
            sconn.close()

    nat_w = np.zeros(len(rows), dtype=np.float64)
    for idx, r in enumerate(rows):
        sh_name = r[8]
        if sh_name in nat_weights_map and nat_weights_map[sh_name] is not None:
            nat_w[idx] = float(nat_weights_map[sh_name])
        elif r[4] is not None and r[5] and r[5] > 0 and r[9] and r[9] > 0 and area_km2 > 0:
            nat_w[idx] = float(r[4]) / (area_km2 * (float(r[5]) / float(r[9])) / reuse)

    return {
        "hex_r_km": hex_r_km,
        "triggered": arr[:, 2].astype(bool),
        "shower_weight": arr[:, 3],
        "natural_weight": nat_w,
        "natural_rate_yr": arr[:, 4],
        "triggers": arr[:, 5],
        "event_id": arr[:, 6].astype(np.int64),
        "zenith_deg": arr[:, 7],
        "hex_size_km": hex_size_km,
        "hex_inner_km": hex_inner_km,
        "area_km2": area_km2,
        "reuse": reuse,
    }


def wilson_half_width(k: np.ndarray, n: np.ndarray, z: float = 1.0) -> np.ndarray:
    """
    Compute the 68% CL (z=1) Wilson score interval half-width in percent (0-100).

    Returns ``NaN`` where ``n <= 0``.
    """
    hw = np.full_like(n, np.nan, dtype=np.float64)
    valid = n > 0
    nv = n[valid]
    pv = np.clip(k[valid] / nv, 0.0, 1.0)
    z2 = z * z
    denom = 1.0 + z2 / nv
    rad = z * np.sqrt(pv * (1.0 - pv) / nv + z2 / (4.0 * nv * nv))
    hw[valid] = 100.0 * (rad / denom)
    return hw


def compute_weighted_efficiency_and_error(
    x: np.ndarray,
    y: np.ndarray,
    triggered: np.ndarray,
    weights: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    z: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute weighted 2D trigger efficiency (%), Kish effective sample size
    ``N_eff``, and Wilson score half-width (%) per spatial bin.
    """
    trig_f = triggered.astype(np.float64)
    sum_w, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=weights)
    sum_w_trig, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=weights * trig_f)
    sum_w2, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=weights * weights)

    eff_w = np.full_like(sum_w, np.nan, dtype=np.float64)
    n_eff = np.zeros_like(sum_w, dtype=np.float64)
    valid = (sum_w > 0) & (sum_w2 > 0)
    eff_w[valid] = 100.0 * (sum_w_trig[valid] / sum_w[valid])
    n_eff[valid] = (sum_w[valid] ** 2) / sum_w2[valid]

    k_eff = (eff_w / 100.0) * n_eff
    err_w = wilson_half_width(k_eff, n_eff, z=z)
    return eff_w, err_w, n_eff


def compute_efficiency_map(
    x: np.ndarray,
    y: np.ndarray,
    triggered: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    """
    Compute 2D trigger efficiency (%) on ``(x_edges, y_edges)``, with ``NaN``
    for bins with zero tested cores.
    """
    total_counts, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    trig_counts, _, _ = np.histogram2d(x[triggered], y[triggered], bins=[x_edges, y_edges])

    eff = np.full_like(total_counts, np.nan, dtype=np.float64)
    valid = total_counts > 0
    eff[valid] = 100.0 * trig_counts[valid] / total_counts[valid]
    return eff


def _bin_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute ``n_bins`` quantile edges, falling back to linear spacing if needed."""
    edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    if len(np.unique(edges)) < n_bins + 1:
        edges = np.linspace(float(np.min(values)), float(np.max(values)), n_bins + 1)
    return edges


def plot_overall_efficiency(
    core_w: np.ndarray,
    core_n: np.ndarray,
    triggered: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    ant_w: np.ndarray,
    ant_n: np.ndarray,
    out_path: str,
) -> None:
    """Plot overall 2D trigger efficiency map across all tested cores."""
    eff = compute_efficiency_map(core_w, core_n, triggered, x_edges, y_edges)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    mesh = ax.pcolormesh(
        x_edges, y_edges, eff.T, cmap=cmap, vmin=0.0, vmax=100.0, shading="flat"
    )
    ax.scatter(
        ant_w, ant_n, s=26, marker="^", facecolor="white", edgecolor="black", linewidth=0.7,
        label=f"Array Antennas ({len(ant_w)})", zorder=4
    )
    cbar = fig.colorbar(mesh, ax=ax, label="Trigger Efficiency (%)")
    cbar.set_ticks(np.linspace(0, 100, 6))

    overall_pct = 100.0 * float(np.mean(triggered))
    ax.set_aspect("equal")
    ax.set_xlabel("Core Westing (m)")
    ax.set_ylabel("Core Northing (m)")
    ax.set_title(
        f"Overall Core Trigger Efficiency ({len(triggered)} cores, mean = {overall_pct:.1f}%)"
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_zenith_energy_grid(
    core_w: np.ndarray,
    core_n: np.ndarray,
    triggered: np.ndarray,
    energy_eev: np.ndarray,
    zenith_deg: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    ant_w: np.ndarray,
    ant_n: np.ndarray,
    out_path: str,
) -> None:
    """Plot 4x4 grid of 2D trigger efficiency maps (4 zenith bins x 4 energy bins)."""
    zen_edges = _bin_edges(zenith_deg, 4)
    egy_edges = _bin_edges(energy_eev, 4)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    fig, axes = plt.subplots(4, 4, figsize=(15, 13), sharex=True, sharey=True)
    last_mesh = None

    for i in range(4):
        z_lo, z_hi = zen_edges[i], zen_edges[i + 1]
        z_mask = (zenith_deg >= z_lo) & (zenith_deg <= z_hi if i == 3 else zenith_deg < z_hi)

        for j in range(4):
            e_lo, e_hi = egy_edges[j], egy_edges[j + 1]
            e_mask = (energy_eev >= e_lo) & (energy_eev <= e_hi if j == 3 else energy_eev < e_hi)
            mask = z_mask & e_mask

            ax = axes[i, j]
            if np.any(mask):
                eff = compute_efficiency_map(
                    core_w[mask], core_n[mask], triggered[mask], x_edges, y_edges
                )
                last_mesh = ax.pcolormesh(
                    x_edges, y_edges, eff.T, cmap=cmap, vmin=0.0, vmax=100.0, shading="flat"
                )
                mean_pct = 100.0 * float(np.mean(triggered[mask]))
                ax.set_title(f"N={np.sum(mask)} ({mean_pct:.1f}%)", fontsize=9)
            else:
                ax.set_title("N=0", fontsize=9)

            ax.scatter(
                ant_w, ant_n, s=8, marker="^", facecolor="white", edgecolor="black", linewidth=0.4, zorder=4
            )
            ax.set_aspect("equal")
            ax.grid(True, linestyle="--", alpha=0.25)

            if i == 0:
                ax.set_title(
                    f"E: [{e_lo:.3f}, {e_hi:.3f}] EeV\n" + ax.get_title(), fontsize=9
                )
            if j == 0:
                ax.set_ylabel(f"Zen: [{z_lo:.1f}, {z_hi:.1f}]°\nNorthing (m)", fontsize=9)
            if i == 3:
                ax.set_xlabel("Westing (m)", fontsize=9)

    fig.subplots_adjust(right=0.90, top=0.92, hspace=0.22, wspace=0.10)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.02, 0.78])
    if last_mesh is not None:
        fig.colorbar(last_mesh, cax=cbar_ax, label="Trigger Efficiency (%)")
    fig.suptitle(
        "Core Trigger Efficiency by Zenith (rows) and Energy (columns)", fontsize=14
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_polar_zenith_azimuth_by_energy(
    triggered: np.ndarray,
    energy_eev: np.ndarray,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    out_path: str,
    n_zen_bins: int = 8,
    n_az_bins: int = 12,
) -> None:
    """Proposal 1: Polar (azimuth, zenith) sky maps of trigger efficiency per energy bin."""
    egy_edges = _bin_edges(energy_eev, 4)
    z_min, z_max = float(np.min(zenith_deg)), float(np.max(zenith_deg))
    if z_max <= z_min:
        z_max = z_min + 1.0
    zen_edges = np.linspace(z_min, z_max, n_zen_bins + 1)
    az_edges_deg = np.linspace(0.0, 360.0, n_az_bins + 1)
    az_edges_rad = np.deg2rad(az_edges_deg)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    fig, axes = plt.subplots(2, 2, figsize=(12, 11), subplot_kw={"projection": "polar"})
    last_mesh = None

    for idx, ax in enumerate(axes.flat):
        e_lo, e_hi = egy_edges[idx], egy_edges[idx + 1]
        mask = (energy_eev >= e_lo) & (energy_eev <= e_hi if idx == 3 else energy_eev < e_hi)

        if np.any(mask):
            az_mod = np.mod(azimuth_deg[mask], 360.0)
            eff = compute_efficiency_map(
                az_mod, zenith_deg[mask], triggered[mask], az_edges_deg, zen_edges
            )
            last_mesh = ax.pcolormesh(
                az_edges_rad, zen_edges, eff.T, cmap=cmap, vmin=0.0, vmax=100.0, shading="flat"
            )
            mean_pct = 100.0 * float(np.mean(triggered[mask]))
            ax.set_title(
                f"E: [{e_lo:.3f}, {e_hi:.3f}] EeV\n(N={np.sum(mask)}, mean={mean_pct:.1f}%)",
                fontsize=10,
                pad=12,
            )
        else:
            ax.set_title(f"E: [{e_lo:.3f}, {e_hi:.3f}] EeV (N=0)", fontsize=10, pad=12)

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(1)
        ax.set_ylim(max(0.0, z_min - 1.0), z_max + 0.5)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.subplots_adjust(right=0.88, top=0.90, hspace=0.30, wspace=0.22)
    cbar_ax = fig.add_axes([0.90, 0.14, 0.025, 0.72])
    if last_mesh is not None:
        fig.colorbar(last_mesh, cax=cbar_ax, label="Trigger Efficiency (%)")
    fig.suptitle("Trigger Efficiency Sky Map: (Azimuth, Zenith) by Energy Bin", fontsize=14)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_shower_aligned_footprint(
    core_n: np.ndarray,
    core_w: np.ndarray,
    triggered: np.ndarray,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    out_path: str,
    n_bins: int = 25,
    bfield_incl_deg: float = 60.79,
    center_n: float = 0.0,
    center_w: float = 0.0,
) -> None:
    """
    Proposal 2: Rotate cores (relative to the array centroid) into the
    shower-aligned frame (along vs perpendicular to shower propagation) and bin
    by Zenith (rows) x sin(alpha_geo) (columns).
    """
    dn = core_n - float(center_n)
    dw = core_w - float(center_w)
    az_rad = np.deg2rad(azimuth_deg)
    x_along = dn * np.cos(az_rad) + dw * np.sin(az_rad)
    y_perp = -dn * np.sin(az_rad) + dw * np.cos(az_rad)

    zen_grand = np.deg2rad(180.0 - zenith_deg)
    az_grand = np.deg2rad((180.0 + azimuth_deg) % 360.0)
    inc = np.deg2rad(bfield_incl_deg)
    cos_alpha = (
        np.sin(zen_grand) * np.cos(az_grand) * np.cos(inc)
        - np.cos(zen_grand) * np.sin(inc)
    )
    sin_alpha = np.sqrt(np.clip(1.0 - cos_alpha**2, 0.0, 1.0))

    max_r = max(float(np.max(np.abs(x_along))), float(np.max(np.abs(y_perp))))
    edges = np.linspace(-max_r, max_r, n_bins + 1)
    zen_edges = _bin_edges(zenith_deg, 4)
    sa_edges = _bin_edges(sin_alpha, 4)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    fig, axes = plt.subplots(4, 4, figsize=(15, 13), sharex=True, sharey=True)
    last_mesh = None

    for i in range(4):
        z_lo, z_hi = zen_edges[i], zen_edges[i + 1]
        z_mask = (zenith_deg >= z_lo) & (zenith_deg <= z_hi if i == 3 else zenith_deg < z_hi)
        for j in range(4):
            s_lo, s_hi = sa_edges[j], sa_edges[j + 1]
            s_mask = (sin_alpha >= s_lo) & (sin_alpha <= s_hi if j == 3 else sin_alpha < s_hi)
            mask = z_mask & s_mask

            ax = axes[i, j]
            if np.any(mask):
                eff = compute_efficiency_map(
                    x_along[mask], y_perp[mask], triggered[mask], edges, edges
                )
                last_mesh = ax.pcolormesh(
                    edges, edges, eff.T, cmap=cmap, vmin=0.0, vmax=100.0, shading="flat"
                )
                mean_pct = 100.0 * float(np.mean(triggered[mask]))
                ax.set_title(f"N={np.sum(mask)} ({mean_pct:.1f}%)", fontsize=9)
            else:
                ax.set_title("N=0", fontsize=9)

            ax.set_aspect("equal")
            ax.grid(True, linestyle="--", alpha=0.25)
            if i == 0:
                ax.set_title(
                    f"sin(α): [{s_lo:.3f}, {s_hi:.3f}]\n" + ax.get_title(), fontsize=9
                )
            if j == 0:
                ax.set_ylabel(f"Zen: [{z_lo:.1f}, {z_hi:.1f}]°\nPerp (m)", fontsize=9)
            if i == 3:
                ax.set_xlabel("Along Shower Axis (m)", fontsize=9)

    fig.subplots_adjust(right=0.90, top=0.92, hspace=0.22, wspace=0.10)
    cbar_ax = fig.add_axes([0.92, 0.12, 0.02, 0.78])
    if last_mesh is not None:
        fig.colorbar(last_mesh, cax=cbar_ax, label="Trigger Efficiency (%)")
    fig.suptitle(
        f"Shower-Aligned Core Trigger Efficiency (Centroid N={center_n:.0f} m, W={center_w:.0f} m): "
        "Zenith (rows) vs. sin(alpha_geo) (columns)",
        fontsize=13,
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_pairwise_marginalized_heatmaps(
    triggered: np.ndarray,
    energy_eev: np.ndarray,
    zenith_deg: np.ndarray,
    azimuth_deg: np.ndarray,
    out_path: str,
) -> None:
    """Proposal 3: Pairwise marginalized trigger efficiency heatmaps across (Zenith, Azimuth, Energy)."""
    e_edges = np.linspace(float(np.min(energy_eev)), float(np.max(energy_eev)) + 1e-9, 7)
    z_edges = np.linspace(float(np.min(zenith_deg)), float(np.max(zenith_deg)) + 1e-9, 7)
    a_edges = np.linspace(0.0, 360.0, 9)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    pairs = [
        (energy_eev, zenith_deg, e_edges, z_edges, "Energy (EeV)", "Zenith (deg)", "(Energy, Zenith)"),
        (energy_eev, np.mod(azimuth_deg, 360.0), e_edges, a_edges, "Energy (EeV)", "Azimuth (deg)", "(Energy, Azimuth)"),
        (zenith_deg, np.mod(azimuth_deg, 360.0), z_edges, a_edges, "Zenith (deg)", "Azimuth (deg)", "(Zenith, Azimuth)"),
    ]

    last_mesh = None
    for ax, (xv, yv, xe, ye, xl, yl, title) in zip(axes, pairs):
        eff = compute_efficiency_map(xv, yv, triggered, xe, ye)
        last_mesh = ax.pcolormesh(xe, ye, eff.T, cmap=cmap, vmin=0.0, vmax=100.0, shading="flat")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.subplots_adjust(right=0.90, top=0.84, wspace=0.26)
    cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.70])
    if last_mesh is not None:
        fig.colorbar(last_mesh, cax=cbar_ax, label="Trigger Efficiency (%)")
    fig.suptitle("Marginalized Core Trigger Efficiency Across Parameter Pairs", fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_core_counts(
    core_w: np.ndarray,
    core_n: np.ndarray,
    triggered: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    ant_w: np.ndarray,
    ant_n: np.ndarray,
    out_path: str,
) -> None:
    """Plot 2D maps of total tested cores and triggered cores over the sampled area."""
    total_counts, _, _ = np.histogram2d(core_w, core_n, bins=[x_edges, y_edges])
    trig_counts, _, _ = np.histogram2d(
        core_w[triggered], core_n[triggered], bins=[x_edges, y_edges]
    )

    total_masked = np.where(total_counts > 0, total_counts, np.nan)
    trig_masked = np.where(total_counts > 0, trig_counts, np.nan)
    vmax = float(np.max(total_counts))

    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad(color="white")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharex=True, sharey=True)
    panels = [
        (total_masked, f"Total Tested Cores (N={len(triggered)})"),
        (trig_masked, f"Triggered Cores (N={int(np.sum(triggered))})"),
    ]
    last_mesh = None
    for ax, (counts, title) in zip(axes, panels):
        last_mesh = ax.pcolormesh(
            x_edges, y_edges, counts.T, cmap=cmap, vmin=0.0, vmax=vmax, shading="flat"
        )
        ax.scatter(
            ant_w, ant_n, s=16, marker="^", facecolor="white", edgecolor="black",
            linewidth=0.6, zorder=4, label=f"Antennas ({len(ant_w)})"
        )
        ax.set_aspect("equal")
        ax.set_xlabel("Core Westing (m)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Core Northing (m)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.subplots_adjust(right=0.90, top=0.88, wspace=0.10)
    cbar_ax = fig.add_axes([0.92, 0.14, 0.02, 0.72])
    if last_mesh is not None:
        fig.colorbar(last_mesh, cax=cbar_ax, label="Core Count per Bin")
    fig.suptitle("Spatial Statistics: Total vs. Triggered Cores", fontsize=14)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_unweighted_error_map(
    core_w: np.ndarray,
    core_n: np.ndarray,
    triggered: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    ant_w: np.ndarray,
    ant_n: np.ndarray,
    out_path: str,
) -> None:
    """Plot 2D Wilson score 68% CL uncertainty map (%) for unweighted trigger efficiency."""
    total_counts, _, _ = np.histogram2d(core_w, core_n, bins=[x_edges, y_edges])
    trig_counts, _, _ = np.histogram2d(
        core_w[triggered], core_n[triggered], bins=[x_edges, y_edges]
    )
    err_pct = wilson_half_width(trig_counts, total_counts, z=1.0)

    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_bad(color="white")
    vmax = min(50.0, float(np.nanmax(err_pct)) * 1.05) if np.any(~np.isnan(err_pct)) else 50.0

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    mesh = ax.pcolormesh(
        x_edges, y_edges, err_pct.T, cmap=cmap, vmin=0.0, vmax=vmax, shading="flat"
    )
    ax.scatter(
        ant_w, ant_n, s=22, marker="^", facecolor="white", edgecolor="black",
        linewidth=0.7, label=f"Array Antennas ({len(ant_w)})", zorder=4
    )
    fig.colorbar(mesh, ax=ax, label="Wilson 68% CL Uncertainty (±%)")
    ax.set_aspect("equal")
    ax.set_xlabel("Core Westing (m)")
    ax.set_ylabel("Core Northing (m)")
    ax.set_title("Spatial Efficiency Uncertainty Map (68% CL Wilson Score)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_weighted_efficiency_and_error(
    core_w: np.ndarray,
    core_n: np.ndarray,
    triggered: np.ndarray,
    weights: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    ant_w: np.ndarray,
    ant_n: np.ndarray,
    out_path: str,
) -> None:
    """Plot 2D weighted trigger efficiency (%) and Kish+Wilson uncertainty (%) side by side."""
    eff_w, err_w, _ = compute_weighted_efficiency_and_error(
        core_w, core_n, triggered, weights, x_edges, y_edges, z=1.0
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.5), sharex=True, sharey=True)
    cmap_eff = plt.get_cmap("viridis").copy()
    cmap_eff.set_bad(color="white")
    cmap_err = plt.get_cmap("magma_r").copy()
    cmap_err.set_bad(color="white")

    m1 = axes[0].pcolormesh(x_edges, y_edges, eff_w.T, cmap=cmap_eff, vmin=0.0, vmax=100.0, shading="flat")
    fig.colorbar(m1, ax=axes[0], label="Weighted Trigger Efficiency (%)")
    axes[0].set_title("Shower-Weighted Trigger Efficiency")

    vmax_e = min(50.0, float(np.nanmax(err_w)) * 1.05) if np.any(~np.isnan(err_w)) else 50.0
    m2 = axes[1].pcolormesh(x_edges, y_edges, err_w.T, cmap=cmap_err, vmin=0.0, vmax=vmax_e, shading="flat")
    fig.colorbar(m2, ax=axes[1], label="Kish + Wilson 68% CL Uncertainty (±%)")
    axes[1].set_title("Weighted Efficiency Uncertainty (Kish N_eff)")

    for ax in axes:
        ax.scatter(
            ant_w, ant_n, s=16, marker="^", facecolor="white", edgecolor="black",
            linewidth=0.6, zorder=4
        )
        ax.set_aspect("equal")
        ax.set_xlabel("Core Westing (m)")
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[0].set_ylabel("Core Northing (m)")

    fig.suptitle("Weighted Spatial Trigger Efficiency & Uncertainty", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_effective_area(
    triggered: np.ndarray,
    energy_eev: np.ndarray,
    zenith_deg: np.ndarray,
    shower_weight: np.ndarray,
    event_id: np.ndarray,
    area_km2: float,
    out_path: str,
) -> None:
    """
    Compute and plot Effective Area A_eff (km^2) vs Energy, decomposing total
    uncertainty into core-sampling variance and shower-to-shower variance.
    """
    unique_ev = np.unique(event_id)
    ev_e, ev_z, ev_w, ev_p, ev_n = [], [], [], [], []
    for eid in unique_ev:
        m = event_id == eid
        ev_e.append(float(energy_eev[m][0]))
        ev_z.append(float(zenith_deg[m][0]))
        ev_w.append(float(shower_weight[m][0]))
        ev_p.append(float(np.mean(triggered[m])))
        ev_n.append(int(np.sum(m)))

    ev_e = np.asarray(ev_e)
    ev_w = np.asarray(ev_w)
    ev_p = np.asarray(ev_p)
    ev_n = np.asarray(ev_n, dtype=np.float64)

    log_e = np.log10(ev_e)
    step = 0.2
    low = np.floor(np.min(log_e) / step + 1e-9) * step
    high = np.ceil(np.max(log_e) / step - 1e-9) * step
    log_edges = np.round(np.arange(low, high + 0.5 * step, step), 10)
    if len(log_edges) < 2:
        log_edges = np.linspace(np.min(log_e), np.max(log_e), 5)
    e_edges = 10.0 ** log_edges
    n_bins = len(e_edges) - 1

    centers, a_eff, sig_core, sig_shower, sig_tot = [], [], [], [], []

    for j in range(n_bins):
        lo, hi = e_edges[j], e_edges[j + 1]
        m = (ev_e >= lo) & (ev_e <= hi if j == n_bins - 1 else ev_e < hi)
        if not np.any(m):
            continue
        w = ev_w[m]
        p = ev_p[m]
        n = ev_n[m]
        w_sum = float(np.sum(w))
        p_bar = float(np.sum(w * p) / w_sum)

        var_core = float(np.sum((w ** 2) * (p * (1.0 - p) / n)) / (w_sum ** 2))
        var_shower = float(np.sum((w ** 2) * ((p - p_bar) ** 2)) / (w_sum ** 2))
        var_tot = var_core + var_shower

        centers.append(10.0 ** (0.5 * (log_edges[j] + log_edges[j + 1])))
        a_eff.append(area_km2 * p_bar)
        sig_core.append(area_km2 * math.sqrt(var_core))
        sig_shower.append(area_km2 * math.sqrt(var_shower))
        sig_tot.append(area_km2 * math.sqrt(var_tot))

    centers = np.asarray(centers)
    a_eff = np.asarray(a_eff)
    sig_core = np.asarray(sig_core)
    sig_shower = np.asarray(sig_shower)
    sig_tot = np.asarray(sig_tot)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    ax1.errorbar(centers, a_eff, yerr=sig_tot, fmt="o-", color="black", capsize=4, label="Total Uncertainty")
    ax1.errorbar(centers, a_eff, yerr=sig_core, fmt="s", color="tab:blue", capsize=3, alpha=0.8, label="Core-Sampling Only")
    ax1.set_xscale("log")
    ax1.set_xticks(e_edges)
    ax1.set_xticklabels([f"{val:.2g}" for val in e_edges], rotation=35, ha="right", fontsize=8)
    ax1.set_xlabel("Primary Energy (EeV) [0.2 dex bins]")
    ax1.set_ylabel("Effective Area $A_{\\mathrm{eff}}$ (km²)")
    ax1.set_title(f"Effective Area vs. Energy ($A_{{\\mathrm{{hex}}}} = {area_km2:.1f}$ km²)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(loc="best", fontsize=9)

    ax2.plot(centers, sig_tot, "o-", color="black", label="Total $\\sigma_{A_{\\mathrm{eff}}}$")
    ax2.plot(centers, sig_shower, "^--", color="tab:red", label="Shower-to-Shower $\\sigma_{\\mathrm{shower}}$")
    ax2.plot(centers, sig_core, "s:", color="tab:blue", label="Core-Sampling $\\sigma_{\\mathrm{core}}$")
    ax2.set_xscale("log")
    ax2.set_xticks(e_edges)
    ax2.set_xticklabels([f"{val:.2g}" for val in e_edges], rotation=35, ha="right", fontsize=8)
    ax2.set_xlabel("Primary Energy (EeV) [0.2 dex bins]")
    ax2.set_ylabel("Uncertainty $\\sigma_{A_{\\mathrm{eff}}}$ (km²)")
    ax2.set_title("Error Budget: Core-Sampling vs. Shower-to-Shower")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _log_energy_and_zenith_edges(energy_eev: np.ndarray, zenith_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return 0.2 dex log10(E/EeV) edges and 10 log10(1/cos(theta)) edges matching Step 1."""
    log_e = np.log10(energy_eev)
    step = 0.2
    low = np.floor(np.min(log_e) / step + 1e-9) * step
    high = np.ceil(np.max(log_e) / step - 1e-9) * step
    e_log_edges = np.round(np.arange(low, high + 0.5 * step, step), 10)
    if len(e_log_edges) < 2:
        e_log_edges = np.linspace(np.min(log_e), np.max(log_e), 11)

    z_log = np.log10(1.0 / np.cos(np.deg2rad(zenith_deg)))
    z_log_edges = np.linspace(float(np.min(z_log)), float(np.max(z_log)), 11)
    return e_log_edges, z_log_edges


def plot_expected_events_3months(
    energy_eev: np.ndarray,
    zenith_deg: np.ndarray,
    natural_rate_yr: np.ndarray,
    out_path: str,
) -> None:
    """Plot expected triggered events in 3 months (0.25 yr) by energy bin and zenith bin."""
    if len(natural_rate_yr) == 0:
        print("WARNING: No NaturalRate_per_yr values found; skipping 3-month event rate plots.")
        return

    counts_3mo = 0.25 * natural_rate_yr
    log_e = np.log10(energy_eev)
    z_log = np.log10(1.0 / np.cos(np.deg2rad(zenith_deg)))
    e_log_edges, z_log_edges = _log_energy_and_zenith_edges(energy_eev, zenith_deg)

    e_sum, _ = np.histogram(log_e, bins=e_log_edges, weights=counts_3mo)
    e_var, _ = np.histogram(log_e, bins=e_log_edges, weights=counts_3mo ** 2)
    e_err = np.sqrt(e_var)
    e_centers = 0.5 * (e_log_edges[:-1] + e_log_edges[1:])
    e_widths = np.diff(e_log_edges)

    z_sum, _ = np.histogram(z_log, bins=z_log_edges, weights=counts_3mo)
    z_var, _ = np.histogram(z_log, bins=z_log_edges, weights=counts_3mo ** 2)
    z_err = np.sqrt(z_var)
    z_centers = 0.5 * (z_log_edges[:-1] + z_log_edges[1:])
    z_widths = np.diff(z_log_edges)
    z_deg_labels = [f"{np.degrees(np.arccos(10.0 ** (-x))):.1f}°" for x in z_log_edges]

    total_3mo = float(np.sum(counts_3mo))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    ax1.bar(e_centers, e_sum, width=e_widths, color="#ff7f0e", edgecolor="black", alpha=0.8)
    ax1.errorbar(e_centers, e_sum, yerr=e_err, fmt="none", ecolor="black", elinewidth=1.2, capsize=3)
    ax1.set_yscale("log")
    ax1.set_xticks(e_log_edges)
    ax1.set_xlabel(r"$\log_{10}(E / \mathrm{EeV})$")
    ax1.set_ylabel("Expected Triggered Events in 3 Months")
    ax1.set_title(f"3-Month Event Yield by Energy (Total = {total_3mo:,.0f})")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)

    ax2.bar(z_centers, z_sum, width=z_widths, color="#1f77b4", edgecolor="black", alpha=0.8)
    ax2.errorbar(z_centers, z_sum, yerr=z_err, fmt="none", ecolor="black", elinewidth=1.2, capsize=3)
    ax2.set_yscale("log")
    ax2.set_xticks(z_log_edges)
    ax2.set_xticklabels(z_deg_labels, rotation=35, ha="right", fontsize=9)
    ax2.set_xlabel(r"Zenith Bin Limits on $\log_{10}(1/\cos\theta)$ Scale")
    ax2.set_ylabel("Expected Triggered Events in 3 Months")
    ax2.set_title(f"3-Month Event Yield by Zenith (Total = {total_3mo:,.0f})")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_expected_events_3months_grid(
    energy_eev: np.ndarray,
    zenith_deg: np.ndarray,
    natural_rate_yr: np.ndarray,
    out_path: str,
) -> None:
    """Plot a 10x10 grid of expected triggered events in 3 months vs (logE, log(1/cos theta))."""
    if len(natural_rate_yr) == 0:
        return

    counts_3mo = 0.25 * natural_rate_yr
    log_e = np.log10(energy_eev)
    z_log = np.log10(1.0 / np.cos(np.deg2rad(zenith_deg)))
    e_log_edges, z_log_edges = _log_energy_and_zenith_edges(energy_eev, zenith_deg)

    grid, _, _ = np.histogram2d(z_log, log_e, bins=[z_log_edges, e_log_edges], weights=counts_3mo)
    z_deg_labels = [f"{np.degrees(np.arccos(10.0 ** (-x))):.1f}°" for x in z_log_edges]

    positive = grid[grid > 0]
    vmin = float(np.min(positive)) if len(positive) > 0 else 1e-2
    vmax = float(np.max(positive)) if len(positive) > 0 else 1.0
    masked = np.ma.masked_where(grid <= 0, grid)

    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#f0f0f0")
    mesh = ax.pcolormesh(e_log_edges, z_log_edges, masked, cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax))
    fig.colorbar(mesh, ax=ax, label="Expected Triggered Events in 3 Months")

    for iz in range(len(z_log_edges) - 1):
        for ie in range(len(e_log_edges) - 1):
            val = grid[iz, ie]
            if val <= 0:
                txt = "0"
                color = "0.4"
            else:
                txt = f"{val:.0f}" if val >= 10 else (f"{val:.1f}" if val >= 1 else f"{val:.2f}")
                color = "white" if val < math.sqrt(vmin * vmax) else "black"
            ax.text(
                0.5 * (e_log_edges[ie] + e_log_edges[ie + 1]),
                0.5 * (z_log_edges[iz] + z_log_edges[iz + 1]),
                txt,
                ha="center",
                va="center",
                fontsize=7.5,
                color=color,
            )

    ax.set_xticks(e_log_edges)
    ax.set_yticks(z_log_edges)
    ax.set_yticklabels(z_deg_labels, fontsize=9)
    ax.set_xlabel(r"$\log_{10}(E / \mathrm{EeV})$")
    ax.set_ylabel(r"Zenith Bin Limits on $\log_{10}(1/\cos\theta)$ Scale")
    ax.set_title(f"Expected Triggered Events in 3 Months (Total = {np.sum(counts_3mo):,.0f})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_expected_events_vs_hex_radius(hex_data: dict, out_path: str, n_bins: int = 10) -> None:
    """Plot expected triggered events in 3 months (0.25 yr) vs hexagonal radius in 10 bins."""
    nat_rate = hex_data["natural_rate_yr"]
    triggers = hex_data["triggers"]
    if np.all(np.isnan(nat_rate)):
        print("WARNING: Missing NaturalRate_per_yr; skipping hex-radius event yield plot.")
        return

    hex_r_km = hex_data["hex_r_km"]
    trig = hex_data["triggered"]
    ev_id = hex_data["event_id"]
    r_edges = np.linspace(hex_data["hex_inner_km"], hex_data["hex_size_km"], n_bins + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_widths = np.diff(r_edges)

    unique_ev, inv = np.unique(ev_id, return_inverse=True)

    # Each triggered core of shower s represents (0.25 * NaturalRate_per_yr) / Triggers
    core_yield_3mo = np.zeros_like(nat_rate, dtype=np.float64)
    valid = trig & (triggers > 0) & ~np.isnan(nat_rate)
    core_yield_3mo[valid] = 0.25 * nat_rate[valid] / triggers[valid]

    ring_yield = np.zeros(n_bins)
    ring_err = np.zeros(n_bins)
    bin_idx = np.clip(np.digitize(hex_r_km, r_edges) - 1, 0, n_bins - 1)
    for k in range(n_bins):
        m = bin_idx == k
        ring_yield[k] = float(np.sum(core_yield_3mo[m]))
        # Group by EventID for shower-level MC variance
        ev_sums = np.bincount(inv[m], weights=core_yield_3mo[m], minlength=len(unique_ev))
        ring_err[k] = float(np.sqrt(np.sum(ev_sums ** 2)))

    total_3mo = float(np.sum(ring_yield))
    cum_frac = 100.0 * np.cumsum(ring_yield) / total_3mo if total_3mo > 0 else np.zeros(n_bins)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax1.bar(r_centers, ring_yield, width=r_widths, color="#2ca02c", edgecolor="black", alpha=0.8)
    ax1.errorbar(r_centers, ring_yield, yerr=ring_err, fmt="none", ecolor="black", elinewidth=1.2, capsize=3)
    ax1.set_xticks(r_edges)
    ax1.set_xticklabels([f"{x:.1f}" for x in r_edges], fontsize=9)
    ax1.set_xlabel("Hexagonal Radius (km)")
    ax1.set_ylabel("Expected Triggered Events in 3 Months")
    ax1.set_title(f"3-Month Event Yield vs. Hexagonal Radius (Total = {total_3mo:,.0f})")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(r_edges[1:], cum_frac, "o-", color="#2ca02c", linewidth=2)
    ax2.axhline(90.0, color="0.5", linestyle="--", linewidth=1, label="90% of events")
    ax2.axhline(99.0, color="0.5", linestyle=":", linewidth=1, label="99% of events")
    ax2.set_xticks(r_edges)
    ax2.set_xticklabels([f"{x:.1f}" for x in r_edges], fontsize=9)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Hexagonal Radius (km)")
    ax2.set_ylabel("Cumulative Fraction of 3-Month Events (%)")
    ax2.set_title("Cumulative Event Containment vs. Hexagonal Radius")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_exposure_vs_hex_radius(hex_data: dict, out_path: str, n_bins: int = 10) -> None:
    """Plot flux-weighted 3-month exposure (km^2 yr sr) and effective area vs hexagonal radius in 10 bins."""
    hex_r_km = hex_data["hex_r_km"]
    trig = hex_data["triggered"]
    nw = hex_data.get("natural_weight")
    sw = nw if (nw is not None and float(np.sum(nw)) > 0.0) else hex_data["shower_weight"]
    zen = hex_data["zenith_deg"]
    r_edges = np.linspace(hex_data["hex_inner_km"], hex_data["hex_size_km"], n_bins + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    r_widths = np.diff(r_edges)

    theta_min = math.radians(float(np.min(zen)))
    theta_max = math.radians(float(np.max(zen)))
    # Projected solid angle onto horizontal ground: int 2*pi*sin(theta)*cos(theta) dtheta
    solid_angle_sr = math.pi * (math.sin(theta_max) ** 2 - math.sin(theta_min) ** 2)
    t_yr = 0.25  # 3 months

    ring_area_km2 = np.array([
        1.5 * math.sqrt(3.0) * (r_edges[k + 1] ** 2 - r_edges[k] ** 2)
        for k in range(n_bins)
    ])
    ring_eff = np.zeros(n_bins)
    bin_idx = np.clip(np.digitize(hex_r_km, r_edges) - 1, 0, n_bins - 1)
    for k in range(n_bins):
        m = bin_idx == k
        w_sum = float(np.sum(sw[m]))
        if w_sum > 0:
            ring_eff[k] = float(np.sum(sw[m & trig]) / w_sum)

    ring_aeff = ring_area_km2 * ring_eff
    ring_exposure = ring_aeff * solid_angle_sr * t_yr
    cum_aeff = np.cumsum(ring_aeff)
    cum_exposure = np.cumsum(ring_exposure)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax1.bar(r_centers, ring_exposure, width=r_widths, color="#1f77b4", edgecolor="black", alpha=0.8, label="Ring Exposure")
    ax1.set_xticks(r_edges)
    ax1.set_xticklabels([f"{x:.1f}" for x in r_edges], fontsize=9)
    ax1.set_xlabel("Hexagonal Radius (km)")
    ax1.set_ylabel("Differential 3-Month Exposure (km² yr sr)")
    ax1.set_title(f"Differential Exposure per Ring ($\\Delta\\Omega_{{\\mathrm{{proj}}}} = {solid_angle_sr:.2f}$ sr, $T = 0.25$ yr)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax1b = ax1.twinx()
    ax1b.plot(r_centers, 100.0 * ring_eff, "o--", color="#d62728", linewidth=1.8, label="Trigger Efficiency (%)")
    ax1b.set_ylabel("Ring Trigger Efficiency (%)", color="#d62728")
    ax1b.set_ylim(0, max(10.0, 1.15 * float(np.max(100.0 * ring_eff))))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)

    ax2.plot(r_edges[1:], cum_exposure, "o-", color="#1f77b4", linewidth=2, label="Cumulative Exposure")
    ax2.set_xticks(r_edges)
    ax2.set_xticklabels([f"{x:.1f}" for x in r_edges], fontsize=9)
    ax2.set_xlabel("Hexagonal Radius (km)")
    ax2.set_ylabel("Cumulative 3-Month Exposure (km² yr sr)")
    ax2.set_title(f"Cumulative Exposure ($A_{{\\mathrm{{eff,tot}}}} = {cum_aeff[-1]:.1f}$ km², $\\mathcal{{E}}_{{\\mathrm{{tot}}}} = {cum_exposure[-1]:.1f}$ km² yr sr)")
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2b = ax2.twinx()
    ax2b.plot(r_edges[1:], cum_aeff, "s:", color="black", alpha=0.0)  # sync scale
    ax2b.set_ylim(0, cum_aeff[-1] * (ax2.get_ylim()[1] / cum_exposure[-1]) if cum_exposure[-1] > 0 else 1.0)
    ax2b.set_ylabel("Cumulative Effective Area $A_{\\mathrm{eff}}$ (km²)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    """CLI entry point for trigger efficiency, error map, and effective area plots."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser = argparse.ArgumentParser(
        description="Analyze 2D spatial core trigger efficiency from TriggeredEvents.sqlite."
    )
    parser.add_argument(
        "--db",
        default=os.path.join(repo_root, "Benchmark_RM2_v2", "DEBUGTriggeredEvents.sqlite"),
        help="Path to TriggeredEvents.sqlite database.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for plots (defaults to the 'figures' subdirectory next to --db).",
    )
    parser.add_argument(
        "--antennas-csv",
        default=os.path.join(repo_root, "4-DC3EventGenerator", "GRAND_GP65_RTK_positions_Corrected.csv"),
        help="Path to antenna positions CSV.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=25,
        help="Number of spatial bins per axis (default: 25).",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.db)), "figures")
    os.makedirs(out_dir, exist_ok=True)
    ant_w, ant_n = load_antenna_positions(args.antennas_csv)
    core_n, core_w, triggered, energy_eev, zenith_deg, azimuth_deg, shower_weight, event_id, area_km2 = load_tested_cores(args.db)

    x_edges = np.linspace(float(np.min(core_w)), float(np.max(core_w)), args.bins + 1)
    y_edges = np.linspace(float(np.min(core_n)), float(np.max(core_n)), args.bins + 1)

    plot_overall_efficiency(
        core_w,
        core_n,
        triggered,
        x_edges,
        y_edges,
        ant_w,
        ant_n,
        os.path.join(out_dir, "TE-core_trigger_efficiency_all.png"),
    )
    plot_zenith_energy_grid(
        core_w,
        core_n,
        triggered,
        energy_eev,
        zenith_deg,
        x_edges,
        y_edges,
        ant_w,
        ant_n,
        os.path.join(out_dir, "TE-core_trigger_efficiency_zenith_energy_grid.png"),
    )
    plot_polar_zenith_azimuth_by_energy(
        triggered,
        energy_eev,
        zenith_deg,
        azimuth_deg,
        os.path.join(out_dir, "TE-core_trigger_efficiency_polar_sky.png"),
    )
    ant_center_n = float(np.mean(ant_n)) if len(ant_n) > 0 else 0.0
    ant_center_w = float(np.mean(ant_w)) if len(ant_w) > 0 else 0.0
    plot_shower_aligned_footprint(
        core_n,
        core_w,
        triggered,
        zenith_deg,
        azimuth_deg,
        os.path.join(out_dir, "TE-core_trigger_efficiency_shower_aligned.png"),
        n_bins=args.bins,
        center_n=ant_center_n,
        center_w=ant_center_w,
    )
    plot_pairwise_marginalized_heatmaps(
        triggered,
        energy_eev,
        zenith_deg,
        azimuth_deg,
        os.path.join(out_dir, "TE-core_trigger_efficiency_pairwise_summary.png"),
    )
    plot_core_counts(
        core_w,
        core_n,
        triggered,
        x_edges,
        y_edges,
        ant_w,
        ant_n,
        os.path.join(out_dir, "TE-core_counts_total_and_triggered.png"),
    )
    plot_unweighted_error_map(
        core_w,
        core_n,
        triggered,
        x_edges,
        y_edges,
        ant_w,
        ant_n,
        os.path.join(out_dir, "TE-core_trigger_efficiency_error_all.png"),
    )
    plot_weighted_efficiency_and_error(
        core_w,
        core_n,
        triggered,
        shower_weight,
        x_edges,
        y_edges,
        ant_w,
        ant_n,
        os.path.join(out_dir, "TE-core_trigger_efficiency_weighted_all.png"),
    )
    plot_effective_area(
        triggered,
        energy_eev,
        zenith_deg,
        shower_weight,
        event_id,
        area_km2,
        os.path.join(out_dir, "TE-effective_area_vs_energy.png"),
    )
    rate_e, rate_z, rate_yr = load_event_rates(args.db)
    plot_expected_events_3months(
        rate_e,
        rate_z,
        rate_yr,
        os.path.join(out_dir, "TE-expected_events_3months.png"),
    )
    plot_expected_events_3months_grid(
        rate_e,
        rate_z,
        rate_yr,
        os.path.join(out_dir, "TE-expected_events_3months_grid.png"),
    )
    hex_data = load_hex_and_natural_cores(args.db)
    plot_expected_events_vs_hex_radius(
        hex_data,
        os.path.join(out_dir, "TE-expected_events_3months_vs_hex_radius.png"),
        n_bins=10,
    )
    plot_exposure_vs_hex_radius(
        hex_data,
        os.path.join(out_dir, "TE-exposure_vs_hex_radius.png"),
        n_bins=10,
    )


if __name__ == "__main__":
    main()
