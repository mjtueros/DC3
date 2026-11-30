"""
################################################################################
# DC3 Flux Generator plots
################################################################################
# plot_flux_distributions() makes the distribution plots of a flux library:
# zenith, log10(1/cos(zenith)), azimuth, log10(energy) and energy, one figure
# each, styled consistently with the RadioMorphing2 / DC3 analysis plots and
# including Poisson sampling error bars (+/- sqrt(N_bin)) on every bin.
#
# It takes plain arrays of the database fields (Zenith_Deg, Azimuth_Deg,
# Energy_GeV), so it does not depend on how the showers are stored. The
# FluxGenerator calls it on the showers it has just drawn, and
# PlotFluxFromDatabase.py calls it on the showers read back from a database.
################################################################################
"""

import os

import numpy as np
import matplotlib.pyplot as plt


def plot_flux_distributions(zenith_deg=None, azimuth_deg=None, energy_gev=None,
                            angle_bins=10, energy_bins=10, show=False, save_dir=None,
                            filename_prefix="", natural_weight=None):
    """
    Make the distribution plots of a flux library, one figure per plot, with
    standardized DC3/RM2 styling and per-bin Poisson sampling error bars.

    Each array given adds its plots, in this order:
        zenith_deg -> ZenithDistribution, ZenithDistributionLog
        azimuth_deg -> AzimuthDistribution
        energy_gev -> LogEnergyDistribution, EnergyDistribution

    Parameters:
    -----------
    zenith_deg : array-like (N,) or None
        Zenith angles in degrees (database field Zenith_Deg).
    azimuth_deg : array-like (N,) or None
        Azimuth angles in degrees (database field Azimuth_Deg).
    energy_gev : array-like (N,) or None
        Primary energies in GeV (database field Energy_GeV). The energy
        plots show them in EeV.
    angle_bins : int
        Number of bins of the zenith, log10(1/cos(zenith)) and azimuth plots.
    energy_bins : int
        Number of bins of the log10(energy) and energy plots.
    show : bool
        If True, each plot is shown as soon as it is made, and the next one is
        made once its window is closed, so they appear one at a time.
    save_dir : str or None
        If given, each plot is saved in this folder as <filename_prefix><name>.png,
        with the names listed above.
    filename_prefix : str
        Optional prefix prepended to each saved PNG filename.

    Returns:
    --------
    figures : dict
        The figures made, keyed by the names listed above and in that order.
    """
    given = [a for a in (zenith_deg, azimuth_deg, energy_gev) if a is not None]
    if not given:
        raise ValueError("give at least one of zenith_deg, azimuth_deg and energy_gev")
    if natural_weight is not None:
        natural_weight = np.asarray(natural_weight, dtype=float)
        if len(natural_weight) != len(given[0]):
            raise ValueError("natural_weight must have the same length as the flux arrays")

    # (key, values, bins, xlabel, title, color, is_uniform_space)
    plots = []
    if zenith_deg is not None:
        zenith_deg = np.asarray(zenith_deg, dtype=float)
        plots.append((
            "ZenithDistribution",
            zenith_deg,
            angle_bins,
            "Zenith (deg)",
            "Zenith Angle Distribution",
            "#1f77b4",
            False,
        ))
        plots.append((
            "ZenithDistributionLog",
            np.log10(1.0 / np.cos(np.deg2rad(zenith_deg))),
            angle_bins,
            r"$\log_{10}(1/\cos\theta)$",
            r"Uniform Sampling Space: $\log_{10}(1/\cos\theta)$",
            "#1f77b4",
            True,
        ))
    if azimuth_deg is not None:
        plots.append((
            "AzimuthDistribution",
            np.asarray(azimuth_deg, dtype=float),
            angle_bins,
            "Azimuth (deg)",
            "Azimuth Angle Distribution (Uniform)",
            "#2ca02c",
            True,
        ))
    if energy_gev is not None:
        # The energy plots are in EeV, as the FluxGenerator has always drawn them
        energy_eev = np.asarray(energy_gev, dtype=float) * 1.0e-9
        log_energy = np.log10(energy_eev)
        if np.ndim(energy_bins) > 0:
            log_energy_bins = energy_bins
        else:
            step = 0.2
            low = np.floor(np.min(log_energy) / step + 1e-9) * step
            high = np.ceil(np.max(log_energy) / step - 1e-9) * step
            log_energy_bins = np.round(np.arange(low, high + 0.5 * step, step), 10)
        plots.append((
            "LogEnergyDistribution",
            log_energy,
            log_energy_bins,
            r"$\log_{10}(E / \mathrm{EeV})$",
            r"Uniform Sampling Space: $\log_{10}(E)$",
            "#ff7f0e",
            True,
        ))
        plots.append((
            "EnergyDistribution",
            energy_eev,
            energy_bins,
            "Energy (EeV)",
            "Primary Energy Distribution",
            "#ff7f0e",
            False,
        ))

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    figures = {}
    rc_style = {
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
    }
    with plt.rc_context(rc_style):
        for name, values, bins, xlabel, title, color, is_uniform in plots:
            fig, ax = plt.subplots(figsize=(9, 5.5))
            counts, edges = np.histogram(values, bins=bins)
            widths = np.diff(edges)
            centers = 0.5 * (edges[:-1] + edges[1:])
            errors = np.sqrt(counts)

            ax.bar(
                centers,
                counts,
                width=widths,
                color=color,
                edgecolor="black",
                alpha=0.8,
                zorder=2,
                label=f"Simulated (N={len(values)})",
            )
            ax.errorbar(
                centers,
                counts,
                yerr=errors,
                fmt="none",
                ecolor="black",
                elinewidth=1.2,
                capsize=3,
                zorder=3,
                label=r"Sampling error ($\pm\sqrt{N_{\mathrm{bin}}}$)",
            )

            if is_uniform and len(counts) > 0:
                expected = len(values) / float(len(counts))
                ax.axhline(
                    expected,
                    color="#d62728",
                    linestyle="--",
                    linewidth=1.8,
                    zorder=4,
                    label=f"Expected uniform ({expected:.1f}/bin)",
                )

            ax.set_xlabel(xlabel)
            ax.set_ylabel("Number of Sims")
            ax.set_title(f"{title} (N={len(values)})")
            if name == "LogEnergyDistribution":
                ax.set_xticks(edges)
            ax.set_ylim(bottom=0)
            ax.grid(True, linestyle="--", alpha=0.35, zorder=1)

            if natural_weight is not None:
                w_sum, _ = np.histogram(values, bins=edges, weights=natural_weight)
                w_var, _ = np.histogram(values, bins=edges, weights=natural_weight ** 2)
                w_err = np.sqrt(w_var)
                ax2 = ax.twinx()
                ax2.errorbar(
                    centers,
                    w_sum,
                    yerr=w_err,
                    fmt="o-",
                    color="#9467bd",
                    linewidth=1.8,
                    markersize=4.5,
                    capsize=3,
                    zorder=5,
                    label=r"Naturally Weighted ($\mathrm{km}^{-2}\,\mathrm{yr}^{-1}$)",
                )
                pos = w_sum[w_sum > 0]
                if len(pos) > 1 and np.max(pos) / np.min(pos) > 20.0:
                    ax2.set_yscale("log")
                else:
                    ax2.set_ylim(bottom=0)
                ax2.set_ylabel(r"Natural Rate ($\mathrm{km}^{-2}\,\mathrm{yr}^{-1}$)", color="#9467bd")
                ax2.tick_params(axis="y", labelcolor="#9467bd")
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, framealpha=0.9, loc="best")
            else:
                ax.legend(framealpha=0.9)

            plt.tight_layout()
            figures[name] = fig
            if save_dir:
                fig.savefig(os.path.join(save_dir, f"{filename_prefix}{name}.png"), dpi=150)
            if show:
                plt.show()
    return figures
