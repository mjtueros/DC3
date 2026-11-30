import os
import sys
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
from DummyXmaxGetter import get_em_fraction, get_xmax  # Theoretical Xmax & EM fraction models

# ==============================================================================
# DATABASE PROCESSING AND PLOTTING
# ==============================================================================
def plot_xmax_vs_energy(db_path, num_bins=10, plot_path=None, show=True):
    print(f"Connecting to database: {db_path}...")
    
    # 1. Read Data from SQLite
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        # We only want showers that successfully got an Xmax assigned
        cursor.execute("""
            SELECT PrimaryType, Energy_GeV, Xmax_g_cm2 
            FROM Showers 
            WHERE Xmax_g_cm2 IS NOT NULL
        """)
        rows = cursor.fetchall()
        conn.close()
    except sqlite3.Error as e:
        print(f"Database error: {e}")
        return

    if not rows:
        print("No valid showers with Xmax data found in the database.")
        return

    # 2. Extract and organize data
    # We store the log10(Energy in eV) and Xmax for each primary type
    data_by_primary = {}
    all_logE = []

    for primary, energy_gev, xmax in rows:
        if primary not in data_by_primary:
            data_by_primary[primary] = {'logE': [], 'xmax': []}
            
        # Convert GeV to eV, then take log10
        log_e = np.log10(energy_gev * 1e9)
        
        data_by_primary[primary]['logE'].append(log_e)
        data_by_primary[primary]['xmax'].append(xmax)
        all_logE.append(log_e)

    # 3. Determine Global Bins
    min_logE = np.min(all_logE)
    max_logE = np.max(all_logE)
    
    # Handle the edge case where all simulated energies are identical
    if min_logE == max_logE:
        print("All showers have the exact same energy. Widening range for plotting.")
        min_logE -= 0.5
        max_logE += 0.5
        
    # Create the bin edges and centers on 0.2 dex steps when possible
    step = 0.2
    low = np.floor(min_logE / step + 1e-9) * step
    high = np.ceil(max_logE / step - 1e-9) * step
    bins = np.round(np.arange(low, high + 0.5 * step, step), 10)
    if len(bins) < 2:
        bins = np.linspace(min_logE, max_logE, num_bins + 1)
    n_bins = len(bins) - 1
    bin_centers = (bins[:-1] + bins[1:]) / 2.0

    # 4. Initialize Plot
    rc_style = {
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
    }
    colors = {"Proton": "#1f77b4", "Iron": "#d62728"}
    markers = {"Proton": "o", "Iron": "s"}

    # Keep track of primary types we found to plot their theoretical lines later
    primaries_found = set(data_by_primary.keys())

    with plt.rc_context(rc_style):
        fig, ax = plt.subplots(figsize=(9, 5.5))

        # 5. Bin the Data and Plot Averages
        for primary, values in data_by_primary.items():
            logE_arr = np.array(values['logE'])
            xmax_arr = np.array(values['xmax'])

            bin_indices = np.digitize(logE_arr, bins)

            binned_mean_xmax = np.full(n_bins, np.nan)
            binned_sem_xmax = np.full(n_bins, np.nan)
            binned_std_xmax = np.full(n_bins, np.nan)

            for i in range(1, n_bins + 1):
                mask = (bin_indices == i)
                if i == n_bins:
                    mask = mask | (bin_indices == n_bins + 1)

                n_in_bin = int(np.sum(mask))
                if n_in_bin > 0:
                    vals = xmax_arr[mask]
                    binned_mean_xmax[i - 1] = np.mean(vals)
                    std_val = np.std(vals, ddof=1) if n_in_bin > 1 else 0.0
                    binned_std_xmax[i - 1] = std_val
                    binned_sem_xmax[i - 1] = std_val / np.sqrt(n_in_bin)

            c = colors.get(primary, "black")
            m = markers.get(primary, "D")

            valid = ~np.isnan(binned_mean_xmax)
            ax.fill_between(
                bin_centers[valid],
                binned_mean_xmax[valid] - binned_std_xmax[valid],
                binned_mean_xmax[valid] + binned_std_xmax[valid],
                color=c,
                alpha=0.15,
                zorder=3,
                label=f"{primary} (Sample Std Dev)",
            )
            ax.errorbar(
                bin_centers,
                binned_mean_xmax,
                yerr=binned_sem_xmax,
                fmt=m,
                color=c,
                label=f"{primary} (Mean ± SEM)",
                capsize=3,
                markersize=6,
                elinewidth=1.2,
                zorder=5,
            )

        # 6. Plot Theoretical Lines
        E_plot_eV = np.logspace(bins[0], bins[-1], 100)
        logE_plot = np.log10(E_plot_eV)

        for p_type in ["Proton", "Iron"]:
            if p_type in primaries_found:
                c = colors.get(p_type, "black")
                y_param = [get_xmax(e * 1e-9, p_type) for e in E_plot_eV]
                ax.plot(
                    logE_plot,
                    y_param,
                    "--",
                    color=c,
                    alpha=0.8,
                    linewidth=1.6,
                    label=f"{p_type} (RM2 Param)",
                )

        # 7. Formatting
        ax.set_xlabel(r"$\log_{10}(E / \mathrm{eV})$")
        ax.set_ylabel(r"Average $X_{\max}$ (g/cm$^2$)")
        ax.set_title(r"Average Depth of Shower Maximum vs Primary Energy")
        ax.set_xticks(bins)
        ax.grid(True, linestyle="--", alpha=0.35, zorder=1)
        ax.legend(framealpha=0.9, loc="upper left")
        plt.tight_layout()

        if plot_path:
            out_dir = os.path.dirname(plot_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            fig.savefig(plot_path, dpi=150)
            print(f"Plot saved to {plot_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)


def plot_non_em_fraction_vs_energy(db_path, num_bins=10, plot_path=None, show=True):
    """Plot the non-electromagnetic energy fraction (1 - EmFraction) vs energy."""
    print(f"Connecting to database: {db_path}...")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT PrimaryType, Energy_GeV, EmFraction
            FROM Showers
            WHERE EmFraction IS NOT NULL
        """)
        rows = cursor.fetchall()
        conn.close()
    except sqlite3.Error as e:
        print(f"Database error: {e}")
        return

    if not rows:
        print("No valid showers with EmFraction data found in the database.")
        return

    data_by_primary = {}
    all_logE = []
    for primary, energy_gev, em_frac in rows:
        data_by_primary.setdefault(primary, {"logE": [], "val": []})
        log_e = np.log10(energy_gev * 1e9)
        data_by_primary[primary]["logE"].append(log_e)
        data_by_primary[primary]["val"].append(1.0 - float(em_frac))
        all_logE.append(log_e)

    min_logE, max_logE = np.min(all_logE), np.max(all_logE)
    if min_logE == max_logE:
        min_logE -= 0.5
        max_logE += 0.5

    step = 0.2
    low = np.floor(min_logE / step + 1e-9) * step
    high = np.ceil(max_logE / step - 1e-9) * step
    bins = np.round(np.arange(low, high + 0.5 * step, step), 10)
    if len(bins) < 2:
        bins = np.linspace(min_logE, max_logE, num_bins + 1)
    n_bins = len(bins) - 1
    bin_centers = (bins[:-1] + bins[1:]) / 2.0

    rc_style = {"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12}
    colors = {"Proton": "#1f77b4", "Iron": "#d62728"}
    markers = {"Proton": "o", "Iron": "s"}
    primaries_found = set(data_by_primary.keys())

    with plt.rc_context(rc_style):
        fig, ax = plt.subplots(figsize=(9, 5.5))

        for primary, values in data_by_primary.items():
            logE_arr = np.array(values["logE"])
            val_arr = np.array(values["val"])
            bin_indices = np.digitize(logE_arr, bins)

            mean_v = np.full(n_bins, np.nan)
            sem_v = np.full(n_bins, np.nan)
            std_v = np.full(n_bins, np.nan)
            for i in range(1, n_bins + 1):
                mask = bin_indices == i
                if i == n_bins:
                    mask = mask | (bin_indices == n_bins + 1)
                n_in_bin = int(np.sum(mask))
                if n_in_bin > 0:
                    vals = val_arr[mask]
                    mean_v[i - 1] = np.mean(vals)
                    std_val = np.std(vals, ddof=1) if n_in_bin > 1 else 0.0
                    std_v[i - 1] = std_val
                    sem_v[i - 1] = std_val / np.sqrt(n_in_bin)

            c = colors.get(primary, "black")
            m = markers.get(primary, "D")
            valid = ~np.isnan(mean_v)
            ax.fill_between(
                bin_centers[valid],
                mean_v[valid] - std_v[valid],
                mean_v[valid] + std_v[valid],
                color=c,
                alpha=0.15,
                zorder=3,
                label=f"{primary} (Sample Std Dev)",
            )
            ax.errorbar(
                bin_centers,
                mean_v,
                yerr=sem_v,
                fmt=m,
                color=c,
                label=f"{primary} (Mean ± SEM)",
                capsize=3,
                markersize=6,
                elinewidth=1.2,
                zorder=5,
            )

        E_plot_eV = np.logspace(bins[0], bins[-1], 100)
        logE_plot = np.log10(E_plot_eV)
        for p_type in ["Proton", "Iron"]:
            if p_type in primaries_found:
                c = colors.get(p_type, "black")
                y_param = [1.0 - get_em_fraction(e * 1e-9, p_type) for e in E_plot_eV]
                ax.plot(
                    logE_plot,
                    y_param,
                    "--",
                    color=c,
                    alpha=0.8,
                    linewidth=1.6,
                    label=f"{p_type} (Matthews Param)",
                )

        ax.set_xlabel(r"$\log_{10}(E / \mathrm{eV})$")
        ax.set_ylabel(r"Non-EM Energy Fraction ($1 - f_{\mathrm{EM}}$)")
        ax.set_title("Non-Electromagnetic Energy Fraction vs Primary Energy")
        ax.set_xticks(bins)
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle="--", alpha=0.35, zorder=1)
        ax.legend(framealpha=0.9, loc="upper right")
        plt.tight_layout()

        if plot_path:
            out_dir = os.path.dirname(plot_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            fig.savefig(plot_path, dpi=150)
            print(f"Plot saved to {plot_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

# ==============================================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python SimpleXmaxPlot.py <DatabaseWithXmax.sqlite> [plot_xmax_vs_energy.png]")
        sys.exit(1)
        
    db_file = sys.argv[1]
    if len(sys.argv) == 3:
        output_file = sys.argv[2]
        plot_xmax_vs_energy(db_file, num_bins=10, plot_path=output_file, show=False)
    else:
        figures_dir = os.path.join(os.path.dirname(os.path.abspath(db_file)), "figures")
        plot_xmax_vs_energy(
            db_file,
            num_bins=10,
            plot_path=os.path.join(figures_dir, "3-XmaxVsEnergy.png"),
            show=True,
        )
        plot_non_em_fraction_vs_energy(
            db_file,
            num_bins=10,
            plot_path=os.path.join(figures_dir, "3-NonEmFractionVsEnergy.png"),
            show=True,
        )