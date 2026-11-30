import os
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# ==============================================================================
# 1. ELONGATION RATE MODEL (Xmax vs Energy)
# ==============================================================================

def get_xmax(energy_GeV, particle_type, fluctuations=False):
    """
    Parameterize slant Xmax (g/cm^2) using the RadioMorphing2 / Sibyll 2.3
    parameterization (XmaxAndAtmosphere.xmax_param) for Proton or Iron primaries.

    If fluctuations=True, samples Gaussian shower-to-shower fluctuations using
    the Sibyll 2.3 parameterization:
        sigma_Proton = 66.5 + 2.84 / E_EeV^0.48  (g/cm^2)
        sigma_Iron   = 20.9 + 3.67 / E_EeV^0.21  (g/cm^2)
    """
    if energy_GeV <= 0.0:
        raise ValueError(f"energy_GeV must be positive, got {energy_GeV}")

    energy_eev = energy_GeV * 1.0e-9
    energy_TeV = energy_GeV * 1.0e-3  # energy_eev * 1e6
    ptype = particle_type.lower()
    if ptype == "proton":
        xmax = 57.4 * np.log10(energy_TeV) + 421.9
        if fluctuations:
            sigma = 66.5 + 2.84 / (energy_eev**0.48)
            xmax = float(np.random.normal(xmax, sigma))
        return float(xmax)
    elif ptype == "iron":
        xmax = 65.2 * np.log10(energy_TeV) + 270.6
        if fluctuations:
            sigma = 20.9 + 3.67 / (energy_eev**0.21)
            xmax = float(np.random.normal(xmax, sigma))
        return float(xmax)
    else:
        raise ValueError("particle_type must be 'Proton' or 'Iron'")


def get_em_fraction(energy_GeV, particle_type, fluctuations=False):
    """
    Estimate the electromagnetic energy fraction of the cascade using the
    Matthews (2005) Heitler parameterization:
        f_EM = 1 - (E / (A * E_crit_pi))^(-beta),
    with E_crit_pi = 20 GeV, beta = 0.15, and A = 1 (Proton) or 56 (Iron).

    If fluctuations=True, samples Gaussian shower-to-shower fluctuations
    (sigma = 0.035 for Proton, 0.012 for Iron), clipped to [0, 1].
    """
    if energy_GeV <= 0.0:
        raise ValueError(f"energy_GeV must be positive, got {energy_GeV}")

    ptype = particle_type.lower()
    if ptype == "proton":
        mass_number = 1.0
        sigma_em = 0.035
    elif ptype == "iron":
        mass_number = 56.0
        sigma_em = 0.012
    else:
        raise ValueError("particle_type must be 'Proton' or 'Iron'")

    e_crit_gev = 20.0
    beta = 0.15
    f_em = 1.0 - (energy_GeV / (mass_number * e_crit_gev)) ** (-beta)
    if fluctuations:
        f_em = float(np.random.normal(f_em, sigma_em))
    return float(np.clip(f_em, 0.0, 1.0))


# ==============================================================================
# 2. LINSLEY 5-LAYER ATMOSPHERE & GEOMETRY
# ==============================================================================

R_EARTH_KM = 6371.0


def linsley_density(h_km):
    if h_km < 4.0:
        b, c = 1222.6562, 9.94186
    elif h_km < 10.0:
        b, c = 1144.9069, 8.78154
    elif h_km < 40.0:
        b, c = 1305.5948, 6.36143
    elif h_km < 100.0:
        b, c = 540.1778, 7.72170
    else:
        return 0.0

    return (b / c) * np.exp(-h_km / c)


def altitude(s, theta_deg, detector_alt_km=0.0):
    """Calculates altitude above sea level for a point at distance s (km)."""
    theta_rad = np.radians(theta_deg)
    r_detector = R_EARTH_KM + detector_alt_km
    r_point = np.sqrt(
        r_detector**2
        + s**2
        + 2.0 * r_detector * s * np.cos(theta_rad)
    )
    return r_point - R_EARTH_KM


# ==============================================================================
# 3. NUMERICAL INTEGRATION & ROOT FINDING
# ==============================================================================

def accumulated_depth(s_target, theta_deg, detector_alt_km=0.0):
    def density_integrand(s):
        h = altitude(s, theta_deg, detector_alt_km)
        return linsley_density(h)

    depth, _ = quad(density_integrand, s_target, 1000.0, limit=100)
    return depth


def find_distance_to_xmax(
    energy_GeV, particle_type, theta_deg, detector_alt_km=0.0, fluctuations=False
):
    target_xmax = get_xmax(energy_GeV, particle_type, fluctuations=fluctuations)
    total_depth_to_ground = accumulated_depth(
        0.0, theta_deg, detector_alt_km
    )

    if target_xmax > total_depth_to_ground:
        return np.nan, np.nan, target_xmax

    def objective(s):
        return (
            accumulated_depth(s, theta_deg, detector_alt_km)
            - target_xmax
        )

    s_xmax = brentq(objective, 0.0, 800.0)
    z_xmax = altitude(s_xmax, theta_deg, detector_alt_km)

    return s_xmax, z_xmax, target_xmax

def calculate_event_xmax(row, detector_alt_km=1.4, fluctuations=False):
    """
    Calculate Xmax for one SQLite event.

    Energy is read from the SQLite DB in GeV and passed to the Xmax model.

    Returns distance to xmax[km], altitude, xmax
    """
    if "Energy_GeV" in row.keys():
        energy_GeV = float(row["Energy_GeV"])
    elif "Energy_EeV" in row.keys():
        energy_GeV = float(row["Energy_EeV"]) * 1.0e9
    else:
        raise KeyError("Row missing energy column ('Energy_GeV' or 'Energy_EeV')")

    particle_type = row["PrimaryType"]
    zenith_deg = float(row["Zenith_Deg"])

    distance, altitude, xmax = find_distance_to_xmax(
        energy_GeV,
        particle_type,
        zenith_deg,
        detector_alt_km=detector_alt_km,
        fluctuations=fluctuations,
    )

    return distance, altitude, xmax


def calculate_event_em_energy_fraction(row, fluctuations=False):
    """Estimate the electromagnetic energy fraction for one SQLite event."""
    if "Energy_GeV" in row.keys():
        energy_GeV = float(row["Energy_GeV"])
    elif "Energy_EeV" in row.keys():
        energy_GeV = float(row["Energy_EeV"]) * 1.0e9
    else:
        raise KeyError("Row missing energy column ('Energy_GeV' or 'Energy_EeV')")

    return get_em_fraction(energy_GeV, row["PrimaryType"], fluctuations=fluctuations)

# ==============================================================================
# 4. ORIGINAL PLOTTING FUNCTIONALITY
# ==============================================================================

def show_plots(detector_alt_km=1.4, show=True, save_dir=None, filename_prefix="3-"):
    energy_GeV = 1e9  # 1 EeV = 1e9 GeV

    print("Calculating distances and altitudes (0 to 89 degrees)...")
    zeniths = np.linspace(0, 89, 90)

    dist_P, alt_P = [], []
    dist_Fe, alt_Fe = [], []

    for z in zeniths:
        dp, ap, _ = find_distance_to_xmax(energy_GeV, "Proton", z, detector_alt_km)
        di, ai, _ = find_distance_to_xmax(energy_GeV, "Iron", z, detector_alt_km)

        dist_P.append(dp)
        alt_P.append(ap)
        dist_Fe.append(di)
        alt_Fe.append(ai)

    dist_P = np.array(dist_P)
    alt_P = np.array(alt_P)
    dist_Fe = np.array(dist_Fe)
    alt_Fe = np.array(alt_Fe)

    # Calculate absolute difference (Iron is further away, so Iron - Proton)
    diff_km = dist_Fe - dist_P

    rc_style = {
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
    }
    with plt.rc_context(rc_style):
        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(9, 7.2),
            sharex=True,
            gridspec_kw={"height_ratios": [2.5, 1]},
        )

        # --- TOP PANEL: DISTANCE AND ALTITUDE ---
        ax1.plot(
            zeniths,
            dist_P,
            color="#1f77b4",
            linewidth=2,
            label=f"Proton Dist. ($X_{{\\max}}={get_xmax(energy_GeV, 'Proton'):.0f}$ g/cm$^2$)",
        )
        ax1.plot(
            zeniths,
            dist_Fe,
            color="#d62728",
            linewidth=2,
            label=f"Iron Dist. ($X_{{\\max}}={get_xmax(energy_GeV, 'Iron'):.0f}$ g/cm$^2$)",
        )

        ax1.set_ylabel("Geometric Distance from Detector (km)")
        ax1.set_yscale("log")
        ax1.grid(True, which="both", linestyle="--", alpha=0.35)

        # Right Y-axis: altitude
        ax1b = ax1.twinx()
        ax1b.plot(
            zeniths,
            alt_P,
            color="#1f77b4",
            linewidth=2,
            linestyle=":",
            alpha=0.8,
            label="Proton Altitude",
        )
        ax1b.plot(
            zeniths,
            alt_Fe,
            color="#d62728",
            linewidth=2,
            linestyle=":",
            alpha=0.8,
            label="Iron Altitude",
        )
        ax1b.set_ylabel("Altitude Above Sea Level (km) [Dotted]")

        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax1b.get_legend_handles_labels()
        ax1.legend(
            lines_1 + lines_2,
            labels_1 + labels_2,
            loc="upper left",
            framealpha=0.9,
        )
        ax1.set_title(
            f"Distance & Altitude to $X_{{\\max}}$ vs Zenith Angle (1 EeV, alt={detector_alt_km:.3f} km)"
        )

        # --- BOTTOM PANEL: DIFFERENCE ---
        ax2.plot(zeniths, diff_km, color="#9467bd", linewidth=2)
        ax2.set_xlabel("Zenith Angle (deg)")
        ax2.set_ylabel(r"$\Delta$ Distance (Fe - P) (km)")
        ax2.grid(True, linestyle="--", alpha=0.35)

        ax2.annotate(
            "Difference skyrockets as showers skim\nthe thin upper atmosphere",
            xy=(85, diff_km[-5]),
            xytext=(35, diff_km[-5] * 0.75),
            arrowprops=dict(
                facecolor="black",
                shrink=0.05,
                width=1.2,
                headwidth=6,
            ),
            fontsize=11,
        )

        plt.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, f"{filename_prefix}XmaxDistanceVsZenith.png")
            fig.savefig(out_path, dpi=150)
        if show:
            plt.show()
        else:
            plt.close(fig)