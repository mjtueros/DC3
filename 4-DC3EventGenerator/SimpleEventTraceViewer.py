import sqlite3
import numpy as np
import matplotlib.pyplot as plt
import argparse
import csv
import os
import sys
import glob
import configparser
import time


def cone_ground_intersection(xmax, core, cone_angle_deg, num_pts=361):
    """
    Computes the (N, W) curve where a cone with vertex `xmax`, axis toward `core`,
    and half-opening angle `cone_angle_deg` intersects the U = 0 ground plane.
    Returns (cone_n, cone_w, is_closed).
    """
    V = np.asarray(xmax, dtype=float)
    C = np.asarray(core, dtype=float)

    axis = C - V
    norm = np.linalg.norm(axis)
    if norm == 0 or V[2] <= 0:
        return np.array([]), np.array([]), False
    a = axis / norm  # Unit vector along cone axis (pointing downward)

    # Build an orthonormal basis (e1, e2, a)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)

    alpha = np.radians(cone_angle_deg)
    phi = np.linspace(0.0, 2.0 * np.pi, num_pts)

    # Ray directions on the cone surface: (3, num_pts)
    d = (
        np.cos(alpha) * a[:, None]
        + np.sin(alpha) * (e1[:, None] * np.cos(phi) + e2[:, None] * np.sin(phi))
    )

    # Intersect V + t * d with U = 0 -> t = -V_U / d_U (must have d_U < 0 for forward ray)
    valid = d[2] < -1e-4
    is_closed = bool(np.all(valid))

    cone_n = np.full(num_pts, np.nan)
    cone_w = np.full(num_pts, np.nan)
    t = -V[2] / d[2, valid]
    cone_n[valid] = V[0] + t * d[0, valid]
    cone_w[valid] = V[1] + t * d[1, valid]

    return cone_n, cone_w, is_closed


def load_simulated_trace(sim_dir, event_name, shower_name, ant_id, trace_mode="efield", rf_chain=None):
    """
    Loads the simulated trace for ant_id from the simulated events directory (e.g. ZHAireS library).
    Matches event folder by event_name or shower_name, parses antpos.dat to find the trace file index,
    and returns (t, c0, c1, c2) as numpy arrays, or None if not found.
    ``trace_mode`` selects ``a{idx}.trace`` (efield), ``a{idx}.voltage.trace`` (voltage),
    or ``a{idx}.adc.trace`` (adc).
    """
    if not sim_dir or not os.path.isdir(sim_dir):
        return None

    event_folder = os.path.join(sim_dir, event_name)
    if not os.path.isdir(event_folder):
        event_folder = os.path.join(sim_dir, shower_name)
    if not os.path.isdir(event_folder):
        matches = glob.glob(os.path.join(sim_dir, f"{event_name}*"))
        if matches:
            event_folder = matches[0]
        else:
            matches = glob.glob(os.path.join(sim_dir, f"{shower_name}*"))
            if matches:
                event_folder = matches[0]
            else:
                return None

    antpos_file = os.path.join(event_folder, "antpos.dat")
    if not os.path.isfile(antpos_file):
        return None

    target_id_str = str(ant_id).strip()
    trace_idx = None
    with open(antpos_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2 and str(parts[1]).strip() == target_id_str:
                try:
                    trace_idx = int(parts[0]) - 1
                    break
                except ValueError:
                    continue

    if trace_idx is None:
        return None

    mode_l = (trace_mode or "efield").strip().lower()
    rf_l = (rf_chain or "").strip().lower()
    if mode_l in ("voltage", "adc"):
        if "farsim" in rf_l:
            trace_file = os.path.join(event_folder, f"a{trace_idx}.farsim.{mode_l}.trace")
        elif "arsene" in rf_l or "dc3" in rf_l:
            cand = os.path.join(event_folder, f"a{trace_idx}.arsene.{mode_l}.trace")
            trace_file = cand if os.path.isfile(cand) else os.path.join(event_folder, f"a{trace_idx}.{mode_l}.trace")
        else:
            trace_file = os.path.join(event_folder, f"a{trace_idx}.{mode_l}.trace")
    else:
        trace_file = os.path.join(event_folder, f"a{trace_idx}.trace")
    if not os.path.isfile(trace_file):
        return None

    try:
        data = np.loadtxt(trace_file)
        if data.ndim == 2 and data.shape[1] >= 4:
            return data[:, 0], data[:, 1], data[:, 2], data[:, 3]
    except Exception as exc:
        print(f"  [Warning] Failed to load {trace_file}: {exc}")

    return None


def plot_trace_comparison(trace_fig, ev_name, selected_antennas, interp_label="RM", trace_mode="efield"):
    """
    Plots interpolated vs simulated traces for all selected antennas on trace_fig:
    left column in absolute time (ns), right column in time relative to trace start (ns).
    selected_antennas: dict mapping ant_id -> {"interp": (t,Ex,Ey,Ez)|None, "sim": (t,Ex,Ey,Ez)|None, "rel_pos": (N,W,U)}
    """
    trace_fig.clf()

    if not selected_antennas:
        ax = trace_fig.add_subplot(111)
        ax.text(0.5, 0.5, "No antennas selected.\nLeft-click antennas on the map to toggle.",
                ha='center', va='center', fontsize=12)
        trace_fig.canvas.draw_idle()
        return

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    axs = trace_fig.subplots(3, 2, sharex='col', sharey='row')

    mode_l = (trace_mode or "efield").strip().lower()
    if mode_l == "voltage":
        pol_names = ["V_SN", "V_EW", "V_Z"]
        unit = "µV"
    elif mode_l == "adc":
        pol_names = ["ADC_SN", "ADC_EW", "ADC_Z"]
        unit = "ADC"
    else:
        pol_names = ["Ex", "Ey", "Ez"]
        unit = "µV/m"
    for idx_ant, (ant_id, info) in enumerate(selected_antennas.items()):
        col = colors[idx_ant % len(colors)]
        interp_data = info["interp"]
        sim_data = info["sim"]

        if interp_data is not None:
            t_int, ex_int, ey_int, ez_int = interp_data
            t_int_rel = t_int - t_int[0]
            for i, s in enumerate((ex_int, ey_int, ez_int)):
                lbl = f"Ant {ant_id} {interp_label}" if i == 0 else None
                axs[i, 0].plot(t_int, s, color=col, lw=1.5, linestyle='-', label=lbl)
                axs[i, 1].plot(t_int_rel, s, color=col, lw=1.5, linestyle='-', label=lbl)

        if sim_data is not None:
            t_sim, ex_sim, ey_sim, ez_sim = sim_data
            t_sim_rel = t_sim - t_sim[0]
            alpha = 0.85 if interp_data is not None else 1.0
            lw = 1.3 if interp_data is not None else 1.5
            for i, s in enumerate((ex_sim, ey_sim, ez_sim)):
                lbl = f"Ant {ant_id} ZHS" if i == 0 else None
                axs[i, 0].plot(t_sim, s, color=col, lw=lw, linestyle='--', alpha=alpha, label=lbl)
                axs[i, 1].plot(t_sim_rel, s, color=col, lw=lw, linestyle='--', alpha=alpha, label=lbl)

    for i, pname in enumerate(pol_names):
        axs[i, 0].set_ylabel(f"{pname} ({unit})", fontsize=10)
        axs[i, 0].grid(True, linestyle="--", alpha=0.5)
        axs[i, 1].grid(True, linestyle="--", alpha=0.5)

    axs[0, 0].legend(loc='upper right', fontsize=8, ncol=2)
    axs[2, 0].set_xlabel("Absolute Time (ns)", fontsize=10)
    axs[2, 1].set_xlabel("Time Relative to Trace Start (ns)", fontsize=10)

    ant_list_str = ", ".join(str(aid) for aid in selected_antennas.keys())
    trace_fig.suptitle(
        f"Event: {ev_name} | Selected Antennas: [{ant_list_str}]\n"
        f"(Solid: {interp_label}, Dashed: Simulated ZHAireS | Right-click map to clear)",
        fontsize=11
    )
    trace_fig.tight_layout()
    trace_fig.canvas.draw_idle()


def view_events_interactively(db_path, sim_dir=None, antennas_csv=None):
    """
    Interactive event viewer that displays core/antenna positions, Cherenkov cone,
    and opens antenna waveform comparisons upon clicking any antenna.
    """
    # 1. Connect to the database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    columns = [r[1] for r in cursor.execute("PRAGMA table_info(Events)")]
    if "Triggers" not in columns:
        print(f"ERROR: '{db_path}' was written by an older EventGenerator (no Triggers column).")
        conn.close()
        return

    # Check if AntennaTraces table exists
    tables = [r[0] for r in cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    has_traces_table = "AntennaTraces" in tables
    if not has_traces_table:
        print(f"[Note] '{db_path}' does not have an AntennaTraces table. Interpolated traces cannot be displayed.")

    # Get sim_dir from RunSettings if not provided on CLI
    if not sim_dir:
        cursor.execute("SELECT Value FROM RunSettings WHERE Name = ?", ("sim_dir",))
        sim_row = cursor.fetchone()
        if sim_row and os.path.isdir(sim_row[0]):
            sim_dir = sim_row[0]

    # Get antenna positions from CLI, RunSettings, or default GP65 CSV fallback
    if not antennas_csv:
        cursor.execute("SELECT Value FROM RunSettings WHERE Name = ?", ("antennas_csv",))
        row = cursor.fetchone()
        antennas_csv = row[0] if row else None

    # Resolve relative antennas_csv relative to cwd or database directory
    if antennas_csv and not os.path.isabs(antennas_csv):
        if os.path.isfile(os.path.abspath(antennas_csv)):
            antennas_csv = os.path.abspath(antennas_csv)
        else:
            db_dir = os.path.dirname(os.path.abspath(db_path))
            resolved_csv = os.path.abspath(os.path.join(db_dir, antennas_csv))
            if os.path.isfile(resolved_csv):
                antennas_csv = resolved_csv

    use_per_event_antpos = False
    if not antennas_csv or not os.path.isfile(antennas_csv):
        use_per_event_antpos = True
        fallback_csv = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "GRAND_GP65_RTK_positions_Corrected.csv",
        )
        if os.path.isfile(fallback_csv):
            antennas_csv = fallback_csv
        else:
            antennas_csv = None

    ant_ids, ant_pos_list = [], []
    if antennas_csv and os.path.isfile(antennas_csv):
        if not use_per_event_antpos:
            print(f"Loading antennas from {antennas_csv}...")
        with open(antennas_csv, mode="r") as f:
            reader = csv.DictReader(filter(lambda r: not r.startswith("#"), f))
            for row in reader:
                ant_ids.append(row["ID"])
                ant_pos_list.append(
                    [
                        float(row["CS_X_North_m"]),
                        float(row["CS_Y_West_m"]),
                        float(row["CS_Z_Height_m"]),
                    ]
                )
    base_ant_pos = np.array(ant_pos_list) if ant_pos_list else np.empty((0, 3), dtype=float)

    # Read cone_angle and hexagon geometry from RunSettings
    cursor.execute("SELECT Value FROM RunSettings WHERE Name = ?", ("cone_angle",))
    row = cursor.fetchone()
    cone_angle_deg = float(row[0]) if row else None

    rs_map = dict(cursor.execute("SELECT Name, Value FROM RunSettings").fetchall())
    interpolator_label = rs_map.get("Interpolator", "RM")
    rf_chain_label = rs_map.get("RFChain")
    trace_mode = rs_map.get("TraceMode") or rs_map.get("RadioMorphing2TraceMode") or rs_map.get("ArseneTraceMode") or "efield"
    trace_mode = trace_mode.strip().lower()
    hex_size = float(rs_map["hex_size"]) if "hex_size" in rs_map else None
    hex_inner = float(rs_map.get("hex_inner", 0.0))
    center_n = float(rs_map.get("center_n", 0.0))
    center_w = float(rs_map.get("center_w", 0.0))

    # 2. Query triggered events
    cursor.execute("""
        SELECT EventID, EventName, ShowerName, PrimaryType, Energy_GeV, Zenith_Deg, Azimuth_Deg, Tries, Triggers,
               Core_N, Core_W, Core_U, Xmax_N, Xmax_W, Xmax_U
        FROM Events 
        WHERE EventWeight > 0
    """)
    triggered_events = cursor.fetchall()
    print(f"Found {len(triggered_events)} triggered events in the database.")
    if sim_dir:
        print(f"Simulated events library: '{sim_dir}'")
    else:
        print("Simulated events library: (none specified)")
    print("\nInteractive controls:")
    print("  - CLICK an antenna to inspect its waveforms and relative differences")
    print("  - UP / PGUP / RIGHT: next event (loops around)")
    print("  - DOWN / PGDN / LEFT: previous event (loops around)")
    print("  - ESC / BACKSPACE or close window: exit\n")

    # 3. Setup interactive plots
    plt.ion()
    fig, ax = plt.subplots(figsize=(9, 8))
    fig.subplots_adjust(right=0.84)
    cax = fig.add_axes([0.87, 0.15, 0.03, 0.7])

    trace_fig = None

    # 4. Cycle through events
    n_events = len(triggered_events)
    i = 0
    while True:
        event_row = triggered_events[i]
        (ev_id, ev_name, shower_name, primary, energy_val, zenith, azimuth,
         tries, triggers, final_core_n, final_core_w, final_core_u,
         xmax_n, xmax_w, xmax_u) = event_row

        energy_GeV = float(energy_val)
        energy_EeV = energy_GeV * 1.0e-9

        # Tested cores
        cursor.execute("SELECT Core_N, Core_W, Triggered FROM TestedCores WHERE EventID = ?", (ev_id,))
        tested_cores = cursor.fetchall()
        missed = [(n, w) for n, w, hit in tested_cores if not hit]
        hits = [(n, w) for n, w, hit in tested_cores if hit]
        miss_n, miss_w = zip(*missed) if missed else ([], [])
        hit_n, hit_w = zip(*hits) if hits else ([], [])

        # Triggered antennas and amplitudes
        cursor.execute("SELECT AntennaID, Rel_N, Rel_W, Rel_U, Amplitude FROM TriggeredAntennas WHERE EventID = ?", (ev_id,))
        antennainfo = cursor.fetchall()
        trig_ant_ids = {str(a[0]) for a in antennainfo}

        # Resolve per-event antenna positions for TestEventGenerator DBs (no antennas_csv in RunSettings)
        ant_pos = base_ant_pos
        if use_per_event_antpos:
            loaded_ev_antpos = False
            if sim_dir:
                for cand in (ev_name, shower_name):
                    ap_file = os.path.join(sim_dir, str(cand), "antpos.dat")
                    if os.path.isfile(ap_file):
                        ev_coords = []
                        with open(ap_file, "r") as apf:
                            for line in apf:
                                parts = line.strip().split()
                                if len(parts) >= 5:
                                    ev_coords.append([float(parts[2]), float(parts[3]), float(parts[4])])
                        if ev_coords:
                            ant_pos = np.asarray(ev_coords, dtype=float)
                            ant_pos[:, 0] += final_core_n
                            ant_pos[:, 1] += final_core_w
                            loaded_ev_antpos = True
                            break
            if not loaded_ev_antpos and antennainfo:
                ant_pos = np.array(
                    [[float(a[1]) + final_core_n, float(a[2]) + final_core_w, float(a[3])] for a in antennainfo],
                    dtype=float,
                )

        # Clear plot
        ax.clear()
        cax.clear()
        cax.set_visible(bool(antennainfo))

        # Plot tested cores
        ax.scatter(miss_n, miss_w, c='gray', s=15, alpha=0.5, label='Tested Cores')
        ax.scatter(hit_n, hit_w, c='tab:blue', s=15, alpha=0.7, label='Tested Cores that Triggered')

        # Plot sampling hexagon contour
        if hex_size is not None:
            angles = np.deg2rad(np.array([0, 60, 120, 180, 240, 300, 0], dtype=float))
            ax.plot(
                center_n + hex_size * np.cos(angles),
                center_w + hex_size * np.sin(angles),
                color='darkgreen', linestyle='--', linewidth=1.2, label='Sampling Hexagon'
            )
            if hex_inner > 0.0:
                ax.plot(
                    center_n + hex_inner * np.cos(angles),
                    center_w + hex_inner * np.sin(angles),
                    color='darkgreen', linestyle=':', linewidth=1.0
                )

        # Plot all antennas as red dots
        ax.scatter(ant_pos[:, 0], ant_pos[:, 1], c='red', s=25, marker="o", edgecolors='black', alpha=0.8, label='All Antennas')

        # Kept core
        ax.scatter([final_core_n], [final_core_w], c='red', s=200, marker='*',
                   edgecolors='black', zorder=4, label='Kept Core')

        # Cosmic Ray direction arrow
        cos_zen = max(np.cos(np.radians(zenith)), 1e-4)
        arrow_len = 30000.0 * np.cos(np.radians(89.0)) / cos_zen
        az_rad = np.radians(azimuth)
        start_n = final_core_n + arrow_len * np.cos(az_rad)
        start_w = final_core_w + arrow_len * np.sin(az_rad)

        ax.plot([start_n, final_core_n], [start_w, final_core_w], color="black", lw=1.5, zorder=5, label="Incoming CR")
        ax.annotate(
            "",
            xy=(final_core_n, final_core_w),
            xytext=(start_n, start_w),
            xycoords="data",
            textcoords="data",
            arrowprops=dict(
                arrowstyle="-|>",
                color="black",
                lw=2,
                mutation_scale=18,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=5,
        )

        # Plot triggered antennas colored and sized by amplitude
        if antennainfo:
            trig_ids, rel_n, rel_w, rel_u, amplitude = zip(*antennainfo)
            rel_n = np.array(rel_n, dtype=float)
            rel_w = np.array(rel_w, dtype=float)
            amp = np.array(amplitude, dtype=float)

            antenna_n = rel_n + final_core_n
            antenna_w = rel_w + final_core_w

            amp_min, amp_max = amp.min(), amp.max()
            norm = (amp - amp_min) / (amp_max - amp_min) if amp_max > amp_min else np.ones_like(amp) * 0.5
            marker_sizes = (5.0 + 25 * norm) ** 2

            color_vals = amp
            cbar_label = 'Amplitude (µV/m)'
            cmap_name = 'viridis'
            if has_traces_table:
                t_map = {}
                for t_row in cursor.execute(
                    "SELECT AntennaID, Time, Ex, Ey, Ez FROM AntennaTraces WHERE EventID=?",
                    (ev_id,),
                ).fetchall():
                    t_arr = np.frombuffer(t_row[1], dtype=np.float32)
                    ex_arr = np.frombuffer(t_row[2], dtype=np.float32)
                    ey_arr = np.frombuffer(t_row[3], dtype=np.float32)
                    ez_arr = np.frombuffer(t_row[4], dtype=np.float32)
                    if len(t_arr) > 0:
                        idx_pk = int(np.argmax(ex_arr**2 + ey_arr**2 + ez_arr**2))
                        t_map[str(t_row[0])] = float(t_arr[idx_pk])
                if all(str(aid) in t_map for aid in trig_ids):
                    color_vals = np.array([t_map[str(aid)] for aid in trig_ids], dtype=float)
                    cbar_label = 'Peak Arrival Time (ns)'
                    cmap_name = 'plasma'

            sc = ax.scatter(
                antenna_n, antenna_w,
                c=color_vals,
                cmap=cmap_name,
                s=marker_sizes,
                marker='o',
                edgecolors='black',
                linewidths=0.4,
                zorder=3,
                label='Triggered Antennas'
            )
            fig.colorbar(sc, cax=cax, label=cbar_label)

            for ant_id, a_n, a_w in zip(trig_ids, antenna_n, antenna_w):
                ax.annotate(
                    str(ant_id),
                    xy=(a_n, a_w),
                    xytext=(4, 4),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=8,
                    zorder=4,
                )

        # Cherenkov selection cone
        cone_n, cone_w, is_closed = (np.array([]), np.array([]), False)
        if cone_angle_deg is not None and None not in (xmax_n, xmax_w, xmax_u, final_core_u):
            cone_n, cone_w, is_closed = cone_ground_intersection(
                (xmax_n, xmax_w, xmax_u),
                (final_core_n, final_core_w, final_core_u),
                cone_angle_deg,
            )

        if cone_n.size and is_closed:
            ax.plot(cone_n, cone_w, color="darkorange", linestyle="--", lw=1.5,
                    zorder=2, label=f"{cone_angle_deg:g}° Cone (U=0)")

        ax.axis('equal')

        if cone_n.size and not is_closed:
            ax.autoscale(False)
            ax.plot(cone_n, cone_w, color="darkorange", linestyle="--", lw=1.5,
                    zorder=2, label=f"{cone_angle_deg:g}° Cone (U=0)")
            ax.autoscale(True)

        ax.set_title(
            f"Event {i+1}/{len(triggered_events)}: {ev_name}\n"
            f"({primary}, {energy_EeV:.2f} EeV, Zenith: {zenith:.1f}°) | Triggered: {triggers} of {tries} cores\n"
            f"[Click any antenna to view traces. Press any key to advance]",
            fontsize=10
        )
        ax.set_xlabel("Northing (m)")
        ax.set_ylabel("Westing (m)")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc='upper left', fontsize=8)

        # Visual indicator marker for selected antennas
        selected_marker, = ax.plot([], [], marker='o', markersize=14, linestyle='none',
                                   markeredgecolor='magenta', markeredgewidth=2.5,
                                   markerfacecolor='none', zorder=6)

        plt.draw()
        print(f"\nShowing event {i+1}/{n_events}: {ev_name}")
        print("  -> Left-click antennas to add/remove them from the trace plot; right-click to clear.")
        print("  -> Up/PgUp/Right: next | Down/PgDn/Left: previous | Esc/Backspace: exit.")

        # Interactive click handler
        nav_action = None
        trace_key_cid = None
        selected_antennas = {}

        def _update_selected_markers():
            if selected_antennas:
                xs = [v["pos"][0] for v in selected_antennas.values()]
                ys = [v["pos"][1] for v in selected_antennas.values()]
                selected_marker.set_data(xs, ys)
            else:
                selected_marker.set_data([], [])
            fig.canvas.draw_idle()

        def handle_key(event):
            nonlocal nav_action
            key = (event.key or "").lower()
            if key in ("up", "pageup", "right", "prior"):
                nav_action = "next"
            elif key in ("down", "pagedown", "left", "next"):
                nav_action = "prev"
            elif key in ("escape", "backspace"):
                nav_action = "quit"

        def handle_click(event):
            nonlocal trace_fig, trace_key_cid
            if event.inaxes != ax or event.xdata is None or event.ydata is None:
                return

            if event.button == 3:
                selected_antennas.clear()
                _update_selected_markers()
                if trace_fig is not None and plt.fignum_exists(trace_fig.number):
                    plot_trace_comparison(trace_fig, ev_name, selected_antennas, interp_label=interpolator_label, trace_mode=trace_mode)
                return

            # Compute pixel distance to all antennas
            screen_coords = ax.transData.transform(np.column_stack([ant_pos[:, 0], ant_pos[:, 1]]))
            click_coord = np.array([event.x, event.y])
            dists = np.linalg.norm(screen_coords - click_coord, axis=1)
            min_idx = np.argmin(dists)

            if dists[min_idx] < 30:  # within 30 screen pixels
                clicked_id = ant_ids[min_idx]
                clicked_pos = ant_pos[min_idx]
                key_id = str(clicked_id)

                if key_id in selected_antennas:
                    del selected_antennas[key_id]
                    print(f"\n[Deselected] Antenna {clicked_id}")
                else:
                    print(f"\n[Selected] Antenna {clicked_id} at Northing={clicked_pos[0]:.1f}m, Westing={clicked_pos[1]:.1f}m")
                    interp_data = None
                    rel_pos = (clicked_pos[0] - final_core_n, clicked_pos[1] - final_core_w, clicked_pos[2] - final_core_u)

                    if has_traces_table:
                        cursor.execute("""
                            SELECT Time, Ex, Ey, Ez, Rel_N, Rel_W, Rel_U
                            FROM AntennaTraces
                            WHERE EventID = ? AND AntennaID = ?
                        """, (ev_id, key_id))
                        t_row = cursor.fetchone()
                        if t_row:
                            t_int = np.frombuffer(t_row[0], dtype=np.float32)
                            ex_int = np.frombuffer(t_row[1], dtype=np.float32)
                            ey_int = np.frombuffer(t_row[2], dtype=np.float32)
                            ez_int = np.frombuffer(t_row[3], dtype=np.float32)
                            interp_data = (t_int, ex_int, ey_int, ez_int)
                            rel_pos = (t_row[4], t_row[5], t_row[6])
                        else:
                            print(f"  [Info] No interpolated traces found in database for Antenna {clicked_id}.")

                    sim_data = None
                    if sim_dir:
                        sim_data = load_simulated_trace(sim_dir, ev_name, shower_name, clicked_id, trace_mode=trace_mode, rf_chain=rf_chain_label)
                        if sim_data:
                            print(f"  [Info] Loaded true {trace_mode} simulated trace for Antenna {clicked_id} from {sim_dir}.")
                        else:
                            print(f"  [Info] No {trace_mode} simulated trace found in {sim_dir} for Antenna {clicked_id}.")

                    selected_antennas[key_id] = {
                        "pos": clicked_pos,
                        "interp": interp_data,
                        "sim": sim_data,
                        "rel_pos": rel_pos,
                    }

                _update_selected_markers()

                # Open or update trace comparison figure (without raising/stealing focus)
                if trace_fig is None or not plt.fignum_exists(trace_fig.number):
                    trace_fig = plt.figure(figsize=(12, 7.5))
                    trace_key_cid = trace_fig.canvas.mpl_connect('key_press_event', handle_key)
                plot_trace_comparison(trace_fig, ev_name, selected_antennas, interp_label=interpolator_label, trace_mode=trace_mode)
                trace_fig.canvas.draw_idle()

        cid = fig.canvas.mpl_connect('button_press_event', handle_click)
        key_cid = fig.canvas.mpl_connect('key_press_event', handle_key)
        if trace_fig is not None and plt.fignum_exists(trace_fig.number):
            trace_key_cid = trace_fig.canvas.mpl_connect('key_press_event', handle_key)

        fig.canvas.draw_idle()

        # Loop on current event without plt.pause() (which raises/flickers windows)
        while nav_action is None:
            if not plt.fignum_exists(fig.number):
                nav_action = "quit"
                break
            fig.canvas.flush_events()
            if trace_fig is not None and plt.fignum_exists(trace_fig.number):
                trace_fig.canvas.flush_events()
            time.sleep(0.03)

        fig.canvas.mpl_disconnect(cid)
        fig.canvas.mpl_disconnect(key_cid)
        if trace_key_cid is not None and trace_fig is not None and plt.fignum_exists(trace_fig.number):
            trace_fig.canvas.mpl_disconnect(trace_key_cid)

        if nav_action == "quit":
            print("\nExiting viewer.")
            break
        elif nav_action == "prev":
            i = (i - 1) % n_events
        else:
            i = (i + 1) % n_events

    # 5. Clean up
    plt.ioff()
    plt.close('all')
    conn.close()
    print("Finished viewing events.")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive DC3 Event and Antenna Trace Viewer with simulated trace comparison."
    )
    parser.add_argument(
        "target",
        help="Path to DC3 configuration INI file or SQLite triggered events database."
    )
    parser.add_argument(
        "sim_dir",
        nargs="?",
        default=None,
        help="Optional path to directory containing ZHAireS simulated event library."
    )
    parser.add_argument(
        "--sim-dir", "-s",
        dest="sim_dir_flag",
        default=None,
        help="Optional path to directory containing ZHAireS simulated event library."
    )
    parser.add_argument(
        "--antennas", "-a",
        dest="antennas_csv",
        default=None,
        help="Optional path to antenna positions CSV (falls back to RunSettings or GRAND_GP65_RTK_positions_Corrected.csv)."
    )

    args = parser.parse_args()

    target_path = os.path.abspath(args.target)
    if not os.path.exists(target_path):
        print(f"ERROR: Target file '{args.target}' not found.")
        sys.exit(1)

    target_dir = os.path.dirname(target_path)
    sim_dir = args.sim_dir_flag or args.sim_dir

    if target_path.endswith(".ini"):
        config = configparser.ConfigParser()
        config.read(target_path)
        if "EventGenerator" not in config:
            print(f"ERROR: Section [EventGenerator] not found in '{target_path}'.")
            sys.exit(1)

        sec = config["EventGenerator"]
        raw_db = sec.get("out_db", "TriggeredEvents.sqlite")
        db_path = raw_db if os.path.isabs(raw_db) else os.path.abspath(os.path.join(target_dir, raw_db))

        # Check if sim_dir can be inferred from config if not given on CLI
        if not sim_dir:
            if "sim_dir" in sec:
                sim_dir = sec.get("sim_dir")
            elif "EventEfieldInputGenerator" in config and "out_dir" in config["EventEfieldInputGenerator"]:
                sim_dir = config["EventEfieldInputGenerator"].get("out_dir")
            elif os.path.isdir(os.path.join(target_dir, "DEBUGEventLibrary")):
                sim_dir = os.path.join(target_dir, "DEBUGEventLibrary")
            elif os.path.isdir(os.path.join(target_dir, "EventLibrary")):
                sim_dir = os.path.join(target_dir, "EventLibrary")
    else:
        db_path = target_path
        if not sim_dir:
            # Check default locations relative to database
            if os.path.isdir(os.path.join(target_dir, "DEBUGEventLibrary")):
                sim_dir = os.path.join(target_dir, "DEBUGEventLibrary")
            elif os.path.isdir(os.path.join(target_dir, "EventLibrary")):
                sim_dir = os.path.join(target_dir, "EventLibrary")

    if not os.path.isfile(db_path):
        print(f"ERROR: Database file not found: '{db_path}'.")
        sys.exit(1)

    # Resolve sim_dir if relative
    if sim_dir:
        if not os.path.isabs(sim_dir):
            # Check relative to cwd first, then relative to target_dir
            if os.path.isdir(os.path.abspath(sim_dir)):
                sim_dir = os.path.abspath(sim_dir)
            elif os.path.isdir(os.path.join(target_dir, sim_dir)):
                sim_dir = os.path.abspath(os.path.join(target_dir, sim_dir))
        if not os.path.isdir(sim_dir):
            print(f"WARNING: Simulated events directory '{sim_dir}' not found. Simulated traces will not be displayed.")
            sim_dir = None

    view_events_interactively(db_path, sim_dir, args.antennas_csv)


if __name__ == "__main__":
    main()
