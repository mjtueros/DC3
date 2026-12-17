import sys
import os
import configparser
import csv
import math
import multiprocessing as mp
import os
import select
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from VisualsEventGenerator import (visualize_cores, visualize_distributions,visualize_xmax, visualize_xmaxfits)

# What to do with an output database that already exists (issue #51), shared by the scripts that write one
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DC3Common"))
import OutputDatabase
import Hexagon
import utils

import RadioMorphinInterpolator.AntennaInterpolator as rmi
import RadioMorphinInterpolator.AntennaInterpolator2 as rmi2
from TriggerEvaluator import (
    evaluate_traces_trigger,
    normalize_trigger_channel,
    normalize_trigger_mode,
)

# Global state shared read-only via Linux fork copy-on-write for RadioMorphing2 workers
_MP_RM2_LIB = None
_MP_ANT_POS = None

# Per-process state for ArseneEmulator workers
_MP_ARSENE_MOD = None
_MP_ARSENE_EM = None

# Global state shared read-only via Linux fork copy-on-write for FarSim workers
_MP_FARSIM_LIB = None
_MP_FARSIM_MOD = None


def _arsene_worker_init(model_path, model_subdir, trace_mode, pulse_emulator_python):
    """Initialize one ArseneEmulator instance per worker process."""
    global _MP_ARSENE_MOD, _MP_ARSENE_EM
    import ArseneInterpolator.AntennaInterpolator2 as arsene_mod

    _MP_ARSENE_MOD = arsene_mod
    _MP_ARSENE_EM = arsene_mod.InitInterpolator(
        ModelPath=model_path,
        model_subdir=model_subdir,
        trace_mode=trace_mode,
        python_executable=pulse_emulator_python,
    )


def _arsene_worker(task):
    """Worker function for parallel ArseneEmulator core evaluation."""
    (
        core_idx,
        core_try,
        primary,
        energy_EeV,
        e_em_GeV,
        zenith,
        azimuth,
        site_altitude,
        xmax_dist_km,
        threshold,
        min_trigger,
        return_traces,
        trigger_mode,
        trigger_channel,
    ) = task
    ant_pos_shifted = np.copy(_MP_ANT_POS)
    ant_pos_shifted[:, 0] -= core_try[0]
    ant_pos_shifted[:, 1] -= core_try[1]
    ant_pos_shifted[:, 2] += site_altitude

    traces = _MP_ARSENE_MOD.AntennaInterpolator(
        _MP_ARSENE_EM,
        primary,
        energy_EeV,
        zenith,
        azimuth,
        site_altitude,
        False,
        ant_pos_shifted,
        XmaxDistance_km=xmax_dist_km,
        E_em_GeV=e_em_GeV,
    )
    ant_ids = list(range(len(_MP_ANT_POS)))
    trig_try, amp_try, time_try = _MP_ARSENE_MOD.TriggeredAntennas(
        traces,
        ant_ids,
        threshold,
        Filter=False,
        Lowcut=30e6,
        Highcut=80e6,
        fs=500e6,
        trigger_mode=trigger_mode,
        trigger_channel=trigger_channel,
    )
    kept_traces = traces if (return_traces and len(trig_try) >= min_trigger) else None
    return core_idx, trig_try, amp_try, time_try, kept_traces


def _farsim_worker(task):
    """Worker function for parallel FarSim (v1 and v1.2) core evaluation."""
    (
        core_idx,
        core_try,
        primary,
        energy_EeV,
        _e_em_GeV,
        zenith,
        azimuth,
        site_altitude,
        xmax_dist_km,
        threshold,
        min_trigger,
        return_traces,
        trigger_mode,
        trigger_channel,
    ) = task
    ant_pos_shifted = np.copy(_MP_ANT_POS)
    ant_pos_shifted[:, 0] -= core_try[0]
    ant_pos_shifted[:, 1] -= core_try[1]
    ant_pos_shifted[:, 2] += site_altitude

    traces = _MP_FARSIM_MOD.AntennaInterpolator(
        _MP_FARSIM_LIB,
        primary,
        energy_EeV,
        zenith,
        azimuth,
        site_altitude,
        False,
        ant_pos_shifted,
        XmaxDistance_km=xmax_dist_km,
        min_antennas=min_trigger,
    )
    ant_ids = list(range(len(_MP_ANT_POS)))
    fs_hz = 500e6 if _MP_FARSIM_LIB.get("trace_mode") in ("voltage", "adc") else 2e9
    trig_try, amp_try, time_try = _MP_FARSIM_MOD.TriggeredAntennas(
        traces,
        ant_ids,
        threshold,
        Filter=False,
        Lowcut=30e6,
        Highcut=80e6,
        fs=fs_hz,
        trigger_mode=trigger_mode,
        trigger_channel=trigger_channel,
    )
    kept_traces = traces if (return_traces and len(trig_try) >= min_trigger) else None
    return core_idx, trig_try, amp_try, time_try, kept_traces


def _rm2_worker(task):
    """Worker function for parallel RadioMorphing2 core evaluation."""
    (
        core_idx,
        core_try,
        primary,
        energy_EeV,
        zenith,
        azimuth,
        site_altitude,
        xmax_dist_km,
        threshold,
        collect_stats,
        trigger_mode,
        trigger_channel,
    ) = task
    ant_pos_shifted = np.copy(_MP_ANT_POS)
    ant_pos_shifted[:, 0] -= core_try[0]
    ant_pos_shifted[:, 1] -= core_try[1]
    ant_pos_shifted[:, 2] += site_altitude

    res = rmi2.AntennaInterpolator(
        _MP_RM2_LIB,
        primary,
        energy_EeV,
        zenith,
        azimuth,
        site_altitude,
        False,
        ant_pos_shifted,
        XmaxDistance_km=xmax_dist_km,
        return_stats=collect_stats,
    )
    if collect_stats:
        traces, rm_stats = res
    else:
        traces, rm_stats = res, None

    ant_ids = list(range(len(_MP_ANT_POS)))
    fs_hz = 500e6 if _MP_RM2_LIB.get("_dc3_trace_mode") in ("voltage", "adc") else 2e9
    trig_try, amp_try, time_try = rmi2.TriggeredAntennas(
        traces,
        ant_ids,
        threshold,
        Filter=False,
        Lowcut=30e6,
        Highcut=80e6,
        fs=fs_hz,
        trigger_mode=trigger_mode,
        trigger_channel=trigger_channel,
    )
    return core_idx, trig_try, amp_try, time_try, rm_stats

# ==============================================================================
# MODULAR CONE SELECTION (Physics / Geometry)
# ==============================================================================
def select_cone(xmax, theta_deg, phi_deg, ant_pos, cone_angle):
    """
    Checks which antennas fall within the Cherenkov cone.
    
    Parameters:
    -----------
    xmax : numpy array (3,)
        3D location of Xmax (Northing, Westing, Up) in meters.
    theta_deg : float
        Zenith angle of the shower in GRAND coordinates (degrees).
    phi_deg : float
        Azimuth angle of the shower in GRAND coordinates (degrees).
    ant_pos : numpy array (N, 3)
        List of N antenna positions (Northing, Westing, Up) in meters.
    cone_angle : float
        Angle of the selection cone (degrees).

    Returns:
    --------
    triggered_indices : numpy array (1D)
        Indices of the antennas that fall within the cone.
    amplitudes : numpy array (1D)
        Expected signal amplitudes for the triggered antennas.
    """
    # 1. SHOWER VECTOR
    # k is the unit vector pointing to where the shower comes from (zenith and azimuth are the direction of origin)
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)
    k = np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )

    # 2. XMAX TO ANTENNA VECTORS
    # u_ant is the unit vector pointing from the antenna position to Xmax, i.e. towards where the shower comes from
    u_ant =  xmax - ant_pos
    # dist is the distance from Xmax to the antenna position
    dist = np.linalg.norm(u_ant, axis=1)
    # Normalize
    u_ant = u_ant / dist[:, np.newaxis]

    # 3. ANGULAR DISTANCE
    # kx is the cosine of the angle between the shower vector and the antenna position vector
    # We use the dot product of the two unit vectors to get the cosine of the angle between them
    kx = np.dot(u_ant, k)
    # Clip the values to the range [-1.0, 1.0] to avoid numerical errors
    kx = np.clip(kx, -1.0, 1.0)
    # w_deg is the angle in degrees between the shower vector and the antenna position vector
    w_deg = np.degrees(np.arccos(kx))

    # 4. TRIGGERED ANTENNAS
    # triggered_indices is the list of indices of the antennas that fall within the cone
    triggered_indices = np.where(w_deg <= cone_angle)[0]
    
    # 5. EXPECTED AMPLITUDE (Mock model)
    amplitudes = np.zeros(len(triggered_indices))
    for i, idx in enumerate(triggered_indices):
        d_km = dist[idx] / 1000.0
        angle = w_deg[idx]
        amplitudes[i] = (1.0 / (d_km**2 + 0.1)) * math.cos(math.radians(angle))

    return triggered_indices, amplitudes


# =============================================================================
# Select antennas with signal above threshold (using the Emulated traces)

def select_DUs_emulated_traces(GeneratedTraces, du_ids, threshold = 50):
    """
    Select antennas with signal above threshold
    GeneratedTraces : numpy array of shape (Nants, 3, Nsamples)
    du_ids : list
        The IDs of the DUs to consider.

    threshold : float
        The signal threshold (E-field or voltage ADC ?)
    
    Returns:
    array of DU_ids that meets the selected criteria
    """
    SelectedDUs = np.where(np.max(GeneratedTraces, axis=(1, 2)) > threshold)[0] # should check that maybe
    triggering_DUs = np.array(du_ids)[SelectedDUs]

    return triggering_DUs


# =============================================================================

# ==============================================================================
# DATABASE SETUP
# ==============================================================================
# The tables of the output database. Its RunSettings table records the settings it was written with, so that it is
# only appended to with the same ones (issue #51).
EVENT_TABLES_SQL = """
        CREATE TABLE IF NOT EXISTS Events (
            EventID INTEGER PRIMARY KEY AUTOINCREMENT,
            EventName TEXT,
            ShowerName TEXT,
            ShowerWeight REAL,
            PrimaryType TEXT,
            Energy_GeV REAL,
            Zenith_Deg REAL,
            Azimuth_Deg REAL,
            Model TEXT,
            RandomSeed TEXT,            
            Xmax_g_cm2 REAL,
            XmaxAltitude_km REAL,
            XmaxDistance_km REAL,
            EmFraction REAL,
            Core_N REAL,
            Core_W REAL,
            Core_U REAL,
            Xmax_N REAL,
            Xmax_W REAL,
            Xmax_U REAL,
            EventWeight REAL,
            Tries INTEGER,
            Triggers INTEGER,
            NaturalRate_per_yr REAL
        );
        CREATE TABLE IF NOT EXISTS TriggeredAntennas (
            EventID INTEGER,
            AntennaID TEXT,
            Rel_N REAL,
            Rel_W REAL,
            Rel_U REAL,
            Amplitude REAL,
            TriggerTime REAL,
            FOREIGN KEY(EventID) REFERENCES Events(EventID)
        );
        CREATE TABLE IF NOT EXISTS TestedCores (
            EventID INTEGER,
            Core_N REAL,
            Core_W REAL,
            Triggered INTEGER,
            NthPeakAmplitude REAL,
            SortedPeaks BLOB,
            FOREIGN KEY(EventID) REFERENCES Events(EventID)
        );
        CREATE TABLE IF NOT EXISTS AntennaTraces (
            EventID INTEGER,
            AntennaID TEXT,
            Rel_N REAL,
            Rel_W REAL,
            Rel_U REAL,
            Time BLOB,
            Ex BLOB,
            Ey BLOB,
            Ez BLOB,
            FOREIGN KEY(EventID) REFERENCES Events(EventID)
        );
        CREATE INDEX IF NOT EXISTS idx_tested_cores_event ON TestedCores(EventID);
        CREATE INDEX IF NOT EXISTS idx_triggered_ant_event ON TriggeredAntennas(EventID);
        CREATE INDEX IF NOT EXISTS idx_antenna_traces_event ON AntennaTraces(EventID);
    """
# Settings added after the first databases were written, with the value those were written with: hex_inner is
# only recorded when it is not 0, so a database without it was written with the whole hexagon.
SETTING_DEFAULTS = {
    "hex_inner": "0.0",
    "trigger_mode": "absolute_threshold",
    "trigger_channel": "modulus",
}

def init_database(db_path, run_settings=None):
    """
    Initializes the SQLite database schema. RunSettings records the settings the database is written with
    (run_settings), so that it is only appended to with the same ones (issue #51).
    """
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.executescript(EVENT_TABLES_SQL)
    tested_cols = {row[1] for row in c.execute("PRAGMA table_info(TestedCores)")}
    if "NthPeakAmplitude" not in tested_cols:
        c.execute("ALTER TABLE TestedCores ADD COLUMN NthPeakAmplitude REAL")
    if "SortedPeaks" not in tested_cols:
        c.execute("ALTER TABLE TestedCores ADD COLUMN SortedPeaks BLOB")
    OutputDatabase.write_run_settings(conn, run_settings or {})
    conn.commit()
    return conn


def init_rm_stats_database(stats_db_path, rm_library):
    """
    Initializes the separate SQLite database used to store raw RadioMorphing2
    statistics when ``save_RM_stats = True``.
    """
    conn = sqlite3.connect(stats_db_path)
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS LibraryFiles (
            Filename TEXT PRIMARY KEY,
            ThetaRef REAL,
            AzRef REAL,
            DSim REAL
        );
        CREATE TABLE IF NOT EXISTS CallStats (
            CallID INTEGER PRIMARY KEY AUTOINCREMENT,
            ShowerName TEXT,
            EventName TEXT,
            CoreIdx INTEGER,
            PrimaryType TEXT,
            Energy_EeV REAL,
            Zenith_Deg REAL,
            Azimuth_Deg REAL,
            NAntTotal INTEGER,
            NInterpolated INTEGER,
            NInnerRing INTEGER,
            NTriggered INTEGER
        );
        CREATE TABLE IF NOT EXISTS PlaneUsage (
            CallID INTEGER,
            Filename TEXT,
            NAntennas INTEGER,
            FOREIGN KEY(CallID) REFERENCES CallStats(CallID)
        );
        CREATE TABLE IF NOT EXISTS InterpolatedAmplitudes (
            CallID INTEGER,
            Amplitude REAL,
            FOREIGN KEY(CallID) REFERENCES CallStats(CallID)
        );
        CREATE INDEX IF NOT EXISTS idx_plane_usage_file ON PlaneUsage(Filename);
        CREATE INDEX IF NOT EXISTS idx_plane_usage_call ON PlaneUsage(CallID);
        CREATE INDEX IF NOT EXISTS idx_interp_amp_call ON InterpolatedAmplitudes(CallID);
    """)
    if rm_library and "planes" in rm_library:
        lib_rows = [
            (plane["filename"], plane["theta_ref"], plane["az_ref"], plane["d_sim"])
            for planes_list in rm_library["planes"].values()
            for plane in planes_list
        ]
        c.executemany(
            "INSERT OR IGNORE INTO LibraryFiles (Filename, ThetaRef, AzRef, DSim) VALUES (?, ?, ?, ?)",
            lib_rows,
        )
    conn.commit()
    return conn


def record_rm_stats(
    stats_conn,
    shower_name,
    event_name,
    core_idx,
    primary,
    energy_eev,
    zenith,
    azimuth,
    n_triggered,
    rm_stats,
):
    """Records one RadioMorphing2 call's statistics into the RMStats database."""
    c = stats_conn.cursor()
    c.execute(
        """
        INSERT INTO CallStats (
            ShowerName, EventName, CoreIdx, PrimaryType,
            Energy_EeV, Zenith_Deg, Azimuth_Deg,
            NAntTotal, NInterpolated, NInnerRing, NTriggered
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            shower_name,
            event_name,
            int(core_idx),
            primary,
            float(energy_eev),
            float(zenith),
            float(azimuth),
            int(rm_stats["n_antennas_total"]),
            int(rm_stats["n_interpolated"]),
            int(rm_stats["n_inner_ring"]),
            int(n_triggered),
        ),
    )
    call_id = c.lastrowid

    plane_usage = rm_stats.get("plane_usage") or {}
    if plane_usage:
        c.executemany(
            "INSERT INTO PlaneUsage (CallID, Filename, NAntennas) VALUES (?, ?, ?)",
            [(call_id, fname, int(cnt)) for fname, cnt in plane_usage.items()],
        )

    max_amps = rm_stats.get("max_amplitudes") or []
    if max_amps:
        c.executemany(
            "INSERT INTO InterpolatedAmplitudes (CallID, Amplitude) VALUES (?, ?)",
            [(call_id, float(amp)) for amp in max_amps],
        )

    if call_id % 100 == 0:
        stats_conn.commit()

def append_problem(db_path, run_settings, showers_db):
    """
    Why the existing database db_path cannot be appended to, or None if it can: it must have the tables this
    EventGenerator writes, have been written with the same settings (its RunSettings table) and hold only
    events of showers of the input database showers_db, so that its events and the new ones are simulated and
    weighted the same way.
    """
    problem = OutputDatabase.settings_problem(db_path, EVENT_TABLES_SQL, run_settings, "EventGenerator",
                                              SETTING_DEFAULTS)
    if problem:
        return problem
    try:
        conn = OutputDatabase.open_read_only(db_path)
        try:
            names = [name for (name,) in conn.execute("SELECT ShowerName FROM Events")]
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return "it is not an SQLite database"
    try:
        conn_in = OutputDatabase.open_read_only(showers_db)
        try:
            input_names = {name for (name,) in conn_in.execute("SELECT ShowerName FROM Showers")}
        finally:
            conn_in.close()
    except sqlite3.DatabaseError as exc:
        return f"its events cannot be compared with the input database ({exc})"
    foreign = [name for name in names if name not in input_names]
    if foreign:
        return f"{len(foreign)} of its events are of showers that are not in the input database (first: {foreign[0]})"
    return None



# ==============================================================================
# MAIN GENERATOR
# ==============================================================================
def main():
    config_file, config = utils.parse_config_argv(sys.argv)

    if "EventGenerator" not in config:
        print(f"ERROR: Section [EventGenerator] not found in '{config_file}'.")
        sys.exit(1)

    sec = config["EventGenerator"]

    showers_db = utils.resolve_ini_path(
        config_file, sec.get("showers_db", fallback="ExampleFluxWithXmax.sqlite")
    )
    antennas_csv = utils.resolve_ini_path(
        config_file,
        sec.get(
            "antennas_csv", fallback="4-DC3EventGenerator/GRAND_GP65_RTK_positions.csv"
        ),
    )
    out_db = utils.resolve_ini_path(
        config_file, sec.get("out_db", fallback="TriggeredEvents.sqlite")
    )
    
    center_n = sec.getfloat("center_n", fallback=0.0)
    center_w = sec.getfloat("center_w", fallback=0.0)
    center_u = sec.getfloat("center_u", fallback=0.0)
    hex_size = sec.getfloat("hex_size", fallback=7000.0)
    # The cores can be drawn in a ring of the hexagon instead of the whole of it: outside the hexagon of size
    # hex_inner, with the same center and orientation. Libraries of rings that do not overlap make up a library
    # of the whole area in which the outskirts get as many events as the center (see the README).
    hex_inner = sec.getfloat("hex_inner", fallback=0.0)
    if hex_inner < 0.0 or (hex_inner > 0.0 and hex_inner >= hex_size):
        print("ERROR: hex_inner must be at least 0 and smaller than hex_size.")
        sys.exit(1)
    cone_angle = sec.getfloat("cone_angle", fallback=1.0)
    min_trigger = sec.getint("min_trigger", fallback=3)
    # Every shower tests the same number of core positions, so that the fraction that triggers is an unbiased
    # estimate of its trigger probability (issue #47). max_tries, which stopped at the first trigger, is gone.
    if "max_tries" in sec:
        print("ERROR: max_tries is no longer used. Set cores_per_event in the [EventGenerator] section instead: the number of core positions tested for every shower.")
        sys.exit(1)
    cores_per_event = sec.getint("cores_per_event", fallback=500)
    reuse = sec.getint("reuse", fallback=1)
    if cores_per_event < 1 or reuse < 1:
        print("ERROR: cores_per_event and reuse must be at least 1.")
        sys.exit(1)
    
    dist_min = sec.getfloat("dist_min", fallback=0.0)
    dist_max = sec.getfloat("dist_max", fallback=1000.0)
    
    show_plots = sec.getboolean("show_plots", fallback=False)
    EventSeed = sec.getint("EventSeed", fallback=np.random.randint(0, 2**31))

    np.random.seed(EventSeed)

    Interpolator = sec.get("Interpolator", fallback="select_cone")
    if Interpolator == "Arsene":
        Interpolator = "ArseneEmulator"
    trace_mode_raw = sec.get("TraceMode", fallback=None)
    if trace_mode_raw is None:
        if Interpolator == "RadioMorphing2":
            trace_mode_raw = sec.get("RadioMorphing2TraceMode", fallback="efield")
        elif Interpolator == "ArseneEmulator":
            trace_mode_raw = sec.get("ArseneTraceMode", fallback="efield")
        elif Interpolator == "FarSim":
            trace_mode_raw = sec.get("FarSimTraceMode", fallback="efield")
        else:
            trace_mode_raw = "efield"
    trace_mode = trace_mode_raw.strip().lower()
    if trace_mode not in ("efield", "filtered", "voltage", "adc"):
        print(f"ERROR: Unknown TraceMode '{trace_mode_raw}'. Use Efield, Voltage, or ADC.")
        sys.exit(1)
    unit_label = {"efield": "uV/m", "filtered": "uV/m", "voltage": "uV", "adc": "ADC"}[trace_mode]
    RadioMorphingPath = sec.get("PathToRadioMorphingInstallation")
    threshold = sec.getfloat("threshold", fallback=12.0)
    try:
        trigger_mode = normalize_trigger_mode(sec.get("trigger_mode", fallback="absolute_threshold"))
        trigger_channel = normalize_trigger_channel(sec.get("trigger_channel", fallback="modulus"))
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    if trigger_mode == "FLT0":
        print(
            "ERROR: trigger_mode='FLT0' is reserved for the future GRAND hardware FLT0 "
            "trigger model and is not yet implemented. Use trigger_mode = absolute_threshold or positive_threshold."
        )
        sys.exit(1)
    n_workers = sec.getint("n_workers", fallback=1)
    if n_workers < 1:
        print(f"ERROR: n_workers must be >= 1, got {n_workers}.")
        sys.exit(1)
    save_RM_stats = sec.getboolean("save_RM_stats", fallback=False)
    if save_RM_stats and Interpolator != "RadioMorphing2":
        print(f"WARNING: save_RM_stats is only supported for Interpolator=RadioMorphing2. Disabling save_RM_stats.")
        save_RM_stats = False

    save_traces_raw = sec.get("save_traces", fallback="False").strip()
    save_traces_threshold = None
    if save_traces_raw.lower() in ("true", "yes", "all"):
        save_traces = "all"
    elif save_traces_raw.lower() in ("nonzero", "non-zero", "non_zero"):
        save_traces = "nonzero"
    elif save_traces_raw.lower() in ("triggered", "trig"):
        save_traces = "triggered"
    elif save_traces_raw.lower() in ("false", "no", "none", "off", ""):
        save_traces = False
    else:
        try:
            save_traces_threshold = float(save_traces_raw)
            if save_traces_threshold < 0.0:
                raise ValueError("negative threshold")
            save_traces = "threshold"
        except ValueError:
            print(f"ERROR: Unknown value for save_traces: '{save_traces_raw}'. Use True, False, 'all', 'nonzero', 'triggered', or a non-negative number.")
            sys.exit(1)

    if save_traces and Interpolator not in ("RadioMorphing", "RadioMorphing2", "ArseneEmulator", "FarSim"):
        print(f"WARNING: save_traces is enabled but Interpolator is '{Interpolator}', which does not produce waveforms. Disabling save_traces.")
        save_traces = False
        save_traces_threshold = None

    save_ant_raw = sec.get("save_antenna_threshold", fallback=sec.get("save_antenna_treshold", fallback="triggered")).strip()
    save_antenna_threshold = None
    if save_ant_raw.lower() in ("triggered", "trig", "none", ""):
        save_antenna_threshold = None
    else:
        try:
            save_antenna_threshold = float(save_ant_raw)
            if save_antenna_threshold < 0.0:
                raise ValueError("negative threshold")
        except ValueError:
            print(f"ERROR: Unknown value for save_antenna_threshold: '{save_ant_raw}'. Use 'triggered' or a non-negative number.")
            sys.exit(1)
        if Interpolator not in ("RadioMorphing", "RadioMorphing2", "ArseneEmulator", "FarSim"):
            print(f"WARNING: Numeric save_antenna_threshold is not supported for Interpolator '{Interpolator}'. Falling back to 'triggered'.")
            save_antenna_threshold = None

    def _opt_float(val):
        if val is None or str(val).strip().lower() in ("", "none"):
            return None
        return float(val)

    t_pre = _opt_float(sec.get("t_pre", fallback=None))
    t_post = _opt_float(sec.get("t_post", fallback=None))
    sampling_rate = _opt_float(sec.get("sampling_rate", fallback=None))

    print("#########################################################")
    print(" Event Generator (Core Drop & Trigger Simulator)")
    print("#########################################################")
    print(f"Config File:     {config_file}")
    print(f"Input DB:        {showers_db}")
    print(f"Antennas CSV:    {antennas_csv}")
    print(f"Output DB:       {out_db}")
    print(f"Hexagon Center:  ({center_n}, {center_w}, {center_u}) m")
    print(f"Hexagon Size:    {hex_size} m")
    if hex_inner > 0.0:
        print(f"Inner Hexagon:   {hex_inner} m (cores drawn in the ring between the two)")
    print(f"Cone Angle:      {cone_angle} deg")
    print(f"Min Trigger:     {min_trigger} antennas")
    print(f"Cores per Event: {cores_per_event}")
    print(f"Reuse Factor:    {reuse}")
    print(f"Distance Range:  [{dist_min}, {dist_max}] km")
    print(f"Show Plots:      {show_plots}")
    if Interpolator in ("RadioMorphing", "RadioMorphing2", "ArseneEmulator", "FarSim"):
        save_traces_desc = f">{save_traces_threshold} {unit_label} (any pol)" if save_traces == "threshold" else str(save_traces)
        save_ant_desc = f">{save_antenna_threshold} {unit_label} ({trigger_channel})" if save_antenna_threshold is not None else "triggered"
        print(f"Interpolator:    {Interpolator} (Mode: {trace_mode}, Trigger: {trigger_mode}/{trigger_channel} > {threshold} {unit_label}, Save Antennas: {save_ant_desc}, Save Traces: {save_traces_desc}, Workers: {n_workers})")
    else:
        print(f"Interpolator:    select_cone")
    print("#########################################################")

    rm2_library = None
    rm2_pool = None
    rm1_rf_chain = None
    arsene_emulator = None
    arsene_mod = None
    arsene_pool = None
    arsene_init_args = None
    farsim_library = None
    farsim_mod = None
    farsim_pool = None
    if Interpolator == "RadioMorphing" and trace_mode in ("voltage", "adc"):
        from AntennaResponse import init_antenna_response
        t_init_start = time.perf_counter()
        rm1_rf_chain = init_antenna_response(
            input_sampling_freq_hz=2e9, out_sampling_freq_hz=5e8, duration_s=2.048e-6
        )
        print(f"RadioMorphing1 RF chain initialized (mode='{trace_mode}') in {time.perf_counter() - t_init_start:.2f} s.")
    elif Interpolator == "RadioMorphing2":
        if n_workers > 1:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
        lib_path = sec.get("PathToRadioMorphing2Library", fallback=None)
        if lib_path:
            lib_path = utils.resolve_ini_path(config_file, lib_path)
        elif RadioMorphingPath:
            rm_abs = utils.resolve_ini_path(config_file, RadioMorphingPath)
            lib_path = os.path.join(rm_abs, "Simulations", "SelectedPlane")
        t_init_start = time.perf_counter()
        rm2_fs = sampling_rate if trace_mode not in ("voltage", "adc") else None
        rm2_library = rmi2.InitInterpolator(
            LibraryPath=lib_path, trace_mode=trace_mode, sampling_rate_hz=rm2_fs
        )
        fs_desc = f"{rm2_library['sampling_rate_hz'] / 1e6:.1f} MHz" if rm2_library.get("sampling_rate_hz") else "native"
        print(f"RadioMorphing2 initialized ({rm2_library['n_planes']} planes, mode='{trace_mode}', fs={fs_desc}) in {time.perf_counter() - t_init_start:.2f} s.")
    elif Interpolator == "ArseneEmulator":
        import ArseneInterpolator.AntennaInterpolator2 as arsene_mod

        model_path = sec.get("PathToArseneModel", fallback=None)
        if model_path:
            model_path = utils.resolve_ini_path(config_file, model_path)
        model_subdir = sec.get("ArseneModelSubdir", fallback="moriond")
        pulse_emulator_python = sec.get("pulse_emulator_python", fallback=None)
        if pulse_emulator_python:
            pulse_emulator_python = utils.resolve_ini_path(config_file, pulse_emulator_python)
        if n_workers > 1:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            arsene_init_args = (model_path, model_subdir, trace_mode, pulse_emulator_python)
        else:
            t_init_start = time.perf_counter()
            arsene_emulator = arsene_mod.InitInterpolator(
                ModelPath=model_path,
                model_subdir=model_subdir,
                trace_mode=trace_mode,
                python_executable=pulse_emulator_python,
            )
            interp_py = pulse_emulator_python or sys.executable
            print(f"ArseneEmulator initialized (model='{arsene_emulator['model_dir']}', mode='{trace_mode}', python='{interp_py}') in {time.perf_counter() - t_init_start:.2f} s.")
    elif Interpolator == "FarSim":
        import FarSimInterpolator.AntennaInterpolator2 as farsim_mod

        if n_workers > 1:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"

        farsim_data_path = sec.get("PathToFarSimData", fallback=None)
        if farsim_data_path:
            farsim_data_path = utils.resolve_ini_path(config_file, farsim_data_path)
        farsim_template = sec.get("FarSimTemplate", fallback="ring_blend_kernel_trace")
        farsim_cache_mode = sec.get("FarSimCacheMode", fallback="raw_unfiltered")
        farsim_version = sec.get("FarSimVersion", fallback="1.2")
        farsim_ref_mode = sec.get("FarSimReferenceMode", fallback="Mixed")
        farsim_cone_raw = sec.get("FarSimConeAngle", fallback=None)
        if farsim_cone_raw is not None and str(farsim_cone_raw).strip().lower() not in ("", "none"):
            farsim_cone_angle = float(farsim_cone_raw)
        else:
            farsim_cone_angle = None
        t_init_start = time.perf_counter()
        farsim_library = farsim_mod.InitInterpolator(
            LibraryPath=farsim_data_path,
            trace_mode=trace_mode,
            template=farsim_template,
            cache_mode=farsim_cache_mode,
            farsim_version=farsim_version,
            reference_mode=farsim_ref_mode,
            cone_angle_deg=farsim_cone_angle,
        )
        cone_desc = f"{farsim_library['cone_angle_deg']:.1f} deg" if farsim_library.get("cone_angle_deg") else "off"
        print(f"FarSim v{farsim_version} initialized (template='{farsim_template}', cache='{farsim_cache_mode}', ref='{farsim_ref_mode}', mode='{trace_mode}', cone={cone_desc}) in {time.perf_counter() - t_init_start:.2f} s.")

    if not os.path.isfile(showers_db):
        print(
            f"ERROR: Input showers database file not found: '{showers_db}' (resolved relative to config file)."
        )
        sys.exit(1)

    if not os.path.isfile(antennas_csv):
        print(
            f"ERROR: Antenna positions CSV file not found: '{antennas_csv}' (resolved relative to config file)."
        )
        sys.exit(1)

    # The settings an existing output database must have been written with to be appended to
    run_settings = {
        "showers_db": OutputDatabase.path_setting(showers_db, out_db),
        "antennas_csv": OutputDatabase.path_setting(antennas_csv, out_db),
        "center_n": repr(center_n),
        "center_w": repr(center_w),
        "center_u": repr(center_u),
        "hex_size": repr(hex_size),
        "cone_angle": repr(cone_angle),
        "min_trigger": str(min_trigger),
        "cores_per_event": str(cores_per_event),
        "reuse": str(reuse),
        "dist_min": repr(dist_min),
        "dist_max": repr(dist_max),
        "Interpolator": Interpolator,
        "TraceMode": trace_mode,
        "threshold": repr(threshold),
        "trigger_mode": trigger_mode,
        "trigger_channel": trigger_channel,
    }
    if Interpolator == "RadioMorphing2":
        run_settings["RadioMorphing2TraceMode"] = trace_mode
    if hex_inner > 0.0:
        run_settings["hex_inner"] = repr(hex_inner)
    if t_pre is not None:
        run_settings["t_pre"] = repr(t_pre)
    if t_post is not None:
        run_settings["t_post"] = repr(t_post)
    if sampling_rate is not None:
        run_settings["sampling_rate"] = repr(sampling_rate)
    # An existing output database is only changed if you say so (issue #51): overwrite it, append the events
    # that are not in it yet, or exit.
    existing_events, appending, overwrite = set(), False, False
    if os.path.exists(out_db):
        if OutputDatabase.ask_about_existing_output(out_db, append_problem(out_db, run_settings, showers_db)) == "append":
            appending = True
            conn_old = OutputDatabase.open_read_only(out_db)
            existing_events = {name for (name,) in conn_old.execute("SELECT EventName FROM Events")}
            conn_old.close()
        else:
            overwrite = True

    utils.pause_for_review(5.0)

    # 1. LOAD ANTENNAS
    if not os.path.exists(antennas_csv):
        print(f"ERROR: Antenna positions CSV '{antennas_csv}' not found.")
        sys.exit(1)

    print(f"Loading antennas from {antennas_csv}...")
    ant_ids, ant_pos_list = [], []
    with open(antennas_csv, mode="r") as f:
        #the filter(lambda row...) is magic to skip the comments in the file header
        reader = csv.DictReader(filter(lambda row: row[0]!='#', f))
              
        for row in reader:
            ant_ids.append(row["ID"])
            ant_pos_list.append(
                [
                    float(row["CS_X_North_m"]),
                    float(row["CS_Y_West_m"]),
                    float(row["CS_Z_Height_m"]),
                ]
            )
    ant_pos = np.array(ant_pos_list)

    if Interpolator == "RadioMorphing2" and n_workers > 1:
        global _MP_RM2_LIB, _MP_ANT_POS
        _MP_RM2_LIB = rm2_library
        _MP_ANT_POS = ant_pos
        mp_ctx = mp.get_context("fork")
        rm2_pool = mp_ctx.Pool(processes=n_workers)
        print(f"Started {n_workers} forked RadioMorphing2 worker processes.")
    elif Interpolator == "ArseneEmulator" and n_workers > 1:
        _MP_ANT_POS = ant_pos
        t_pool_start = time.perf_counter()
        mp_ctx = mp.get_context("fork")
        arsene_pool = mp_ctx.Pool(
            processes=n_workers,
            initializer=_arsene_worker_init,
            initargs=arsene_init_args,
        )
        print(f"Started {n_workers} ArseneEmulator worker processes (mode='{trace_mode}') in {time.perf_counter() - t_pool_start:.2f} s.")
    elif Interpolator == "FarSim" and n_workers > 1:
        global _MP_FARSIM_LIB, _MP_FARSIM_MOD
        _MP_FARSIM_LIB = farsim_library
        _MP_FARSIM_MOD = farsim_mod
        _MP_ANT_POS = ant_pos
        mp_ctx = mp.get_context("fork")
        farsim_pool = mp_ctx.Pool(processes=n_workers)
        print(f"Started {n_workers} forked FarSim v{farsim_version} worker processes (mode='{trace_mode}').")

    # 2. INIT DATABASE
    # You chose to overwrite it: the old database is deleted only now, just before the new one is written
    if overwrite:
        OutputDatabase.delete_old_output(out_db)
    conn = init_database(out_db, run_settings)
    cursor = conn.cursor()

    rm_stats_conn = None
    if save_RM_stats and Interpolator == "RadioMorphing2":
        out_stem = out_db[:-7] if out_db.endswith(".sqlite") else out_db
        rm_stats_db_path = f"{out_stem}_RMStats.sqlite"
        rm_stats_conn = init_rm_stats_database(rm_stats_db_path, rm2_library)
        print(f"Saving RadioMorphing2 statistics to {rm_stats_db_path}")

    # Variables for dry-run plotting
    plot_all_cores, plot_triggered_cores = [], []
    in_zen, in_az, in_egy, in_wgt = [], [], [], []
    out_zen, out_az, out_egy, out_wgt, out_xmax, out_primary = [], [], [], [], [], []

    # 3. LOOP EVENTS
    if not os.path.exists(showers_db):
        print(f"ERROR: Showers database '{showers_db}' not found.")
        sys.exit(1)

    print(f"Processing showers from {showers_db} (Reuse factor: {reuse})...")
    center_pos = np.array([center_n, center_w, center_u])
    # Area of the hexagon, or of its ring, the cores are drawn in (km^2). A natural weight (showers per km^2 of ground
    # per year, the FluxGenerator's natural_geometry = flat) times this area and the trigger probability gives the
    # triggered events per year that an event stands for, so the rates of rings that do not overlap add up. A sphere
    # weight is per km^2 across the shower: 1/cos(zenith) times larger.
    hex_area_km2 = Hexagon.area_km2(hex_size, hex_inner)
    
    success_count = 0
    event_count = 0
    skipped_count = 0
    already_count = 0
    natural_count = 0
    natural_rate_total = 0.0
    
    # Read showers from the SQLite database
    conn_in = sqlite3.connect(showers_db)
    conn_in.row_factory = sqlite3.Row
    cursor_in = conn_in.cursor()
    cursor_in.execute("SELECT * FROM Showers")
    
    for i, row in enumerate(cursor_in.fetchall()):
        if row['XmaxDistance_km'] is None:
            skipped_count += 1
            continue
            
        xmax_dist_km = float(row["XmaxDistance_km"])
        xmax_g_cm2 = float(row["Xmax_g_cm2"])
        if not (dist_min <= xmax_dist_km <= dist_max):
            skipped_count += 1
            continue

        # Read parameters directly (Assuming GRAND coords already)
        zenith = float(row['Zenith_Deg'])
        azimuth = float(row['Azimuth_Deg'])
        energy_GeV = float(row['Energy_GeV']) 
        original_weight = float(row['ShowerWeight'])
        primary = str(row["PrimaryType"])

        if "EmFraction" in row.keys() and row["EmFraction"] is not None:
            E_em_GeV = energy_GeV * float(row["EmFraction"])
        elif "Energy_EM_GeV" in row.keys() and row["Energy_EM_GeV"] is not None:
            E_em_GeV = float(row["Energy_EM_GeV"])
        else:
            E_em_GeV = energy_GeV

        # Showers per km^2 per year (see the FluxGenerator); empty in databases without it, e.g. rebuilt from a library
        natural_weight = row['NaturalWeight'] if 'NaturalWeight' in row.keys() else None
        
        theta_rad = np.radians(zenith)
        phi_rad = np.radians(azimuth)
        k_vector = np.array(
            [
            np.sin(theta_rad) * np.cos(phi_rad),
            np.sin(theta_rad) * np.sin(phi_rad),
                np.cos(theta_rad),
            ]
        )

        # EVENT REUSE LOOP
        for reuse_idx in range(reuse):
            unique_event_name = f"{row['ShowerName']}_r{reuse_idx}"
            # Appending: the events already in the database are kept, not simulated again
            if unique_event_name in existing_events:
                already_count += 1
                continue
            tested_cores = []
            n_triggers = 0
            first_trigger = None
            first_traces = None
            
            # Collect stats for Step 4 plots
            in_zen.append(zenith)
            in_az.append(azimuth)
            in_egy.append(energy_GeV)
            in_wgt.append(original_weight)
            
            # Pre-draw all core positions deterministically so serial and parallel runs match
            core_tries = [
                Hexagon.rand_in_ring(center_pos, hex_size, hex_inner)
                for _ in range(cores_per_event)
            ]

            if Interpolator == "RadioMorphing2" and rm2_pool is not None:
                site_altitude = 1231
                energy_EeV = energy_GeV / 1e9
                tasks = [
                    (
                        c_idx,
                        core_try,
                        primary,
                        energy_EeV,
                        zenith,
                        azimuth,
                        site_altitude,
                        xmax_dist_km,
                        threshold,
                        save_RM_stats,
                        trigger_mode,
                        trigger_channel,
                    )
                    for c_idx, core_try in enumerate(core_tries)
                ]
                chunksize = max(1, cores_per_event // (n_workers * 2))
                for c_idx, trig_try, amp_try, time_try, rm_stats in rm2_pool.map(_rm2_worker, tasks, chunksize=chunksize):
                    if rm_stats_conn is not None and rm_stats is not None:
                        record_rm_stats(
                            rm_stats_conn,
                            row["ShowerName"],
                            unique_event_name,
                            c_idx,
                            primary,
                            energy_EeV,
                            zenith,
                            azimuth,
                            len(trig_try),
                            rm_stats,
                        )
                    core_try = core_tries[c_idx]
                    xmax_try = core_try + (xmax_dist_km * 1000.0 * k_vector)
                    hit = len(trig_try) >= min_trigger
                    if hit:
                        sorted_amps = np.sort(np.asarray(amp_try, dtype=np.float32))[::-1]
                        nth_peak = float(sorted_amps[min_trigger - 1])
                        sorted_peaks_blob = sqlite3.Binary(np.ascontiguousarray(sorted_amps, dtype=np.float32).tobytes())
                    else:
                        nth_peak = 0.0
                        sorted_peaks_blob = None
                    tested_cores.append((core_try, hit, nth_peak, sorted_peaks_blob))
                    if hit:
                        n_triggers += 1
                        if first_trigger is None:
                            first_trigger = (core_try, xmax_try, trig_try, amp_try, time_try)
                            if save_traces or save_antenna_threshold is not None:
                                ant_pos_shifted = np.copy(ant_pos)
                                ant_pos_shifted[:, 0] -= core_try[0]
                                ant_pos_shifted[:, 1] -= core_try[1]
                                ant_pos_shifted[:, 2] += site_altitude
                                first_traces = rmi2.AntennaInterpolator(
                                    rm2_library,
                                    primary,
                                    energy_EeV,
                                    zenith,
                                    azimuth,
                                    site_altitude,
                                    False,
                                    ant_pos_shifted,
                                    XmaxDistance_km=xmax_dist_km,
                                )
            elif (Interpolator == "ArseneEmulator" and arsene_pool is not None) or (Interpolator == "FarSim" and farsim_pool is not None):
                site_altitude = 1231
                energy_EeV = energy_GeV / 1e9
                tasks = [
                    (
                        c_idx,
                        core_try,
                        primary,
                        energy_EeV,
                        E_em_GeV,
                        zenith,
                        azimuth,
                        site_altitude,
                        xmax_dist_km,
                        threshold,
                        min_trigger,
                        bool(save_traces or save_antenna_threshold is not None),
                        trigger_mode,
                        trigger_channel,
                    )
                    for c_idx, core_try in enumerate(core_tries)
                ]
                chunksize = max(1, cores_per_event // (n_workers * 2))
                active_pool = arsene_pool if Interpolator == "ArseneEmulator" else farsim_pool
                active_worker = _arsene_worker if Interpolator == "ArseneEmulator" else _farsim_worker
                for c_idx, trig_try, amp_try, time_try, kept_traces in active_pool.map(active_worker, tasks, chunksize=chunksize):
                    core_try = core_tries[c_idx]
                    xmax_try = core_try + (xmax_dist_km * 1000.0 * k_vector)
                    hit = len(trig_try) >= min_trigger
                    if hit:
                        sorted_amps = np.sort(np.asarray(amp_try, dtype=np.float32))[::-1]
                        nth_peak = float(sorted_amps[min_trigger - 1])
                        sorted_peaks_blob = sqlite3.Binary(np.ascontiguousarray(sorted_amps, dtype=np.float32).tobytes())
                    else:
                        nth_peak = 0.0
                        sorted_peaks_blob = None
                    tested_cores.append((core_try, hit, nth_peak, sorted_peaks_blob))
                    if hit:
                        n_triggers += 1
                        if first_trigger is None:
                            first_trigger = (core_try, xmax_try, trig_try, amp_try, time_try)
                            if (save_traces or save_antenna_threshold is not None) and kept_traces is not None:
                                first_traces = kept_traces
            else:
                # Test cores_per_event core positions, without stopping at the first trigger (issue #47)
                for c_idx, core_try in enumerate(core_tries):
                    # k_vector points to where the shower comes from, so Xmax is xmax_dist up the axis from the core.
                    # Core and antennas are both in the site CS, so Xmax is too.
                    xmax_try = core_try + (xmax_dist_km * 1000.0 * k_vector)

                    if Interpolator in ("RadioMorphing", "RadioMorphing2", "ArseneEmulator", "FarSim"):
                        site_altitude = 1231

                        # Interpolators expect antenna position X Y centered on core position at ground level, and Z as ASL
                        ant_pos_shifted = np.copy(ant_pos)
                        ant_pos_shifted[:, 0] -= core_try[0]
                        ant_pos_shifted[:, 1] -= core_try[1]
                        ant_pos_shifted[:, 2] += site_altitude

                        # 1 EeV = 10^9 GeV (1e9)
                        energy_EeV = energy_GeV / 1e9

                        # Interpolation step
                        if Interpolator == "RadioMorphing":
                            Traces = rmi.AntennaInterpolator(
                                RadioMorphingPath, primary, energy_EeV, zenith, azimuth,
                                site_altitude, False, ant_pos_shifted,
                                trace_mode=trace_mode, rf_chain=rm1_rf_chain, XmaxDistance_km=xmax_dist_km,
                            )
                            AntennaIds = list(range(len(ant_pos)))
                            fs_hz = 500e6 if trace_mode in ("voltage", "adc") else 2e9
                            trig_try, amp_try, time_try = rmi.TriggeredAntennas(Traces, AntennaIds, threshold, Filter = False, Lowcut = 30e6, Highcut = 80e6, fs = fs_hz, trigger_mode=trigger_mode, trigger_channel=trigger_channel)
                        elif Interpolator == "ArseneEmulator":
                            Traces = arsene_mod.AntennaInterpolator(arsene_emulator, primary, energy_EeV, zenith, azimuth, site_altitude, False, ant_pos_shifted, XmaxDistance_km=xmax_dist_km, E_em_GeV=E_em_GeV)
                            AntennaIds = list(range(len(ant_pos)))
                            trig_try, amp_try, time_try = arsene_mod.TriggeredAntennas(Traces, AntennaIds, threshold, Filter=False, Lowcut=30e6, Highcut=80e6, fs=500e6, trigger_mode=trigger_mode, trigger_channel=trigger_channel)
                        elif Interpolator == "FarSim":
                            Traces = farsim_mod.AntennaInterpolator(farsim_library, primary, energy_EeV, zenith, azimuth, site_altitude, False, ant_pos_shifted, XmaxDistance_km=xmax_dist_km, min_antennas=min_trigger)
                            AntennaIds = list(range(len(ant_pos)))
                            fs_hz = 500e6 if trace_mode in ("voltage", "adc") else 2e9
                            trig_try, amp_try, time_try = farsim_mod.TriggeredAntennas(Traces, AntennaIds, threshold, Filter=False, Lowcut=30e6, Highcut=80e6, fs=fs_hz, trigger_mode=trigger_mode, trigger_channel=trigger_channel)
                        else:
                            res = rmi2.AntennaInterpolator(rm2_library, primary, energy_EeV, zenith, azimuth, site_altitude, False, ant_pos_shifted, XmaxDistance_km=xmax_dist_km, return_stats=save_RM_stats)
                            if save_RM_stats:
                                Traces, rm_stats = res
                            else:
                                Traces, rm_stats = res, None
                            AntennaIds = list(range(len(ant_pos)))
                            fs_hz = 500e6 if trace_mode in ("voltage", "adc") else 2e9
                            trig_try, amp_try, time_try = rmi2.TriggeredAntennas(Traces, AntennaIds, threshold, Filter = False, Lowcut = 30e6, Highcut = 80e6, fs = fs_hz, trigger_mode=trigger_mode, trigger_channel=trigger_channel)
                            if rm_stats_conn is not None and rm_stats is not None:
                                record_rm_stats(
                                    rm_stats_conn,
                                    row["ShowerName"],
                                    unique_event_name,
                                    c_idx,
                                    primary,
                                    energy_EeV,
                                    zenith,
                                    azimuth,
                                    len(trig_try),
                                    rm_stats,
                                )

                    elif Interpolator == "select_cone":
                        trig_try, amp_try = select_cone(xmax_try, zenith, azimuth, ant_pos, cone_angle)
                        time_try = [None] * len(trig_try)
                    
                    hit = len(trig_try) >= min_trigger
                    if hit:
                        sorted_amps = np.sort(np.asarray(amp_try, dtype=np.float32))[::-1]
                        nth_peak = float(sorted_amps[min_trigger - 1])
                        sorted_peaks_blob = sqlite3.Binary(np.ascontiguousarray(sorted_amps, dtype=np.float32).tobytes())
                    else:
                        nth_peak = 0.0
                        sorted_peaks_blob = None
                    tested_cores.append((core_try, hit, nth_peak, sorted_peaks_blob))
                    if hit:
                        n_triggers += 1
                        if first_trigger is None:
                            first_trigger = (core_try, xmax_try, trig_try, amp_try, time_try)
                            if (save_traces or save_antenna_threshold is not None) and Interpolator in ("RadioMorphing", "RadioMorphing2", "ArseneEmulator", "FarSim"):
                                first_traces = Traces.copy()

            # Keep the first core that triggered: the cores are drawn uniformly, so it is a uniform draw from the
            # area where this shower triggers, as in nature. Without a trigger, keep the last core tested.
            triggered = first_trigger is not None
            if triggered:
                core_pos, xmax_pos, trig_idx, amplitudes, trig_times = first_trigger
                success_count += 1
            else:
                core_pos, xmax_pos = core_try, xmax_try

            # Handle Weights & Failed Triggers
            # The fraction of tested cores that trigger is an unbiased estimate of the trigger probability
            # (1/tries, used before, overestimated it). A reused shower shares its weight among its reuses.
            trigger_fraction = n_triggers / cores_per_event
            new_weight = original_weight * trigger_fraction / reuse
            event_count += 1
            if natural_weight is None:
                natural_rate = None
            else:
                natural_rate = float(natural_weight) * hex_area_km2 * trigger_fraction / reuse
                natural_count += 1
                natural_rate_total += natural_rate

            # Save data for Step 4 plots
            plot_all_cores.extend(c for c, _, _, _ in tested_cores)
            if triggered:
                plot_triggered_cores.append(core_pos)
                out_primary.append(primary)
                out_zen.append(zenith)
                out_az.append(azimuth)
                out_egy.append(energy_GeV)
                out_wgt.append(new_weight)
                out_xmax.append(xmax_g_cm2)

            # Save to Database
            if True:

                
                cursor.execute("""
                    INSERT INTO Events (EventName, ShowerName, ShowerWeight, PrimaryType, Energy_GeV, Zenith_Deg, Azimuth_Deg, Model, RandomSeed, Xmax_g_cm2, XmaxAltitude_km, XmaxDistance_km, 
                                        EmFraction, Core_N, Core_W, Core_U, Xmax_N, Xmax_W, Xmax_U, EventWeight, Tries , Triggers, NaturalRate_per_yr)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    unique_event_name, row['ShowerName'], row['ShowerWeight'], row['PrimaryType'], energy_GeV, zenith, azimuth, row['Model'],
                    row['RandomSeed'], row['Xmax_g_cm2'], row['XmaxAltitude_km'], row['XmaxDistance_km'],row['EmFraction'], core_pos[0], core_pos[1], core_pos[2],
                    xmax_pos[0], xmax_pos[1], xmax_pos[2], new_weight, cores_per_event,n_triggers, natural_rate
                ))
                event_id = cursor.lastrowid
                
                # Only insert antennas if it actually triggered
                if triggered:
                    if save_antenna_threshold is not None and first_traces is not None:
                        save_idx, save_amps, save_times = evaluate_traces_trigger(
                            first_traces,
                            list(range(len(ant_pos))),
                            threshold=save_antenna_threshold,
                            trigger_mode=trigger_mode,
                            trigger_channel=trigger_channel,
                        )
                    else:
                        save_idx, save_amps, save_times = trig_idx, amplitudes, trig_times

                    ant_inserts = []
                    for idx, amp, t_trig in zip(save_idx, save_amps, save_times):
                        #ant_pos is in site CS, and core_pos is in site CS too, so the difference is the relative position
                        rel_pos = ant_pos[idx] - core_pos
                        ant_inserts.append(
                            (
                                event_id,
                                ant_ids[idx],
                                rel_pos[0],
                                rel_pos[1],
                                rel_pos[2],
                                amp,
                                t_trig,
                            )
                        )
                        
                    cursor.executemany("""
                        INSERT INTO TriggeredAntennas (EventID, AntennaID, Rel_N, Rel_W, Rel_U, Amplitude, TriggerTime)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, ant_inserts)
                    if save_antenna_threshold is not None:
                        print(f"Event {unique_event_name}: {n_triggers} of {cores_per_event} cores triggered; kept core has {len(trig_idx)} triggered antennas ({len(save_idx)} saved > {save_antenna_threshold} {unit_label}).")
                    else:
                        print(f"Event {unique_event_name}: {n_triggers} of {cores_per_event} cores triggered; the kept core has {len(trig_idx)} antennas.")

                    # Save interpolated antenna traces if enabled
                    if save_traces and first_traces is not None:
                        if t_pre is not None or t_post is not None or sampling_rate is not None:
                            first_traces = utils.trim_and_resample_traces(
                                first_traces,
                                t_pre=t_pre,
                                t_post=t_post,
                                sampling_rate_hz=sampling_rate,
                            )
                        if save_traces == "triggered":
                            ant_indices = trig_idx
                        elif save_traces == "threshold":
                            ant_indices = [
                                idx for idx in range(len(ant_pos))
                                if float(np.max(np.abs(first_traces[idx, 1:]))) > save_traces_threshold
                            ]
                        elif save_traces == "nonzero":
                            ant_indices = [
                                idx for idx in range(len(ant_pos))
                                if np.any(first_traces[idx, 1:] != 0.0)
                            ]
                        else:  # "all"
                            ant_indices = range(len(ant_pos))

                        trace_inserts = []
                        for idx in ant_indices:
                            rel_pos = ant_pos[idx] - core_pos
                            # Store traces as float32 binary blobs (1999 float32 samples per channel)
                            t_blob = sqlite3.Binary(np.ascontiguousarray(first_traces[idx, 0], dtype=np.float32).tobytes())
                            ex_blob = sqlite3.Binary(np.ascontiguousarray(first_traces[idx, 1], dtype=np.float32).tobytes())
                            ey_blob = sqlite3.Binary(np.ascontiguousarray(first_traces[idx, 2], dtype=np.float32).tobytes())
                            ez_blob = sqlite3.Binary(np.ascontiguousarray(first_traces[idx, 3], dtype=np.float32).tobytes())
                            trace_inserts.append((
                                event_id,
                                ant_ids[idx],
                                float(rel_pos[0]),
                                float(rel_pos[1]),
                                float(rel_pos[2]),
                                t_blob,
                                ex_blob,
                                ey_blob,
                                ez_blob,
                            ))
                        cursor.executemany("""
                            INSERT INTO AntennaTraces (EventID, AntennaID, Rel_N, Rel_W, Rel_U, Time, Ex, Ey, Ez)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, trace_inserts)
                
                # Always save tested cores, each with trigger flag, min_trigger-th peak, and sorted triggered peaks
                core_inserts = [(event_id, c[0], c[1], int(hit), nth_peak, sp_blob) for c, hit, nth_peak, sp_blob in tested_cores]
                cursor.executemany("INSERT INTO TestedCores (EventID, Core_N, Core_W, Triggered, NthPeakAmplitude, SortedPeaks) VALUES (?, ?, ?, ?, ?, ?)", core_inserts)
                conn.commit()
                
    if rm_stats_conn is not None:
        rm_stats_conn.commit()
        rm_stats_conn.close()

    if rm2_pool is not None:
        rm2_pool.close()
        rm2_pool.join()
    if arsene_pool is not None:
        arsene_pool.close()
        arsene_pool.join()
    if farsim_pool is not None:
        farsim_pool.close()
        farsim_pool.join()

    conn_in.close()
    print(f"\n{success_count} of {event_count} events triggered ({cores_per_event} cores tested per shower).")
    if skipped_count:
        print(f"{skipped_count} showers were skipped (no Xmax distance, or outside dist_min to dist_max): they are not in the database or in the natural rate.")
    if already_count:
        print(f"{already_count} events were already in the database: they were kept, not simulated again.")
    if event_count == 0:
        print("No event was simulated, so there is no natural rate.")
    elif natural_count == event_count:
        print(f"Natural rate of triggered events{' of this run' if appending else ''}: {natural_rate_total:.6g} per year (sum of NaturalRate_per_yr).")
    elif natural_count == 0:
        print("The input database has no NaturalWeight, so NaturalRate_per_yr is left empty.")
    else:
        print(f"NaturalWeight is empty for {event_count - natural_count} of the {event_count} events, so their NaturalRate_per_yr is empty.")
    if appending:
        n_all, n_triggered, n_rate, rate_all = cursor.execute(
            "SELECT COUNT(*), COALESCE(SUM(Triggers > 0), 0), COUNT(NaturalRate_per_yr), SUM(NaturalRate_per_yr) FROM Events").fetchone()
        summary = f"The database now holds {n_all} events, {n_triggered} of them triggered"
        if n_all and n_rate == n_all:
            summary += f"; their natural rate of triggered events is {rate_all:.6g} per year"
        print(summary + ".")

    # 4. WRAP UP & PLOTTING
    conn.close()
    print(f"\nSimulation complete. Saved to {out_db}")

    figures_dir = os.path.join(os.path.dirname(os.path.abspath(out_db)), "figures")
    print(f"Generating Step 4 plots in {figures_dir}...")
    visualize_cores(
        ant_pos,
        cone_angle,
        plot_all_cores,
        plot_triggered_cores,
        figures_dir=figures_dir,
        show=show_plots,
        filename_prefix="4-",
    )
    visualize_distributions(
        cone_angle,
        min_trigger,
        in_zen,
        out_zen,
        in_az,
        out_az,
        in_egy,
        out_egy,
        out_xmax,
        out_wgt,
        figures_dir=figures_dir,
        show=show_plots,
        filename_prefix="4-",
    )
    visualize_xmax(
        cone_angle,
        min_trigger,
        out_zen,
        out_az,
        out_egy,
        out_xmax,
        out_wgt,
        out_primary,
        figures_dir=figures_dir,
        show=show_plots,
        filename_prefix="4-",
    )
    visualize_xmaxfits(
        cone_angle,
        min_trigger,
        out_egy,
        out_xmax,
        out_wgt,
        out_primary,
        figures_dir=figures_dir,
        show=show_plots,
        filename_prefix="4-",
    )

if __name__ == "__main__":
    main()
