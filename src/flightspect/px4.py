"""PX4 numbering that a log does not explain itself, by firmware release.

Sources (PX4-Autopilot, msg/vehicle_status.msg, later msg/VehicleStatus.msg and
msg/versioned/VehicleStatus.msg, on each release branch) and PX4 Flight Review
(app/plot_app/config_tables.py). Where PX4 renumbered a value between releases the
table depends on the release; for a log without a release the name is given only
where every release agrees.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

Release = Optional[Tuple[int, int, int, str]]

# vehicle_status.nav_state: the values every release from 1.9 agrees on, named as PX4
# Flight Review names them (flight_modes_table) ...
NAV_STATES: Dict[int, str] = {
    0: "Manual", 1: "Altitude", 2: "Position", 3: "Mission", 4: "Loiter", 5: "Return to Land",
    10: "Acro", 12: "Descend", 13: "Terminate", 14: "Offboard", 15: "Stabilized", 17: "Takeoff",
    18: "Land", 19: "Follow Target", 20: "Precision Land", 21: "Orbit",
}
# ... and the ones PX4 reused or added: (first minor release, last minor release, name),
# from NAVIGATION_STATE_* in vehicle_status.msg on each release tag.
_NAV_BY_RELEASE: Dict[int, List[Tuple[int, int, str]]] = {
    6: [(0, 10, "RC Recovery"), (15, 99, "Position (Slow)")],
    7: [(0, 10, "Return to GPS-denied (RTGS)")],
    8: [(0, 13, "Land (engine failure)"), (17, 99, "Altitude Cruise")],
    9: [(0, 12, "Land (GPS failure)")],
    16: [(0, 11, "Rattitude")],
    22: [(13, 99, "VTOL Takeoff")],
    **{23 + i: [(15, 99, f"External {i + 1}")] for i in range(8)},
}

# vehicle_status.vehicle_type
VEHICLE_TYPES: Dict[int, str] = {0: "unspecified", 1: "rotary wing", 2: "fixed wing", 3: "rover",
                                 4: "airship"}

ARMED = 2  # vehicle_status.arming_state ARMING_STATE_ARMED, every release

# vehicle_status.latest_disarming_reason (from 1.11). 0..13 up to release 1.17;
# renumbered in 1.18 (msg/versioned/VehicleStatus.msg from v1.18.0-alpha1).
_DISARM_OLD = {0: "transition to standby", 1: "RC stick", 2: "RC switch", 3: "internal command",
               4: "external command", 5: "mission start", 6: "safety button",
               7: "auto-disarm after landing", 8: "auto-disarm before takeoff", 9: "kill switch",
               10: "lockdown", 11: "failure detector", 12: "shutdown", 13: "unit test"}
_DISARM_NEW = {1: "stick gesture", 2: "RC switch", 3: "internal command", 4: "external command",
               5: "mission start", 6: "landing", 7: "inaction before takeoff", 8: "kill switch",
               13: "RC button", 14: "failsafe"}

# Disarm reasons that mean the motors were stopped by something other than a landing.
DISARM_IN_FLIGHT_CAUSES_OLD = {9, 10, 11, 12}
DISARM_IN_FLIGHT_CAUSES_NEW = {8, 14}


def _new_disarm_table(release: Release) -> Optional[bool]:
    """True from 1.18, False up to 1.17, None when it cannot be told: no release, or a
    development build of 1.17 (main between the two numberings)."""
    if release is None:
        return None
    minor = (release[0], release[1])
    if minor >= (1, 18):
        return True
    if minor == (1, 17) and release[3] == "dev":
        return None
    return False


def disarm_reason(code: int, release: Release) -> Tuple[str, bool]:
    """(name, whether it is a forced stop such as a kill switch or failure detector)."""
    newer = _new_disarm_table(release)
    if newer is None:
        a, b = _DISARM_OLD.get(code), _DISARM_NEW.get(code)
        if a == b and a is not None:
            return a, code in DISARM_IN_FLIGHT_CAUSES_OLD
        why = "the log does not say its release" if release is None else "a development build between the two"
        return (f"code {code} ({a or 'unknown'} up to PX4 1.17, {b or 'unknown'} from 1.18; {why})"), False
    table, forced = (_DISARM_NEW, DISARM_IN_FLIGHT_CAUSES_NEW) if newer else (_DISARM_OLD, DISARM_IN_FLIGHT_CAUSES_OLD)
    return table.get(code, f"code {code}"), code in forced


# vehicle_status.failure_detector_status bits.
_FD_COMMON = {0: "roll", 1: "pitch", 2: "altitude", 3: "external (ATS)", 4: "ESC arming"}
_FD_1_13 = {5: "high wind", 6: "battery", 7: "imbalanced propeller"}
_FD_1_14 = {5: "battery", 6: "imbalanced propeller", 7: "motor"}


def failure_bits(value: int, release: Release) -> List[str]:
    """Names of the failure detector bits set in ``value``."""
    out = []
    for bit in range(16):
        if not value & (1 << bit):
            continue
        if bit in _FD_COMMON:
            out.append(_FD_COMMON[bit])
        elif bit in (5, 6, 7):
            if release is None:
                out.append(f"bit {bit} ({_FD_1_13[bit]} in PX4 1.13, {_FD_1_14[bit]} from 1.14)")
            elif (release[0], release[1]) == (1, 13):
                out.append(_FD_1_13[bit])
            elif (release[0], release[1]) >= (1, 14):
                out.append(_FD_1_14[bit])
            else:
                out.append(f"bit {bit}")
        else:
            out.append(f"bit {bit}")
    return out


# battery_status.warning (BatteryStatus.msg): 0..4 in every release; 10 from 1.13 to 1.16;
# 6 and 7 only on main after 1.18.
BATTERY_WARNINGS: Dict[int, str] = {0: "none", 1: "low", 2: "critical", 3: "emergency", 4: "failed",
                                    6: "unhealthy", 7: "charging", 10: "over-temperature"}
BATTERY_WARNING_SEVERITY: Dict[int, str] = {1: "warning", 6: "warning", 7: "info", 10: "warning"}  # 7 charging; others critical

# The failure_detector_status topic (from 1.14) names its flags.
FD_TOPIC_FLAGS: Dict[str, str] = {
    "fd_roll": "roll", "fd_pitch": "pitch", "fd_tilt": "tilt", "fd_alt": "altitude",
    "fd_ext": "external (ATS)", "fd_arm_escs": "ESC arming", "fd_battery": "battery",
    "fd_imbalanced_prop": "imbalanced propeller", "fd_motor": "motor",
}

# failsafe_flags fields (from 1.14) worth reporting when they turn true in flight, with
# PX4's own description (msg/FailsafeFlags.msg). Fields renamed between releases are listed
# under every spelling: primary_geofence_breached (1.14) became geofence_breached (1.15),
# local_position_accuracy_low (1.14 to 1.16) became position_accuracy_low (1.17); fd_alt_loss
# and gnss_lost appear in 1.18.
FAILSAFE_FLAGS: Dict[str, str] = {
    "angular_velocity_invalid": "angular velocity invalid",
    "attitude_invalid": "attitude invalid",
    "local_position_invalid": "local position estimate invalid",
    "global_position_invalid": "global position estimate invalid",
    "offboard_control_signal_lost": "offboard signal lost",
    "manual_control_signal_lost": "manual control (RC) signal lost",
    "gcs_connection_lost": "GCS connection lost",
    "battery_low_remaining_time": "low battery based on remaining flight time",
    "battery_unhealthy": "battery unhealthy",
    "fd_critical_failure": "critical failure (attitude limit exceeded, or external ATS)",
    "fd_esc_arming_failure": "ESC failed to arm",
    "fd_imbalanced_prop": "imbalanced propeller detected",
    "fd_motor_failure": "motor failure",
    "fd_motor_stuck_failure": "motor stuck during spool-up",
    "fd_alt_loss": "uncommanded altitude loss",
    "geofence_breached": "geofence breached",
    "primary_geofence_breached": "geofence breached",
    "local_position_accuracy_low": "position accuracy low",
    "gnss_lost": "GNSS lost",
    "mission_failure": "mission failure",
    "vtol_fixed_wing_system_failure": "fixed-wing system failure (quad-chute)",
    "wind_limit_exceeded": "wind limit exceeded",
    "flight_time_limit_exceeded": "maximum flight time exceeded",
    "position_accuracy_low": "position accuracy low",
    "navigator_failure": "navigator failed to execute a mode",
}


def nav_state(code: int, release: Release = None) -> str:
    """The flight mode's name; for a value PX4 reused, only when the release tells which."""
    code = int(code)
    if code in NAV_STATES:
        return NAV_STATES[code]
    ranges = _NAV_BY_RELEASE.get(code, [])
    if release is not None and release[0] == 1:
        for lo, hi, name in ranges:
            if lo <= release[1] <= hi:
                return name
        return f"nav_state {code}"
    if len(ranges) == 1:
        lo, hi, name = ranges[0]
        return f"nav_state {code} ({name} in PX4 1.{lo}{'' if hi == 99 else f' to 1.{hi}'})"
    if ranges:
        return f"nav_state {code} (" + ", ".join(
            f"{n} in 1.{lo}{'+' if hi == 99 else f'-1.{hi}'}" for lo, hi, n in ranges) + ")"
    return f"nav_state {code}"


def release_text(release: Release) -> Optional[str]:
    if release is None:
        return None
    major, minor, patch, kind = release
    return f"{major}.{minor}.{patch}" + ("" if kind == "release" else f" ({kind})")
