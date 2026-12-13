"""Deterministic checks over a PX4 log: what happened, when, and on what basis.

Each finding says its basis:
- "px4": PX4 itself flagged it in flight (a failsafe, the failure detector, a battery
  warning, the land detector's free-fall flag, an error it logged, a disarm reason).
- "px4-param": a limit the vehicle was configured with (a parameter in the log).
- "flight-review": a limit PX4 Flight Review draws (the vibration bands).
- "flightspect": a limit chosen here, stated in the finding.
Checks whose data is not in the log are listed as skipped with the reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import px4
from .ulog import UNDEFINED_EVENT, Log

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}

VIBRATION_WARN = 4.905      # m/s^2, Flight Review's orange band (0.5 g)
VIBRATION_BAD = 9.81        # m/s^2, Flight Review's red band (1 g)
SUSTAIN_S = 1.0             # how long a level must hold to count, where stated
TEST_RATIO_FAIL = 1.0       # EKF innovation test ratio above which a measurement is rejected
TRACKING_ERROR_DEG = 20.0   # flightspect: attitude more than this far from its setpoint
MOTOR_SATURATION = 0.99     # fraction of the output range counted as "at maximum"
MOTOR_OTHERS_BELOW = 0.80   # flightspect: one motor at maximum counts only while the others average below this
MAX_GROUP_TIMES = 5
ACRO = 10                   # vehicle_status.nav_state of Acro         # times listed for a repeated finding


@dataclass
class Finding:
    severity: str
    category: str
    t_s: float
    title: str
    detail: str
    basis: str
    until_s: Optional[float] = None
    count: int = 1
    source: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"severity": self.severity, "category": self.category, "t": _r(self.t_s),
                               "title": self.title, "detail": self.detail, "basis": self.basis}
        if self.until_s is not None:
            out["until_t"] = _r(self.until_s)
        if self.count != 1:
            out["count"] = self.count
        if self.source:
            out["source"] = self.source
        out.update(self.extra)
        return out


def _r(x: float, nd: int = 3) -> Optional[float]:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), nd)


# --- helpers -------------------------------------------------------------------------
def _step_at(src_t: np.ndarray, src_v: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    """Value of a step signal at query times (the last sample at or before each time)."""
    idx = np.searchsorted(src_t, query_t, side="right") - 1
    out = src_v[np.clip(idx, 0, len(src_v) - 1)]
    return np.where(idx >= 0, out, src_v[0])


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """(first, last) index of each run of True."""
    if mask.size == 0:
        return []
    m = np.concatenate(([False], mask.astype(bool), [False]))
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _rising(values: np.ndarray) -> np.ndarray:
    """Indices where a boolean signal turns true. A signal already true at the first
    sample is the state the log started in, not an event."""
    v = values.astype(bool)
    if v.size < 2:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(v[1:] & ~v[:-1]) + 1


def _intervals(t: np.ndarray, state: np.ndarray, end_t: float) -> List[Tuple[float, float]]:
    out = []
    for a, b in _runs(state):
        out.append((float(t[a]), float(t[b + 1]) if b + 1 < len(t) else end_t))
    return out


def _within(t: np.ndarray, intervals: Sequence[Tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(t.shape, dtype=bool)
    for a, b in intervals:
        mask |= (t >= a) & (t <= b)
    return mask


def _inside(x: float, intervals: Sequence[Tuple[float, float]]) -> bool:
    return any(a <= x <= b for a, b in intervals)


@dataclass
class Context:
    log: Log
    end_t: float
    armed: List[Tuple[float, float]]
    airborne: List[Tuple[float, float]]
    armed_source: Optional[str]
    airborne_source: Optional[str]

    def t(self, d: Dict[str, np.ndarray]) -> np.ndarray:
        return self.log.t(d["timestamp"])


def context(log: Log) -> Context:
    end_t = log.duration_s
    armed: List[Tuple[float, float]] = []
    armed_src = None
    vs = log.data("vehicle_status")
    if vs is not None and "arming_state" in vs and len(vs["timestamp"]):
        armed = _intervals(log.t(vs["timestamp"]), vs["arming_state"] == px4.ARMED, end_t)
        armed_src = "vehicle_status.arming_state"
    else:
        aa = log.data("actuator_armed")
        if aa is not None and "armed" in aa and len(aa["timestamp"]):
            armed = _intervals(log.t(aa["timestamp"]), aa["armed"].astype(bool), end_t)
            armed_src = "actuator_armed.armed"
    airborne: List[Tuple[float, float]] = []
    air_src = None
    ld = log.data("vehicle_land_detected")
    if ld is not None and "landed" in ld and len(ld["timestamp"]):
        t = log.t(ld["timestamp"])
        flying = ~ld["landed"].astype(bool)
        if armed:
            flying &= _within(t, armed)
        airborne = _intervals(t, flying, end_t)
        air_src = "vehicle_land_detected.landed"
    return Context(log, end_t, armed, airborne, armed_src, air_src)


# --- checks --------------------------------------------------------------------------
CheckFn = Callable[[Context], Tuple[List[Finding], Optional[str]]]


# printed at boot by many boards and harmless for the flight
_BENIGN_MESSAGES = ("Failed to register ULog file to the hardfault handler",)


def check_messages(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    msgs = ctx.log.messages()
    if not msgs:
        return [], "no logged messages or events"
    groups: Dict[Tuple[str, str], List[float]] = {}
    for m in msgs:
        if m.level not in ("emergency", "alert", "critical", "error", "warning"):
            continue
        t = float(ctx.log.t(m.t_us))
        if m.source == "event" and m.text.startswith(UNDEFINED_EVENT):
            continue  # an ID without its definition says nothing a reader can use
        if m.level == "warning" and not _inside(t, ctx.armed):
            continue  # pre-flight warnings are common and mostly about arming checks
        groups.setdefault((m.level, m.text), []).append(t)
    out = []
    for (level, msg), times in groups.items():
        sev = "critical" if level in ("emergency", "alert", "critical") else ("warning" if level == "error" else "info")
        if any(b in msg for b in _BENIGN_MESSAGES):
            sev = "info"
        out.append(Finding(sev, "logged message", times[0], f"PX4 logged {level}: {msg}",
                           f"{len(times)} time(s)" + (", first while armed" if _inside(times[0], ctx.armed) else ""),
                           "px4", count=len(times), source="logged messages",
                           extra={"times": [_r(x) for x in times[:MAX_GROUP_TIMES]]} if len(times) > 1 else {}))
    return out, None


def check_disarm(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    vs = ctx.log.data("vehicle_status")
    if vs is None or "arming_state" not in vs:
        return [], "no vehicle_status.arming_state"
    t = ctx.t(vs)
    armed = vs["arming_state"] == px4.ARMED
    out = []
    release = ctx.log.release
    for i in np.flatnonzero(armed[:-1] & ~armed[1:]) + 1:
        td = float(t[i])
        in_air = _inside(td - 1e-6, ctx.airborne) if ctx.airborne_source else None
        reason, forced = None, False
        if "latest_disarming_reason" in vs:
            reason, forced = px4.disarm_reason(int(vs["latest_disarming_reason"][i]), release)
        if in_air or forced:
            title = "Disarmed while airborne" if in_air else f"Disarmed by {reason}"
            detail = ("The motors were stopped while the land detector still reported flight"
                      if in_air else "The motors were stopped by a forced disarm")
            if reason:
                detail += f"; PX4's disarm reason: {reason}"
            out.append(Finding("critical", "disarm", td, title, detail, "px4",
                               source="vehicle_status.arming_state" + (", latest_disarming_reason" if reason else "")))
    return out, None


def check_log_end(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    if not ctx.armed_source:
        return [], "no arming state"
    end = ctx.end_t
    if not ctx.armed or ctx.armed[-1][1] < end:
        return [], None
    in_air = ctx.airborne and ctx.airborne[-1][1] >= end
    trunc = " The last message is cut short." if ctx.log.truncated else ""
    if in_air:
        state = ""
        lp = ctx.log.data("vehicle_local_position")
        if lp is not None and "z" in lp and len(lp["z"]):
            z0 = float(lp["z"][np.flatnonzero(_within(ctx.t(lp), ctx.armed))[0]]) if _within(ctx.t(lp), ctx.armed).any() else 0.0
            h = z0 - float(lp["z"][-1])
            state = f" Last estimate: {abs(h):.1f} m {'above' if h >= 0 else 'below'} the arming point"
            if "vz" in lp:
                vz = float(lp["vz"][-1])
                state += f", {'descending' if vz > 0 else 'climbing'} at {abs(vz):.1f} m/s"
            state += "."
        return [Finding("critical", "log end", end, "The log ends in flight",
                        "The vehicle was armed and the land detector reported flight when the log stopped: "
                        "the logger lost power or stopped, as in a crash or a power loss." + state + trunc,
                        "px4", source=f"{ctx.armed_source}, {ctx.airborne_source}")], None
    return [Finding("warning", "log end", end, "The log ends while armed",
                    "The vehicle was still armed when the log stopped." + trunc, "px4",
                    source=ctx.armed_source)], None


def _flag_edges(ctx: Context, d: Dict[str, np.ndarray], fields: Dict[str, str], topic: str,
                severity: str, category: str, only_armed: bool = True) -> List[Finding]:
    t = ctx.t(d)
    out = []
    for name, label in fields.items():
        if name not in d:
            continue
        v = d[name].astype(bool)
        for i in _rising(v):
            ti = float(t[i])
            if only_armed and not _inside(ti, ctx.armed):
                continue
            end = np.flatnonzero(~v[i:])
            until = float(t[i + end[0]]) if end.size else None
            out.append(Finding(severity, category, ti, label[0].upper() + label[1:],
                               "Set by PX4 while armed" + (f" until t={until:.3f} s" if until is not None else
                                                          " to the end of the log"),
                               "px4", until_s=until, source=f"{topic}.{name}"))
    return out


def check_failsafe(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    vs = ctx.log.data("vehicle_status")
    ff = ctx.log.data("failsafe_flags")
    if vs is None and ff is None:
        return [], "no vehicle_status or failsafe_flags"
    out: List[Finding] = []
    if vs is not None:
        t = ctx.t(vs)
        if "failsafe" in vs:
            v = vs["failsafe"].astype(bool)
            for i in _rising(v):
                ti = float(t[i])
                if not _inside(ti, ctx.armed):
                    continue
                mode = px4.nav_state(int(vs["nav_state"][i])) if "nav_state" in vs else None
                end = np.flatnonzero(~v[i:])
                until = float(t[i + end[0]]) if end.size else None
                out.append(Finding("warning", "failsafe", ti, "Failsafe triggered",
                                   "PX4 entered a failsafe" + (f"; active mode: {mode}" if mode else ""),
                                   "px4", until_s=until, source="vehicle_status.failsafe"))
        legacy = {"rc_signal_lost": "RC signal lost", "data_link_lost": "data link (GCS) lost",
                  "engine_failure": "engine failure", "mission_failure": "mission failure",
                  "geofence_violated": "geofence violated", "high_latency_data_link_lost": "high-latency link lost"}
        if ff is None:
            out += _flag_edges(ctx, vs, legacy, "vehicle_status", "warning", "failsafe")
        if "nav_state" in vs:
            for i in _rising(vs["nav_state"] == 13):
                if _inside(float(t[i]), ctx.armed):
                    out.append(Finding("critical", "failsafe", float(t[i]), "Flight termination",
                                       "PX4 switched to the Terminate mode", "px4", source="vehicle_status.nav_state"))
    if ff is not None:
        out += _flag_edges(ctx, ff, px4.FAILSAFE_FLAGS, "failsafe_flags", "warning", "failsafe")
        if "battery_warning" in ff:
            pass  # reported by the battery check from battery_status
    return out, None


def check_failure_detector(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    fd = ctx.log.data("failure_detector_status")
    vs = ctx.log.data("vehicle_status")
    out: List[Finding] = []
    if fd is not None:
        out += _flag_edges(ctx, fd, {k: f"failure detector: {v}" for k, v in px4.FD_TOPIC_FLAGS.items()},
                           "failure_detector_status", "critical", "failure detector")
        if out or any(k in fd for k in px4.FD_TOPIC_FLAGS):
            return out, None
    if vs is None or "failure_detector_status" not in vs:
        return [], "no failure detector state in the log"
    t = ctx.t(vs)
    bits = vs["failure_detector_status"].astype(np.int64)
    prev = np.concatenate((bits[:1], bits[:-1]))
    for i in np.flatnonzero(bits & ~prev):
        ti = float(t[i])
        if not _inside(ti, ctx.armed):
            continue
        names = px4.failure_bits(int(bits[i] & ~prev[i]), ctx.log.release)
        out.append(Finding("critical", "failure detector", ti, "Failure detector: " + ", ".join(names),
                           "PX4's failure detector set " + ", ".join(names), "px4",
                           source="vehicle_status.failure_detector_status"))
    return out, None


def check_battery(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    inst = ctx.log.instances("battery_status")
    if not inst:
        return [], "no battery_status"
    out: List[Finding] = []
    for multi, d in inst:
        if not len(d["timestamp"]):
            continue
        t = ctx.t(d)
        armed = _within(t, ctx.armed)
        tag = f" (battery {multi + 1})" if len(inst) > 1 else ""
        if "connected" in d and armed.any():
            c = d["connected"].astype(bool)
            # a battery that was connected while armed and then reads disconnected
            for i in np.flatnonzero(c[:-1] & ~c[1:] & armed[1:]) + 1:
                out.append(Finding("critical", "battery", float(t[i]), "Battery reads disconnected" + tag,
                                   "battery_status.connected went false while armed (power loss or a "
                                   "power-module fault)", "px4", source=f"battery_status.connected"))
        if "warning" in d:
            w = d["warning"].astype(np.int64)
            prev = np.concatenate((w[:1], w[:-1]))
            for i in np.flatnonzero((w != prev) & (w != 0) & (w != 7)):
                ti = float(t[i])
                if not _inside(ti, ctx.armed):
                    continue
                name = px4.BATTERY_WARNINGS.get(int(w[i]), f"warning {int(w[i])}")
                sev = "warning" if int(w[i]) in (1, 6) else "critical"
                v = d.get("voltage_v")
                volts = f" at {float(v[i]):.2f} V" if v is not None and float(v[i]) > 0 else ""
                out.append(Finding(sev, "battery", ti, f"Battery warning: {name}{tag}",
                                   f"PX4 raised the battery warning to {name}{volts}", "px4",
                                   source="battery_status.warning"))
        if "voltage_v" in d and armed.any():
            v = d["voltage_v"][armed]
            tv = t[armed]
            ok = v > 0
            if ok.any():
                i = int(np.argmin(np.where(ok, v, np.inf)))
                out.append(Finding("info", "battery", float(tv[i]), f"Lowest voltage while armed{tag}: {float(v[i]):.2f} V",
                                   "", "measured", source="battery_status.voltage_v"))
    return out, None


def check_vibration(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    inst = [(m, d) for m, d in ctx.log.instances("vehicle_imu_status") if "accel_vibration_metric" in d]
    out: List[Finding] = []
    skipped = None
    rel = ctx.log.release
    if not inst:
        skipped = "no vehicle_imu_status.accel_vibration_metric (PX4 1.11 and later)"
    elif rel is not None and (rel[0], rel[1]) < (1, 13):
        skipped = ("the vibration metric before PX4 1.13 is in other units, so Flight Review's bands do "
                   "not apply")
    elif not ctx.airborne_source:
        skipped = "no land detector, so flight time is unknown"
    else:
        for multi, d in inst:
            t = ctx.t(d)
            fly = _within(t, ctx.airborne)
            if not fly.any():
                continue
            v = d["accel_vibration_metric"]
            peak_i = int(np.argmax(np.where(fly, v, -np.inf)))
            peak = float(v[peak_i])
            for limit, sev, band in ((VIBRATION_BAD, "critical", "red"), (VIBRATION_WARN, "warning", "orange")):
                over = fly & (v > limit)
                long = [(a, b) for a, b in _runs(over) if t[b] - t[a] >= SUSTAIN_S]
                if long:
                    share = float(over.sum()) / float(fly.sum())
                    out.append(Finding(
                        sev, "vibration", float(t[long[0][0]]),
                        f"Accelerometer {multi} vibration above {limit:g} m/s² ({band} band)",
                        f"Above {limit:g} m/s² for {share:.0%} of flight; peak {peak:.1f} m/s² at "
                        f"t={float(t[peak_i]):.3f} s. Flight Review shades {VIBRATION_WARN:g} to "
                        f"{VIBRATION_BAD:g} orange and above {VIBRATION_BAD:g} red; flightspect reports a band "
                        f"when it holds for {SUSTAIN_S:g} s.",
                        "flight-review", until_s=float(t[long[-1][1]]),
                        source=f"vehicle_imu_status{':' + str(multi) if multi else ''}.accel_vibration_metric"))
                    break
    # accelerometer clipping: the sensor hit its range limit
    clips = []
    for multi, d in ctx.log.instances("sensor_accel"):
        keys = [k for k in ("clip_counter[0]", "clip_counter[1]", "clip_counter[2]") if k in d]
        if not keys:
            continue
        t = ctx.t(d)
        fly = _within(t, ctx.airborne) if ctx.airborne_source else _within(t, ctx.armed)
        total = sum(d[k].astype(np.int64) for k in keys)
        hit = fly & (total > 0)
        if hit.any():
            clips.append((multi, int(total[fly].sum()), float(t[np.flatnonzero(hit)[0]])))
    for multi, n, first in clips:
        out.append(Finding("warning", "vibration", first, f"Accelerometer {multi} clipping: {n} samples in flight",
                           "The accelerometer reached the end of its range; PX4's vibration guide says clipping "
                           "should not happen in flight and causes position and altitude errors.",
                           "px4", source=f"sensor_accel{':' + str(multi) if multi else ''}.clip_counter"))
    if skipped and not clips:
        return out, skipped
    return out, None


def check_estimator(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    es = ctx.log.data("estimator_status")
    if es is None:
        return [], "no estimator_status"
    t = ctx.t(es)
    out: List[Finding] = []
    armed = _within(t, ctx.armed)
    if "filter_fault_flags" in es:
        f = es["filter_fault_flags"].astype(np.int64)
        for i in np.flatnonzero((f != 0) & armed)[:1]:
            out.append(Finding("critical", "estimator", float(t[i]), "EKF filter fault",
                               f"estimator_status.filter_fault_flags = 0x{int(f[i]):x}: a numerical fault in the "
                               "state estimator", "px4", source="estimator_status.filter_fault_flags"))
    window = _within(t, ctx.airborne) if ctx.airborne_source else armed
    names = {"vel_test_ratio": "velocity", "pos_test_ratio": "position", "hgt_test_ratio": "height",
             "mag_test_ratio": "magnetometer"}
    for key, label in names.items():
        if key not in es:
            continue
        over = window & (es[key] > TEST_RATIO_FAIL)
        long = [(a, b) for a, b in _runs(over) if t[b] - t[a] >= SUSTAIN_S]
        if long:
            peak = float(np.max(es[key][over]))
            total = sum(float(t[b] - t[a]) for a, b in long)
            out.append(Finding(
                "warning", "estimator", float(t[long[0][0]]), f"EKF {label} measurements rejected",
                f"The {label} innovation test ratio stayed above {TEST_RATIO_FAIL:g} (PX4 rejects the measurement) "
                f"for {total:.1f} s in {len(long)} stretch(es) of {SUSTAIN_S:g} s or more; peak {peak:.2f}",
                "px4", until_s=float(t[long[-1][1]]), source=f"estimator_status.{key}"))
    return out, None


def check_gps(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    g = ctx.log.data("vehicle_gps_position")
    if g is None or "fix_type" not in g:
        return [], "no vehicle_gps_position"
    if not ctx.airborne_source:
        return [], "no land detector, so flight time is unknown"
    t = ctx.t(g)
    fly = _within(t, ctx.airborne)
    if not fly.any() or not (g["fix_type"][fly] >= 3).any():
        return [], None
    first3 = np.flatnonzero(fly & (g["fix_type"] >= 3))[0]
    lost = fly & (g["fix_type"] < 3) & (np.arange(len(t)) > first3)
    long = [(a, b) for a, b in _runs(lost) if t[b] - t[a] >= SUSTAIN_S]
    out = []
    for a, b in long[:MAX_GROUP_TIMES]:
        out.append(Finding("warning", "gps", float(t[a]), "GPS 3D fix lost in flight",
                           f"fix_type below 3 for {float(t[b] - t[a]):.1f} s (lowest {int(np.min(g['fix_type'][a:b + 1]))})",
                           "px4", until_s=float(t[b]), source="vehicle_gps_position.fix_type",
                           count=len(long) if a == long[0][0] else 1))
    if "satellites_used" in g:
        s = g["satellites_used"][fly]
        i = int(np.argmin(s))
        out.append(Finding("info", "gps", float(t[fly][i]), f"Fewest satellites in flight: {int(s[i])}", "",
                           "measured", source="vehicle_gps_position.satellites_used"))
    return out, None


# MAVLink MAV_TYPE (the MAV_TYPE parameter) of multicopter frames -> rotor count
_MAV_TYPE_ROTORS = {2: 4, 3: 2, 13: 6, 14: 8, 15: 3, 29: 12}


def _rotor_count(ctx: Context) -> Optional[int]:
    n = ctx.log.param("CA_ROTOR_COUNT")
    if n is not None and int(n) > 0:
        return int(n)
    return _MAV_TYPE_ROTORS.get(int(ctx.log.param("MAV_TYPE", -1) or -1))


def _motor_outputs(ctx: Context) -> Optional[Tuple[np.ndarray, List[np.ndarray], str]]:
    """Normalised motor commands (0 = minimum, 1 = maximum) per output, or None."""
    am = ctx.log.data("actuator_motors")
    if am is not None:
        cols = [am[k] for k in sorted((k for k in am if k.startswith("control[")),
                                      key=lambda k: int(k[8:-1]))]
        n = _rotor_count(ctx)
        if n is not None:
            cols = cols[:n]
        cols = [c for c in cols if np.isfinite(c).any()]
        if cols:
            return ctx.t(am), cols, "actuator_motors.control"
    ao = ctx.log.data("actuator_outputs")
    if ao is None:
        return None
    n = _rotor_count(ctx)
    if n is None:
        return None
    t = ctx.t(ao)
    fly = _within(t, ctx.airborne)
    if not fly.any():
        return None
    cols = []
    for i in range(min(n, 16)):
        key = f"output[{i}]"
        if key not in ao:
            break
        hi = ctx.log.param(f"PWM_MAIN_MAX{i + 1}", -1)
        lo = ctx.log.param(f"PWM_MAIN_MIN{i + 1}", -1)
        if hi is None or hi <= 0:
            hi = ctx.log.param("PWM_MAX", 2000)
        if lo is None or lo <= 0:
            lo = ctx.log.param("PWM_MIN", 1000)
        if hi <= lo:
            continue
        col = ao[key].astype(np.float64)
        # only outputs that move in flight between their limits are taken as motors
        flown = col[fly]
        if flown.size == 0 or not ((flown > lo + 0.05 * (hi - lo)).mean() > 0.5) or np.ptp(flown) < 1:
            cols.append(np.full(col.shape, np.nan))
            continue
        cols.append((col - lo) / (hi - lo))
    if not any(np.isfinite(c).any() for c in cols):
        return None
    return t, cols, "actuator_outputs.output (PWM_MAIN_MAXn / PWM_MAX)"


def check_motors(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    vs = ctx.log.data("vehicle_status")
    if vs is not None and "vehicle_type" in vs and len(vs["vehicle_type"]):
        if not (vs["vehicle_type"] == 1).any():
            return [], "not a multicopter"
        if "is_vtol" in vs and vs["is_vtol"].astype(bool).any():
            return [], "a VTOL: its outputs mix motors and control surfaces"
    if not ctx.airborne_source:
        return [], "no land detector, so flight time is unknown"
    got = _motor_outputs(ctx)
    if got is None:
        if _rotor_count(ctx) is None:
            return [], "the rotor count is not known (no CA_ROTOR_COUNT or multicopter MAV_TYPE)"
        return [], "no motor outputs in flight"
    t, cols, source = got
    fly = _within(t, ctx.airborne)
    live = [j for j, c in enumerate(cols) if np.isfinite(c).any()]
    out = []
    all_top = np.ones(t.shape, dtype=bool)
    for j in live:
        all_top &= np.nan_to_num(cols[j], nan=0.0) >= MOTOR_SATURATION
    for i in live:
        others = [j for j in live if j != i]
        if not others:
            continue
        top = fly & (np.nan_to_num(cols[i], nan=0.0) >= MOTOR_SATURATION)
        stretches = []
        for a, b in _runs(top):
            if t[b] - t[a] < SUSTAIN_S:
                continue
            mean_others = float(np.nanmean([np.nanmean(cols[j][a:b + 1]) for j in others]))
            if math.isfinite(mean_others) and mean_others < MOTOR_OTHERS_BELOW:
                stretches.append((a, b, mean_others))
        if not stretches:
            continue
        total = sum(float(t[b] - t[a]) for a, b, _ in stretches)
        a0, _, m0 = stretches[0]
        detail = (f"Motor output {i + 1} stayed at {MOTOR_SATURATION:.0%} of its range or more for {total:.1f} s "
                  f"while the other motors averaged below {MOTOR_OTHERS_BELOW:.0%} ({m0:.0%} in the first "
                  f"stretch; stretches of {SUSTAIN_S:g} s or more). One motor held at maximum while the others "
                  "are lower is the controller compensating for lost thrust on that arm (a motor, ESC or "
                  "propeller), or a heavy, unbalanced or misconfigured frame.")
        out.append(Finding("warning", "motors", float(t[a0]), f"Motor {i + 1} saturated at maximum", detail,
                           "flightspect", until_s=float(t[stretches[-1][1]]), source=source))
    together = [(a, b) for a, b in _runs(fly & all_top) if t[b] - t[a] >= SUSTAIN_S]
    if together and len(live) > 1:
        total = sum(float(t[b] - t[a]) for a, b in together)
        out.append(Finding("info", "motors", float(t[together[0][0]]), "All motors at maximum",
                           f"Every motor stayed at {MOTOR_SATURATION:.0%} or more together for {total:.1f} s: the "
                           "vehicle used all its thrust (a hard climb, a heavy load or a weak battery)",
                           "measured", until_s=float(t[together[-1][1]]), source=source))
    return out, None


def _euler(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    roll = np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
    pitch = np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))
    return np.degrees(roll), np.degrees(pitch)


def check_attitude(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    va = ctx.log.data("vehicle_attitude")
    if va is None or "q[0]" not in va:
        return [], "no vehicle_attitude"
    if not ctx.airborne_source:
        return [], "no land detector, so flight time is unknown"
    t = ctx.t(va)
    fly = _within(t, ctx.airborne)
    if not fly.any():
        return [], None
    roll, pitch = _euler(va["q[0]"], va["q[1]"], va["q[2]"], va["q[3]"])
    out = []
    vs = ctx.log.data("vehicle_status")
    multicopter = (vs is not None and "vehicle_type" in vs and bool((vs["vehicle_type"] == 1).all())
                   and not ("is_vtol" in vs and vs["is_vtol"].astype(bool).any()))
    if multicopter:
        for axis, angle, pname in (("roll", roll, "FD_FAIL_R"), ("pitch", pitch, "FD_FAIL_P")):
            limit = ctx.log.param(pname)
            if limit is None or limit <= 0:
                continue
            over = fly & (np.abs(angle) > limit)
            if over.any():
                i = int(np.flatnonzero(over)[0])
                out.append(Finding("critical", "attitude", float(t[i]), f"{axis.title()} beyond {limit:g}°",
                                   f"{axis.title()} reached {float(angle[i]):.0f}° in flight; {pname}={limit:g}° is the "
                                   "angle at which PX4's failure detector declares loss of control",
                                   "px4-param", source="vehicle_attitude.q"))
    sp = ctx.log.data("vehicle_attitude_setpoint")
    # tracking: multicopters only (fixed-wing launches and VTOL transitions do not track a
    # setpoint this way), and not in Acro, which commands rates, not an attitude
    if multicopter and sp is not None and "roll_body" in sp and len(sp["timestamp"]) > 1:
        st = ctx.t(sp)
        r_sp = np.degrees(_step_at(st, sp["roll_body"], t))
        p_sp = np.degrees(_step_at(st, sp["pitch_body"], t))
        err = np.maximum(np.abs(roll - r_sp), np.abs(pitch - p_sp))
        controlled = np.ones(t.shape, dtype=bool)
        if "nav_state" in vs:
            controlled = _step_at(ctx.t(vs), vs["nav_state"], t) != ACRO
        over = fly & controlled & (err > TRACKING_ERROR_DEG)
        long = [(a, b) for a, b in _runs(over) if t[b] - t[a] >= SUSTAIN_S]
        if long:
            a, b = long[0]
            peak = float(np.max(err[a:b + 1]))
            out.append(Finding("warning", "attitude", float(t[a]), "Attitude did not follow its setpoint",
                               f"Roll or pitch stayed more than {TRACKING_ERROR_DEG:g}° from the setpoint for "
                               f"{float(t[b] - t[a]):.1f} s (peak {peak:.0f}°); {len(long)} such stretch(es) of "
                               f"{SUSTAIN_S:g} s or more", "flightspect", until_s=float(t[long[-1][1]]),
                               source="vehicle_attitude.q, vehicle_attitude_setpoint"))
    return out, None


def check_freefall(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    ld = ctx.log.data("vehicle_land_detected")
    if ld is None or "freefall" not in ld:
        return [], "no vehicle_land_detected.freefall"
    return _flag_edges(ctx, ld, {"freefall": "free fall detected"}, "vehicle_land_detected",
                       "critical", "free fall"), None


def check_dropouts(ctx: Context) -> Tuple[List[Finding], Optional[str]]:
    drops = list(getattr(ctx.log.ulog, "dropouts", []) or [])
    if not drops:
        return [], None
    armed = [(float(ctx.log.t(d.timestamp)), int(d.duration)) for d in drops
             if _inside(float(ctx.log.t(d.timestamp)), ctx.armed)]
    if not armed:
        return [], None
    total = sum(ms for _, ms in armed)
    return [Finding("info", "logging", armed[0][0], f"Logger dropped data while armed: {len(armed)} gap(s), {total} ms",
                    "The logger's buffer overflowed, so some samples are missing (an SD card too slow for the "
                    "logging rate); gaps in other findings may come from this.", "px4", source="ulog dropouts")], None


CHECKS: List[Tuple[str, CheckFn]] = [
    ("logged messages", check_messages),
    ("disarm", check_disarm),
    ("log end", check_log_end),
    ("failsafe", check_failsafe),
    ("failure detector", check_failure_detector),
    ("battery", check_battery),
    ("vibration", check_vibration),
    ("estimator", check_estimator),
    ("gps", check_gps),
    ("motors", check_motors),
    ("attitude", check_attitude),
    ("free fall", check_freefall),
    ("logging", check_dropouts),
]

TOPICS = ["vehicle_local_position", "vehicle_status", "actuator_armed", "vehicle_land_detected", "failsafe_flags", "failure_detector_status",
          "battery_status", "vehicle_imu_status", "sensor_accel", "estimator_status", "vehicle_gps_position",
          "actuator_motors", "actuator_outputs", "vehicle_attitude", "vehicle_attitude_setpoint", "event"]


def _group(findings: List[Finding]) -> List[Finding]:
    """One finding per (category, title): the first, with the count and the first few times."""
    by: Dict[Tuple[str, str, str], List[Finding]] = {}
    for f in findings:
        by.setdefault((f.severity, f.category, f.title), []).append(f)
    out = []
    for group in by.values():
        group.sort(key=lambda f: f.t_s)
        first = group[0]
        if len(group) > 1:
            first.count = sum(f.count for f in group)
            first.extra = dict(first.extra)
            first.extra["times"] = [_r(f.t_s) for f in group[:MAX_GROUP_TIMES]]
            last = group[-1]
            first.until_s = last.until_s if last.until_s is not None else last.t_s
            first.detail += f" ({len(group)} times, the last at t={last.t_s:.3f} s)"
        out.append(first)
    return out


def run(log: Log) -> Dict[str, Any]:
    ctx = context(log)
    findings: List[Finding] = []
    skipped: Dict[str, str] = {}
    for name, fn in CHECKS:
        got, why = fn(ctx)
        findings += got
        if why:
            skipped[name] = why
    findings = _group(findings)
    findings.sort(key=lambda f: (f.t_s, SEVERITY_ORDER[f.severity]))
    first = next((f for f in findings if f.severity != "info" and _inside(f.t_s, ctx.armed)), None)
    return {
        "context": ctx,
        "findings": findings,
        "skipped": skipped,
        "first_anomaly_while_armed": first,
    }
