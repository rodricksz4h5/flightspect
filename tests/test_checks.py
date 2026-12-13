"""ulog_check on synthetic flights with known events (written by ulogw, parsed by pyulog)."""

import math

import pytest

from flightspect import checks, px4, tools
from ulogw import V1_11, V1_14, Writer, flight, frange


def run(path, severity="info"):
    return tools.call("ulog_check", {"path": path, "severity": severity})


def titles(r, severity=None):
    return [f["title"] for f in r["findings"] if severity is None or f["severity"] == severity]


def test_clean_flight_has_no_warnings(tmp_path):
    r = run(flight(tmp_path / "ok.ulg"))
    assert r["armed"] == [[1, 58]] and r["airborne"] == [[5, 55]]
    assert r["first_anomaly_while_armed"] is None
    assert [f["severity"] for f in r["findings"]] == ["info"]
    assert r["findings"][0]["basis"] == "measured"


def test_rc_loss_failsafe_and_crash(tmp_path):
    p = flight(tmp_path / "rc.ulg", landing=None, disarm=None, end_logged=30.0,
               status=lambda t: dict(failsafe=t >= 20, rc_signal_lost=t >= 20, nav_state=5 if t >= 20 else 2))
    r = run(p, "warning")
    assert titles(r) == ["Failsafe triggered", "RC signal lost", "The log ends in flight"]
    first = r["first_anomaly_while_armed"]
    assert first["t"] == 20 and first["title"] == "Failsafe triggered"
    assert "active mode: Return" in first["detail"] or "Return" in first["detail"]
    end = r["findings"][-1]
    assert end["severity"] == "critical" and end["t"] == 30
    assert "10.0 m above the arming point" in end["detail"]


def test_state_already_set_at_start_is_not_an_event(tmp_path):
    """A GCS link that was never up before arming is the starting state, not a loss in flight."""
    p = flight(tmp_path / "nolink.ulg", status=lambda t: dict(data_link_lost=True))
    assert "Data link (GCS) lost" not in titles(run(p))


def test_flags_only_count_while_armed(tmp_path):
    p = flight(tmp_path / "ground.ulg", status=lambda t: dict(rc_signal_lost=t >= 59))
    assert "RC signal lost" not in titles(run(p))


@pytest.mark.parametrize("release, code, reason", [
    (V1_14, 9, "kill switch"),          # tables up to 1.17
    (0x011100FF, 9, "kill switch"),     # 1.17.0 still has the old numbering
    (0x011200FF, 8, "kill switch"),     # renumbered in 1.18
    (V1_14, 11, "failure detector"),
])
def test_forced_disarm_reason_follows_the_release(tmp_path, release, code, reason):
    p = flight(tmp_path / "kill.ulg", landing=None, disarm=30.0, release=release,
               status=lambda t: dict(latest_disarming_reason=code if t >= 30 else 0))
    r = run(p, "critical")
    f = next(f for f in r["findings"] if f["category"] == "disarm")
    assert f["title"] == "Disarmed while airborne" and f["t"] == 30
    assert f"PX4's disarm reason: {reason}" in f["detail"]


def test_unknown_release_does_not_guess_the_disarm_reason():
    name, forced = px4.disarm_reason(8, None)
    assert "or" in name and forced is False
    assert px4.disarm_reason(8, (1, 17, 0, "release")) == ("auto-disarm before takeoff", False)
    assert px4.disarm_reason(8, (1, 18, 0, "release")) == ("kill switch", True)
    name, forced = px4.disarm_reason(8, (1, 17, 0, "dev"))
    assert "development build" in name and forced is False


def test_failure_detector_edges_are_grouped(tmp_path):
    p = flight(tmp_path / "fd.ulg",
               status=lambda t: dict(failure_detector_status=1 if (10 <= t < 11 or 20 <= t < 21 or 30 <= t < 31) else 0))
    r = run(p, "critical")
    f = next(f for f in r["findings"] if f["category"] == "failure detector")
    assert f["title"] == "Failure detector: roll" and f["count"] == 3
    assert f["times"] == [10, 20, 30]


def test_failure_detector_bits_follow_the_release():
    assert px4.failure_bits(1 << 5, (1, 13, 0, "release")) == ["high wind"]
    assert px4.failure_bits(1 << 5, (1, 14, 0, "release")) == ["battery"]
    assert "bit 5" in px4.failure_bits(1 << 5, None)[0]


def test_one_motor_saturated_but_not_all(tmp_path):
    def one(t, air):
        if air and 20 <= t < 23:
            return {"control": [1.0, 0.5, 0.5, 0.5] + [math.nan] * 8}

    def all_(t, air):
        if air and 20 <= t < 23:
            return {"control": [1.0] * 4 + [math.nan] * 8}
    r = run(flight(tmp_path / "one.ulg", motors=one))
    assert titles(r, "warning") == ["Motor 1 saturated at maximum"]
    r = run(flight(tmp_path / "all.ulg", motors=all_))
    assert titles(r, "warning") == [] and "All motors at maximum" in titles(r, "info")


def test_motor_check_skips_vtol(tmp_path):
    p = flight(tmp_path / "vtol.ulg", status=lambda t: dict(is_vtol=True),
               motors=lambda t, air: {"control": [1.0, 0.2, 0.2, 0.2] + [math.nan] * 8} if air else None)
    r = run(p)
    assert "motors" in r["skipped_checks"] and not any(f["category"] == "motors" for f in r["findings"])


def test_battery_warning_edges(tmp_path):
    w = Writer()
    w.info("ver_sw_release", V1_14)
    for name, fields in (("vehicle_status", [("uint8_t", "arming_state"), ("uint8_t", "vehicle_type")]),
                         ("battery_status", [("float", "voltage_v"), ("uint8_t", "warning")])):
        w.topic(name, fields)
    for t in frange(0, 20, 0.5):
        w.data("vehicle_status", t, arming_state=2, vehicle_type=1)
        w.data("battery_status", t, voltage_v=15.0, warning=0 if t < 10 else (1 if t < 15 else 2))
    r = run(w.save(tmp_path / "bat2.ulg"))
    assert [f["title"] for f in r["findings"] if f["category"] == "battery" and f["severity"] != "info"] == [
        "Battery warning: low", "Battery warning: critical"]


def test_attitude_beyond_the_failure_detector_limit(tmp_path):
    w_roll = math.radians(70)
    q = [math.cos(w_roll / 2), math.sin(w_roll / 2), 0.0, 0.0]
    p = flight(tmp_path / "flip.ulg", att=lambda t: q if 30 <= t < 32 else None)
    r = run(p, "critical")
    f = next(f for f in r["findings"] if f["category"] == "attitude")
    assert f["title"] == "Roll beyond 60°" and f["basis"] == "px4-param"


def test_free_fall_and_messages(tmp_path):
    def extra(w, t):
        if abs(t - 40) < 1e-9:
            w.log(t, 2, "Critical failure detected: lockdown")
            w.log(t, 3, "[logger] Failed to register ULog file to the hardfault handler (-2)")
    p = flight(tmp_path / "ff.ulg", extra=extra, land=lambda t: dict(freefall=40 <= t < 41))
    r = run(p)
    ff = next(f for f in r["findings"] if f["category"] == "free fall")
    assert ff["t"] == 40 and ff["until_t"] == 41 and ff["severity"] == "critical"
    msgs = {f["title"]: f["severity"] for f in r["findings"] if f["category"] == "logged message"}
    assert msgs["PX4 logged critical: Critical failure detected: lockdown"] == "critical"
    assert msgs["PX4 logged error: [logger] Failed to register ULog file to the hardfault handler (-2)"] == "info"


def test_truncated_log_still_checks(tmp_path):
    p = flight(tmp_path / "cut.ulg", landing=None, disarm=None)
    data = open(p, "rb").read()
    open(p, "wb").write(data[:-7])
    r = run(p, "critical")
    end = next(f for f in r["findings"] if f["category"] == "log end")
    assert "cut short" in end["detail"]


def test_skipped_checks_say_why(tmp_path):
    w = Writer()
    w.topic("vehicle_status", [("uint8_t", "arming_state")])
    for t in frange(0, 5, 0.5):
        w.data("vehicle_status", t, arming_state=1)
    r = run(w.save(tmp_path / "bare.ulg"))
    assert r["findings"] == [] and len(r["skipped_checks"]) >= 8
    assert all(isinstance(v, str) and v for v in r["skipped_checks"].values())


def test_real_logs_run_every_check():
    from conftest import EVENTS, SMALL
    for p in (SMALL, EVENTS):
        r = run(p)
        assert r["duration_s"] > 0 and isinstance(r["findings"], list)


def test_helpers():
    import numpy as np
    assert checks._rising(np.array([True, True, False, True])).tolist() == [3]
    assert checks._rising(np.array([True])).tolist() == []
    assert checks._runs(np.array([0, 1, 1, 0, 1], dtype=bool)) == [(1, 2), (4, 4)]


def _tilted(t):
    if 30 <= t < 33:
        a = math.radians(35)
        return [math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]


def test_attitude_tracking_only_where_an_attitude_is_commanded(tmp_path):
    r = run(flight(tmp_path / "mc.ulg", att=_tilted))
    assert "Attitude did not follow its setpoint" in titles(r, "warning")
    r = run(flight(tmp_path / "acro.ulg", att=_tilted, status=lambda t: dict(nav_state=10)))
    assert "Attitude did not follow its setpoint" not in titles(r)
    r = run(flight(tmp_path / "vtol.ulg", att=_tilted, status=lambda t: dict(is_vtol=True)))
    assert "Attitude did not follow its setpoint" not in titles(r)


def test_nav_state_names_follow_the_release():
    assert px4.nav_state(8, (1, 13, 3, "release")) == "Land (engine failure)"
    assert px4.nav_state(8, (1, 18, 0, "release")) == "Altitude Cruise"
    assert px4.nav_state(8, (1, 17, 0, "release")) == "Altitude Cruise"
    assert px4.nav_state(8, (1, 16, 0, "release")) == "nav_state 8"
    assert px4.nav_state(8, (1, 15, 0, "release")) == "nav_state 8"
    assert px4.nav_state(6, None).startswith("nav_state 6 (")
    assert px4.nav_state(2, None) == "Position"


def test_tracking_error_wraps_and_reads_q_d(tmp_path):
    """1.16 logs carry only q_d; a yaw-free 179 deg vs -179 deg roll is 2 deg apart, not 358."""
    from ulogw import ATT, BATT, LAND, STATUS
    w = Writer()
    w.info("ver_sw_release", 0x011000FF).param("FD_FAIL_R", 0).param("FD_FAIL_P", 0).param("MAV_TYPE", 2)
    w.topic("vehicle_status", STATUS)
    w.topic("vehicle_land_detected", LAND)
    w.topic("vehicle_attitude", ATT)
    w.topic("vehicle_attitude_setpoint", [("float[4]", "q_d")])
    def q(deg):
        a = math.radians(deg)
        return [math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]
    for t in frange(0, 20, 0.1):
        w.data("vehicle_status", t, arming_state=2, nav_state=2, vehicle_type=1)
        w.data("vehicle_land_detected", t, landed=False)
        w.data("vehicle_attitude", t, q=q(179) if t < 10 else q(40))
        w.data("vehicle_attitude_setpoint", t, q_d=q(-179) if t < 10 else q(0))
    r = run(w.save(tmp_path / "wrap.ulg"))
    f = [f for f in r["findings"] if f["title"] == "Attitude did not follow its setpoint"]
    assert len(f) == 1 and f[0]["t"] >= 10 and "peak 40" in f[0]["detail"]


def test_unknown_vehicle_type_falls_back_to_system_type(tmp_path):
    p = flight(tmp_path / "sitl.ulg", status=lambda t: dict(vehicle_type=0),
               motors=lambda t, air: {"control": [1.0, 0.5, 0.5, 0.5] + [math.nan] * 8} if air and 20 <= t < 23 else None)
    r = run(p)
    assert "motors" not in r["skipped_checks"] and "Motor 1 saturated at maximum" in titles(r)


def _pwm_flight(path, params, instance=0, top=1949):
    """A 1.12-style log: actuator_outputs PWM on the given instance; motor 1 pinned at top."""
    from ulogw import LAND, STATUS
    w = Writer()
    w.info("ver_sw_release", 0x010C03FF).param("MAV_TYPE", 2)
    for k, v in params.items():
        w.param(k, v)
    w.topic("vehicle_status", STATUS)
    w.topic("vehicle_land_detected", LAND)
    if instance:
        w.topic("actuator_outputs", [("uint32_t", "noutputs"), ("float[16]", "output")], 0)
    w.topic("actuator_outputs", [("uint32_t", "noutputs"), ("float[16]", "output")], instance)
    for t in frange(0, 30, 0.1):
        air = 2 <= t < 28
        w.data("vehicle_status", t, arming_state=2, vehicle_type=1)
        w.data("vehicle_land_detected", t, landed=not air)
        out = [1500.0 + 10 * math.sin(t * 7 + k) for k in range(4)] + [0.0] * 12
        if 10 <= t < 13:
            out[0] = top
        if instance:
            w.data("actuator_outputs", t, 0, noutputs=0, output=[0.0] * 16)
        w.data("actuator_outputs", t, instance, noutputs=4, output=out)
    return w.save(path)


def test_pwm_range_from_pwm_main_max_and_second_instance(tmp_path):
    r = run(_pwm_flight(tmp_path / "a.ulg", {"PWM_MAIN_MAX": 1950, "PWM_MAIN_MIN": 1075}))
    f = [f for f in r["findings"] if f["category"] == "motors"]
    assert [x["title"] for x in f] == ["Motor 1 saturated at maximum"] and "PWM_MAIN_MIN/PWM_MAIN_MAX" in f[0]["source"]
    r = run(_pwm_flight(tmp_path / "b.ulg", {"PWM_MAIN_MAX": 1950, "PWM_MAIN_MIN": 1075}, instance=1))
    assert "Motor 1 saturated at maximum" in titles(r)
    r = run(_pwm_flight(tmp_path / "c.ulg", {"PWM_MAIN_MAX": 2000, "PWM_MAIN_MIN": 1000}))
    assert not any(f["category"] == "motors" for f in r["findings"])


def test_clipping_counted_from_imu_status_totals(tmp_path):
    def extra(w, t):
        if t == 0.0:
            w.topic("vehicle_imu_status", [("uint32_t[3]", "accel_clipping")])
        n = 0 if t < 20 else int((t - 20) * 100)
        w.data("vehicle_imu_status", t, accel_clipping=[0, 0, n])
    r = run(flight(tmp_path / "clip.ulg", extra=extra))
    f = next(f for f in r["findings"] if "clipping" in f["title"])
    # 10 per 0.1 s from t=20.1 until landing at 55
    assert 20.0 < f["t"] <= 20.15 and f["title"].endswith(": 3500 clip events")


def test_kill_switch_lockdown_is_reported_when_it_happens(tmp_path):
    def extra(w, t):
        if t == 0.0:
            w.topic("actuator_armed", [("bool", "armed"), ("bool", "lockdown"), ("bool", "manual_lockdown")])
        w.data("actuator_armed", t, armed=True, manual_lockdown=t >= 30)
    r = run(flight(tmp_path / "kill.ulg", landing=None, disarm=35.0, extra=extra), "critical")
    first = r["findings"][0]
    assert first["title"] == "Motors stopped by the kill switch" and first["t"] == 30


def test_fault_bits_are_named(tmp_path):
    def extra(w, t):
        if t == 0.0:
            w.topic("estimator_status", [("uint32_t", "filter_fault_flags")])
        w.data("estimator_status", t, filter_fault_flags=(1 << 17) if t >= 20 else 0)
    r = run(flight(tmp_path / "ekf.ulg", extra=extra))
    f = next(f for f in r["findings"] if f["category"] == "estimator")
    assert f["title"] == "EKF fault: delta-velocity clipping" and f["severity"] == "warning"


def test_fault_already_set_at_arming_is_reported(tmp_path):
    def extra(w, t):
        if t == 0.0:
            w.topic("estimator_status", [("uint32_t", "filter_fault_flags")])
        w.data("estimator_status", t, filter_fault_flags=1 if t >= 0.5 else 0)
    r = run(flight(tmp_path / "pre.ulg", extra=extra))
    f = next(f for f in r["findings"] if f["category"] == "estimator")
    assert f["t"] == 1 and f["title"] == "EKF fault: numerical error fusing magnetometer X"


def test_pwm_limits_by_era(tmp_path):
    # 1.13 without control allocation: PWM_MAIN_MAXn are inactive allocation parameters
    p = _pwm_flight(tmp_path / "a.ulg", {"PWM_MAIN_MAX": 1950, "PWM_MAIN_MIN": 1075, "PWM_MAIN_MAX1": 2000,
                                         "SYS_CTRL_ALLOC": 0})
    import struct as _s
    data = bytearray(open(p, "rb").read())
    i = data.index(_s.pack("<I", 0x010C03FF))
    data[i:i + 4] = _s.pack("<I", 0x010D03FF)   # make it 1.13.3
    open(p, "wb").write(bytes(data))
    assert "Motor 1 saturated at maximum" in titles(run(p))
    # 1.12: a per-channel maximum above 0 overrides the global one
    p = _pwm_flight(tmp_path / "b.ulg", {"PWM_MAIN_MAX": 2000, "PWM_MAIN_MIN": 1000, "PWM_MAIN_MAX1": 1950})
    assert "Motor 1 saturated at maximum" in titles(run(p))
