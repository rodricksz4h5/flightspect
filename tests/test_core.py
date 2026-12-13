"""info, stats, read and export against pyulog as the oracle; hostile and damaged files."""

import csv
import io
import json
import os
import random

import numpy as np
import pytest
from pyulog import ULog

from flightspect import core, tools, ulog
from flightspect.paths import FlightSpectError
from conftest import EVENTS, SMALL
from ulogw import Writer, flight, frange


def call(name, **a):
    return tools.call(name, a)


@pytest.fixture(scope="module")
def oracle():
    return ULog(SMALL)


# --- info --------------------------------------------------------------------------
def test_info_topics_match_pyulog(oracle):
    r = call("ulog_info", path=SMALL, limit=1000)
    want = {(d.name if d.multi_id == 0 else f"{d.name}:{d.multi_id}"): len(d.data["timestamp"])
            for d in oracle.data_list}
    got = {t["topic"]: t["samples"] for t in r["topics"]["items"]}
    assert got == want and r["topics"]["total"] == len(want)
    assert r["parameters"]["count"] == len(oracle.initial_parameters)
    assert r["duration_s"] == pytest.approx((oracle.last_timestamp - oracle.start_timestamp) / 1e6, abs=1e-3)


def test_info_paging_and_params(oracle):
    r = call("ulog_info", path=SMALL, limit=3, offset=2, params="mc_")
    assert len(r["topics"]["items"]) == 3 and r["topics"]["next_offset"] == 5
    m = r["parameters"]["matching"]
    assert m and all("MC_" in k for k in m)
    assert m == {k: pytest.approx(v) for k, v in oracle.initial_parameters.items() if "MC_" in k}


def test_events_are_decoded_offline():
    events = [m for m in ulog.open_log(EVENTS).messages() if m.source == "event"]
    assert events and all(not m.text.startswith(ulog.UNDEFINED_EVENT) for m in events)
    assert any("opening log file" in m.text for m in events)


def test_info_flights_and_modes(tmp_path):
    p = flight(tmp_path / "f.ulg", status=lambda t: dict(nav_state=5 if t >= 50 else 2))
    r = call("ulog_info", path=p)
    assert r["flights"] == [{"armed_t": 1, "disarmed_t": 58, "takeoff_t": 5, "landing_t": 55, "airborne_s": 50}]
    assert [m["mode"] for m in r["modes"]] == [core.px4.nav_state(2), core.px4.nav_state(5)]
    assert r["system"]["firmware"] == "1.14.0" and r["system"]["vehicle_type"] == "rotary wing"


# --- stats -------------------------------------------------------------------------
def test_stats_match_numpy(oracle):
    d = oracle.get_dataset("sensor_combined").data
    t = (d["timestamp"] - oracle.start_timestamp) / 1e6
    r = call("ulog_stats", path=SMALL, topics=["sensor_combined"], fields=["gyro_rad[0]"])
    f = r["topics"][0]["fields"]["gyro_rad[0]"]
    v = d["gyro_rad[0]"].astype(np.float64)
    assert f["count"] == len(v)
    assert f["min"]["value"] == pytest.approx(v.min(), rel=1e-6) and f["min"]["t"] == pytest.approx(t[v.argmin()], abs=1e-6)
    assert f["max"]["value"] == pytest.approx(v.max(), rel=1e-6)
    assert f["mean"] == pytest.approx(v.mean(), rel=1e-5) and f["std"] == pytest.approx(v.std(), rel=1e-5)


def test_stats_window_and_gaps(tmp_path):
    w = Writer()
    w.topic("sensor_baro", [("float", "pressure")])
    for t in frange(0, 10, 0.1):
        if not 4.0 < t < 6.0:
            w.data("sensor_baro", t, pressure=1000.0 + t)
    p = w.save(tmp_path / "gap.ulg")
    r = call("ulog_stats", path=p, topics=["sensor_baro"])["topics"][0]
    assert r["timing"]["gaps_over_5x_median"] == 1
    assert r["timing"]["largest_gaps"][0]["s"] == pytest.approx(2.0, abs=1e-6)
    r = call("ulog_stats", path=p, topics=["sensor_baro"], start_s=7, stop_s=8)["topics"][0]
    assert r["samples"] == 11 and r["fields"]["pressure"]["min"]["value"] == pytest.approx(1007)


def test_stats_and_read_name_instances(tmp_path):
    w = Writer()
    w.topic("sensor_accel", [("float", "x")], 0)
    w.topic("sensor_accel", [("float", "x")], 1)
    for t in frange(0, 1, 0.1):
        w.data("sensor_accel", t, 0, x=1.0)
        w.data("sensor_accel", t, 1, x=2.0)
    p = w.save(tmp_path / "multi.ulg")
    r = call("ulog_stats", path=p, topics=["sensor_accel", "sensor_accel:1"])
    assert [x["fields"]["x"]["max"]["value"] for x in r["topics"]] == [1, 2]
    with pytest.raises(FlightSpectError, match="instances present: sensor_accel, sensor_accel:1"):
        call("ulog_read", path=p, topic="sensor_accel:2")
    with pytest.raises(FlightSpectError, match="must be a number"):
        call("ulog_read", path=p, topic="sensor_accel:x")


# --- read --------------------------------------------------------------------------
def test_read_minmax_keeps_extremes(oracle):
    d = oracle.get_dataset("sensor_combined").data
    r = call("ulog_read", path=SMALL, topic="sensor_combined", fields=["gyro_rad[0]"], max_points=50)
    pts = r["fields"]["gyro_rad[0]"]
    assert r["reduced"] and len(pts) <= 50
    vals = [v for _, v in pts]
    assert min(vals) == pytest.approx(float(d["gyro_rad[0]"].min()), rel=1e-6)
    assert max(vals) == pytest.approx(float(d["gyro_rad[0]"].max()), rel=1e-6)
    ts = [t for t, _ in pts]
    assert ts == sorted(ts)


def test_read_decimate_and_short(tmp_path):
    r = call("ulog_read", path=SMALL, topic="vehicle_attitude", fields=["q[0]"], max_points=10, mode="decimate")
    assert len(r["fields"]["q[0]"]) == 10
    p = flight(tmp_path / "f.ulg")
    r = call("ulog_read", path=p, topic="battery_status", fields=["voltage_v"], start_s=10, stop_s=10.5)
    assert r["reduced"] is False and [t for t, _ in r["fields"]["voltage_v"]] == [10, 10.1, 10.2, 10.3, 10.4, 10.5]


def test_read_refuses_bad_requests():
    with pytest.raises(FlightSpectError, match="no field 'nope'"):
        call("ulog_read", path=SMALL, topic="vehicle_attitude", fields=["nope"])
    with pytest.raises(FlightSpectError, match="max_points"):
        call("ulog_read", path=SMALL, topic="vehicle_attitude", max_points=5)
    with pytest.raises(FlightSpectError, match="stop_s is before start_s"):
        call("ulog_read", path=SMALL, topic="vehicle_attitude", start_s=5, stop_s=1)
    with pytest.raises(FlightSpectError, match="not in the log"):
        call("ulog_read", path=SMALL, topic="no_such_topic")


# --- export ------------------------------------------------------------------------
def test_export_rows_match_pyulog(oracle, tmp_path):
    out = str(tmp_path / "att.csv")
    r = call("ulog_export", path=SMALL, out=out, topic="vehicle_attitude", fields=["q[0]", "q[3]"])
    d = oracle.get_dataset("vehicle_attitude").data
    assert r["rows"] == len(d["timestamp"]) and r["columns"] == 4
    rows = list(csv.reader(open(out, newline="", encoding="utf-8")))
    assert rows[0] == ["t_s", "timestamp_us", "q[0]", "q[3]"]
    assert int(rows[1][1]) == int(d["timestamp"][0])
    assert float(rows[-1][3]) == pytest.approx(float(d["q[3]"][-1]), rel=1e-6)
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".flightspect-")]


def test_export_never_replaces_without_overwrite(tmp_path):
    out = tmp_path / "x.csv"
    out.write_text("keep")
    with pytest.raises(FlightSpectError, match="exists"):
        call("ulog_export", path=SMALL, out=str(out), topic="vehicle_attitude")
    assert out.read_text() == "keep"
    r = call("ulog_export", path=SMALL, out=str(out), topic="vehicle_attitude", overwrite=True, max_rows=5)
    assert r["rows"] == 5 and r["stopped_at"].startswith("max_rows")


def test_export_refuses_the_log_and_odd_suffixes(tmp_path):
    with pytest.raises(FlightSpectError, match="must end in"):
        call("ulog_export", path=SMALL, out=str(tmp_path / "x.ulg"), topic="vehicle_attitude")
    with pytest.raises(FlightSpectError, match="must end in"):
        call("ulog_export", path=SMALL, out=SMALL, topic="vehicle_attitude", overwrite=True)


def test_export_tsv(tmp_path):
    out = str(tmp_path / "x.tsv")
    call("ulog_export", path=SMALL, out=out, topic="vehicle_attitude", fields=["q[0]"], max_rows=2)
    assert open(out, encoding="utf-8").readline().rstrip("\n").split("\t") == ["t_s", "timestamp_us", "q[0]"]


# --- damaged and hostile files ----------------------------------------------------
def test_not_a_ulog(tmp_path):
    for name, data in (("empty.ulg", b""), ("text.ulg", b"hello world" * 100), ("magic.ulg", b"ULog\x01\x12\x35")):
        p = tmp_path / name
        p.write_bytes(data)
        with pytest.raises(FlightSpectError):
            call("ulog_info", path=str(p))


def test_wrong_suffix_and_missing(tmp_path):
    p = tmp_path / "log.bin"
    p.write_bytes(open(SMALL, "rb").read())
    with pytest.raises(FlightSpectError, match="must end in .ulg"):
        call("ulog_info", path=str(p))
    with pytest.raises(FlightSpectError, match="File not found"):
        call("ulog_info", path=str(tmp_path / "none.ulg"))


def test_truncation_at_any_point_is_handled(tmp_path):
    data = open(SMALL, "rb").read()
    rng = random.Random(1)
    cuts = sorted(rng.sample(range(16, len(data)), 25)) + [17, 40, 100, 1000]
    for cut in cuts:
        p = tmp_path / f"cut{cut}.ulg"
        p.write_bytes(data[:cut])
        for name in ("ulog_info", "ulog_check"):
            try:
                json.dumps(call(name, path=str(p)), allow_nan=False)
            except FlightSpectError as exc:
                assert "unexpectedly" not in str(exc), (cut, name, str(exc))


def test_corrupted_bytes_are_handled(tmp_path):
    data = bytearray(open(SMALL, "rb").read())
    rng = random.Random(2)
    for k in range(12):
        d = bytearray(data)
        for _ in range(50):
            d[rng.randrange(16, len(d))] = rng.randrange(256)
        p = tmp_path / f"bad{k}.ulg"
        p.write_bytes(bytes(d))
        for name in ("ulog_info", "ulog_check"):
            try:
                json.dumps(call(name, path=str(p)), allow_nan=False)
            except FlightSpectError as exc:
                assert "unexpectedly" not in str(exc), (k, name, str(exc))


def test_truncated_flag(tmp_path):
    data = open(SMALL, "rb").read()
    assert ulog.open_log(SMALL).truncated is False
    p = tmp_path / "cut.ulg"
    p.write_bytes(data[:-3])
    assert ulog.open_log(str(p)).truncated is True
    assert call("ulog_info", path=str(p))["file"]["truncated"] is True


def test_size_cap(monkeypatch):
    monkeypatch.setattr(ulog, "MAX_FILE_BYTES", 1000)
    with pytest.raises(FlightSpectError, match="GiB"):
        call("ulog_info", path=SMALL)


def test_event_metadata_is_bounded(monkeypatch):
    monkeypatch.setattr(ulog, "MAX_EVENT_METADATA_BYTES", 100)
    events = [m for m in ulog.open_log(EVENTS).messages() if m.source == "event"]
    assert events and all(m.text.startswith(ulog.UNDEFINED_EVENT) for m in events)
    r = call("ulog_check", path=EVENTS, severity="info")
    assert not any(ulog.UNDEFINED_EVENT in f["title"] for f in r["findings"])


def test_pyulog_prints_never_reach_stdout(tmp_path, capfd):
    data = open(SMALL, "rb").read()
    p = tmp_path / "cut.ulg"
    p.write_bytes(data[: len(data) // 2] + b"\x00" * 64 + data[len(data) // 2:])
    call("ulog_info", path=str(p))
    call("ulog_check", path=str(p))
    assert capfd.readouterr().out == ""
