"""Files built to exhaust memory or time, break the JSON contract, or trick the path checks."""

import json
import lzma
import os
import struct
import subprocess
import sys
import threading

import pytest

from flightspect import checks, core, tools, ulog
from flightspect.paths import FlightSpectError
from conftest import SMALL
from ulogw import Writer, _msg, flight, frange


def call(name, **a):
    return tools.call(name, a)


def test_nested_formats_that_multiply_are_refused(tmp_path):
    """153 bytes that would make pyulog build a 60000 x N field layout."""
    w = Writer()
    w.defs += _msg(b"F", b"inner:uint8_t[60000] a;")
    w.defs += _msg(b"F", b"vehicle_status:uint64_t timestamp;inner[2000] b;")
    w.body += _msg(b"A", struct.pack("<BH", 0, 0) + b"vehicle_status")
    p = w.save(tmp_path / "nest.ulg")
    for name in ("ulog_info", "ulog_check"):
        with pytest.raises(FlightSpectError, match="expands to more than"):
            call(name, path=p)


def test_self_referencing_format_is_refused(tmp_path):
    w = Writer()
    w.defs += _msg(b"F", b"loop:uint64_t timestamp;loop[2] x;")
    with pytest.raises(FlightSpectError, match="expands to more than"):
        call("ulog_info", path=w.save(tmp_path / "loop.ulg"))


@pytest.mark.parametrize("record, what", [
    (_msg(b"Z", b""), "unknown types"),
    (_msg(b"O", struct.pack("<H", 1)), "dropout"),
    (_msg(b"D", struct.pack("<H", 77) + bytes(8)), "without a subscription"),
])
def test_floods_of_records_pyulog_handles_one_by_one_are_refused(tmp_path, record, what):
    w = Writer()
    w.topic("vehicle_status", [("uint8_t", "arming_state")])
    w.data("vehicle_status", 0.0)
    limit = ulog.MAX_ODD_RECORDS if what != "dropout" else ulog._ODD_LIMITS["logger dropout records"]
    w.body += record * (limit + 1)
    with pytest.raises(FlightSpectError, match=what):
        call("ulog_read", path=w.save(tmp_path / "flood.ulg"), topic="vehicle_status")


def _with_event_metadata(path, raw_json: bytes):
    w = Writer()
    w.info("metadata_events_sha256", "0" * 64)
    blob = lzma.compress(raw_json, format=lzma.FORMAT_XZ)
    key = b"uint8_t[%d] metadata_events" % len(blob)
    w.defs += _msg(b"M", bytes([0, len(key)]) + key + blob)
    w.topic("event", [("uint32_t", "id"), ("uint16_t", "event_sequence"), ("uint8_t[25]", "arguments"),
                      ("uint8_t", "log_levels")])
    w.data("event", 1.0, id=1, log_levels=0x44)
    return w.save(path)


def test_event_metadata_bomb_is_not_parsed(tmp_path, monkeypatch):
    seen = []
    real = json.loads
    monkeypatch.setattr(ulog.json, "loads", lambda raw, *a, **k: seen.append(len(raw)) or real(raw, *a, **k))
    p = _with_event_metadata(tmp_path / "bomb.ulg", b"[" + b"[],"  * 1_200_000 + b"[]]")
    r = call("ulog_info", path=p)
    assert seen == [] and r["messages"]["counts"]


def test_non_finite_info_values_keep_the_contract(tmp_path):
    w = Writer()
    w.info("sys_name", float("nan")).info("ver_hw", float("inf"))
    w.topic("vehicle_status", [("uint8_t", "arming_state")])
    w.data("vehicle_status", 0.0)
    r = call("ulog_info", path=w.save(tmp_path / "nan.ulg"))
    assert r["system"]["system"] is None and r["system"]["hardware"] is None
    json.dumps(r, allow_nan=False)


def test_errors_are_size_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_fields", lambda *a: (_ for _ in ()).throw(FlightSpectError("x" * 100_000)))
    with pytest.raises(FlightSpectError) as e:
        call("ulog_read", path=SMALL, topic="vehicle_attitude")
    assert len(str(e.value)) < tools.MAX_ERROR_CHARS + 100


def test_check_stays_usable_with_thousands_of_distinct_errors(tmp_path):
    def extra(w, t):
        if t < 30:
            w.log(t, 3, f"Sensor fault #{int(t * 10)} " + "y" * 500)
    r = call("ulog_check", path=flight(tmp_path / "errs.ulg", extra=extra), severity="info")
    msgs = [f for f in r["findings"] if f["category"] == "logged message"]
    assert len(msgs) == checks.MAX_MESSAGE_FINDINGS + 1
    assert msgs[-1]["title"].endswith("more distinct logged messages not listed") or any(
        "more distinct" in f["title"] for f in msgs)
    assert all(len(f["title"]) < 400 for f in msgs)


@pytest.mark.skipif(os.name != "nt", reason="8.3 short names and streams are Windows features")
def test_short_name_cannot_hide_another_suffix(tmp_path):
    victim = tmp_path / "notes.csvbackup"
    victim.write_text("keep")
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    ctypes.windll.kernel32.GetShortPathNameW(str(victim), buf, 1024)
    short = buf.value
    if not short or short.lower() == str(victim).lower() or not short.upper().endswith(".CSV"):
        pytest.skip("8.3 short names are off on this volume")
    with pytest.raises(FlightSpectError, match="another name for"):
        call("ulog_export", path=SMALL, out=short, topic="vehicle_attitude", overwrite=True)
    assert victim.read_text() == "keep"


@pytest.mark.skipif(os.name != "nt", reason="alternate data streams are an NTFS feature")
def test_alternate_data_streams_are_refused(tmp_path):
    with pytest.raises(FlightSpectError, match="alternate data streams"):
        call("ulog_export", path=SMALL, out=str(tmp_path / "flight.ulg:evil.csv"), topic="vehicle_attitude")


def _nested(w):
    w.defs += _msg(b"F", b"inner:uint8_t[60000] a;")
    w.defs += _msg(b"F", b"vehicle_status:uint64_t timestamp;inner[2000] b;")
    w.body += _msg(b"A", struct.pack("<BH", 0, 0) + b"vehicle_status")
    return w


def test_appended_data_flag_does_not_switch_off_the_scan(tmp_path):
    w = _nested(Writer())
    w.head[16 + 3 + 8] |= 1   # incompat_flags[0] bit 0: "appended data" (offsets left at zero)
    with pytest.raises(FlightSpectError, match="expands to more than"):
        call("ulog_info", path=w.save(tmp_path / "appended.ulg"))


def test_a_stray_byte_does_not_switch_off_the_flood_caps(tmp_path):
    w = Writer()
    w.topic("vehicle_status", [("uint8_t", "arming_state")])
    w.data("vehicle_status", 0.0)
    w.body += b"\x00" + _msg(b"Z", b"") * (ulog.MAX_ODD_RECORDS + 1)
    with pytest.raises(FlightSpectError, match="unknown types"):
        call("ulog_info", path=w.save(tmp_path / "stray.ulg"))


def test_too_much_damage_is_refused(tmp_path):
    w = Writer()
    w.topic("vehicle_status", [("uint8_t", "arming_state")])
    w.data("vehicle_status", 0.0)
    w.body += b"\x00" * (ulog.MAX_DAMAGED_BYTES + 10)
    with pytest.raises(FlightSpectError, match="MiB of it is not ULog"):
        call("ulog_info", path=w.save(tmp_path / "damage.ulg"))


def test_deep_nesting_cannot_hide_a_blow_up(tmp_path):
    # 5000 x 5000 split across the depth limit, reached through the topic first
    w = Writer()
    w.defs += _msg(b"F", b"vehicle_status:uint64_t timestamp;t0 z;")
    for k in range(31):
        w.defs += _msg(b"F", b"t%d:t%d y;" % (k, k + 1))
    w.defs += _msg(b"F", b"t31:mid[5000] x;")   # at depth 32: its children sit past the depth limit
    w.defs += _msg(b"F", b"mid:uint8_t[5000] a;")
    w.body += _msg(b"A", struct.pack("<BH", 0, 0) + b"vehicle_status")
    with pytest.raises(FlightSpectError, match="expands to more than"):
        call("ulog_info", path=w.save(tmp_path / "deep.ulg"))


def test_quiet_threads_are_silenced_and_others_are_not(capfd):
    """Deterministic: a parsing thread's prints vanish while another thread's print shows,
    two parsing threads overlap (no global lock), and stdout comes back afterwards."""
    original = sys.stdout
    inside = threading.Barrier(2)
    leave = threading.Event()

    def parser(tag):
        with ulog._quiet():
            print(f"pyulog noise {tag}")
            inside.wait(timeout=10)      # both threads are inside at once
            leave.wait(timeout=10)
            print(f"more noise {tag}")
    threads = [threading.Thread(target=parser, args=(k,)) for k in range(2)]
    for t in threads:
        t.start()
    import time
    for _ in range(200):
        if ulog._users == 2:
            break
        time.sleep(0.01)
    assert ulog._users == 2
    print("visible from the main thread")
    leave.set()
    for t in threads:
        t.join()
    out = capfd.readouterr().out
    assert "visible from the main thread" in out and "noise" not in out
    assert sys.stdout is original and ulog._users == 0


def test_concurrent_parses_never_print(tmp_path, capfd):
    """pyulog prints on odd files; the redirect must hold while another thread parses."""
    w = Writer()
    w.topic("vehicle_status", [("uint8_t", "arming_state")])
    for t in frange(0, 2, 0.1):
        w.data("vehicle_status", t)
    w.body += _msg(b"D", struct.pack("<H", 99) + bytes(8)) * 2000  # "no subscription found" prints
    noisy = w.save(tmp_path / "noisy.ulg")
    errors = []

    def work(p):
        try:
            for _ in range(5):
                call("ulog_info", path=p)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)
    threads = [threading.Thread(target=work, args=(p,)) for p in (noisy, SMALL, noisy, SMALL)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert capfd.readouterr().out == ""
    assert sys.stdout is not None and type(sys.stdout).__name__ != "_Discard"
