"""A minimal ULog writer for tests: builds flights with known events, parsed back by pyulog.

Format: https://docs.px4.io/main/en/dev_log/ulog_file_format.html
"""

from __future__ import annotations

import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MAGIC = b"ULog\x01\x12\x35"
_TYPES = {"uint8_t": "B", "int8_t": "b", "bool": "?", "uint16_t": "H", "int16_t": "h", "uint32_t": "I",
          "int32_t": "i", "uint64_t": "Q", "int64_t": "q", "float": "f", "double": "d", "char": "c"}


def _msg(kind: bytes, body: bytes) -> bytes:
    return struct.pack("<HB", len(body), kind[0]) + body


class Topic:
    def __init__(self, name: str, fields: Sequence[Tuple[str, str]]):
        """fields: (type, name) after the timestamp; type may be an array, e.g. float[4]."""
        self.name = name
        self.fields = [("uint64_t", "timestamp")] + list(fields)
        fmt = "<"
        self.names: List[Tuple[str, int]] = []
        for typ, fname in self.fields:
            base, _, n = typ.partition("[")
            count = int(n[:-1]) if n else 1
            fmt += (str(count) if count > 1 else "") + _TYPES[base]
            self.names.append((fname, count))
        self.struct = struct.Struct(fmt)

    def format(self) -> bytes:
        return f"{self.name}:" .encode() + b"".join(f"{t} {n};".encode() for t, n in self.fields)

    def pack(self, values: Dict[str, object]) -> bytes:
        flat: List[object] = []
        for fname, count in self.names:
            v = values.get(fname, 0)
            if count > 1:
                v = list(v) if isinstance(v, (list, tuple)) else [v] * count
                flat.extend(v)
            else:
                flat.append(v)
        return self.struct.pack(*flat)


class Writer:
    def __init__(self, start_us: int = 1_000_000):
        self.start_us = start_us
        self.head = bytearray(MAGIC + b"\x01" + struct.pack("<Q", start_us))
        self.head += _msg(b"B", bytes(8) + bytes(8) + bytes(24))
        self.defs = bytearray()
        self.body = bytearray()
        self.topics: Dict[Tuple[str, int], Tuple[Topic, int]] = {}
        self.formats: Dict[str, Topic] = {}
        self.next_id = 0

    def info(self, key: str, value) -> "Writer":
        if isinstance(value, str):
            typ, raw = f"char[{len(value)}]", value.encode()
        elif isinstance(value, float):
            typ, raw = "float", struct.pack("<f", value)
        else:
            typ, raw = "uint32_t", struct.pack("<I", value)
        k = f"{typ} {key}".encode()
        self.defs += _msg(b"I", bytes([len(k)]) + k + raw)
        return self

    def param(self, name: str, value) -> "Writer":
        typ, raw = ("float", struct.pack("<f", value)) if isinstance(value, float) else ("int32_t", struct.pack("<i", value))
        k = f"{typ} {name}".encode()
        self.defs += _msg(b"P", bytes([len(k)]) + k + raw)
        return self

    def topic(self, name: str, fields: Sequence[Tuple[str, str]], multi_id: int = 0) -> Topic:
        if name not in self.formats:
            t = Topic(name, fields)
            self.formats[name] = t
            self.defs += _msg(b"F", t.format())
        t = self.formats[name]
        msg_id = self.next_id
        self.next_id += 1
        self.topics[(name, multi_id)] = (t, msg_id)
        self.body += _msg(b"A", struct.pack("<BH", multi_id, msg_id) + name.encode())
        return t

    def data(self, name: str, t_s: float, multi_id: int = 0, **values) -> "Writer":
        t, msg_id = self.topics[(name, multi_id)]
        values["timestamp"] = self.start_us + int(round(t_s * 1e6))
        self.body += _msg(b"D", struct.pack("<H", msg_id) + t.pack(values))
        return self

    def series(self, name: str, times: Iterable[float], multi_id: int = 0, **columns) -> "Writer":
        """columns: a value, or a function of t, per field."""
        for t in times:
            self.data(name, t, multi_id, **{k: (v(t) if callable(v) else v) for k, v in columns.items()})
        return self

    def log(self, t_s: float, level: int, text: str) -> "Writer":
        ts = self.start_us + int(round(t_s * 1e6))
        self.body += _msg(b"L", bytes([ord("0") + level]) + struct.pack("<Q", ts) + text.encode())
        return self

    def dropout(self, ms: int) -> "Writer":
        self.body += _msg(b"O", struct.pack("<H", ms))
        return self

    def bytes(self) -> bytes:
        return bytes(self.head + self.defs + self.body)

    def save(self, path) -> str:
        with open(path, "wb") as f:
            f.write(self.bytes())
        return str(path)


def frange(a: float, b: float, step: float) -> List[float]:
    n = int(round((b - a) / step))
    return [a + i * step for i in range(n + 1)]


# PX4 1.14.0 release: 0x010E00FF (major 1, minor 14, patch 0, type 0xFF = release)
V1_14 = 0x010E00FF
V1_11 = 0x010B00FF

STATUS = [("uint8_t", "arming_state"), ("uint8_t", "nav_state"), ("uint8_t", "vehicle_type"),
          ("bool", "is_vtol"), ("bool", "failsafe"), ("bool", "rc_signal_lost"), ("bool", "data_link_lost"),
          ("uint16_t", "failure_detector_status"), ("uint8_t", "latest_disarming_reason")]
LAND = [("bool", "landed"), ("bool", "freefall")]
ATT = [("float[4]", "q")]
ATT_SP = [("float", "roll_body"), ("float", "pitch_body"), ("float", "yaw_body")]
BATT = [("float", "voltage_v"), ("float", "remaining"), ("uint8_t", "warning"), ("uint8_t", "id")]
MOTORS = [("float[12]", "control")]
LOCAL = [("float", "z"), ("float", "vz")]


def flight(path, *, duration=60.0, takeoff=5.0, landing: Optional[float] = 55.0, disarm: Optional[float] = 58.0,
           release=V1_14, rate=10.0, status=None, extra=None, end_logged: Optional[float] = None,
           motors=None, rotors=4, land=None, att=None) -> str:
    """A quadcopter flight: armed from t=1, airborne from takeoff to landing (None: never lands),
    disarmed at disarm (None: never). status/extra/motors are callables(t) overriding values."""
    w = Writer()
    w.info("sys_name", "PX4").info("ver_hw", "TEST_BOARD").info("ver_sw_release", release)
    w.param("FD_FAIL_R", 60).param("FD_FAIL_P", 60).param("MAV_TYPE", 2).param("CA_ROTOR_COUNT", rotors)
    for name, fields in (("vehicle_status", STATUS), ("vehicle_land_detected", LAND),
                         ("vehicle_attitude", ATT), ("vehicle_attitude_setpoint", ATT_SP),
                         ("battery_status", BATT), ("actuator_motors", MOTORS),
                         ("vehicle_local_position", LOCAL)):
        w.topic(name, fields)
    end = end_logged if end_logged is not None else duration
    for t in frange(0.0, end, 1.0 / rate):
        armed = t >= 1.0 and (disarm is None or t < disarm)
        air = armed and t >= takeoff and (landing is None or t < landing)
        s = dict(arming_state=2 if armed else 1, nav_state=2, vehicle_type=1)
        if status:
            s.update(status(t) or {})
        w.data("vehicle_status", t, **s)
        w.data("vehicle_land_detected", t, landed=not air, **((land(t) or {}) if land else {}))
        w.data("vehicle_attitude", t, q=(att(t) if att else None) or [1.0, 0.0, 0.0, 0.0])
        w.data("vehicle_attitude_setpoint", t)
        w.data("battery_status", t, voltage_v=16.0 - t * 0.01, remaining=0.9)
        m = {"control": [0.5 if air else 0.0] * rotors + [float("nan")] * (12 - rotors)}
        if motors:
            m.update(motors(t, air) or {})
        w.data("actuator_motors", t, **m)
        w.data("vehicle_local_position", t, z=-10.0 if air else 0.0, vz=0.0)
        if extra:
            extra(w, t)
    return w.save(path)
