"""Reading a PX4 ULog file through pyulog, within limits.

pyulog (PX4's own reader, BSD-3-Clause) parses the file. This module adds what an
agent-facing reader needs around it: a size limit, only the topics a request needs
loaded, pyulog's prints kept off stdout (an MCP stdio server's protocol stream), and
PX4 event messages decoded from the definitions embedded in the log, with the
decompression bounded and never a download of default definitions.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import json
import lzma
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .paths import FlightSpectError, os_reason, text

MAX_FILE_BYTES = 2 * 1024 ** 3        # larger logs are refused
MAX_EVENT_METADATA_BYTES = 4 * 1024 ** 2   # embedded event definitions, after decompression
MAX_EVENT_METADATA_NODES = 200_000         # JSON arrays and objects in them (PX4's own: about 10,000)
MAX_FORMAT_FIELDS = 20_000   # scalar fields one topic format may expand to (PX4's largest: a few hundred)
MAX_ODD_RECORDS = 100_000    # unknown-type or orphan-data records (pyulog warns on each)
MAX_DAMAGED_BYTES = 1024 ** 2  # bytes that are not a message (pyulog steps through them one by one)
_ODD_LIMITS = {"records of unknown types": MAX_ODD_RECORDS,
               "data records without a subscription": MAX_ODD_RECORDS,
               "logger dropout records": 1_000_000, "logged text messages": 1_000_000}
SUFFIXES = (".ulg",)
UNDEFINED_EVENT = "[event"  # text of an event the log carries no definition for

LEVELS = {0: "emergency", 1: "alert", 2: "critical", 3: "error", 4: "warning",
          5: "notice", 6: "info", 7: "debug"}


class _Discard:
    """A stdout that drops what pyulog prints and keeps nothing."""

    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        pass


class _ThreadQuiet:
    """Stands in for sys.stdout while any thread is parsing: drops what quiet threads print
    and passes everything else to the stdout it replaced."""

    def __init__(self, real: Any) -> None:
        self._real = real

    def write(self, s: str) -> int:
        if getattr(_STATE, "depth", 0):
            return len(s)
        return self._real.write(s)

    def flush(self) -> None:
        if not getattr(_STATE, "depth", 0):
            self._real.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


_STATE = threading.local()
_SWAP_LOCK = threading.Lock()   # held only to swap sys.stdout, never while parsing
_users = 0
_saved: Any = None


@contextlib.contextmanager
def _quiet():
    """Discard what pyulog prints in this thread. sys.stdout is process-wide, so it is
    swapped once for all parsing threads (counted) and restored when the last one ends;
    other threads keep printing through it, and parses run in parallel."""
    global _users, _saved
    with _SWAP_LOCK:
        if _users == 0:
            _saved = sys.stdout
            sys.stdout = _ThreadQuiet(_saved)
        _users += 1
    _STATE.depth = getattr(_STATE, "depth", 0) + 1
    try:
        yield
    finally:
        _STATE.depth -= 1
        with _SWAP_LOCK:
            _users -= 1
            if _users == 0:
                if isinstance(sys.stdout, _ThreadQuiet):
                    sys.stdout = _saved
                _saved = None


@dataclass
class Message:
    t_us: int
    level: str
    text: str
    source: str  # "log" (logged string) or "event" (PX4 event)


@dataclass
class Log:
    path: str
    size: int
    ulog: Any                       # pyulog.ULog
    start_us: int
    end_us: int
    loaded: Optional[Tuple[str, ...]]  # topics loaded, or None for all
    corrupt: bool
    truncated: bool
    _messages: Optional[List[Message]] = field(default=None, repr=False)

    # --- time ------------------------------------------------------------------
    def t(self, us: Any) -> Any:
        """Seconds from the start of the log."""
        return (np.asarray(us, dtype=np.float64) - self.start_us) / 1e6

    @property
    def duration_s(self) -> float:
        return max(0.0, (self.end_us - self.start_us) / 1e6)

    # --- metadata --------------------------------------------------------------
    @property
    def info(self) -> Dict[str, Any]:
        return self.ulog.msg_info_dict

    @property
    def params(self) -> Dict[str, Any]:
        return self.ulog.initial_parameters

    def param(self, name: str, default: Any = None) -> Any:
        return self.ulog.initial_parameters.get(name, default)

    @property
    def release(self) -> Optional[Tuple[int, int, int, str]]:
        """PX4 release from ver_sw_release (0xMMmmppTT), or None."""
        v = self.info.get("ver_sw_release")
        try:
            v = int(v)
        except (TypeError, ValueError):
            return None
        if v <= 0:
            return None
        major, minor, patch, kind = (v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF
        tag = "release" if kind == 0xFF else ("rc" if kind >= 0xC0 else ("beta" if kind >= 0x80 else
                                                                         ("alpha" if kind >= 0x40 else "dev")))
        return major, minor, patch, tag

    # --- data ------------------------------------------------------------------
    def topics(self) -> List[Any]:
        return list(self.ulog.data_list)

    def data(self, name: str, multi_id: int = 0) -> Optional[Dict[str, np.ndarray]]:
        """The fields of one topic instance, or None when it is not in the log."""
        for d in self.ulog.data_list:
            if d.name == name and d.multi_id == multi_id:
                return d.data
        return None

    def instances(self, name: str) -> List[Tuple[int, Dict[str, np.ndarray]]]:
        return sorted(((d.multi_id, d.data) for d in self.ulog.data_list if d.name == name),
                      key=lambda x: x[0])

    # --- messages --------------------------------------------------------------
    def messages(self) -> List[Message]:
        """Logged strings and decoded PX4 events, in time order."""
        if self._messages is None:
            logged = list(self.ulog.logged_messages)
            for tagged in (getattr(self.ulog, "logged_messages_tagged", None) or {}).values():
                logged.extend(tagged)
            out = [Message(int(m.timestamp), _level(m.log_level), str(m.message), "log") for m in logged]
            out += _events(self)
            out.sort(key=lambda m: m.t_us)
            self._messages = out
        return self._messages


def _level(raw: Any) -> str:
    try:
        lv = int(raw)
    except (TypeError, ValueError):
        return "unknown"
    # logged strings carry the level as an ASCII digit ('0'..'7'); pyulog keeps it as the byte value
    if 48 <= lv <= 55:
        lv -= 48
    return LEVELS.get(lv, "unknown")


def _bounded_lzma(data: bytes) -> Optional[bytes]:
    d = lzma.LZMADecompressor()
    try:
        out = d.decompress(data, max_length=MAX_EVENT_METADATA_BYTES + 1)
    except lzma.LZMAError:
        return None
    if len(out) > MAX_EVENT_METADATA_BYTES or not d.eof:
        return None
    return out


def _events(log: Log) -> List[Message]:
    """PX4 events (the 'event' topic), decoded with the definitions the log carries.

    A log without embedded definitions gets each event as its ID: the definitions are
    never downloaded.
    """
    ev = log.data("event")
    if ev is None or len(ev.get("id", ())) == 0:
        return []
    parser = None
    meta = log.ulog.msg_info_multiple_dict.get("metadata_events")
    if meta and "metadata_events_sha256" in log.info:
        raw = _bounded_lzma(b"".join(meta[0]))
        if raw is not None and raw.count(b"[") + raw.count(b"{") > MAX_EVENT_METADATA_NODES:
            raw = None  # json.loads would build millions of objects from a few MB
        if raw is not None:
            try:
                from pyulog.libevents_parse.parser import Parser
                parser = Parser()
                with _quiet():
                    parser.load_definitions(json.loads(raw))
                    parser.set_profile("dev")
            except Exception:
                parser = None
    out: List[Message] = []
    nargs = 0
    while f"arguments[{nargs}]" in ev:
        nargs += 1
    for i, event_id in enumerate(ev["id"]):
        level = (int(ev["log_levels"][i]) >> 4) & 0xF
        if level >= 8:
            continue
        msg = None
        if parser is not None:
            try:
                with _quiet():
                    parsed = parser.parse(int(event_id), bytes(int(ev[f"arguments[{k}]"][i]) & 0xFF
                                                               for k in range(nargs)))
                if parsed is not None:
                    if parsed.group() != "default":
                        continue
                    msg = parsed.message()
            except Exception:
                msg = None
        out.append(Message(int(ev["timestamp"][i]), LEVELS.get(level, "unknown"),
                           msg if msg is not None else f"{UNDEFINED_EVENT} {int(event_id)} without a definition in the log]",
                           "event"))
    return out


def open_log(path: str, topics: Optional[Iterable[str]] = None) -> Log:
    """Parse ``path``; with ``topics``, only those topics' data is loaded."""
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise FlightSpectError(f"Cannot access {text(path)}: {os_reason(exc)}") from None
    if size > MAX_FILE_BYTES:
        raise FlightSpectError(f"{text(path)} is {size / 1024 ** 3:.1f} GiB; logs up to "
                               f"{MAX_FILE_BYTES // 1024 ** 3} GiB are read")
    names = tuple(sorted(set(topics))) if topics is not None else None
    scan = _scan(path, size)
    if scan.refusal:
        raise FlightSpectError(f"{text(path)} is refused: {scan.refusal}")
    try:
        from pyulog import ULog
    except ImportError:  # pragma: no cover - a dependency
        raise FlightSpectError("pyulog is not installed") from None
    try:
        from pyulog import ULogException  # pyulog 1.4 and later
    except ImportError:
        ULogException = NotImplementedError  # earlier releases raise TypeError, ValueError or this
    try:
        with _quiet():
            u = ULog(path, list(names) if names is not None else None, True)
    except ULogException as exc:
        raise FlightSpectError(f"{text(path)} is not a readable ULog file ({text(exc)})") from None
    except MemoryError:
        raise
    except TypeError as exc:  # pyulog before 1.4: an invalid header
        raise FlightSpectError(f"{text(path)} is not a readable ULog file ({text(exc)})") from None
    except Exception as exc:  # anything else pyulog raises on a damaged file (struct.error, IndexError, ...)
        raise FlightSpectError(f"{text(path)} could not be read as a ULog file ({type(exc).__name__})") from None
    start = int(u.start_timestamp)
    end = int(u.last_timestamp)
    return Log(path=path, size=size, ulog=u, start_us=start, end_us=max(end, start), loaded=names,
               corrupt=bool(getattr(u, "file_corruption", False)),
               truncated=scan.truncated)


@dataclass
class _Scan:
    truncated: bool = False
    refusal: Optional[str] = None


_KNOWN = frozenset(b"BFIMPQARDLCSO")
_PRIMITIVE = {"int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
              "float", "double", "bool", "char"}


def _format_fields(formats: Dict[str, List[Tuple[str, int]]]) -> Tuple[Optional[str], int]:
    """The format that expands to the most scalar fields (nested types multiply)."""
    memo: Dict[str, int] = {}

    def count(name: str, depth: int) -> int:
        if name in memo:
            return memo[name]
        if name not in formats:
            return 1
        if depth > 32:
            return MAX_FORMAT_FIELDS + 1  # deeper nesting than any PX4 topic: too many
        memo[name] = MAX_FORMAT_FIELDS + 1  # a cycle counts as too many
        total = 0
        for base, n in formats[name]:
            total += n * (1 if base in _PRIMITIVE else count(base, depth + 1))
            if total > MAX_FORMAT_FIELDS:
                break
        memo[name] = total
        return total
    worst, most = None, 0
    for name in formats:
        c = count(name, 0)
        if c > most:
            worst, most = name, c
    return worst, most


def _parse_format(body: bytes) -> Optional[Tuple[str, List[Tuple[str, int]]]]:
    try:
        textual = body.decode("ascii")
    except UnicodeDecodeError:
        return None
    name, _, rest = textual.partition(":")
    fields = []
    for item in rest.split(";"):
        item = item.strip()
        if not item:
            continue
        typ = item.split(" ", 1)[0]
        base, _, arr = typ.partition("[")
        n = 1
        if arr:
            try:
                n = max(1, int(arr.rstrip("]")))
            except ValueError:
                n = 1
        fields.append((base, n))
    return name, fields


def _scan(path: str, size: int) -> _Scan:
    """One pass over the 3-byte message headers before pyulog reads the file.

    Refuses what would make pyulog take unbounded memory or time: topic formats that expand
    past MAX_FORMAT_FIELDS through nested types, more records of one kind than _ODD_LIMITS
    allows (kinds pyulog handles one by one in Python), and more than MAX_DAMAGED_BYTES of
    bytes that are not a message (pyulog steps through those one byte at a time, as this
    scan does). Also tells whether the last message is cut short (the logger stopped
    mid-write, as in a crash); a file with appended data or damage is not judged on that.
    """
    chunk = 1 << 20
    out = _Scan()
    formats: Dict[str, List[Tuple[str, int]]] = {}
    subscribed = set()
    unknown = orphan = drops = texts = damaged = 0
    judge = True          # whether the truncation verdict means anything
    definitions = True    # pyulog reads formats only before the first subscription or text
    try:
        with open(path, "rb") as f:
            head = f.read(16)
            if len(head) < 16 or head[:7] != b"ULog\x01\x12\x35":
                return out
            pos = 16
            buf = b""
            buf_at = pos   # file offset of buf[0]
            buf_len = 0
            while True:
                rel = pos - buf_at
                if rel + 5 > buf_len:     # a header and a data record's msg_id
                    f.seek(pos)
                    buf = f.read(chunk)
                    buf_at = pos
                    buf_len = len(buf)
                    rel = 0
                    if buf_len == 0:
                        break                 # ended exactly at a message boundary
                    if buf_len < 3:
                        out.truncated = judge  # a header cut short
                        break
                kind = buf[rel + 2]
                if not 0x41 <= kind <= 0x5A:  # not 'A'..'Z': damage
                    judge = False
                    damaged += 1
                    if damaged > MAX_DAMAGED_BYTES:
                        out.refusal = (f"more than {MAX_DAMAGED_BYTES // 1024 ** 2} MiB of it is not ULog "
                                       "messages")
                        return out
                    pos += 1
                    continue
                n = buf[rel] | (buf[rel + 1] << 8)
                if pos + 3 + n > size:
                    out.truncated = judge
                    break
                if kind == 0x44:              # 'D' data: the commonest record, kept cheap
                    if rel + 5 <= buf_len and (buf[rel + 3] | (buf[rel + 4] << 8)) not in subscribed:
                        orphan += 1
                    definitions = False
                elif kind in (0x46, 0x41, 0x42):
                    if rel + 3 + n > buf_len:
                        f.seek(pos)           # the body runs past the buffer: refill
                        buf = f.read(chunk)
                        buf_at = pos
                        buf_len = len(buf)
                        rel = 0
                    body = buf[rel + 3:rel + 3 + n]
                    if kind == 0x46:
                        if definitions:
                            parsed = _parse_format(body)
                            if parsed:
                                formats[parsed[0]] = parsed[1]
                    elif kind == 0x41:
                        definitions = False
                        if len(body) >= 3:
                            subscribed.add(body[1] | (body[2] << 8))
                    elif pos == 16 and len(body) >= 9 and body[8] & 1:
                        judge = False         # appended data: keep counting, do not judge the end
                elif kind == 0x4F:
                    drops += 1
                elif kind == 0x4C or kind == 0x43:
                    texts += 1
                    definitions = False
                elif kind not in _KNOWN:
                    unknown += 1
                pos += 3 + n
    except OSError:
        return out
    worst, most = _format_fields(formats)
    if most > MAX_FORMAT_FIELDS:
        out.refusal = (f"topic format {text(worst)!r} expands to more than {MAX_FORMAT_FIELDS:,} fields "
                       "(PX4's largest have a few hundred)")
        return out
    for what, count in (("records of unknown types", unknown), ("data records without a subscription", orphan),
                        ("logger dropout records", drops), ("logged text messages", texts)):
        if count > _ODD_LIMITS[what]:
            out.refusal = (f"it holds more than {_ODD_LIMITS[what]:,} {what} (a PX4 log has at most "
                           "thousands)")
            return out
    return out
