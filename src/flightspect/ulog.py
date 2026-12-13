"""Reading a PX4 ULog file through pyulog, within limits.

pyulog (PX4's own reader, BSD-3-Clause) parses the file. This module adds what an
agent-facing reader needs around it: a size limit, only the topics a request needs
loaded, pyulog's prints kept off stdout (an MCP stdio server's protocol stream), and
PX4 event messages decoded from the definitions embedded in the log, with the
decompression bounded and never a download of default definitions.
"""

from __future__ import annotations

import contextlib
import json
import lzma
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .paths import FlightSpectError, os_reason, text

MAX_FILE_BYTES = 2 * 1024 ** 3        # larger logs are refused
MAX_EVENT_METADATA_BYTES = 32 * 1024 ** 2  # embedded event definitions, after decompression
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


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(_Discard()):  # type: ignore[type-var]
        yield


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
               truncated=_cut_off(path, size))


def _cut_off(path: str, size: int) -> bool:
    """Whether the last message is cut short (the logger stopped mid-write, as in a crash).

    Walks the 3-byte message headers through the file a chunk at a time. A file with
    appended data or damage in the middle is not judged (False).
    """
    chunk = 1 << 20
    try:
        with open(path, "rb") as f:
            head = f.read(16)
            if len(head) < 16 or head[:7] != b"ULog\x01\x12\x35":
                return False
            pos = 16
            buf = b""
            buf_at = pos   # file offset of buf[0]
            while True:
                rel = pos - buf_at
                if rel + 3 > len(buf):
                    f.seek(pos)
                    buf = f.read(chunk)
                    buf_at = pos
                    rel = 0
                    if len(buf) == 0:
                        return False          # ended exactly at a message boundary
                    if len(buf) < 3:
                        return True           # a header cut short
                n = buf[rel] | (buf[rel + 1] << 8)
                kind = buf[rel + 2]
                if kind == 0x42 and pos == 16:   # 'B' flag bits: appended data?
                    if rel + 3 + 40 <= len(buf) and buf[rel + 3 + 8] & 1:
                        return False
                if not (0x41 <= kind <= 0x5A):    # not 'A'..'Z': damage, not judged
                    return False
                if pos + 3 + n > size:
                    return True
                pos += 3 + n
    except OSError:
        return False
