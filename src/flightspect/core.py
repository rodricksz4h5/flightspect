"""What the tools return: info, check, stats, read and export over a PX4 ULog file.

Times are seconds from the start of the log (``t``). Topics are named as PX4 names
them; a second instance of a topic is ``name:1``. Fields are named as pyulog names
them (``xyz[0]``).
"""

from __future__ import annotations

import csv
import datetime as _dt
import math
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import checks, px4
from .paths import FlightSpectError, admit_input, admit_output, os_reason, text
from .ulog import SUFFIXES, Log, open_log

MAX_RESULT_CHARS = 1_000_000
DEFAULT_PAGE = 100
MAX_PAGE = 1000
MAX_MODES = 200
MAX_MESSAGES = 200
DEFAULT_MESSAGES = 50
MAX_PARAMS = 500
MAX_TOPICS_PER_CALL = 20
MAX_FIELDS = 64
DEFAULT_POINTS = 500
MIN_POINTS = 10
MAX_POINTS = 5000
POINT_BUDGET = 8000
MAX_GAPS = 10
DEFAULT_EXPORT_ROWS = 1_000_000
MAX_EXPORT_ROWS = 10_000_000
EXPORT_SECONDS = 600.0
MAX_EXPORT_BYTES = 4 * 1024 ** 3


def _r(x: Any, nd: Optional[int] = None) -> Any:
    """A JSON number: ``nd`` decimal places, or by default 10 significant digits (exact for
    float32 and below a centimetre for latitude and longitude in degrees)."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f.is_integer() and abs(f) < 2 ** 53:
        return int(f)
    return round(f, nd) if nd is not None else float(f"{f:.10g}")


def _t(x: float) -> Optional[float]:
    return _r(x, 6)


def _admit(path: str) -> str:
    return admit_input(path, SUFFIXES)


# --- topic and field names ---------------------------------------------------------
def _split_topic(ref: Any) -> Tuple[str, int]:
    if not isinstance(ref, str) or not ref.strip():
        raise FlightSpectError("A topic must be a non-empty string such as 'vehicle_status' or 'sensor_accel:1'")
    name, _, inst = ref.strip().partition(":")
    if inst == "":
        return name, 0
    if not inst.isdigit() or len(inst) > 3:
        raise FlightSpectError(f"Topic instance in {text(ref)!r} must be a number, as in sensor_accel:1")
    return name, int(inst)


def _topic_label(name: str, multi: int) -> str:
    return name if multi == 0 else f"{name}:{multi}"


def _topic_data(log: Log, ref: str) -> Tuple[str, Dict[str, np.ndarray]]:
    name, multi = _split_topic(ref)
    d = log.data(name, multi)
    if d is None:
        present = sorted({_topic_label(x.name, x.multi_id) for x in log.topics() if x.name == name})
        if present:
            raise FlightSpectError(f"Topic {text(ref)!r} is not in the log; instances present: {', '.join(present)}")
        raise FlightSpectError(f"Topic {text(ref)!r} is not in the log; ulog_info lists the topics")
    return _topic_label(name, multi), d


def _fields(d: Dict[str, np.ndarray], wanted: Optional[Sequence[str]], topic: str) -> List[str]:
    numeric = [k for k, v in d.items() if k != "timestamp" and np.issubdtype(v.dtype, np.number)]
    if wanted is None:
        return numeric[:MAX_FIELDS]
    missing = [f for f in wanted if f not in d]
    if missing:
        sample = ", ".join(text(n)[:60] for n in numeric[:20])
        raise FlightSpectError(f"{topic} has no field {text(missing[0])!r}; fields include: {sample}")
    out = []
    for f in wanted:
        if f == "timestamp" or not np.issubdtype(d[f].dtype, np.number):
            raise FlightSpectError(f"{text(f)!r} is not a numeric field of {topic}")
        if f not in out:
            out.append(f)
    return out


def _window(log: Log, d: Dict[str, np.ndarray], start_s: Optional[float], stop_s: Optional[float]) -> np.ndarray:
    t = log.t(d["timestamp"])
    mask = np.ones(t.shape, dtype=bool)
    if start_s is not None:
        mask &= t >= start_s
    if stop_s is not None:
        mask &= t <= stop_s
    return mask


def _check_window(start_s: Optional[float], stop_s: Optional[float]) -> None:
    if start_s is not None and stop_s is not None and stop_s < start_s:
        raise FlightSpectError("stop_s is before start_s")


# --- info --------------------------------------------------------------------------
def _utc_start(log: Log) -> Optional[str]:
    """Wall-clock time of the start of the log, from the GPS receiver's UTC time."""
    for name in ("vehicle_gps_position", "sensor_gps"):
        g = log.data(name)
        if g is None or "time_utc_usec" not in g:
            continue
        ok = np.flatnonzero(g["time_utc_usec"] > 10 ** 15)  # after 2001
        if ok.size == 0:
            continue
        i = int(ok[0])
        utc_us = int(g["time_utc_usec"][i]) - (int(g["timestamp"][i]) - log.start_us)
        try:
            return _dt.datetime.fromtimestamp(utc_us / 1e6, _dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        except (OverflowError, OSError, ValueError):
            return None
    return None


def _system(log: Log) -> Dict[str, Any]:
    i = log.info
    out: Dict[str, Any] = {}
    for key, name in (("sys_name", "system"), ("ver_hw", "hardware"), ("ver_hw_subtype", "hardware_subtype"),
                      ("ver_sw", "firmware_git"), ("ver_sw_branch", "firmware_branch"),
                      ("sys_os_name", "os"), ("sys_os_ver_release", "os_version"), ("sys_uuid", "uuid")):
        if key in i:
            v = i[key]
            out[name] = _r(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else text(v)
    rel = px4.release_text(log.release)
    if rel:
        out["firmware"] = rel
    vs = log.data("vehicle_status")
    if vs is not None and "vehicle_type" in vs and len(vs["vehicle_type"]):
        types = sorted({px4.VEHICLE_TYPES.get(int(v), f"type {int(v)}") for v in np.unique(vs["vehicle_type"])})
        out["vehicle_type"] = types[0] if len(types) == 1 else types
        if "is_vtol" in vs and vs["is_vtol"].astype(bool).any():
            out["vtol"] = True
    for p in ("SYS_AUTOSTART", "MAV_TYPE", "CA_ROTOR_COUNT"):
        v = log.param(p)
        if v is not None:
            out[p] = _r(v)
    return out


def _modes(log: Log, ctx: checks.Context) -> List[Dict[str, Any]]:
    vs = log.data("vehicle_status")
    if vs is None or "nav_state" not in vs or not len(vs["nav_state"]):
        return []
    t = log.t(vs["timestamp"])
    n = vs["nav_state"].astype(np.int64)
    idx = np.concatenate(([0], np.flatnonzero(n[1:] != n[:-1]) + 1))
    out = []
    for k, i in enumerate(idx):
        end = float(t[idx[k + 1]]) if k + 1 < len(idx) else log.duration_s
        out.append({"t": _t(float(t[i])), "until_t": _t(end), "mode": px4.nav_state(int(n[i]), log.release),
                    "armed": checks._inside(float(t[i]), ctx.armed)})
    return out


def info(path: str, offset: int = 0, limit: int = DEFAULT_PAGE, params: Optional[str] = None,
         messages: int = DEFAULT_MESSAGES) -> Dict[str, Any]:
    path = _admit(path)
    if not (1 <= limit <= MAX_PAGE):
        raise FlightSpectError(f"limit must be 1 to {MAX_PAGE}")
    if offset < 0:
        raise FlightSpectError("offset must be 0 or more")
    if not (0 <= messages <= MAX_MESSAGES):
        raise FlightSpectError(f"messages must be 0 to {MAX_MESSAGES}")
    log = open_log(path)
    ctx = checks.context(log)
    topics = []
    for d in sorted(log.topics(), key=lambda x: (x.name, x.multi_id)):
        ts = d.data["timestamp"]
        n = len(ts)
        entry: Dict[str, Any] = {"topic": _topic_label(d.name, d.multi_id), "samples": n,
                                 "fields": sum(1 for k in d.data if k != "timestamp")}
        if n:
            t = log.t(ts)
            entry["first_t"], entry["last_t"] = _t(float(t[0])), _t(float(t[-1]))
            if n > 1 and t[-1] > t[0]:
                entry["rate_hz"] = _r((n - 1) / float(t[-1] - t[0]), 2)
        topics.append(entry)
    modes = _modes(log, ctx)
    msgs = log.messages()
    levels: Dict[str, int] = {}
    for m in msgs:
        levels[m.level] = levels.get(m.level, 0) + 1
    important = [m for m in msgs if m.level in ("emergency", "alert", "critical", "error", "warning")]
    shown = important[:messages]
    drops = list(getattr(log.ulog, "dropouts", []) or [])
    flights = []
    for a, b in ctx.armed:
        f: Dict[str, Any] = {"armed_t": _t(a), "disarmed_t": _t(b) if b < log.duration_s else None}
        air = [(x, y) for x, y in ctx.airborne if a <= x <= b]
        if air:
            f["takeoff_t"], f["landing_t"] = _t(air[0][0]), _t(air[-1][1]) if air[-1][1] < log.duration_s else None
            f["airborne_s"] = _r(sum(y - x for x, y in air), 3)
        flights.append(f)
    result: Dict[str, Any] = {
        "file": {"path": path, "bytes": log.size, "truncated": log.truncated, "corrupt": log.corrupt,
                 "ulog_version": getattr(log.ulog, "file_version", None)},
        "system": _system(log),
        "start_time": _utc_start(log),
        "duration_s": _r(log.duration_s, 3),
        "flights": flights,
        "armed_from": ctx.armed_source,
        "modes": modes[:MAX_MODES],
        "messages": {"counts": levels, "shown": [{"t": _t(float(log.t(m.t_us))), "level": m.level,
                                                  "text": text(m.text), "source": m.source} for m in shown],
                     "more_warnings_or_errors": max(0, len(important) - len(shown))},
        "dropouts": {"count": len(drops), "total_ms": int(sum(int(d.duration) for d in drops))},
        "parameters": {"count": len(log.params)},
        "topics": {"total": len(topics), "offset": offset, "items": topics[offset:offset + limit]},
    }
    if len(modes) > MAX_MODES:
        result["modes_truncated"] = True
    if offset + limit < len(topics):
        result["topics"]["next_offset"] = offset + limit
    if params is not None:
        needle = params.strip().upper()
        found = {k: _r(v) for k, v in sorted(log.params.items()) if needle in k.upper()}
        result["parameters"]["matching"] = dict(list(found.items())[:MAX_PARAMS])
        if len(found) > MAX_PARAMS:
            result["parameters"]["more_matching"] = len(found) - MAX_PARAMS
        changed = [c for c in (getattr(log.ulog, "changed_parameters", None) or [])
                   if needle in str(c[1]).upper()]
        if changed:
            result["parameters"]["changed_in_flight"] = [
                {"t": _t(float(log.t(c[0]))), "name": text(c[1]), "value": _r(c[2])} for c in changed[:MAX_PARAMS]]
    return result


# --- check -------------------------------------------------------------------------
def check(path: str, severity: str = "warning") -> Dict[str, Any]:
    path = _admit(path)
    if severity not in ("critical", "warning", "info"):
        raise FlightSpectError("severity must be critical, warning or info")
    log = open_log(path, checks.TOPICS)
    r = checks.run(log)
    keep = checks.SEVERITY_ORDER[severity]
    findings = [f for f in r["findings"] if checks.SEVERITY_ORDER[f.severity] <= keep]
    counts: Dict[str, int] = {}
    for f in r["findings"]:
        counts[f.severity] = counts.get(f.severity, 0) + 1
    first = r["first_anomaly_while_armed"]
    ctx = r["context"]
    return {
        "duration_s": _r(log.duration_s, 3),
        "firmware": px4.release_text(log.release),
        "armed": [[_t(a), _t(b)] for a, b in ctx.armed],
        "airborne": [[_t(a), _t(b)] for a, b in ctx.airborne],
        "first_anomaly_while_armed": first.to_json() if first else None,
        "counts": counts,
        "findings": [f.to_json() for f in findings],
        "skipped_checks": r["skipped"],
        "note": ("Findings are evidence for a diagnosis, not the diagnosis: each says its basis (px4 = PX4 "
                 "itself flagged it; px4-param = a limit from the vehicle's parameters; flight-review = Flight "
                 "Review's limit; flightspect = a limit chosen by this tool, stated in the detail; measured = a value from the log, no judgement)."),
    }


# --- stats -------------------------------------------------------------------------
def _longest_run(v: np.ndarray) -> Tuple[int, int]:
    """(start index, length) of the longest run of one value."""
    if v.size == 0:
        return 0, 0
    change = np.flatnonzero(v[1:] != v[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [v.size]))
    lengths = ends - starts
    k = int(np.argmax(lengths))
    return int(starts[k]), int(lengths[k])


def _field_stats(t: np.ndarray, v: np.ndarray) -> Dict[str, Any]:
    v = v.astype(np.float64)
    finite = np.isfinite(v)
    out: Dict[str, Any] = {"count": int(v.size)}
    nan = int((~finite).sum())
    if nan:
        out["non_finite"] = nan
    if not finite.any():
        return out
    vf, tf = v[finite], t[finite]
    i_min, i_max = int(np.argmin(vf)), int(np.argmax(vf))
    out["min"] = {"value": _r(vf[i_min]), "t": _t(float(tf[i_min]))}
    out["max"] = {"value": _r(vf[i_max]), "t": _t(float(tf[i_max]))}
    out["mean"] = _r(float(np.mean(vf)))
    out["std"] = _r(float(np.std(vf)))
    out["changes"] = int((vf[1:] != vf[:-1]).sum())
    s, n = _longest_run(v)
    if n > 1:
        out["longest_constant_run"] = {"value": _r(v[s]), "samples": n, "from_t": _t(float(t[s])),
                                       "to_t": _t(float(t[s + n - 1]))}
    return out


def _gaps(t: np.ndarray) -> Optional[Dict[str, Any]]:
    if t.size < 3:
        return None
    dt = np.diff(t)
    med = float(np.median(dt))
    if med <= 0:
        return None
    big = np.flatnonzero(dt > 5 * med)
    out: Dict[str, Any] = {"median_period_s": _r(med), "max_period_s": _r(float(dt.max()))}
    if big.size:
        order = big[np.argsort(-dt[big])][:MAX_GAPS]
        out["gaps_over_5x_median"] = int(big.size)
        out["largest_gaps"] = [{"from_t": _t(float(t[i])), "to_t": _t(float(t[i + 1])),
                                "s": _r(float(dt[i]))} for i in sorted(order.tolist())]
    return out


def stats(path: str, topics: Sequence[str], fields: Optional[Sequence[str]] = None,
          start_s: Optional[float] = None, stop_s: Optional[float] = None) -> Dict[str, Any]:
    path = _admit(path)
    _check_window(start_s, stop_s)
    if not topics:
        raise FlightSpectError("Name at least one topic; ulog_info lists them")
    if len(topics) > MAX_TOPICS_PER_CALL:
        raise FlightSpectError(f"At most {MAX_TOPICS_PER_CALL} topics per call")
    if fields is not None and len(topics) != 1:
        raise FlightSpectError("fields can be given only with a single topic")
    log = open_log(path, {_split_topic(t)[0] for t in topics})
    out = []
    for ref in topics:
        label, d = _topic_data(log, ref)
        names = _fields(d, fields, label)
        m = _window(log, d, start_s, stop_s)
        t = log.t(d["timestamp"])[m]
        entry: Dict[str, Any] = {"topic": label, "samples": int(m.sum())}
        if t.size:
            entry["first_t"], entry["last_t"] = _t(float(t[0])), _t(float(t[-1]))
        g = _gaps(t)
        if g:
            entry["timing"] = g
        entry["fields"] = {f: _field_stats(t, d[f][m]) for f in names}
        all_numeric = [k for k, v in d.items() if k != "timestamp" and np.issubdtype(v.dtype, np.number)]
        if fields is None and len(all_numeric) > MAX_FIELDS:
            entry["more_fields"] = len(all_numeric) - MAX_FIELDS
        out.append(entry)
    return {"window": {"start_s": start_s, "stop_s": stop_s}, "topics": out}


# --- read --------------------------------------------------------------------------
def _reduce(t: np.ndarray, v: np.ndarray, max_points: int, mode: str) -> Tuple[List[List[Any]], bool]:
    n = v.size
    if n <= max_points:
        return [[_t(float(a)), _r(b)] for a, b in zip(t, v)], False
    if mode == "decimate":
        idx = np.linspace(0, n - 1, max_points).astype(np.int64)
        return [[_t(float(t[i])), _r(v[i])] for i in idx], True
    buckets = max(1, max_points // 2)
    edges = np.linspace(0, n, buckets + 1).astype(np.int64)
    pts: List[List[Any]] = []
    vf = np.where(np.isfinite(v), v, np.nan)
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = vf[a:b]
        if np.isnan(seg).all():
            pts.append([_t(float(t[a])), None])
            continue
        i, j = a + int(np.nanargmin(seg)), a + int(np.nanargmax(seg))
        for k in sorted({i, j}):
            pts.append([_t(float(t[k])), _r(v[k])])
    return pts, True


def read(path: str, topic: str, fields: Optional[Sequence[str]] = None, start_s: Optional[float] = None,
         stop_s: Optional[float] = None, max_points: Optional[int] = None, mode: str = "minmax") -> Dict[str, Any]:
    path = _admit(path)
    _check_window(start_s, stop_s)
    if mode not in ("minmax", "decimate"):
        raise FlightSpectError("mode must be minmax or decimate")
    log = open_log(path, [_split_topic(topic)[0]])
    label, d = _topic_data(log, topic)
    names = _fields(d, fields, label)
    if fields is None and len(names) > 16:
        names = names[:16]
    per = max_points if max_points is not None else max(MIN_POINTS, min(DEFAULT_POINTS, POINT_BUDGET // max(1, len(names))))
    if not (MIN_POINTS <= per <= MAX_POINTS):
        raise FlightSpectError(f"max_points must be {MIN_POINTS} to {MAX_POINTS}")
    if per * len(names) > 5 * POINT_BUDGET:
        raise FlightSpectError(f"{per} points for {len(names)} fields is over {5 * POINT_BUDGET:,} in all; ask for fewer")
    m = _window(log, d, start_s, stop_s)
    t = log.t(d["timestamp"])[m]
    series = {}
    reduced = False
    for f in names:
        pts, red = _reduce(t, d[f][m].astype(np.float64), per, mode)
        reduced |= red
        series[f] = pts
    return {"topic": label, "samples": int(m.sum()), "reduced": reduced, "mode": mode if reduced else None,
            "max_points": per, "fields": series}


# --- export ------------------------------------------------------------------------
def _move_new(tmp: str, dest: str) -> None:
    """Move the finished export to ``dest`` only if nothing has been created there meanwhile."""
    exists = FlightSpectError(f"{text(dest)} was created while exporting; it was left as it is. "
                          "Pass overwrite=true to replace it.")
    if os.name == "nt":
        try:
            os.rename(tmp, dest)  # Windows: fails if dest exists
        except FileExistsError:
            raise exists from None
        return
    try:
        os.link(tmp, dest)  # POSIX: fails if dest exists; the caller removes tmp
    except FileExistsError:
        raise exists from None
    except OSError:  # no hard links on this file system: the check below leaves a short window
        if os.path.lexists(dest):
            raise exists from None
        os.rename(tmp, dest)


def _new_temp(dest: str) -> str:
    """Create an empty file next to ``dest``; created like any new file, so the umask applies."""
    folder = os.path.dirname(dest)
    for _ in range(100):
        tmp = os.path.join(folder, f".flightspect-{os.urandom(6).hex()}.partial")
        try:
            os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
            return tmp
        except FileExistsError:
            continue
        except (OSError, ValueError) as exc:
            raise FlightSpectError(f"Could not write in {text(folder)}: {os_reason(exc)}") from None
    raise FlightSpectError(f"Could not create a temporary file in {text(folder)}")


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v) if math.isfinite(v) else ("nan" if math.isnan(v) else ("inf" if v > 0 else "-inf"))
    if isinstance(v, int):
        return str(v)
    return _safe_text(str(v))


_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
# A formula character right after a separator: a spreadsheet that splits on ; or tab (many
# locales) would start a cell there.
_SEPARATED_FORMULA = re.compile(r"""([,;\t]\s*"?)([=+\-@])""")


def _safe_text(value: str) -> str:
    """Text a spreadsheet will not run as a formula."""
    value = _SEPARATED_FORMULA.sub(r"\1'\2", value)
    return "'" + value if value.startswith(_FORMULA_START) else value


def export_csv(path: str, out: str, topic: str, fields: Optional[Sequence[str]] = None,
               start_s: Optional[float] = None, stop_s: Optional[float] = None,
               max_rows: int = DEFAULT_EXPORT_ROWS, overwrite: bool = False) -> Dict[str, Any]:
    path = _admit(path)
    _check_window(start_s, stop_s)
    if not (1 <= max_rows <= MAX_EXPORT_ROWS):
        raise FlightSpectError(f"max_rows must be 1 to {MAX_EXPORT_ROWS:,}")
    out = admit_output(out, (path,), overwrite, (".csv", ".tsv"))
    log = open_log(path, [_split_topic(topic)[0]])
    label, d = _topic_data(log, topic)
    names = [k for k in d if k != "timestamp" and np.issubdtype(d[k].dtype, np.number)] if fields is None \
        else _fields(d, fields, label)
    m = _window(log, d, start_s, stop_s)
    idx = np.flatnonzero(m)
    t = log.t(d["timestamp"])
    delim = "\t" if out.lower().endswith(".tsv") else ","
    tmp = _new_temp(out)
    rows = 0
    stopped = None
    deadline = time.monotonic() + EXPORT_SECONDS
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=delim)
            w.writerow(["t_s", "timestamp_us"] + [_safe_text(str(n)) for n in names])
            cols = [d[n] for n in names]
            for i in idx:
                if rows >= max_rows:
                    stopped = f"max_rows ({max_rows:,})"
                    break
                if rows % 10000 == 0:
                    if time.monotonic() > deadline:
                        stopped = f"the {EXPORT_SECONDS:g} s time limit"
                        break
                    if f.tell() > MAX_EXPORT_BYTES:
                        stopped = f"the {MAX_EXPORT_BYTES // 1024 ** 3} GiB file size limit"
                        break
                w.writerow([f"{float(t[i]):.6f}", int(d["timestamp"][i])] + [_cell(c[i].item()) for c in cols])
                rows += 1
        if overwrite:
            os.replace(tmp, out)
        else:
            _move_new(tmp, out)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
    res: Dict[str, Any] = {"out": out, "topic": label, "rows": rows, "columns": 2 + len(names)}
    if stopped:
        res["stopped_at"] = stopped
    return res
