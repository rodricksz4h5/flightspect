"""The five agent tools: names, descriptions, JSON schemas and argument checking.

Both front ends (the MCP server and the Hermes plugin) use these, so an agent sees
the same tools and the same answers in either. ``call`` returns a dict; it raises
``FlightSpectError`` for a request it cannot serve.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Dict, List, Optional

from . import core, paths
from .paths import FlightSpectError, clean_path, text

PathCheck = Callable[[str], None]
MAX_ERROR_CHARS = 2000

_PATH = {"type": "string", "description": "PX4 flight log (.ulg)."}
_START = {"type": "number", "description": "Start of the window, in seconds from the start of the log."}
_STOP = {"type": "number", "description": "End of the window, in seconds from the start of the log."}
_TOPIC = {"type": "string", "description": "A topic as ulog_info lists it, e.g. vehicle_attitude, or sensor_accel:1 "
                                           "for a second instance."}
_FIELDS = {"type": "array", "items": {"type": "string"}, "maxItems": core.MAX_FIELDS,
           "description": "Fields of the topic as ulog_info's topic and ulog_stats show them, e.g. xyz[0] "
                          "(default: all numeric fields)."}

INFO = {
    "name": "ulog_info",
    "description": (
        "Summarise a local PX4 flight log (ULog .ulg): vehicle, hardware and firmware, the UTC start time, "
        "each flight (armed, takeoff, landing), the flight mode timeline, PX4's logged errors and warnings "
        "(including its events), logger dropouts, and every topic with its sample count and rate, a page at a "
        "time. With params, the parameters whose names contain that text, with any changed in flight. Use it "
        "first."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": _PATH,
            "params": {"type": "string", "maxLength": 64,
                       "description": "Return parameters whose names contain this text, e.g. MC_ or BAT_."},
            "messages": {"type": "integer", "minimum": 0, "maximum": core.MAX_MESSAGES,
                         "description": f"Errors and warnings to list (default {core.DEFAULT_MESSAGES})."},
            "offset": {"type": "integer", "minimum": 0, "description": "First topic of the page (default 0)."},
            "limit": {"type": "integer", "minimum": 1, "maximum": core.MAX_PAGE,
                      "description": f"Topics per page (default {core.DEFAULT_PAGE})."},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}

CHECK = {
    "name": "ulog_check",
    "description": (
        "Find what went wrong in a PX4 flight, with times: failsafes and their causes (RC or data link lost, "
        "low battery, ...), PX4's failure detector, disarming in the air or by kill switch, a log that ends in "
        "flight (power loss or crash), free fall, battery warnings, vibration and accelerometer clipping, EKF "
        "faults and rejected measurements, GPS loss, motors saturated at maximum, attitude beyond the failure "
        "detector's limit or away from its setpoint, and the errors PX4 logged. Each finding gives its time, "
        "its evidence and its basis: PX4's own detection, a vehicle parameter, Flight Review's limit, or a "
        "limit this tool states. Checks whose data the log lacks are listed as skipped. Read-only."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": _PATH,
            "severity": {"type": "string", "enum": ["critical", "warning", "info"],
                         "description": "Lowest severity to list (default warning)."},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}

STATS = {
    "name": "ulog_stats",
    "description": (
        "Exact statistics over every sample of PX4 topics in a flight log (not a preview): per field the min "
        "and max with the time they occur, mean, std, number of changes and the longest run of one value; per "
        "topic the sample timing and its largest gaps. Optionally within a time window."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": _PATH,
            "topics": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                       "maxItems": core.MAX_TOPICS_PER_CALL, "description": "Topics, e.g. [\"battery_status\"]."},
            "fields": _FIELDS,
            "start_s": _START,
            "stop_s": _STOP,
        },
        "required": ["path", "topics"],
        "additionalProperties": False,
    },
}

READ = {
    "name": "ulog_read",
    "description": (
        "One PX4 topic's fields over time as [t, value] points, t in seconds from the start of the log. A long "
        "window is reduced to max_points per field: by default each bucket keeps its lowest and highest value "
        "(mode 'minmax', so spikes stay visible), or every k-th value (mode 'decimate')."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": _PATH,
            "topic": _TOPIC,
            "fields": _FIELDS,
            "start_s": _START,
            "stop_s": _STOP,
            "max_points": {"type": "integer", "minimum": core.MIN_POINTS, "maximum": core.MAX_POINTS,
                           "description": (f"Most points per field (default {core.DEFAULT_POINTS}, fewer when "
                                           f"many fields are read: {core.POINT_BUDGET} in all).")},
            "mode": {"type": "string", "enum": ["minmax", "decimate"],
                     "description": "How to reduce a long window (default minmax)."},
        },
        "required": ["path", "topic"],
        "additionalProperties": False,
    },
}

EXPORT = {
    "name": "ulog_export",
    "description": (
        "Write one PX4 topic from a flight log to a new CSV (or .tsv) file: a row per sample with the time and "
        "the chosen fields. Will not replace an existing file unless overwrite is true, and never writes over "
        f"the log. Stops at max_rows (default {core.DEFAULT_EXPORT_ROWS:,})."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": _PATH,
            "out": {"type": "string", "description": "CSV file to write (.csv or .tsv)."},
            "topic": _TOPIC,
            "fields": _FIELDS,
            "start_s": _START,
            "stop_s": _STOP,
            "max_rows": {"type": "integer", "minimum": 1, "maximum": core.MAX_EXPORT_ROWS},
            "overwrite": {"type": "boolean", "description": "Replace out if it exists (default false)."},
        },
        "required": ["path", "out", "topic"],
        "additionalProperties": False,
    },
}

SCHEMAS = [INFO, CHECK, STATS, READ, EXPORT]
READ_ONLY = {"ulog_info", "ulog_check", "ulog_stats", "ulog_read"}


# --- Argument checking -------------------------------------------------------------
def _label(value: Any) -> str:
    return text(repr(value) if not isinstance(value, str) else value)


def _check_args(args: Dict[str, Any], schema: Dict[str, Any]) -> None:
    extra = sorted(set(args) - set(schema["parameters"]["properties"]), key=str)
    if extra:
        shown = ", ".join(_label(k) for k in extra[:10])
        more = f" and {len(extra) - 10} more" if len(extra) > 10 else ""
        raise FlightSpectError(f"Unknown argument(s) for {schema['name']}: {shown}{more}")
    missing = [k for k in schema["parameters"]["required"] if args.get(k) is None]
    if missing:
        raise FlightSpectError(f"{schema['name']} needs: {', '.join(missing)}")


def _int(args: Dict[str, Any], key: str, default: Optional[int] = None) -> Optional[int]:
    v = args.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not v.is_integer()):
        raise FlightSpectError(f"'{key}' must be an integer")
    return int(v)


def _seconds(args: Dict[str, Any], key: str) -> Optional[float]:
    v = args.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise FlightSpectError(f"'{key}' must be a number of seconds")
    try:
        f = float(v)
    except OverflowError:
        raise FlightSpectError(f"'{key}' must be a finite number") from None
    if not math.isfinite(f):
        raise FlightSpectError(f"'{key}' must be a finite number")
    return f


def _str(args: Dict[str, Any], key: str, limit: int = 300) -> Optional[str]:
    v = args.get(key)
    if v is None:
        return None
    if not isinstance(v, str):
        raise FlightSpectError(f"'{key}' must be a string")
    if len(v) > limit:
        raise FlightSpectError(f"'{key}' is longer than {limit} characters")
    return v


def _strs(args: Dict[str, Any], key: str, limit: int) -> Optional[List[str]]:
    v = args.get(key)
    if v is None:
        return None
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise FlightSpectError(f"'{key}' must be a list of strings")
    if len(v) > limit:
        raise FlightSpectError(f"'{key}' has {len(v)} entries; at most {limit}")
    if any(len(x) > 300 for x in v):
        raise FlightSpectError(f"'{key}' has an entry longer than 300 characters")
    return v


def _bool(args: Dict[str, Any], key: str) -> bool:
    v = args.get(key, False)
    if not isinstance(v, bool):
        raise FlightSpectError(f"'{key}' must be true or false")
    return v


def call(name: str, args: Dict[str, Any], check_read: Optional[PathCheck] = None,
         check_write: Optional[PathCheck] = None) -> Dict[str, Any]:
    """Run tool ``name``. ``check_read``/``check_write`` may refuse a path by raising.

    The checks run on the absolute path before flightspect touches the file or follows a link.
    """
    try:
        result = _call(name, args, check_read, check_write)
        size = len(json.dumps(result, allow_nan=False))
    except FlightSpectError as exc:
        message = str(exc)
        if len(message) > MAX_ERROR_CHARS:
            raise FlightSpectError(message[:MAX_ERROR_CHARS] + f"... ({len(message):,} characters)") from None
        raise
    except MemoryError:
        raise FlightSpectError("Out of memory reading the log; ask for fewer topics or a smaller window") from None
    except Exception as exc:  # a bug: say what kind, never the message, which could quote a file
        raise FlightSpectError(f"flightspect failed unexpectedly ({type(exc).__name__}); please report it") from None
    if size > core.MAX_RESULT_CHARS:
        raise FlightSpectError(f"The result is {size:,} characters, over the {core.MAX_RESULT_CHARS:,} limit; "
                               "ask for fewer fields, topics or points, or a smaller page")
    return result


def _call(name: str, args: Dict[str, Any], check_read: Optional[PathCheck],
          check_write: Optional[PathCheck]) -> Dict[str, Any]:
    if not isinstance(args, dict):
        raise FlightSpectError("Arguments must be an object")
    schema = {s["name"]: s for s in SCHEMAS}.get(name)
    if schema is None:
        raise FlightSpectError(f"Unknown tool {_label(name)!r}")
    _check_args(args, schema)
    path = clean_path(args["path"])
    if check_read:
        # the path as given, then the file a link leads to (links are checked before followed)
        check_read(path)
        real = paths.followed(path)
        if real != path:
            check_read(real)
    window = dict(start_s=_seconds(args, "start_s"), stop_s=_seconds(args, "stop_s"))
    if name == "ulog_info":
        return core.info(path, offset=_int(args, "offset", 0), limit=_int(args, "limit", core.DEFAULT_PAGE),
                         params=_str(args, "params", 64), messages=_int(args, "messages", core.DEFAULT_MESSAGES))
    if name == "ulog_check":
        return core.check(path, severity=_str(args, "severity") or "warning")
    if name == "ulog_stats":
        return core.stats(path, _strs(args, "topics", core.MAX_TOPICS_PER_CALL) or [],
                          fields=_strs(args, "fields", core.MAX_FIELDS), **window)
    if name == "ulog_read":
        return core.read(path, _str(args, "topic") or "", fields=_strs(args, "fields", core.MAX_FIELDS),
                         max_points=_int(args, "max_points"), mode=_str(args, "mode") or "minmax", **window)
    overwrite = _bool(args, "overwrite")
    out = clean_path(args["out"], "out")
    if check_write:
        check_write(out)
    return core.export_csv(path, out, _str(args, "topic") or "", fields=_strs(args, "fields", core.MAX_FIELDS),
                           max_rows=_int(args, "max_rows", core.DEFAULT_EXPORT_ROWS), overwrite=overwrite, **window)
