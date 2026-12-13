"""Command line: ``flightspect check|info|stats|read|export ...``, printing the tools' JSON."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__, paths, tools
from .paths import FlightSpectError


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="flightspect", description="Inspect PX4 flight logs (ULog .ulg): what "
                                "went wrong and when, and the data behind it. Prints JSON.")
    p.add_argument("--version", action="version", version=f"flightspect {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def window(sp):
        sp.add_argument("--start", type=float, dest="start_s", help="window start, seconds from the start of the log")
        sp.add_argument("--stop", type=float, dest="stop_s", help="window end, seconds from the start of the log")

    sp = sub.add_parser("check", help="find what went wrong in the flight, with times")
    sp.add_argument("path", help="PX4 log (.ulg)")
    sp.add_argument("--severity", choices=["critical", "warning", "info"])

    sp = sub.add_parser("info", help="vehicle, flights, modes, messages and topics")
    sp.add_argument("path", help="PX4 log (.ulg)")
    sp.add_argument("--params", help="list parameters whose names contain this text")
    sp.add_argument("--messages", type=int)
    sp.add_argument("--offset", type=int)
    sp.add_argument("--limit", type=int)

    sp = sub.add_parser("stats", help="exact statistics of topics")
    sp.add_argument("path", help="PX4 log (.ulg)")
    sp.add_argument("topics", nargs="+")
    sp.add_argument("--fields", nargs="+")
    window(sp)

    sp = sub.add_parser("read", help="one topic's fields over time")
    sp.add_argument("path", help="PX4 log (.ulg)")
    sp.add_argument("topic")
    sp.add_argument("--fields", nargs="+")
    sp.add_argument("--max-points", type=int, dest="max_points")
    sp.add_argument("--mode", choices=["minmax", "decimate"])
    window(sp)

    sp = sub.add_parser("export", help="write one topic to CSV")
    sp.add_argument("path", help="PX4 log (.ulg)")
    sp.add_argument("topic")
    sp.add_argument("out", help="CSV file to write")
    sp.add_argument("--fields", nargs="+")
    sp.add_argument("--max-rows", type=int, dest="max_rows")
    sp.add_argument("--overwrite", action="store_true", default=None)
    window(sp)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    paths.allow_all_unc = True  # a person typed these paths
    if command == "export" and args.get("overwrite") is None:
        args.pop("overwrite")
    try:
        result = tools.call(f"ulog_{command}", {k: v for k, v in args.items() if v is not None})
    except FlightSpectError as exc:
        print(f"flightspect: {exc}", file=sys.stderr)
        return 2
    json.dump(result, sys.stdout, indent=2, ensure_ascii=False, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
