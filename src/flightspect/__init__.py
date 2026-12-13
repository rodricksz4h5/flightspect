"""flightspect: find what went wrong in a PX4 flight log (ULog), from the command line,
Python, or any AI agent over MCP."""

__version__ = "0.1.0"

from .core import check, export_csv, info, read, stats  # noqa: E402
from .paths import FlightSpectError  # noqa: E402

__all__ = ["check", "info", "stats", "read", "export_csv", "FlightSpectError", "__version__"]
