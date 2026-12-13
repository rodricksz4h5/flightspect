"""flightspect plugin: inspect PX4 flight logs (ULog .ulg).

Registers four read-only tools (``ulog_info``, ``ulog_check``, ``ulog_stats``,
``ulog_read``) and ``ulog_export``, which writes only the CSV file it is given. The
work is the flightspect package's; this plugin adds Hermes' read and write denylists.
"""

from __future__ import annotations

from . import flightspect_tools as _t


def register(ctx) -> None:
    """Called once by the plugin loader."""
    for schema in _t.SCHEMAS:
        ctx.register_tool(name=schema["name"], toolset="flightspect", schema=schema,
                          handler=_t.handler(schema["name"]))
