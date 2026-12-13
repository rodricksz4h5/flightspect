"""MCP server exposing the flightspect tools over stdio.

Run ``uvx flightspect-mcp`` (or ``python -m flightspect.mcp_server`` with ``flightspect[mcp]``) from any MCP
client: Claude Code, Claude Desktop, Cursor, VS Code, Codex, Hermes and others.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

from . import __version__, core, tools
from .paths import FlightSpectError

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as exc:  # pragma: no cover - depends on the optional extra
    raise SystemExit("flightspect-mcp needs the MCP SDK 2.x: pip install flightspect-mcp") from exc


def _run(name: str, args: Dict[str, Any]) -> str:
    """Run a tool; a request it cannot serve becomes an MCP tool error (isError) with the reason."""
    try:
        return json.dumps(tools.call(name, {k: v for k, v in args.items() if v is not None}), allow_nan=False)
    except FlightSpectError as exc:
        raise ToolError(str(exc)) from None


def build() -> "MCPServer":
    server = MCPServer(
        name="flightspect", version=__version__,
        instructions=("Inspect PX4 flight logs (ULog .ulg). Call ulog_check to find what went wrong and when, "
                      "ulog_info for the vehicle, flights, modes, messages and topics, then ulog_stats and "
                      "ulog_read for the data around a finding."),
    )
    ro = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                         open_world_hint=False)
    # writes a file, and with overwrite=true replaces one
    rw = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True,
                         open_world_hint=False)

    @server.tool(name="ulog_info", description=tools.INFO["description"], annotations=ro)
    async def ulog_info(path: str, params: Optional[str] = None, messages: int = core.DEFAULT_MESSAGES,
                        offset: int = 0, limit: int = core.DEFAULT_PAGE) -> str:
        return await asyncio.to_thread(_run, "ulog_info", dict(
            path=path, params=params, messages=messages, offset=offset, limit=limit))

    @server.tool(name="ulog_check", description=tools.CHECK["description"], annotations=ro)
    async def ulog_check(path: str, severity: str = "warning") -> str:
        return await asyncio.to_thread(_run, "ulog_check", dict(path=path, severity=severity))

    @server.tool(name="ulog_stats", description=tools.STATS["description"], annotations=ro)
    async def ulog_stats(path: str, topics: List[str], fields: Optional[List[str]] = None,
                         start_s: Optional[float] = None, stop_s: Optional[float] = None) -> str:
        return await asyncio.to_thread(_run, "ulog_stats", dict(
            path=path, topics=topics, fields=fields, start_s=start_s, stop_s=stop_s))

    @server.tool(name="ulog_read", description=tools.READ["description"], annotations=ro)
    async def ulog_read(path: str, topic: str, fields: Optional[List[str]] = None,
                        start_s: Optional[float] = None, stop_s: Optional[float] = None,
                        max_points: Optional[int] = None, mode: str = "minmax") -> str:
        return await asyncio.to_thread(_run, "ulog_read", dict(
            path=path, topic=topic, fields=fields, start_s=start_s, stop_s=stop_s, max_points=max_points,
            mode=mode))

    @server.tool(name="ulog_export", description=tools.EXPORT["description"], annotations=rw)
    async def ulog_export(path: str, out: str, topic: str, fields: Optional[List[str]] = None,
                          start_s: Optional[float] = None, stop_s: Optional[float] = None,
                          max_rows: int = core.DEFAULT_EXPORT_ROWS, overwrite: bool = False) -> str:
        return await asyncio.to_thread(_run, "ulog_export", dict(
            path=path, out=out, topic=topic, fields=fields, start_s=start_s, stop_s=stop_s,
            max_rows=max_rows, overwrite=overwrite))

    return server


def main() -> None:
    build().run("stdio")


if __name__ == "__main__":
    main()
