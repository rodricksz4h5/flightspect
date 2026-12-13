"""The shared tool layer, the CLI, the MCP server and the Hermes plugin."""

import asyncio
import importlib.util
import json
import os
import shutil
import sys
import types

import pytest

from flightspect import cli, core, tools
from flightspect.paths import FlightSpectError
from conftest import SMALL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"ulog_info", "ulog_check", "ulog_stats", "ulog_read", "ulog_export"}


# --- tools.call --------------------------------------------------------------------
def test_call_checks_arguments(tmp_path):
    with pytest.raises(FlightSpectError, match="Unknown argument"):
        tools.call("ulog_info", {"path": SMALL, "bogus": 1})
    with pytest.raises(FlightSpectError, match="needs: topic"):
        tools.call("ulog_read", {"path": SMALL})
    with pytest.raises(FlightSpectError, match="'offset' must be an integer"):
        tools.call("ulog_info", {"path": SMALL, "offset": 1.5})
    with pytest.raises(FlightSpectError, match="'start_s' must be a finite number"):
        tools.call("ulog_read", {"path": SMALL, "topic": "x", "start_s": float("nan")})
    with pytest.raises(FlightSpectError, match="number of seconds"):
        tools.call("ulog_read", {"path": SMALL, "topic": "x", "start_s": True})
    with pytest.raises(FlightSpectError, match="'overwrite' must be true or false"):
        tools.call("ulog_export", {"path": SMALL, "out": str(tmp_path / "o.csv"), "topic": "x", "overwrite": "yes"})
    with pytest.raises(FlightSpectError, match="'topics' must be a list of strings"):
        tools.call("ulog_stats", {"path": SMALL, "topics": "vehicle_status"})
    with pytest.raises(FlightSpectError, match="severity must be"):
        tools.call("ulog_check", {"path": SMALL, "severity": "all"})
    with pytest.raises(FlightSpectError, match="Unknown tool"):
        tools.call("ulog_upload", {"path": SMALL})
    with pytest.raises(FlightSpectError, match="Unknown argument.*start_s"):
        tools.call("ulog_info", {"path": SMALL, "start_s": 1})


def test_call_runs_path_checks_before_reading_and_writing(tmp_path):
    seen = []

    def deny_read(p):
        seen.append(p)
        raise FlightSpectError("read denied")

    with pytest.raises(FlightSpectError, match="read denied"):
        tools.call("ulog_check", {"path": SMALL}, check_read=deny_read)
    assert seen == [os.path.abspath(SMALL)]

    def deny_write(p):
        raise FlightSpectError("write denied")
    out = tmp_path / "o.csv"
    with pytest.raises(FlightSpectError, match="write denied"):
        tools.call("ulog_export", {"path": SMALL, "out": str(out), "topic": "vehicle_attitude"},
                   check_write=deny_write)
    assert not out.exists()


def test_schemas_are_closed():
    for s in tools.SCHEMAS:
        assert s["parameters"]["additionalProperties"] is False
        assert set(s["parameters"]["required"]) <= set(s["parameters"]["properties"])
    assert {s["name"] for s in tools.SCHEMAS} == NAMES


def test_result_cap(monkeypatch):
    monkeypatch.setattr(core, "MAX_RESULT_CHARS", 500)
    with pytest.raises(FlightSpectError, match="over the 500 limit"):
        tools.call("ulog_info", {"path": SMALL})


def test_unexpected_errors_name_only_the_type(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret file contents")
    monkeypatch.setattr(core, "check", boom)
    with pytest.raises(FlightSpectError) as e:
        tools.call("ulog_check", {"path": SMALL})
    assert "RuntimeError" in str(e.value) and "secret" not in str(e.value)


# --- CLI ---------------------------------------------------------------------------
def test_cli(capsys, tmp_path):
    assert cli.main(["check", SMALL, "--severity", "info"]) == 0
    assert "findings" in json.loads(capsys.readouterr().out)
    assert cli.main(["info", SMALL, "--limit", "2", "--params", "MC_"]) == 0
    assert len(json.loads(capsys.readouterr().out)["topics"]["items"]) == 2
    assert cli.main(["stats", SMALL, "vehicle_attitude", "--fields", "q[0]"]) == 0
    assert json.loads(capsys.readouterr().out)["topics"][0]["fields"]["q[0]"]["count"] > 0
    assert cli.main(["read", SMALL, "vehicle_attitude", "--fields", "q[0]", "--max-points", "10"]) == 0
    assert len(json.loads(capsys.readouterr().out)["fields"]["q[0]"]) <= 10
    out = str(tmp_path / "o.csv")
    assert cli.main(["export", SMALL, "vehicle_attitude", out, "--max-rows", "3"]) == 0
    capsys.readouterr()
    assert cli.main(["export", SMALL, "vehicle_attitude", out]) == 2
    assert "exists; pass overwrite=true" in capsys.readouterr().err
    assert cli.main(["export", SMALL, "vehicle_attitude", out, "--overwrite"]) == 0


# --- MCP ---------------------------------------------------------------------------
def _text(res):
    blocks = res[0] if isinstance(res, tuple) else res
    if hasattr(blocks, "content"):
        blocks = blocks.content
    return blocks[0].text


def test_mcp_tools():
    pytest.importorskip("mcp")
    from flightspect import mcp_server
    server = mcp_server.build()

    async def go():
        listed = await server.list_tools()
        names = {t.name: t for t in listed}
        assert set(names) == NAMES
        assert all(names[n].annotations.read_only_hint is True for n in NAMES - {"ulog_export"})
        assert names["ulog_export"].annotations.read_only_hint is False
        return await server.call_tool("ulog_stats", {"path": SMALL, "topics": ["vehicle_attitude"],
                                                     "fields": ["q[0]"]})
    res = asyncio.run(go())
    assert json.loads(_text(res))["topics"][0]["fields"]["q[0]"]["count"] > 0

    async def bad():
        return await server.call_tool("ulog_read", {"path": SMALL, "topic": "nope"})
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError, match="not in the log"):
        asyncio.run(bad())


def test_mcp_stdio_round_trip(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    exe = shutil.which("flightspect-mcp", path=os.path.dirname(sys.executable))
    cmd, args = (exe, []) if exe else (sys.executable, ["-m", "flightspect.mcp_server"])

    async def go():
        params = StdioServerParameters(command=cmd, args=args, env={**os.environ, "HOME": str(tmp_path)})
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                init = await s.initialize()
                listed = (await s.list_tools()).tools
                check = await s.call_tool("ulog_check", {"path": SMALL})
                bad = await s.call_tool("ulog_info", {"path": str(tmp_path / "missing.ulg")})
                return init, listed, check, bad

    init, listed, check, bad = asyncio.run(go())
    assert init.server_info.name == "flightspect"
    assert {t.name for t in listed} == NAMES
    assert "findings" in json.loads(check.content[0].text)
    assert bad.is_error is True and "File not found" in bad.content[0].text


# --- Hermes plugin -----------------------------------------------------------------
def _load_plugin(monkeypatch, file_safety=None):
    if file_safety is not None:
        agent = types.ModuleType("agent")
        agent.file_safety = file_safety
        monkeypatch.setitem(sys.modules, "agent", agent)
        monkeypatch.setitem(sys.modules, "agent.file_safety", file_safety)
    spec = importlib.util.spec_from_file_location(
        "flightspect_hermes", os.path.join(ROOT, "hermes", "__init__.py"),
        submodule_search_locations=[os.path.join(ROOT, "hermes")])
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "flightspect_hermes", mod)
    spec.loader.exec_module(mod)
    registered = {}

    class Ctx:
        def register_tool(self, name, toolset, schema, handler, **kw):
            registered[name] = (toolset, schema, handler)
    mod.register(Ctx())
    return registered


def test_hermes_registers_five_tools(monkeypatch):
    reg = _load_plugin(monkeypatch)
    assert set(reg) == NAMES
    toolset, schema, handler = reg["ulog_check"]
    assert toolset == "flightspect" and schema["name"] == "ulog_check"
    assert "findings" in json.loads(handler({"path": SMALL}))
    assert json.loads(handler("not a dict"))["ok"] is False


def test_hermes_denylists(monkeypatch, tmp_path):
    fs = types.ModuleType("agent.file_safety")
    fs.get_read_block_error = lambda p: "Access denied: secret" if "secret" in p else None
    fs.get_write_denied_error = lambda p, verb="Write": f"{verb} denied: protected" if "prot" in p else None
    reg = _load_plugin(monkeypatch, fs)
    info = reg["ulog_info"][2]
    export = reg["ulog_export"][2]

    secret = tmp_path / "secret.ulg"
    secret.write_bytes(open(SMALL, "rb").read())
    assert json.loads(info({"path": str(secret)}))["error"] == "Access denied: secret"
    r = json.loads(export({"path": SMALL, "out": str(tmp_path / "prot.csv"), "topic": "vehicle_attitude"}))
    assert r == {"ok": False, "error": "Export denied: protected"}
    assert not (tmp_path / "prot.csv").exists()
    ok = json.loads(export({"path": SMALL, "out": str(tmp_path / "fine.csv"), "topic": "vehicle_attitude",
                            "max_rows": 4}))
    assert ok["rows"] == 4


def test_hermes_denylist_failure_refuses(monkeypatch):
    fs = types.ModuleType("agent.file_safety")

    def broken(p):
        raise RuntimeError("x")
    fs.get_read_block_error = broken
    reg = _load_plugin(monkeypatch, fs)
    r = json.loads(reg["ulog_info"][2]({"path": SMALL}))
    assert "read denylist check failed" in r["error"]


def test_plugin_yaml_matches_schemas():
    text = open(os.path.join(ROOT, "hermes", "plugin.yaml"), encoding="utf-8").read()
    for s in tools.SCHEMAS:
        assert f"  - {s['name']}" in text


def test_read_check_sees_the_file_a_link_leads_to(tmp_path):
    target = tmp_path / "secret.ulg"
    target.write_bytes(open(SMALL, "rb").read())
    link = tmp_path / "innocent.ulg"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not permitted here")
    seen = []

    def deny(p):
        seen.append(p)
        if p.endswith("secret.ulg"):
            raise FlightSpectError("read denied")
    with pytest.raises(FlightSpectError, match="read denied"):
        tools.call("ulog_info", {"path": str(link)}, check_read=deny)
    assert seen[0] == os.path.abspath(str(link)) and seen[-1].endswith("secret.ulg")
