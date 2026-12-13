"""CLI as a real stdio MCP client. These tests need no weights or GPU."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from mcp import types

CLI = Path(__file__).resolve().parents[1] / "mcp" / "effigy_cli.py"
spec = importlib.util.spec_from_file_location("effigy_cli", CLI)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def invoke(tmp_path, *command, api="http://127.0.0.1:1", stdin="", code=0):
    proc = subprocess.run(
        [sys.executable, str(CLI), *command],
        cwd=tmp_path,
        env=os.environ | {"EFFIGY_API": api},
        input=stdin.encode("utf-8"),
        capture_output=True,
        check=False,
        timeout=35,
    )
    assert proc.returncode == code, (proc.stdout, proc.stderr)
    assert b"Traceback" not in proc.stderr
    assert len(proc.stdout.splitlines()) == 1
    return json.loads(proc.stdout.decode("utf-8"))


def test_local_schema_and_errors(tmp_path):
    schema = invoke(tmp_path, "schema", "run_step")
    assert schema["name"] == "run_step"
    assert "step" in schema["input_schema"]["required"]
    assert "unreachable" in invoke(tmp_path, "list_assets", code=1)["error"]
    assert "error" in invoke(tmp_path, "run_step", "-", stdin="{", code=2)


def test_mcp_bridge_live_backend(tmp_path, monkeypatch, live_server):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path / "assets"))
    (tmp_path / "mein Auftrag.json").write_text('{"name":"Flügel"}', encoding="utf-8-sig")
    out = invoke(tmp_path, "call", "create_asset", "@mein Auftrag.json", api=live_server)
    assert out == {"asset_id": "fl_gel"}
    listed = invoke(tmp_path, "list_assets", "-", stdin='{"query":"Flügel"}', api=live_server)
    assert listed["assets"][0]["name"] == "Flügel"
    docs = invoke(tmp_path, "describe_steps", api=live_server)
    assert {"brief", "concepts", "trellis2", "rig_skin", "anim", "export"} <= docs["steps"].keys()
    args = {"asset_id": "fl_gel", "parent": None, "step": "_echo", "params": {"op": "live"}}
    job = invoke(tmp_path, "run_step", json.dumps(args), "--wait", "20", api=live_server)
    assert job["status"] == "done" and job["version"]["metrics"]["op"] == "live"


@pytest.mark.parametrize(
    "params", [["call"], ["list", "--wait", "30"], ["start", "[1]"], ["x", "--wait", "nan"]]
)
def test_usage(params):
    assert cli.main(params)[0] == 2


def test_preserve_mixed_content():
    output = cli._value(
        types.CallToolResult(
            content=[
                types.ImageContent(type="image", data="AA==", mime_type="image/png"),
                types.TextContent(type="text", text="preview.png"),
            ]
        )
    )
    image, label = output["content"]
    assert (image["data"], image["mimeType"], label["text"]) == ("AA==", "image/png", "preview.png")


@pytest.mark.parametrize("end,code", [("failed", 1), ("done", 0), ("cancelled", 1), ("timeout", 3)])
def test_wait_follows_pipeline_and_never_replays_or_cancels(monkeypatch, end, code):
    calls = []

    class Session:
        async def list_tools(self, *, params):
            return SimpleNamespace(
                next_cursor=None,
                tools=[
                    SimpleNamespace(name="pipeline", input_schema={"properties": {"wait_s": {}}}),
                    SimpleNamespace(name="pipeline_status", input_schema={}),
                ],
            )

        async def call_tool(self, name, args):
            calls.append((name, args))
            obj = (
                {"pipeline_id": "p", "status": "queued", "job_id": "j"}
                if len(calls) == 1
                else {"status": end}
            )
            return SimpleNamespace(is_error=False, structured_content=obj)

    async def fast(_):
        pass

    if end != "timeout":
        monkeypatch.setattr(cli.anyio, "sleep", fast)
    result_code, data = anyio.run(
        cli._execute, Session(), "call", "pipeline", {}, 0.02 if end == "timeout" else 1
    )
    assert result_code == code and data["pipeline_id"] == "p"
    assert calls[0] == ("pipeline", {"wait_s": 0})
    if end == "timeout":
        assert len(calls) == 1 and data["timed_out"]
    else:
        assert calls[1:] == [("pipeline_status", {"pipeline_id": "p"})]
