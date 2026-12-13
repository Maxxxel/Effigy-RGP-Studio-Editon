"""JSON command line for every tool served by the local Effigy MCP bridge.

    effigy.bat list
    effigy.bat schema run_step
    effigy.bat call run_step @step.json --wait 300
    effigy.bat pipeline_status -

Arguments are a JSON object, @file, or - for stdin. Omit for {}. Paths for
@file are relative to the caller. A timeout leaves the task running. Continue
with pipeline_status, job_status or batch_status and the returned identifier.
Exit codes: 0 success, 1 tool error or failed task, 2 usage, 3 wait timeout.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import anyio
from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client

BRIDGE = Path(__file__).resolve().with_name("effigy_server.py")
POLL = {"pipeline_id": "pipeline_status", "batch_id": "batch_status", "job_id": "job_status"}


class UsageError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def _arguments(source: str) -> dict:
    if source == "-":
        source = sys.stdin.buffer.read().decode("utf-8-sig")
    elif source.startswith("@"):
        source = Path(source[1:]).read_text(encoding="utf-8-sig")
    value = json.loads(source)
    if not isinstance(value, dict):
        raise UsageError("Tool arguments must be a JSON object.")
    # Reject infinities and NaN before starting the bridge.
    json.dumps(value, allow_nan=False)
    return value


def _parse(argv):
    parser = Parser(add_help=False, allow_abbrev=False)
    parser.add_argument("--wait", type=float)
    parser.add_argument("args", nargs="*")
    opts = parser.parse_intermixed_args(argv)
    parts = opts.args
    if opts.wait is not None and (not math.isfinite(opts.wait) or opts.wait < 0):
        raise UsageError("--wait must be a finite, nonnegative number of seconds.")
    if not parts:
        raise UsageError("Specify list, schema or a tool. See --help.")
    if parts[0] in ("list", "schema"):
        if opts.wait is not None or len(parts) > (1 if parts[0] == "list" else 2):
            raise UsageError("Expected list or schema [TOOL].")
        return parts[0], parts[1] if len(parts) == 2 else "", {}, None
    if parts[0] == "call":
        parts.pop(0)
    if not 1 <= len(parts) <= 2:
        raise UsageError("Expected [call] TOOL [JSON|@file|-] [--wait SECONDS].")
    return "call", parts[0], _arguments(parts[1]) if len(parts) == 2 else {}, opts.wait


async def _tools(session):
    results = {}
    params = None
    while True:
        page = await session.list_tools(params=params)
        results.update((tool.name, tool) for tool in page.tools)
        if not page.next_cursor:
            return results
        params = types.PaginatedRequestParams(cursor=page.next_cursor)


def _value(result):
    if result.is_error:
        message = " ".join(t.text for t in result.content if t.type == "text")
        raise RuntimeError(message or "Effigy tool failed.")
    if result.structured_content is not None:
        return result.structured_content
    if len(result.content) == 1 and result.content[0].type == "text":
        text = result.content[0].text
        try:
            return json.loads(text)
        except ValueError:
            return text
    # Preserve base64 data and MIME type, plus any text (e.g. look's local path).
    return {
        "content": [
            c.model_dump(mode="json", by_alias=True, exclude_none=True) for c in result.content
        ]
    }


async def _execute(session, op, name, args, wait):
    tools = await _tools(session)
    if (name or op == "call") and name not in tools:
        raise UsageError(f"Unknown tool {name!r}. Use list.")
    if op != "call":

        def describe(t):
            doc = t.description or ""
            if op == "list":
                return {"name": t.name, "description": " ".join(doc.split())[:180]}
            return {"name": t.name, "description": doc, "input_schema": t.input_schema}

        return 0, describe(tools[name]) if name else {
            "tools": [describe(t) for t in tools.values()]
        }

    if wait is not None and "wait_s" in tools[name].input_schema.get("properties", {}):
        # Wait in this client, so even a short deadline returns a handle for a long job.
        args = args | {"wait_s": 0}
    deadline = time.monotonic() + (wait or 0)
    data = _value(await session.call_tool(name, args))
    if not isinstance(data, dict):
        return 0, data
    if name in POLL.values():
        for key in POLL:
            if key in args:
                data.setdefault(key, args[key])
    ident = next((key for key in POLL if data.get(key)), None)
    if wait and ident:
        handle = {ident: data[ident]}
        # import_batch returns a batch id with an item count, without an initial status.
        while data.get("status") in ("running", "queued") or (
            ident == "batch_id" and "status" not in data
        ):
            left = deadline - time.monotonic()
            if left <= 0:
                return 3, data | {"timed_out": True}
            await anyio.sleep(min(0.75, left))
            if deadline <= time.monotonic():
                return 3, data | {"timed_out": True}
            poll = POLL[ident]
            query = handle.copy()
            if "wait_s" in tools[poll].input_schema.get("properties", {}):
                query["wait_s"] = 0
            try:
                status = _value(await session.call_tool(poll, query))
            except RuntimeError as exc:
                return 1, handle | {"error": str(exc)}
            # Do not lose the upload/asset id of import_file after polling its prep job.
            source = {k: data[k] for k in ("asset_id", "upload") if k in data}
            data = source | handle | status
    failed = data.get("status") == "failed" or (
        data.get("status") == "cancelled" and not name.startswith("cancel_")
    )
    return int(failed), data


async def _run(*request):
    env = {
        k: os.environ[k]
        for k in ("EFFIGY_API", "EFFIGY_SETTINGS", "EFFIGY_PORT")
        if k in os.environ
    }
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(BRIDGE)],
        env=env | {"PYTHONIOENCODING": "utf-8"},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        return await _execute(session, *request)


def main(argv):
    if argv in (["-h"], ["--help"], ["help"]):
        return 0, {"help": __doc__}
    try:
        request = _parse(argv)
    except (ValueError, OSError, RecursionError) as exc:
        return 2, {"error": str(exc)}
    try:
        return anyio.run(_run, *request)
    except Exception as exc:  # noqa: BLE001 - all SDK failures are JSON at the CLI boundary
        # stdio_client and ClientSession both wrap exceptions in AnyIO task groups.
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        return (2 if isinstance(exc, UsageError) else 1), {"error": str(exc) or type(exc).__name__}
    except KeyboardInterrupt:
        return 130, {"error": "Interrupted. Check the task before retrying."}


if __name__ == "__main__":
    code, result = main(sys.argv[1:])
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(code)
