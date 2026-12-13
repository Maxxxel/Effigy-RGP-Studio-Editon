"""Register the local stdio bridge once, preserving any existing Codex entry."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    python = str(ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    script = str(ROOT / "mcp" / "effigy_server.py")
    if not Path(python).is_file() or not Path(script).is_file():
        print("Start run.bat once in the extracted Effigy folder.", file=sys.stderr)
        return 1
    codex = shutil.which("codex")
    if not codex:
        print(
            "Codex CLI not found. In Effigy, open Setup and copy the Codex entry into ~/.codex/config.toml.",
            file=sys.stderr,
        )
        return 1

    def run(*args):
        return subprocess.run(
            [codex, "mcp", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=True,
        ).stdout

    def same(row):
        transport = row.get("transport") or {}
        return (
            row.get("enabled") is True
            and transport.get("type") == "stdio"
            and transport.get("command") == python
            and transport.get("args") == [script]
        )

    try:
        servers = json.loads(run("list", "--json"))
        if not isinstance(servers, list) or not all(
            isinstance(r, dict) and "name" in r for r in servers
        ):
            raise ValueError("Unexpected Codex MCP list format.")
        found = next((r for r in servers if r["name"] == "effigy"), None)
        if found is not None:
            if same(found):
                print("Effigy is already registered in Codex.")
                return 0
            print(
                "An effigy entry already exists. Kept it unchanged. Check codex mcp get effigy and the Codex entry in Effigy Setup.",
                file=sys.stderr,
            )
            return 2
        run("add", "effigy", "--", python, script)
        if not same(json.loads(run("get", "effigy", "--json"))):
            raise ValueError("Check the new entry with codex mcp get effigy.")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(
            f"Could not verify the Codex entry ({type(exc).__name__}). See codex mcp list and Effigy Setup.",
            file=sys.stderr,
        )
        return 1
    print(
        "Effigy registered for the local Codex user. Keep run.bat open and start a new Codex session."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
