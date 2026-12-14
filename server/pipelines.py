"""Asynchronous chains of ordinary Effigy jobs, shared by REST, MCP and CLI clients.

A chain owns only the job it submitted. Every completed step is a normal version.
Like jobs, run records live for the lifetime of this backend.
"""

import json
import re
import threading
import uuid
from copy import deepcopy
from dataclasses import dataclass, field

from server import jobs, library, presets, soundrefs
from server.library import ApiError

_RUNNING = ("queued", "running")
_lock = threading.Lock()  # serialise cancellation, submission and status snapshots, never GPU work


@dataclass
class _Run:
    plan: list[dict]
    data: dict
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


_runs: dict[str, _Run] = {}
_active: dict[str, _Run] = {}


def _invalid(message):
    raise ApiError(400, "bad_params", message)


def _resolve(value, versions):
    """Validate and substitute only explicit references. A prompt is always literal text."""
    if isinstance(value, list):
        return [_resolve(v, versions) for v in value]
    if isinstance(value, dict):
        if "$version" in value:
            name = value["$version"]
            if len(value) != 1 or not isinstance(name, str) or name not in versions:
                _invalid("$version must refer to an earlier step id.")
            return versions[name]
        return {k: _resolve(v, versions) for k, v in value.items()}
    return value


def _plan(steps: list[dict]) -> list[dict]:
    if not isinstance(steps, list) or not 1 <= len(steps) <= 64:
        _invalid("A pipeline needs 1 to 64 steps.")
    try:
        json.dumps(steps, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        _invalid("Use JSON values and finite numbers in pipeline steps.")
    allowed = {p.stem for p in (jobs.ROOT / "steps").glob("[a-z]*.py")}
    names, plan, previous, recordings = {}, [], "input", set()
    for i, item in enumerate(steps, 1):
        if not isinstance(item, dict) or item.keys() - {"id", "step", "params", "on"}:
            _invalid(f"Step {i} must be an object with step and optional id, params and on.")
        name, step = item.get("id", f"s{i}"), item.get("step")
        if not isinstance(name, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,64}", name):
            _invalid(f"Step {i} needs a short id using letters, numbers, - or _.")
        if name in names or name in ("previous", "input"):
            _invalid(f"Step {i} has a duplicate or reserved id.")
        if not isinstance(step, str) or step not in allowed:
            _invalid(f"Step {i} needs a public Effigy step. See describe_steps.")
        on = item.get("on", "previous")
        if on == "previous":
            on = previous
        if not isinstance(on, str) or (on != "input" and on not in names):
            _invalid(f"Step {name} must use input, previous or an earlier id for on.")
        params = item.get("params", {})
        if not isinstance(params, dict) or "$version" in params:
            _invalid(f"Step {name} needs a params object.")
        # Keep references in the plan until the actual version names exist.
        try:
            params = _resolve(params, names)
        except RecursionError:
            _invalid(f"Step {name} parameters are too deeply nested.")
        if "preset" in params:
            preset = params["preset"]
            if not isinstance(preset, str):
                _invalid(f"Step {name} needs a preset name.")
            if preset in presets.PRESETS.get(step, {}):
                del params["preset"]
                params = presets.PRESETS[step][preset] | params
            elif not (step == "trellis2" and preset == "best"):
                _invalid(f"Unknown preset {preset!r} for {step}.")
        if step == "export" and "sfx" in params:
            sfx = params["sfx"]
            if not isinstance(sfx, dict):
                _invalid(f"Step {name} needs an sfx object.")
            if "reference" in sfx:
                token = sfx["reference"]
                if not isinstance(token, str) or not re.fullmatch("[a-f0-9]{32}", token):
                    _invalid(f"Step {name} needs a valid sound reference id.")
                if token in recordings:
                    _invalid("Each export requires a separate temporary recording.")
                recordings.add(token)
        names[name] = {"$version": name}
        previous = name
        plan.append({"id": name, "step": step, "on": on, "params": params})
    return plan


def _get(pipeline_id: str) -> _Run:
    if pipeline_id not in _runs:
        raise ApiError(404, "not_found", f"No pipeline {pipeline_id!r} in this server session.")
    return _runs[pipeline_id]


def _snapshot(run: _Run) -> dict:
    data = deepcopy(run.data)
    if job_id := data["job_id"]:
        job = jobs.get(job_id)
        data.update(progress=job.progress, text=job.text)
    return data


def active(asset_id: str | None = None) -> bool:
    with _lock:
        return bool(_active) if asset_id is None else asset_id in _active


def status(pipeline_id: str) -> dict:
    with _lock:
        return _snapshot(_get(pipeline_id))


def status_list(asset_id: str = "") -> list[dict]:
    """Reconnect after a client restart without launching a second copy."""
    with _lock:
        results = []
        for run in reversed(_runs.values()):
            if not asset_id or asset_id == run.data["asset_id"]:
                results.append(_snapshot(run))
                if len(results) == 20:
                    break
        return results


def start(asset_id: str, parent: str | None, steps: list[dict], dry_run: bool = False) -> dict:
    plan = _plan(steps)
    if asset_id or not dry_run:
        library.asset_dir(asset_id)
    if parent is not None:
        library.version_dir(asset_id, parent)
    data = {
        "pipeline_id": None,
        "asset_id": asset_id,
        "parent": parent,
        "status": "planned" if dry_run else "queued",
        "step_id": None,
        "job_id": None,
        "version": None,
    }
    if dry_run:
        return data | {"steps": [s | {"status": "planned"} for s in plan]}
    with _lock:
        if existing := _active.get(asset_id):
            if existing.plan == plan and existing.data["parent"] == parent:
                return _snapshot(existing)
            raise ApiError(
                409, "busy", f"Pipeline {existing.data['pipeline_id']} is busy on {asset_id}."
            )
        for item in plan:
            if (
                item["step"] == "export"
                and (token := item["params"].get("sfx", {}).get("reference"))
                and not soundrefs.path(asset_id, token).is_file()
            ):
                raise ApiError(400, "missing_input", "Upload the sound reference again.")
        rows = [{k: s[k] for k in ("id", "step", "on")} | {"status": "queued"} for s in plan]
        data.update(pipeline_id=uuid.uuid4().hex[:12], steps=rows)
        run = _Run(plan, data)
        run.thread = threading.Thread(target=_work, args=(run,), daemon=True)
        _runs[data["pipeline_id"]] = _active[asset_id] = run
        try:
            run.thread.start()
        except RuntimeError:
            del _active[asset_id], _runs[data["pipeline_id"]]
            raise
        return _snapshot(run)


def _finish(run, state, error=None):
    """Called under the lock, before another chain can use this asset."""
    data = run.data
    for row, item in zip(data["steps"], run.plan, strict=True):
        if row["status"] == "queued":
            row["status"] = "skipped"
        if item["step"] == "export" and state != "done":
            soundrefs.cleanup(jobs.Job(data["asset_id"], "export", None, item["params"]))
    if error:
        data["error"] = error
    data.update(status=state, job_id=None)
    del _active[data["asset_id"]]
    run.plan.clear()  # retain only the status record after the chain ends


def _work(run: _Run):
    data = run.data
    versions = {}
    try:
        for item, row in zip(run.plan, data["steps"], strict=True):
            with _lock:
                if run.stop.is_set():
                    return _finish(run, "cancelled")
                data.update(status="running", step_id=row["id"])
                row["status"] = "running"
                parent = data["parent"] if row["on"] == "input" else versions[row["on"]]
                params = _resolve(item["params"], versions)
                # Initial requests deduplicate at the chain level. Each job belongs to this run.
                job, _ = jobs.submit(data["asset_id"], row["step"], parent, params)
                row["job_id"] = data["job_id"] = job.id
            while job.status in _RUNNING:
                run.stop.wait(0.1)
            with _lock:
                data["job_id"] = None
                row["status"] = job.status
                if job.status != "done":
                    row["error"] = job.error or {"code": job.status, "message": "Step cancelled."}
                    return _finish(run, job.status, row["error"])
                versions[row["id"]] = row["version"] = data["version"] = job.version
        with _lock:
            data["step_id"] = None
            _finish(run, "done")
    except Exception as e:  # noqa: BLE001 - a failed submission must not leave the asset busy
        with _lock:
            row["status"] = "failed"
            row["error"] = {"code": getattr(e, "code", "failed"), "message": str(e)}
            _finish(run, "failed", row["error"])


def cancel(pipeline_id: str) -> dict:
    with _lock:
        run = _get(pipeline_id)
        if run.data["status"] in _RUNNING:
            run.stop.set()
            if job_id := run.data["job_id"]:
                jobs.cancel(job_id)
    # No model runs in this thread. The job process is managed by jobs.cancel.
    run.thread.join()
    return status(pipeline_id)


def shutdown() -> None:
    with _lock:
        pending = [r.data["pipeline_id"] for r in _active.values()]
    for pipeline_id in pending:
        cancel(pipeline_id)
