"""The Effigy MCP server (stdio): the Effigy library and steps as tools for an agent (IMPLEMENTATION.md §3.7).

A thin client of the backend's REST API (EFFIGY_API, else 127.0.0.1 on EFFIGY_PORT or the port chosen in
Setup, else 8000), so it needs the
backend running. Versions are append-only: no tool deletes or overwrites anything. Requests carry no
Origin header and go to 127.0.0.1, which is what the API's Host/Origin check lets through.
"""

import ast
import contextlib
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import anyio.from_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import (
    ToolError,
)  # its message reaches the agent; others are hidden
from mcp.server.mcpserver.utilities.types import Image
from mcp.types import ToolAnnotations

ROOT = Path(__file__).resolve().parents[1]


def _api() -> str:
    """EFFIGY_API, else 127.0.0.1 on EFFIGY_PORT or the port chosen in Setup (settings.json, as the backend reads
    it at start), else 8000."""
    if api := os.environ.get("EFFIGY_API"):
        return api
    f = Path(os.environ.get("EFFIGY_SETTINGS") or ROOT / "settings.json")
    try:
        saved = json.loads(f.read_text(encoding="utf-8")).get("port")
    except (OSError, ValueError):
        saved = None
    return f"http://127.0.0.1:{os.environ.get('EFFIGY_PORT') or saved or 8000}"


API = _api()
GUIDE = Path(__file__).with_name("SKILL.md")


def _hints(read_only=False, idempotent=False) -> ToolAnnotations:
    return ToolAnnotations(
        read_only_hint=read_only,
        destructive_hint=False,  # append-only: nothing is deleted or overwritten
        idempotent_hint=read_only or idempotent,
        open_world_hint=False,
    )


READ, ADD, SAME = _hints(True), _hints(), _hints(idempotent=True)
STOP = ToolAnnotations(  # cancelling throws away the work done so far
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)

INSTRUCTIONS = (
    "Effigy manages versioned local 3D, 2D, material and sound outputs. Check studio_status and "
    "describe_pipeline. Use run_pipeline with a recipe or custom steps, then pipeline_status. Use "
    "describe_steps and run_step for individual jobs, job_status for progress and look to inspect. "
    "Never guess asset or version ids. Prefer a dry run before GPU work. Check licences, validation "
    "and rig fit. Use copy_export on a completed export. Read effigy://guide for details."
)
server = MCPServer("effigy", instructions=INSTRUCTIONS)


# --- the API ----------------------------------------------------------------------------------


def _err(e: urllib.error.HTTPError) -> ToolError:
    try:
        err = json.load(e).get("error", {})
    except ValueError:
        err = {}
    return ToolError(f"{err.get('code', e.code)}: {err.get('message', e.reason)}")


def api(method: str, path: str, body=None, raw: bool = False, timeout: int = 300):
    """JSON in and out (`raw`: the response bytes); an API error becomes a ToolError, not a crash."""
    headers = {} if body is None else {"content-type": "application/json"}
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(API + path, data, headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read() if raw else json.load(r)
    except urllib.error.HTTPError as e:
        raise _err(e) from None
    except urllib.error.URLError as e:
        raise ToolError(
            f"unreachable: Effigy backend not at {API} ({e.reason}), start run.bat"
        ) from None


def _q(s: str) -> str:
    return urllib.parse.quote(s, safe="")


def _file_url(asset_id: str, version: str, name: str) -> str:
    return f"{API}/files/{_q(asset_id)}/{_q(version)}/{'/'.join(map(_q, name.split('/')))}"


# --- what the UI calls a version (ui/src/workflow.ts `label`) ---------------------------------

STEP_LABELS = {
    "textures": "Texture edit",
    "brief": "Description",
    "concepts": "Concept images",
    "prep": "Cut-out reference",
    "vecshape": "VecShape mesh",
    "direct3d": "Direct3D V3 mesh",
    "normal": "Aligned surface normals",
    "canon": "Re-posed reference",
    "transform": "Moved model",
    "blender": "Blender edit",
    "claude": "Claude edit",
    "clean": "Cleaned",
    "remesh": "Simplified",
    "uv": "Unwrapped",
    "bake": "Textured model",
    "project": "Face from image",
    "refine": "Refined texture",
    "rig_fit": "Skeleton",
    "rig_skin": "Skinned model",
    "anim": "Animated model",
    "anim_edit": "Edited animation",
    "motion": "Motion from text",
    "import_motion": "Animation from a file",
    "parts": "Parts",
    "pixelize": "Pixel art",
    "redraw": "Redrawn picture",
    "sprites": "Sprites",
}
PROFILES = {
    "godot": "Godot",
    "unreal": "Unreal",
    "unity": "Unity",
    "web": "Web / AR",
    "obj": "OBJ",
    "print": "3D print",
    "godot-2d": "Godot 2D",  # M53: a sprite sheet (pixelize, sprites)
    "unreal-2d": "Unreal Paper2D",
    "textures": "Texture set",
}


def label(m: dict) -> str:
    step, out = m["step"], m.get("outputs", {})
    par, met = m.get("params") or {}, m.get("metrics") or {}
    if step == "textures":
        return {
            "upscale": "Upscaled texture",
            "resize": "Resized texture",
            "generate": "Generated texture",
            "retexture": "New texture set",
            "replace": "Replaced map",
            "apply": "Applied material",
            "import": "Imported material",
            "enhance": "Enhanced texture",
            "surface": "Estimated surface maps",
            "extract": "Saved material",
            "adjust": "Adjusted texture",
            "create": "New texture",
            "seamless": "Repeating texture",
        }.get(par.get("op"), "Texture edit")
    if step == "upload":
        if any(k != "model" and f.endswith(".glb") for k, f in out.items()):
            return "Imported model"
        return "Original file" if "model" in out else "Uploaded picture"
    if step == "import_model":
        if "rigged_anim" in out:
            return "Imported animation"
        return "Imported rig" if "rigged" in out else "Imported model"
    if step == "export":
        return f"Export: {PROFILES.get(str(met.get('profile')), met.get('profile', ''))}"
    if step == "trellis2":
        return (
            "Retextured model"
            if par.get("op") == "texture"
            else f"Generated model ({par.get('weights', '')})"
        )
    if step == "parts":
        if par.get("op") == "views":
            return "Parts: views"
        names = [n for n in (met.get("parts") or {}) if n != "Body"]
        return f"Parts: {', '.join(names)}" if names else "Parts"
    if step == "validate":
        return f"Checks: {met['fail']} failed" if met.get("fail") else "Checks"
    if m.get("provenance") == "blender_pull":
        return STEP_LABELS["blender"]
    if m.get("provenance") == "claude_run":
        return STEP_LABELS["claude"]
    return STEP_LABELS.get(step, step)


# --- reading ----------------------------------------------------------------------------------


@server.tool(annotations=READ)
def list_assets(
    query: str = "", limit: int = 30, offset: int = 0, kind: str = "", folder: str = ""
) -> dict:
    """Use this first to find an asset id: lists the library, newest first, optionally only assets whose
    name or id contains `query`. Returns {assets: [{id, name, created, versions, newest: {version, label},
    folder?, tags?, archived?}], total, folders}; page with limit (1-100) and offset. kind: texture (standalone
    materials), 2d, 3d, or empty for all. folder: only assets in that library folder or a folder inside it
    ("Props/Crates" is Crates inside Props). `folders`: every folder in the library."""
    q = query.lower()
    every = api("GET", "/api/assets")
    found = [a for a in every if q in a["id"].lower() or q in a["name"].lower()]
    if kind not in ("", "texture", "2d", "3d"):
        raise ToolError("bad_params: kind must be texture, 2d, 3d or empty")
    found = [a for a in found if not kind or a.get("kind", "3d") == kind]
    f = folder.strip().strip("/")
    found = [a for a in found if not f or _inside(a.get("folder", ""), f)]
    found.sort(key=lambda a: a.get("updated", ""), reverse=True)
    page = []
    for a in found[max(0, offset) :][: max(1, min(limit, 100))]:
        vs = api("GET", f"/api/assets/{_q(a['id'])}")["versions"]
        newest = {"version": vs[-1]["version"], "label": label(vs[-1])} if vs else None
        page.append(
            {k: a[k] for k in ("id", "name", "created")}
            | {"kind": a.get("kind", "3d"), "versions": len(vs), "newest": newest}
            | {k: a[k] for k in ("folder", "tags", "archived") if a.get(k)}
        )
    return {"assets": page, "total": len(found), "folders": _folders(every)}


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder + "/")


def _folders(assets: list[dict]) -> list[str]:
    """Every folder and each one above it (a folder exists while an asset is under it)."""
    parts = (a["folder"].split("/") for a in assets if a.get("folder"))
    return sorted({"/".join(p[: i + 1]) for p in parts for i in range(len(p))})


@server.tool(annotations=READ)
def get_asset(asset_id: str) -> dict:
    """Use this to see what an asset holds before choosing a parent version: every version with its step,
    label (as the app shows it), parent, created time, output file names and numeric metrics."""
    a = api("GET", f"/api/assets/{_q(asset_id)}")
    versions = [
        {
            "version": m["version"],
            "step": m["step"],
            "label": label(m),
            "parent": m.get("parent"),
            "created": m.get("created"),
            "outputs": list(m.get("outputs", {}).values()),
            "metrics": {
                k: v
                for k, v in (m.get("metrics") or {}).items()
                if isinstance(v, int | float | str | bool)
            },
        }
        for m in a["versions"]
    ]
    return {
        "id": asset_id,
        "name": a["asset"].get("name"),
        "kind": a["asset"].get("kind", "3d"),
        "versions": versions,
    }


@server.tool(annotations=READ)
def get_version(asset_id: str, version: str) -> dict:
    """Use this for the full meta.json of one version: outputs, params, metrics, parent, licences, note."""
    for meta in api("GET", f"/api/assets/{_q(asset_id)}")["versions"]:
        if meta["version"] == version:
            return meta
    raise ToolError(f"not_found: no version {version!r} in {asset_id!r}, list them with get_asset")


@server.tool(annotations=READ)
def describe_steps(step: str = "") -> dict:
    """Use this to learn what the steps are and which params they take. Without `step`: the guide's summary
    and every runnable step with its purpose, its input and its presets. With `step`: that step's whole
    docstring (the params) and presets. The full how-to is the resource effigy://guide."""
    presets = api("GET", "/api/steps")

    def doc(name: str) -> str:
        return (
            ast.get_docstring(ast.parse((ROOT / "steps" / f"{name}.py").read_text("utf-8"))) or ""
        )

    if step:
        if step not in presets:
            raise ToolError(f"not_found: no step {step!r}, call describe_steps() for the list")
        return {"step": step, "doc": doc(step), "presets": presets[step]}
    summary = re.search(r"^description:\s*(.+)$", GUIDE.read_text("utf-8"), re.MULTILINE)
    steps = {}
    for name, p in presets.items():
        text = doc(name)
        into = re.search(r"(?:\bInput|\bin):\s*([^\n]*)", text)
        steps[name] = {
            "does": text.split("\n", 1)[0],
            "in": into[1][:160] if into else "",
            "presets": list(p),
        }
    return {"guide": summary[1] if summary else "", "steps": steps}


@server.tool(annotations=READ, structured_output=False)
def look(asset_id: str, version: str, clip: str = "", size: int = 768) -> list:
    """Use this to see a version: a mesh as a 2x2 sheet (front, right, back, three-quarter; textured if it
    has textures), a picture version as a grid, and with `clip` four frames of that animation clip. `size`
    256-1024. Returns one PNG and the path of the cached file."""
    size = max(256, min(size, 1024))
    path = f"/api/assets/{_q(asset_id)}/versions/{_q(version)}/look?clip={_q(clip)}&size={size}"
    req = urllib.request.Request(API + path)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            png, where = r.read(), r.headers.get("X-Effigy-File")
    except urllib.error.HTTPError as e:
        raise _err(e) from None
    except urllib.error.URLError as e:
        raise ToolError(
            f"unreachable: Effigy backend not at {API} ({e.reason}), start run.bat"
        ) from None
    return [
        Image(data=png, format="png"),
        *([f"saved at {urllib.parse.unquote(where)}"] if where else []),
    ]


@server.tool(annotations=READ)
def read_file(asset_id: str, version: str, name: str) -> dict:
    """Use this to read a JSON or text output of a version (report.json, skeleton.json, clips.json, qa.json,
    checklist.json, edit.json, meta.json, brief.yaml), at most 200 KB. For a picture or a mesh use look, or export."""
    meta = get_version(asset_id, version)
    if name != "meta.json" and name not in meta.get("outputs", {}).values():
        raise ToolError(f"not_found: {name!r} is not an output of {version}, see get_asset")
    if not name.endswith((".json", ".txt", ".yaml", ".yml", ".md", ".csv")):
        raise ToolError(f"not_readable: {name!r} is not text, use look, or export")
    try:
        with urllib.request.urlopen(_file_url(asset_id, version, name), timeout=30) as r:
            data = r.read(200_001)
    except urllib.error.HTTPError as e:
        raise _err(e) from None
    if len(data) > 200_000:
        raise ToolError(f"too_large: {name!r} is over 200 KB, read a smaller output")
    return {"name": name, "text": data.decode("utf-8", "replace")}


@server.tool(annotations=READ)
def fit_check(asset_id: str, version: str) -> dict:
    """Use this on a rig_fit or rig_skin version to score how well its skeleton sits in its mesh (joints
    outside the mesh, bone lengths); run it before skinning, fix the markers with run_step rig_fit."""
    return api("POST", f"/api/assets/{_q(asset_id)}/versions/{_q(version)}/fit-check", {})


@server.resource("effigy://guide", mime_type="text/markdown")
def guide() -> str:
    """How to use Effigy: pipelines, steps, animation edits, checking, exporting."""
    return GUIDE.read_text("utf-8")


# --- jobs -------------------------------------------------------------------------------------


def _progress(ctx: Context, job: dict) -> None:
    with contextlib.suppress(Exception):  # a courtesy: the loop's result does not depend on it
        anyio.from_thread.run(ctx.report_progress, job.get("progress", 0), 1, job.get("text", ""))


def _wait(job_id: str, wait_s: float, ctx: Context, own: bool) -> dict:
    """Poll a job each second for at most wait_s (0..45): the finished job, or status running. If this call
    is cancelled and started the job (`own`), the job is cancelled too."""
    end = time.monotonic() + max(0.0, min(wait_s, 45.0))
    try:
        while True:
            j = api("GET", f"/api/jobs/{_q(job_id)}")
            if j["status"] == "done":
                return j
            if j["status"] == "cancelled":
                raise ToolError(
                    "cancelled: the job was cancelled, run the step again if it is still wanted"
                )
            if j["status"] == "failed":
                e = j.get("error") or {}
                raise ToolError(
                    f"{e.get('code', 'failed')}: {e.get('message', 'the job failed')}"
                    ", adjust the params and run the step again"
                )
            _progress(ctx, j)
            anyio.from_thread.check_cancelled()
            if (left := end - time.monotonic()) <= 0:
                return j
            time.sleep(min(1.0, left))
    except (
        BaseException
    ) as e:  # this call cancelled (not an error): the job it started must not outlive it
        if own and not isinstance(e, Exception):
            with contextlib.suppress(Exception):
                api("POST", f"/api/jobs/{_q(job_id)}/cancel", {})
        raise


def _result(j: dict) -> dict:
    """A polled job as the tool result: done + its version's meta.json, or running + job_id."""
    if j["status"] == "done":
        return {
            "status": "done",
            "job_id": j["job_id"],
            "version": get_version(j["asset_id"], j["version"]),
        }
    return {k: j[k] for k in ("job_id", "progress", "text") if k in j} | {"status": "running"}


def _start(asset_id, parent, step, params, wait_s, ctx) -> dict:
    body = {"parent": parent, "params": params, "dedupe": True}
    job = api("POST", f"/api/assets/{_q(asset_id)}/steps/{_q(step)}", body)
    return _result(_wait(job["job_id"], wait_s, ctx, own=not job.get("deduped")))


@server.tool(annotations=ADD)
def run_step(
    asset_id: str,
    parent: str | None,
    step: str,
    params: dict | None = None,
    wait_s: float = 40,
    ctx: Context = None,
) -> dict:
    """Use this to run a pipeline step on a `parent` version (null for brief and other root steps); params
    are in describe_steps(step), or a preset's name as {"preset": "faithful"} (its params, yours on top;
    {"preset": "best"}: the best this card runs). Waits up to wait_s (0-45): {status: done, version: {meta.json}} or
    {status: running, job_id, progress}, then continue with job_status. The same request while a job for it
    runs returns that job. The result is a new version; nothing is overwritten."""
    return _start(asset_id, parent, step, params or {}, wait_s, ctx)


@server.tool(annotations=READ)
def job_status(job_id: str, wait_s: float = 0, ctx: Context = None) -> dict:
    """Use this to follow a job that run_step, validate, export or import_file left running: waits up to
    wait_s (0-45) for it; returns {status: running|done, job_id, progress, text, version}. A failure comes
    back as an error with its code and message."""
    return _result(_wait(job_id, wait_s, ctx, own=False))


@server.tool(annotations=STOP)
def cancel_job(job_id: str) -> dict:
    """Use this to stop a queued or running job (e.g. a wrong step); the job ends as cancelled and the
    library is unchanged. Returns {job_id, status}."""
    api("POST", f"/api/jobs/{_q(job_id)}/cancel", {})
    return {"job_id": job_id, "status": api("GET", f"/api/jobs/{_q(job_id)}")["status"]}


@server.tool(annotations=ADD)
def create_asset(name: str, kind: str = "") -> dict:
    """Use this to start an asset from a description: then run_step(asset_id, null, "brief", {prompt,
    category}). Returns {asset_id}: the name in lower case, other characters as _, cut at 36 characters (and
    _2, _3 when taken), so use the id it returns. kind="2d" for a picture, pixel-art or sprite asset (no 3D
    model); kind="texture" for a standalone material, then edit_texture op=create or generate.
    Leave it empty for a 3D asset. To start from a file use import_file or import_texture_set."""
    body = {"name": name} | ({"kind": kind} if kind else {})
    return {"asset_id": api("POST", "/api/assets", body)["id"]}


# --- organising the library (as the Library page does) ------------------------------------------


@server.tool(annotations=SAME)
def update_asset(
    asset_id: str,
    name: str | None = None,
    folder: str | None = None,
    tags: list[str] | None = None,
    archived: bool | None = None,
) -> dict:
    """Use this to organise the library: rename an asset, file it in a folder, tag or archive it (versions are
    untouched). folder: a path, "Props/Crates" is Crates inside Props (up to 8 names of 1-64 characters); a new
    one exists as soon as an asset is in it, "" takes the asset out of its folder. tags replaces the list.
    archived hides it from the Library's default view. Only the arguments given change. Returns the asset."""
    body = {"name": name, "folder": folder, "tags": tags, "archived": archived}
    return api(
        "PATCH", f"/api/assets/{_q(asset_id)}", {k: v for k, v in body.items() if v is not None}
    )


@server.tool(annotations=SAME)
def move_folder(folder: str, to: str = "") -> dict:
    """Use this to rename, move or remove a library folder: everything in `folder` and its subfolders moves
    to `to` keeping the structure below it ("Props/Crates" to "Kit" makes "Kit/Small" of "Props/Crates/Small";
    to "Props" puts Crates' contents in Props). to="" moves them to the top level: that removes the folder.
    No asset is deleted. Returns {moved: [{asset_id, folder}]}."""
    f, t = folder.strip().strip("/"), to.strip().strip("/")
    if not f:
        raise ToolError("bad_params: folder is the path of an existing folder, e.g. Props/Crates")
    if _inside(t, f) and t != f:
        raise ToolError(f"bad_params: {to!r} is inside {folder!r}; pick a folder outside it")
    moved = [a for a in api("GET", "/api/assets") if _inside(a.get("folder", ""), f)]
    if not moved:
        raise ToolError(f"not_found: no folder {folder!r}; list_assets returns `folders`")
    out = []
    for a in moved:
        dest = (t + a["folder"][len(f) :]).strip("/")
        api("PATCH", f"/api/assets/{_q(a['id'])}", {"folder": dest})
        out.append({"asset_id": a["id"], "folder": dest})
    return {"moved": out}


# --- import and export ------------------------------------------------------------------------

MODELS = {
    ".glb",
    ".gltf",
    ".fbx",
    ".usdz",
    ".usdc",
    ".usd",
    ".usda",
    ".obj",
    ".ply",
    ".stl",
    ".zip",
}
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".tga"}
VIDEOS = {".mp4", ".mov", ".webm"}


@server.tool(annotations=ADD)
def import_file(
    path: str = "",
    name: str = "",
    still: bool = False,
    kind: str = "",
    library_file: str = "",
    asset_id: str = "",
    wait_s: float = 40,
    ctx: Context = None,
) -> dict:
    """Use this to bring a local file into the library as a new asset: an absolute path to a model (.glb
    .gltf .fbx .obj .stl .ply .usd*), a .zip of one, a picture (.png .jpg .webp) or a video (.mp4 .mov
    .webm), at most 1 GB. A model runs import_model (a known skeleton is kept unless still=true), a picture
    runs prep (the cut-out for 3D) unless kind="2d" (a wallpaper, tile or sprite picture: only uploaded,
    into a 2D asset); a video only uploads (run mocap yourself). Instead of `path`, library_file
    "<asset_id>/<version>/<file>" takes a picture already in the library: a 2D character's picture into a
    new 3D asset to animate (the app's Animate this character). With asset_id the file is only uploaded,
    as a new version of that existing asset (e.g. redraw's `protect` mask beside its picture), nothing runs.
    Returns {asset_id, upload, ...} like run_step."""
    source = None
    if library_file:  # a picture of another asset, through the API: the agent needs no library path
        src, version, file = (library_file.split("/", 2) + ["", ""])[:3]
        if not file:
            raise ToolError(
                f"bad_path: library_file {library_file!r} is <asset_id>/<version>/<file>"
            )
        data = api(
            "GET", f"/files/{_q(src)}/{_q(version)}/{'/'.join(map(_q, file.split('/')))}", raw=True
        )
        source = api("GET", f"/api/assets/{_q(src)}")["asset"]
        p, size = Path(file), len(data)
        name = name or f"{source.get('name') or src} ({'2D' if kind == '2d' else '3D'})"
    else:
        p = Path(path)
        if not p.is_absolute() or not p.is_file():
            raise ToolError(f"bad_path: {path!r} must be the absolute path of an existing file")
        size = p.stat().st_size
    ext = p.suffix.lower()
    if ext not in MODELS | PICTURES | VIDEOS:
        raise ToolError(
            f"bad_type: {ext!r} is not a model, .zip, picture or video, convert it first"
        )
    if size > 2**30:
        raise ToolError(f"too_large: {size >> 20} MB, uploads are limited to 1024 MB")
    into = asset_id
    if into:
        api("GET", f"/api/assets/{_q(into)}")  # not_found before streaming the file
    else:
        body = {"name": name or p.stem} | ({"kind": kind} if kind else {})
        asset_id = api("POST", "/api/assets", body)["id"]
    # a file streams from disk with a Content-Length, never read whole; a library picture is in memory already
    with io.BytesIO(data) if library_file else p.open("rb") as f:
        req = urllib.request.Request(
            f"{API}/api/assets/{_q(asset_id)}/upload/{_q(p.name)}",
            f,
            {"content-length": str(size), "content-type": "application/octet-stream"},
            method="PUT",
        )
        stays = "" if into else f", the empty asset {asset_id} stays"
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                upload = json.load(r)["version"]
        except urllib.error.HTTPError as e:
            raise ToolError(f"{_err(e)}{stays}") from None
        except (urllib.error.URLError, OSError) as e:
            raise ToolError(f"upload_failed: {e}{stays}; is run.bat running?") from None
    head = {"asset_id": asset_id, "upload": upload}
    if into:
        return head | {
            "status": "uploaded",
            "note": f"a new version {upload} of {asset_id}, nothing ran",
        }
    if kind == "texture":
        if ext in PICTURES:
            return head | _start(
                asset_id,
                upload,
                "textures",
                {"op": "import", "uploads": {"basecolor": upload}},
                wait_s,
                ctx,
            )
        if ext == ".glb":
            return head | _start(
                asset_id,
                upload,
                "textures",
                {
                    "op": "extract",
                    "source_asset": asset_id,
                    "source_version": upload,
                    "source_material": 0,
                },
                wait_s,
                ctx,
            )
        return head | {
            "status": "uploaded",
            "note": "For a standalone material, use exported PBR images or an embedded-texture GLB; native engine containers need export first.",
        }
    if ext in VIDEOS:
        return head | {
            "status": "uploaded",
            "note": "a video has no step yet: run_step mocap on it",
        }
    if kind == "2d" and ext in PICTURES:
        note = "a 2D picture: run_step pixelize on it, or redraw (op upscale | redraw) to enlarge or redraw it"
        return head | {"status": "uploaded", "note": note}
    step, params = ("prep", {}) if ext in PICTURES else ("import_model", {"rig": not still})
    # a flat picture (a 2D asset's) makes a cardboard model: the redraw comes first
    if source and source.get("kind") == "2d" and ext in PICTURES:
        head["next"] = 'on the prep: canon {"look": "render"}, then prep on that, then trellis2'
    return head | _start(asset_id, upload, step, params, wait_s, ctx)


@server.tool(annotations=ADD)
def import_batch(
    source: str,
    only: list[str] | None = None,
    limit: int = 0,
    license: str = "",
    dry_run: bool = False,
) -> dict:
    """Use this to import many model files at once: `source` is the absolute path of a folder (every model file under
    it: .glb .fbx .obj .stl .ply .usd* .zip, named after the file, tagged with its subfolders; a .gltf is skipped,
    zip it with its .bin) or of a manifest: effigy-import/1 ({"schema", "defaults", "items": [{"file", "name"?,
    "tags"?, "category"?, "source"?, "license"?, "restricted"?, "rig"?}]}, files relative to it) or a Parkour
    library.json. Each file becomes a still model (import_model) with its tags, one at a time; an item with
    "rig": true keeps its known skeleton (a character). `license`: the licence of files that
    name none (a folder's: all); without a clean one (CC0-1.0, MIT, Apache-2.0, or "own": the owner's own work) a
    file is imported restricted and export refuses it, so ask the owner when unsure. A rerun skips unchanged files
    and re-imports changed ones into the same asset, keeping the tags given to it since. dry_run=true lists the items and what would happen (new |
    update | skip), creating nothing. `only`: names or source keys containing one of these words; `limit`: the first
    n. Returns {batch_id, items}: follow it with batch_status."""
    body = {"source": source, "only": only or None, "limit": limit or None, "license": license}
    return api("POST", "/api/import/batch", body | {"dry_run": dry_run})


@server.tool(annotations=READ)
def batch_status(batch_id: str, wait_s: float = 0) -> dict:
    """Use this to follow an import_batch: waits up to wait_s (0-45) for it to finish; returns {status: running |
    done | cancelled, counts, items: [{name, status: queued | running | done | skipped | failed, asset_id?, version?,
    error?}]}."""
    end = time.monotonic() + max(0.0, min(wait_s, 45.0))
    while (b := api("GET", f"/api/import/batch/{_q(batch_id)}"))["status"] == "running":
        if time.monotonic() >= end:
            break
        time.sleep(1)
    keep = ("name", "status", "asset_id", "version", "reason", "error")
    return b | {"items": [{k: it[k] for k in keep if k in it} for it in b["items"]]}


TEXTURE_ROLES = {"basecolor", "roughness", "metallic", "normal", "ao", "height", "emissive"}
TEXTURE_OPS = {
    "create",
    "generate",
    "import",
    "replace",
    "adjust",
    "settings",
    "resize",
    "upscale",
    "enhance",
    "edit",
    "project",
    "retexture",
    "apply",
    "extract",
    "surface",
    "seamless",
}


@server.tool(annotations=READ)
def inspect_textures(asset_id: str, version: str) -> dict:
    """Use this before editing textures: lists material slots, maps, dimensions, colour spaces, settings,
    UV/AI capabilities and restrictions for a model or standalone material. Choose a material index from this result."""
    return api("GET", f"/api/assets/{_q(asset_id)}/versions/{_q(version)}/textures")


@server.tool(annotations=READ, structured_output=False)
def texture_map(
    asset_id: str, version: str, role: str = "basecolor", material: int = 0, size: int = 1024
) -> list:
    """Use this to see a material's basecolor, roughness, metallic, normal, ao, height or emissive map.
    Returns a PNG preview up to size 256-2048. Original resolution/bit depth is retained in exports, not this preview."""
    if role not in TEXTURE_ROLES:
        raise ToolError("bad_params: choose an existing texture map role")
    from PIL import Image as PILImage

    data = api(
        "GET",
        f"/api/assets/{_q(asset_id)}/versions/{_q(version)}/textures/image?material={material}&role={_q(role)}",
        raw=True,
    )
    with PILImage.open(io.BytesIO(data)) as image:
        image = image.convert("RGBA")
        image.thumbnail((max(256, min(size, 2048)),) * 2)
        output = io.BytesIO()
        image.save(output, format="PNG")
    return [Image(data=output.getvalue(), format="png")]


@server.tool(annotations=ADD)
def edit_texture(
    asset_id: str,
    parent: str | None,
    op: str,
    params: dict | None = None,
    wait_s: float = 40,
    ctx: Context = None,
) -> dict:
    """Use this for every texture workflow; saves a new version and keeps model geometry, rigs and animation.
    op: create (color,size,tileable), generate (prompt,size,tileable; standalone colour), upscale (role,size),
    resize (role,size; normals normalized), enhance (prompt,strength), edit (prompt,region upload,mask_source),
    project (reference face), retexture (image=prep version,size; model colour/roughness/metallic),
    adjust (role,brightness,contrast,saturation,hue), settings (roughness,metallic,alpha_mode),
    replace/import (uploads={role:upload version},normal_convention), surface (estimated missing maps),
    seamless (edge blend), apply (source_asset,source_version,source_material,mapping=atlas|repeat,repeat,rotation),
    extract (source_asset,source_version,source_material). material selects the destination slot; role defaults
    basecolor; size is width 64-4096 with a 16MP limit. Paint externally, import_file(asset_id=...), then replace.
    AI upscales colour/emissive only. Standalone surface maps are estimates, not full-PBR synthesis.
    For warm repeated generation use run_step concepts (op=image|tile), then textures (op=settings) on its result.
    describe_steps("textures") and effigy://guide give detailed params. Poll job_status if still running."""
    if op not in TEXTURE_OPS:
        raise ToolError("bad_params: unknown texture operation; see describe_steps('textures')")
    return _start(asset_id, parent, "textures", {**(params or {}), "op": op}, wait_s, ctx)


@server.tool(annotations=ADD)
def extract_material(asset_id: str, version: str, material: int = 0, name: str = "") -> dict:
    """Use this to save one model material into a new standalone Texture / Material asset. Copies its maps,
    settings, credits and restrictions; later source edits do not change it. Returns asset and version metadata."""
    return api(
        "POST",
        f"/api/assets/{_q(asset_id)}/versions/{_q(version)}/textures/extract",
        {"material": material, "name": name},
    )


@server.tool(annotations=ADD)
def import_texture_set(
    name: str,
    paths: dict[str, str] | None = None,
    packed_path: str = "",
    packing: str = "orm",
    normal_convention: str = "OpenGL",
    tileable: bool = False,
    wait_s: float = 40,
    ctx: Context = None,
) -> dict:
    """Use this to import base images or exported engine PBR maps into a new standalone material.
    paths maps basecolor/roughness/metallic/normal/ao/height/emissive to absolute PNG/JPEG/WebP/TIFF/TGA paths.
    packed_path optionally imports glTF/Unreal ORM (R AO,G roughness,B metallic), Unity HDRP unity_mask
    (R metallic,G AO,A smoothness), or unity_metallic (R metallic,A smoothness); smoothness is inverted.
    Separate maps override packed channels. normal_convention: OpenGL or DirectX. Each image <=16MP.
    Native .mat/.uasset files need exported textures; for embedded-texture GLB use import_file(kind="texture").
    Returns asset_id and job result. Poll job_status if running. All source files are copied, never modified."""
    paths = paths or {}
    if set(paths) - TEXTURE_ROLES or not (paths or packed_path):
        raise ToolError("bad_params: supply known map roles or packed_path")
    if packing not in ("orm", "unity_mask", "unity_metallic") or normal_convention not in (
        "OpenGL",
        "DirectX",
    ):
        raise ToolError("bad_params: choose a supported packing and normal convention")
    for value in [*paths.values(), *([packed_path] if packed_path else [])]:
        path = Path(value)
        if not path.is_absolute() or not path.is_file() or path.suffix.lower() not in PICTURES:
            raise ToolError(
                f"bad_path: {value!r} must be an absolute path to a supported texture image"
            )
        if path.stat().st_size > 2**30:
            raise ToolError("too_large: each upload is limited to 1 GB")
    asset_id = create_asset(name, kind="texture")["asset_id"]
    uploads = {
        role: import_file(path=path, asset_id=asset_id)["upload"] for role, path in paths.items()
    }
    params = {
        "op": "import",
        "uploads": uploads,
        "tileable": tileable,
        "normal_convention": normal_convention,
    }
    parent = next(reversed(uploads.values())) if uploads else None
    if packed_path:
        parent = import_file(path=packed_path, asset_id=asset_id)["upload"]
        params.update(packed_upload=parent, packing=packing)
    return {"asset_id": asset_id} | _start(asset_id, parent, "textures", params, wait_s, ctx)


@server.tool(annotations=ADD)
def validate(asset_id: str, version: str, wait_s: float = 40, ctx: Context = None) -> dict:
    """Use this to check a version before exporting: runs the validate step and returns {status: done,
    items: [{name, status pass|warn|fail, ...}]}, or running + job_id like run_step. Fix fails first."""
    out = _start(asset_id, version, "validate", {}, wait_s, ctx)
    if out["status"] == "done":
        meta = out["version"]
        rel = meta.get("outputs", {}).get("checklist")
        if not rel:
            raise ToolError(f"no_checklist: {meta['version']} wrote none, see get_version")
        out["items"] = json.loads(read_file(asset_id, meta["version"], rel)["text"])["items"]
    return out


@server.tool(annotations=ADD)
def export(
    asset_id: str,
    version: str,
    profile: str,
    options: dict | None = None,
    to_folder: str = "",
    wait_s: float = 40,
    ctx: Context = None,
) -> dict:
    """Use this to export a version for godot|unreal|unity|web|print|obj, or a sprite sheet (pixelize,
    sprites) for godot-2d|unreal-2d, or profile textures for a standalone/model material ZIP and individual maps.
    Options include lods and collision. Textures takes material (slot index). Game profiles support
    footsteps stone/wood/grass, and sfx with prompt, seconds (0.5–10), seed, sync (once or feet), at
    (seconds for once), optional reference id from sound_reference and strength. Includes credits. to_folder: an existing absolute directory; the files are
    also copied into a new <asset>_<profile> folder in it (an existing one is refused). Returns {status,
    version, files}, or running + job_id."""
    target = None
    if to_folder:
        d = Path(to_folder)
        if not d.is_absolute() or not d.is_dir():
            raise ToolError(
                f"bad_path: to_folder {to_folder!r} must be an existing absolute directory"
            )
        target = d / re.sub(r"[^A-Za-z0-9_-]", "_", f"{asset_id}_{profile}")
        if target.exists():
            raise ToolError(
                f"exists: {target} exists, pick another to_folder or remove it yourself"
            )
    params = {"profile": profile} | (options or {})
    # an identical export already made is reused: an export that outlived wait_s is fetched by asking again
    same = [
        m
        for m in api("GET", f"/api/assets/{_q(asset_id)}")["versions"]
        if m["step"] == "export" and m.get("parent") == version and m.get("params") == params
    ]
    if same:
        out = {"status": "done", "version": same[-1]}
    else:
        out = _start(asset_id, version, "export", params, wait_s, ctx)
    if out["status"] != "done":
        return out | {
            "note": "still exporting: when job_status says done, call export again with the same "
            "arguments: it reuses this export" + (" and copies it into to_folder" if target else "")
        }
    meta = out["version"]
    files = list(meta["outputs"].values())
    if target:
        dests = [
            target / Path(rel).relative_to(profile) for rel in files
        ]  # outputs: <profile>/<file>
        try:
            target.mkdir()  # never into an existing folder: this is the check that counts
        except FileExistsError:
            raise ToolError(f"exists: {target} exists, pick another to_folder") from None
        try:
            for rel, dest in zip(files, dests, strict=True):
                dest.parent.mkdir(parents=True, exist_ok=True)
                with (
                    urllib.request.urlopen(
                        _file_url(asset_id, meta["version"], rel), timeout=300
                    ) as r,
                    dest.open("xb") as f,
                ):
                    shutil.copyfileobj(r, f)
        except (urllib.error.URLError, OSError) as e:
            shutil.rmtree(target, ignore_errors=True)  # no half-filled folder that blocks a retry
            raise ToolError(
                f"copy_failed: {e}; nothing was left in {to_folder}, try again"
            ) from None
        files = [str(d) for d in dests]
    return out | {"files": files}


# --- automation: every client uses the backend's scheduler and the same version history ----------


@server.tool(annotations=READ)
def studio_status() -> dict:
    """Use this first to check the local Effigy server, GPU/RAM, models, optional geometry engines,
    Python environments, Blender and current jobs. No installs. Missing model groups require Setup."""
    return api("GET", "/api/studio")


@server.tool(annotations=READ)
def describe_pipeline() -> dict:
    """Use this to see built-in recipes, options and custom step chaining before calling run_pipeline."""
    return api("GET", "/api/pipelines/recipes") | {
        "custom": 'steps is a list of {id,step,params,on}. id defaults to s1, s2 etc. on defaults to the previous result. Use input for parent, or a previous id. In params use {"$version":"id"} to insert an earlier result\'s version. See describe_steps.',
        "example": {
            "name": "Forest scout",
            "recipe": "game-character",
            "options": {
                "prompt": "A forest scout in a green coat",
                "preset": "fast",
                "clips": ["Walk"],
                "footsteps": "grass",
                "profile": "godot",
            },
            "dry_run": True,
        },
    }


@server.tool(annotations=ADD)
def run_pipeline(
    recipe: str = "",
    options: dict | None = None,
    steps: list[dict] | None = None,
    name: str = "",
    asset_id: str = "",
    parent: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Use this to schedule a complete local workflow and return its pipeline_id immediately.
    Give a new name OR an existing asset_id with optional parent version. Pass a recipe (game-prop,
    game-character, animated-export) and options, or steps from describe_steps. See describe_pipeline for
    exact options. dry_run=true expands and checks the plan without new assets, downloads or jobs.
    For a sound reference, create_asset first and pass its asset_id and options.sfx.reference from
    sound_reference. Poll pipeline_status, then inspect get_version and copy_export. Each new name
    creates another asset. After lost replies use list_pipelines before retrying. Jobs survive an MCP
    disconnect while Effigy stays open. Check the validate result even when the export succeeds."""
    return api(
        "POST",
        "/api/pipelines",
        {
            "recipe": recipe,
            "options": options or {},
            "steps": steps,
            "name": name,
            "asset_id": asset_id,
            "parent": parent,
            "dry_run": dry_run,
        },
    )


@server.tool(annotations=READ)
def pipeline_status(pipeline_id: str, wait_s: float = 0) -> dict:
    """Use this to follow run_pipeline. Wait 0 to 45 seconds. Returns current step and job, completed
    versions, last version and any failure. Status is queued, running, done, failed or cancelled."""
    end = time.monotonic() + min(max(wait_s, 0), 45)
    while True:
        row = api("GET", f"/api/pipelines/{_q(pipeline_id)}")
        remaining = end - time.monotonic()
        if row["status"] not in ("queued", "running") or remaining <= 0:
            return row
        anyio.from_thread.check_cancelled()
        time.sleep(min(1.0, remaining))


@server.tool(annotations=READ)
def list_pipelines(asset_id: str = "") -> dict:
    """Use this to find recent pipeline ids in this backend session, optionally for a single asset."""
    return api("GET", "/api/pipelines" + ("?asset_id=" + _q(asset_id) if asset_id else ""))


@server.tool(annotations=STOP)
def cancel_pipeline(pipeline_id: str) -> dict:
    """Use this to stop a pipeline and its current job. Completed versions stay available."""
    return api("POST", f"/api/pipelines/{_q(pipeline_id)}/cancel", {})


@server.tool(annotations=READ)
def list_clips(template: str = "mixamo52") -> dict:
    """Use this for installed motion clip names, including creature skeletons. Check licences before use."""
    return {"clips": api("GET", "/api/clips?template=" + _q(template))}


@server.tool(annotations=ADD)
def copy_export(asset_id: str, version: str, to_folder: str) -> dict:
    """Use this to copy an already completed export including credits, sound and JSON into a new
    asset_profile directory in an existing absolute local folder. Check skipped for restrictions and existing files."""
    return api(
        "POST",
        "/api/export/copy",
        {"folder": to_folder, "items": [{"asset_id": asset_id, "version": version}]},
    )


def _reference_pcm(path: str) -> bytes:
    import math
    import struct
    import wave

    import numpy as np
    from scipy.signal import resample_poly

    src = Path(path)
    if not src.is_absolute() or src.suffix.lower() != ".wav" or not src.is_file():
        raise ToolError("bad_path: Select an existing local PCM WAV file by absolute path.")
    try:
        with wave.open(str(src), "rb") as f:
            channels, width, rate, n, kind, _ = f.getparams()
            if (
                channels not in (1, 2)
                or width not in (1, 2, 3, 4)
                or kind != "NONE"
                or not 8000 <= rate <= 192000
                or not 1 <= n <= rate * 10
            ):
                raise ValueError
            buf = f.readframes(n)
            if len(buf) != channels * width * n:
                raise ValueError
    except (wave.Error, OSError, EOFError, ValueError, struct.error, OverflowError):
        raise ToolError(
            "bad_params: Use up to 10 seconds of mono or stereo PCM WAV (8–192 kHz)."
        ) from None
    if width == 1:
        x = (np.frombuffer(buf, np.uint8).astype(np.float32) - 128) / 128
    elif width == 3:
        # Sign-extend packed little-endian 24-bit PCM via a left shift into int32.
        packed = np.zeros((n * channels, 4), np.uint8)
        packed[:, 1:] = np.frombuffer(buf, np.uint8).reshape(-1, 3)
        x = packed.view("<i4").astype(np.float32) / 2**31
    else:
        x = np.frombuffer(buf, f"<i{width}").astype(np.float32) / 2 ** (width * 8 - 1)
    mono = x.reshape(n, channels).mean(axis=1)
    if rate != 44100:
        g = math.gcd(rate, 44100)
        mono = resample_poly(mono, 44100 // g, rate // g)
    dest = io.BytesIO()
    with wave.open(dest, "wb") as f:
        f.setparams((1, 2, 44100, 0, "NONE", "PCM"))
        f.writeframes(
            np.clip(np.rint(mono[:441000] * 32768), -32768, 32767).astype("<i2").tobytes()
        )
    return dest.getvalue()


@server.tool(annotations=ADD)
def sound_reference(asset_id: str, path: str) -> dict:
    """Use this to stage a user-selected local PCM WAV recording (max 10s) on an existing asset.
    Pass the returned id once as sfx.reference on that asset's export. Use sfx.strength 0.05–0.95.
    Only the converted audio goes to the local app. The source file is untouched."""
    if urllib.parse.urlsplit(API).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ToolError("bad_path: Sound references require a local Effigy server.")
    req = urllib.request.Request(
        f"{API}/api/assets/{_q(asset_id)}/sound-reference",
        data=_reference_pcm(path),
        headers={"Content-Type": "audio/wav"},
        method="PUT",
    )
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=30
        ) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        raise _err(e) from None
    except OSError as e:
        raise ToolError(f"upload_failed: {e}. Is Effigy running?") from None


# --- Blender ----------------------------------------------------------------------------------


@server.tool(annotations=ADD)
def pull_from_blender(asset_id: str, version: str | None = None) -> dict:
    """Use this after editing in the live Blender scene: saves the asset's objects as a new version and
    returns its meta.json. With several versions of the asset open, `version` says which (else the one
    opened last; the note names what else was open)."""
    pulled = api("POST", f"/api/assets/{_q(asset_id)}/blender/pull", {"version": version})
    return get_version(asset_id, pulled["version"])


@server.tool(annotations=SAME)
def close_in_blender(asset_id: str, version: str | None = None) -> list[str]:
    """Use this to take an asset's open versions out of the Blender scene (`version`: just that one; else
    all of them), e.g. an older one before editing the newer. Returns the collections removed."""
    return api("POST", f"/api/assets/{_q(asset_id)}/blender/close", {"version": version})["closed"]


@server.tool(annotations=SAME)
def open_in_blender(asset_id: str, version: str) -> list[str]:
    """Use this to look at or edit a version in the live Blender: imports it into the scene (collection
    EFFIGY_<asset>_v<NNN>); returns the object names. With the app's Setup option "Start Blender when it is
    needed" on, a closed Blender is started first (up to 90 s); do not start one yourself."""
    return api("POST", f"/api/assets/{_q(asset_id)}/blender/open", {"version": version})["objects"]


if __name__ == "__main__":
    server.run()
