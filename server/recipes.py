"""Expand an agent's game asset request into ordinary Effigy jobs before using any GPU time."""

import re
from pathlib import Path

from server import presets
from server.library import ApiError
from steps._common import StepError

RECIPES = ("game-prop", "game-character", "animated-export")


def _require(condition, message):
    if not condition:
        raise ApiError(400, "bad_params", message)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def _export(options: dict, prop: bool) -> dict:
    profile = options.get("profile", "godot")
    _require(
        profile in ("godot", "unity", "unreal", "web"), "Expected godot, unity, unreal or web."
    )
    params = {"profile": profile}
    if "footsteps" in options:
        _require(options["footsteps"] in ("stone", "wood", "grass"), "Unknown footstep surface.")
        params["footsteps"] = options["footsteps"]
    if "sfx" in options:
        from steps import _sound

        spec = options["sfx"]
        keys = {"prompt", "seed", "seconds", "at", "sync", "reference", "strength"}
        _require(isinstance(spec, dict) and spec.keys() <= keys, "Invalid sfx options.")
        if spec.get("sync") == "feet":
            _require(
                not prop and "at" not in spec, "Foot sync needs an animation and no fixed time."
            )
        if "reference" in spec:
            token = spec["reference"]
            _require(
                isinstance(token, str) and re.fullmatch("[a-f0-9]{32}", token),
                "Invalid sfx reference id.",
            )
        else:
            _require("strength" not in spec, "Reference strength needs a sound reference.")
        # Validate the exporter's ranges even in dry runs. The export checks the asset's actual recording.
        try:
            _sound.validate(
                {k: v for k, v in spec.items() if k != "reference"},
                Path("."),
                params.get("footsteps"),
            )
        except StepError as e:
            raise ApiError(400, e.code, str(e)) from None
        params["sfx"] = dict(spec)
    return params


def _reference(options: dict, seed: int, character: bool, add) -> None:
    if "prompt" in options:
        prompt = options["prompt"]
        _require(_text(prompt), "Expected a nonempty prompt.")
        generator = options.get("generator", "krea")
        _require(generator in ("krea", "zimage"), "Expected generator krea or zimage.")
        backend = options.get("backend", "q6")
        _require(backend in ("q6", "w4a4"), "Choose backend q6 or w4a4.")
        _require("backend" not in options or generator == "krea", "Only Krea has a backend option.")
        disk = options.get("disk", False)
        _require(
            type(disk) is bool and (not disk or (generator == "krea" and backend == "q6")),
            "Only the Krea q6 backend supports disk streaming.",
        )
        add(
            "brief",
            "brief",
            {"prompt": prompt.strip(), "category": "character" if character else "prop"},
        )
        params = {"generator": generator, "n": 1, "seed": seed}
        if backend == "w4a4":
            params["backend"] = backend
        if disk:
            params["disk"] = True
        add("concepts", "concepts", params)
        add("prep", "prep", {"pick": 0})
    else:
        prepare = options.get("prepare", False)
        _require(type(prepare) is bool, "prepare must be a boolean.")
        if "pick" in options:
            pick = options["pick"]
            _require(
                type(pick) is int and 0 <= pick <= 3 and not prepare,
                "Choose pick 0–3 or prepare, separately.",
            )
            add("prep", "prep", {"pick": pick})
        elif prepare:
            add("prep", "prep", {})
    if character:
        canon = options.get("canon", True)
        _require(type(canon) is bool, "canon must be a boolean.")
        if canon:
            add("pose", "canon", {"seed": seed})
            add("posed", "prep", {})


def _animate(options: dict, seed: int, skin: str, add) -> None:
    if "motion_prompt" in options:
        prompt = options["motion_prompt"]
        _require(
            _text(prompt) and "clips" not in options,
            "Choose either a motion_prompt or a clips list.",
        )
        seconds = options.get("motion_seconds", 5)
        _require(
            type(seconds) in (int, float) and 0.5 <= seconds <= 10, "motion_seconds must be 0.5–10."
        )
        add("motion", "motion", {"prompt": prompt.strip(), "seconds": seconds, "seed": seed}, skin)
        # Kimodo writes a motion version. Retarget its clip onto the original skinned mesh.
        clips = [{"$version": "motion"}]
    else:
        _require("motion_seconds" not in options, "motion_seconds requires motion_prompt.")
        clips = options.get("clips", ["Idle_A", "Walk", "Jog"])
        _require(
            isinstance(clips, list) and clips and all(map(_text, clips)),
            "Expected a nonempty list of clip names.",
        )
        clips = [name.strip() for name in clips]
        _require(len(set(clips)) == len(clips), "Choose each clip only once.")
    add("animate", "anim", {"clips": clips}, skin)


def build(recipe: str, options: dict, parent: str | None = None) -> list[dict]:
    """game-prop and game-character generate a game mesh. Give a prompt or a parent version, never both.
    For text use generator krea (default) or zimage. Krea backend defaults to q6, with disk true for SSD
    streaming. The optional w4a4 backend uses Nunchaku without disk streaming. One image is made.
    For a parent use the prepared image from import_file, prepare true for raw uploads, or pick 0–3 for concepts.
    Choose preset draft, fast (default), faithful, faithful-hq or faithful-hd. Seed defaults to 7 (0–2147483647).
    Set refine to preview, balanced or detail for a Direct3D V3 1.1 pass before mesh preparation and baking.
    refine defaults to off. Direct3D's INT8 models and DINOv3 encoder must be installed separately.
    With refinement enabled, conditioning image (default) uses the picture. conditioning normal first predicts
    aligned normals with the optional Marigold 1.1 model. The geometry generator still uses the original picture.
    game-character fits and skins a humanoid. Use canon false to skip the default A-pose redraw.
    Use clips (default ["Idle_A","Walk","Jog"]) or motion_prompt with motion_seconds (0.5–10, default 5).
    animated-export validates and exports an already animated parent. On a skinned parent supply clips or
    motion_prompt to animate it first. Use footsteps stone, wood or grass for animated characters.
    All recipes take profile godot (default), unity, unreal or web. Optional sfx contains prompt, seconds
    (0.5–10), seed, sync once with at (seconds) or feet (instead of footsteps), and an optional uploaded
    reference id with strength 0.05–0.95. Validate and export both use the final mesh as input.
    """
    _require(recipe in RECIPES, f"Choose a recipe from {RECIPES}.")
    _require(isinstance(options, dict), "Recipe options must be an object.")
    prop, character = recipe == "game-prop", recipe == "game-character"
    allowed = {"profile", "sfx"}
    if not prop:
        allowed.update(("footsteps", "clips", "motion_prompt", "motion_seconds"))
    if character:
        allowed.add("canon")
    if character or prop:
        _require(("prompt" in options) != bool(parent), "Supply a prompt or an input version.")
        allowed.update(("preset", "seed", "refine", "conditioning"))
        allowed.update(
            ("prepare", "pick") if parent else ("prompt", "generator", "backend", "disk")
        )
    else:
        _require(bool(parent), "animated-export needs an input version.")
        if "motion_prompt" in options:
            allowed.add("seed")
    if extra := options.keys() - allowed:
        raise ApiError(
            400, "bad_params", f"Unsupported {recipe} options: {sorted(map(str, extra))}"
        )
    seed = options.get("seed", 7)
    _require(
        type(seed) is int and 0 <= seed < 2**31, "Expected an integer seed from 0 to 2147483647."
    )
    steps = []

    def add(key, step, params, on=None):
        item = {"id": key, "step": step, "params": params}
        if on is not None:
            item["on"] = on
        steps.append(item)

    target, check = "input", {}
    if character or prop:
        _reference(options, seed, character, add)
        preset = options.get("preset", "fast")
        _require(preset in presets.GENERATE, f"Choose a 3D preset from {presets.GENERATE}.")
        settings = presets.PRESETS["trellis2"][preset]
        refine = options.get("refine", "off")
        _require(
            refine in ("off", "preview", "balanced", "detail"),
            "Choose refine off, preview, balanced or detail.",
        )
        conditioning = options.get("conditioning", "image")
        _require(conditioning in ("image", "normal"), "Choose conditioning image or normal.")
        _require(
            "conditioning" not in options or refine != "off",
            "conditioning requires refinement. Choose refine preview, balanced or detail.",
        )
        faces = 10_000 if prop else 15_000
        check = {"max_triangles": faces}
        reference = steps[-1]["id"] if steps else "input"
        if conditioning == "normal":
            add("normal", "normal", {"seed": seed}, reference)
        add(
            "geometry",
            "trellis2",
            {"preset": preset, "seed": seed},
            reference if conditioning == "normal" else None,
        )
        if refine != "off":
            params = {"preset": refine, "seed": seed}
            if conditioning == "normal":
                params["reference"] = {"$version": "normal"}
            add("detail", "direct3d", params)
        add("clean", "clean", {})
        add("remesh", "remesh", {"faces": faces})
        add("uv", "uv", {})
        bake = {"texture_size": settings["texture_size"]}
        if refine != "off":
            bake.update(normal_map=True, hi_denoise=2)
        add("bake", "bake", bake)
        target = "bake"
        if character:
            if settings["weights"] == "faithful":  # Only Pixal3D has an aligned reference camera.
                add("project", "project", {"region": "head"})
            add("fit", "rig_fit", {})
            add("skin", "rig_skin", {"engine": "auto"})
            target = "skin"
    if character or "motion_prompt" in options or "clips" in options:
        _animate(options, seed, target, add)
        target = "animate"
    elif "motion_seconds" in options:
        raise ApiError(400, "bad_params", "motion_seconds requires motion_prompt.")
    add("check", "validate", check, target)
    add("export", "export", _export(options, prop), target)
    return steps
