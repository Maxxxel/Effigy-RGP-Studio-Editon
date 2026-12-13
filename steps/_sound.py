"""Prompted local game sounds, optionally guided by a recording and aligned to an animation."""

import json
import math
import re
from pathlib import Path

import numpy as np

from steps import _foley
from steps._common import StepError
from steps._footsteps import RATE, mix_clips, write_wav

MODEL = "stabilityai/stable-audio-3-small-sfx"
REVISION = "05ca3857881c94a2b84026b1111c537d78f5f9f0"


def validate(spec, asset: Path, footsteps=None) -> Path | None:
    if not isinstance(spec, dict):
        raise StepError("bad_params", "Expected a sound prompt and timing.")
    prompt = spec.get("prompt")
    if (
        not isinstance(prompt, str)
        or not 1 <= len(prompt.strip()) <= 500
        or "\x00" in prompt
        or len(prompt) > 500
    ):
        raise StepError("bad_params", "Enter a sound prompt of 1 to 500 characters.")
    if spec.get("sync", "once") not in ("once", "feet") or (
        spec.get("sync") == "feet" and footsteps
    ):
        raise StepError("bad_params", "Choose one footstep sound source, or play the effect once.")
    if type(spec.get("seed", 0)) is not int or not 0 <= spec.get("seed", 0) < 2**31:
        raise StepError("bad_params", "Expected a sound seed from 0 to 2147483647.")
    for key, default, low, high in [
        ("seconds", 2, 0.5, 10),
        ("at", 0, 0, 600),
        ("strength", 0.45, 0.05, 0.95),
    ]:
        value = spec.get(key, default)
        if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
            raise StepError("bad_params", f"Sound {key} must be between {low} and {high}.")
    if "reference" not in spec:
        return None
    token = spec["reference"]
    if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
        raise StepError("bad_params", "Invalid sound reference id.")
    recording = asset / "inbox" / f"sfx-{token}.wav"
    if (
        not recording.is_file()
        or recording.is_symlink()
        or recording.resolve().parent != asset.resolve() / "inbox"
    ):
        raise StepError("missing_input", "Please record or select the sound reference again.")
    return recording


def export(src: Path, out: Path, spec: dict, asset: Path) -> tuple[list[str], str]:
    from steps._sfx_model import generate

    ref = validate(spec, asset)
    feet = spec.get("sync") == "feet"
    at = spec.get("at", 0)
    sound = generate(
        spec["prompt"].strip(),
        spec.get("seconds", 2),
        spec.get("seed", 0),
        ref,
        spec.get("strength", 0.45),
        out,
    )
    if (
        sound.ndim != 1
        or not sound.size
        or not np.isfinite(sound).all()
        or np.max(np.abs(sound)) < 1e-6
    ):
        raise StepError("failed", "The sound was silent or invalid. Try another seed or prompt.")
    if feet:
        # Align the first transient rather than placing generated pre-roll at the contact time.
        active = np.flatnonzero(np.abs(sound) >= np.max(np.abs(sound)) * 0.05)
        sound = sound[max(int(active[0]) - RATE // 500, 0) :]
    write_wav(out / "sound.wav", sound)
    clips = _foley.contacts(src)
    if not feet:
        for clip in clips:
            clip.pop("message", None)
            clip["events"] = [{"time": at}] if at < clip["duration"] <= 600 else []
    tracks = mix_clips(clips, out, "sound", ["sound.wav"], [sound])
    manifest = {
        "sync": "feet" if feet else "once",
        "time_unit": "seconds",
        "sample_rate": RATE,
        "clips": clips,
        "file": "sound.wav",
        "reference_used": ref is not None,
    }
    (out / "sound.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    hits = sum(len(c["events"]) for c in clips)
    note = f"Sound effect saved. {hits} cues and {len(tracks)} timed tracks. "
    if hits:
        note += "Use the events in sound.json or play each matching WAV with its animation."
    elif feet:
        note += "No clear foot contacts. Only the standalone sound is available."
    elif clips:
        note += "The cue falls outside the clips. Use sound.wav or choose an earlier time."
    else:
        note += "Use the standalone sound.wav."
    return ["sound.wav", "sound.json", *tracks], note
