"""Footfall cues from the animated feet in a glTF Y-up, metre-scale character."""

import math
import re
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from steps import _anim
from steps._common import StepError

_INVALID = (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError, StepError)


def _feet(doc):
    """Effigy, Mixamo, Blender and Unreal names. Ignore mesh nodes and IK helpers."""
    nodes = doc["nodes"]
    joints = {i for skin in doc.get("skins", []) for i in skin["joints"]}
    feet = {}
    for i in joints or range(len(nodes)):
        name = nodes[i].get("name", "").split(":")[-1].lower().removeprefix("def-")
        name = re.sub(r"[-_. ]", "", name)
        for side in ("left", "right"):
            if any(
                name in (side + b, b + side, side[0] + b, b + side[0]) for b in ("foot", "ankle")
            ):
                if side in feet:
                    raise ValueError("Ambiguous foot joints")
                feet[side] = i
    if len(feet) != 2:
        raise ValueError("No matching left and right foot joints")
    return feet


def _height(doc, blob, parents, joint, tracks, times):
    """Transform the joint origin up its parent chain, including non-joint armature nodes."""
    point = np.zeros((len(times), 3))
    seen = set()
    while joint is not None:
        if joint in seen:
            raise ValueError("Cyclic node hierarchy")
        seen.add(joint)
        node = doc["nodes"][joint]
        channels = tracks.get(joint, {})
        if "matrix" in node:
            if channels:
                raise ValueError("Cannot animate a matrix node")
            m = np.asarray(node["matrix"], float).reshape(4, 4).T
            point = point @ m[:3, :3].T + m[:3, 3]
        else:
            values = dict(node)
            for prop, (sampler, t) in channels.items():
                interp = sampler.get("interpolation", "LINEAR")
                if interp not in ("LINEAR", "STEP"):
                    raise ValueError(f"Unsupported interpolation: {interp}")
                v = _anim._acc(doc, blob, sampler["output"])
                rot = prop == "rotation"
                if v.shape != (len(t), 4 if rot else 3) or not np.isfinite(v).all():
                    raise ValueError("Invalid joint track")
                if rot and not np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=0.001):
                    raise ValueError("Invalid joint rotation")
                values[prop] = _anim._sample(t, v, interp, times, rot)
            q = Rotation.from_quat(values.get("rotation", [0, 0, 0, 1]))
            point = q.apply(point * values.get("scale", 1)) + values.get("translation", 0)
        joint = parents.get(joint)
    if not np.isfinite(point).all():
        raise ValueError("Invalid joint position")
    return point[:, 1]


def _events(doc, blob, clip, row):
    tracks, end = {}, 0.0
    for channel in clip["channels"]:
        sampler = clip["samplers"][channel["sampler"]]
        t = _anim._acc(doc, blob, sampler["input"]).squeeze(axis=1)
        if not np.isfinite(t).all() or t[0] < 0 or np.any(np.diff(t) <= 0):
            raise ValueError("Invalid animation times")
        end = max(end, float(t[-1]))
        target = channel["target"]
        prop = target["path"]
        if prop in ("translation", "rotation", "scale"):
            channels = tracks.setdefault(target["node"], {})
            if prop in channels:
                raise ValueError("Duplicate joint track")
            channels[prop] = sampler, t
    row["duration"] = end
    if not 0 < end <= 600:  # bound allocations on malformed or very long imported clips
        raise ValueError("Expected a clip of up to ten minutes")
    times = np.linspace(0, end, math.ceil(60 * end) + 1)
    parents = _anim._parents(doc)
    if len(parents) != sum(len(n.get("children", [])) for n in doc["nodes"]):
        raise ValueError("Ambiguous node hierarchy")
    heights = {
        foot: _height(doc, blob, parents, joint, tracks, times)
        for foot, joint in _feet(doc).items()
    }
    # Flat ground only. In-place walks slide horizontally, so use vertical clearance.
    # A planted first frame is never a strike. Require a new lift before each contact.
    floor = min(float(h.min()) for h in heights.values())
    events = []
    for foot, y in heights.items():
        lifted, last = False, -1.0
        for i, clearance in enumerate(y - floor):
            if clearance >= 0.03:
                lifted = True
            elif lifted and clearance <= 0.01 and (i + 1 == len(y) or y[i + 1] >= y[i] - 0.0001):
                lifted = False
                stamp = float(times[min(i, len(times) - 2)])  # keep seam hits inside the clip
                if stamp - last >= 0.1:
                    events.append({"time": round(stamp, 6), "foot": foot})
                    last = stamp
    return sorted(events, key=lambda e: (e["time"], e["foot"]))


def contacts(path: Path) -> list[dict]:
    """Keep one timeline per clip. Unsupported tracks leave that timeline silent."""
    try:
        doc, blob = _anim.read_glb(path)
        clips = doc.get("animations", [])
    except (*_INVALID, OSError, struct.error):
        return []
    if not isinstance(clips, list):
        return []
    rows = []
    for n, clip in enumerate(clips):
        row = {"name": f"Clip {n + 1}", "duration": 0.0, "events": []}
        try:
            row["name"] = clip.get("name") or row["name"]
            row["events"] = _events(doc, blob, clip, row)
        except _INVALID as e:
            row["message"] = f"Foot contacts unavailable: {e}"
        rows.append(row)
    return rows
