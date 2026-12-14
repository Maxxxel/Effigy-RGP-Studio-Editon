"""Animation-derived sound cues on the connector's GLB rig, including its rotated armature."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from steps import _foley, _glb
from tests.test_connect import glb


def _write(tmp_path, clips, prefix=""):
    doc, blob = glb(clips, prefix)
    path = tmp_path / "steps.glb"
    _glb.write(path, doc, blob)
    return path


def _leg(side, times, angles):
    return (
        side + "Leg",
        "rotation",
        times,
        Rotation.from_euler("x", np.asarray(angles)[:, None], degrees=True).as_matrix(),
    )


def test_parent_rotation_slerp_and_no_invented_static_steps(tmp_path):
    # Both keys have the same foot height. Only the interpolated shin reaches the floor.
    path = _write(
        tmp_path,
        {
            "Swing": [_leg("Left", [0, 1], [-60, 60])],
            "Slide": [("Hips", "translation", [0, 2], [[0, 1, 0], [2, 1, 0]])],
            "Idle": [_leg("Right", [0, 0.5, 1], [0, 3, 0])],
        },
        "mixamorig:",
    )
    walk, slide, idle = _foley.contacts(path)
    assert (walk["name"], walk["duration"]) == ("Swing", 1)
    assert len(walk["events"]) == 1
    event = walk["events"][0]
    assert event["foot"] == "left" and event["time"] == pytest.approx(0.5, abs=1 / 60)
    assert slide["duration"] == 2
    assert slide["events"] == idle["events"] == []


def test_loop_has_two_actual_landings_and_no_seam_duplicate(tmp_path):
    path = _write(
        tmp_path,
        {
            "Loop": [
                _leg("Right", [0, 0.2, 0.4, 1], [0, 55, 0, 0]),
                _leg("Left", [0, 0.5, 0.8, 1], [0, 0, 55, 0]),
            ]
        },
    )
    doc, blob = _glb.read(path)
    for node in doc["nodes"]:
        if node.get("name") == "LeftFoot":
            node["name"] = "DEF-foot.L"
        if node.get("name") == "RightFoot":
            node["name"] = "foot_r"
    doc["animations"][0]["samplers"][1]["interpolation"] = "STEP"
    _glb.write(path, doc, blob)
    (loop,) = _foley.contacts(path)
    assert [e["foot"] for e in loop["events"]] == ["right", "left"]
    assert 0.3 < loop["events"][0]["time"] <= 0.4
    assert 0.98 <= loop["events"][1]["time"] < loop["duration"]


def test_bad_clip_leaves_next_clip_usable(tmp_path):
    path = _write(
        tmp_path,
        {
            "Bad times": [_leg("Left", [0, 0, 1], [0, 55, 0])],
            "Unsupported": [_leg("Left", [0, 1], [60, 0])],
            "Good": [
                _leg("Left", [0, 0.3, 1], [0, 0, 0]),
                ("Hips", "translation", [0, 0.2, 0.5], [[0, 1, 0], [0, 1.4, 0], [0, 1, 0]]),
            ],
        },
    )
    doc, blob = _glb.read(path)
    doc["animations"][1]["samplers"][0]["interpolation"] = "CUBICSPLINE"
    _glb.write(path, doc, blob)
    bad, cubic, good = _foley.contacts(path)
    assert bad["events"] == cubic["events"] == []
    assert "times" in bad["message"] and "CUBICSPLINE" in cubic["message"]
    assert [e["foot"] for e in good["events"]] == ["left", "right"]
    assert [e["time"] for e in good["events"]] == pytest.approx([0.5, 0.5], abs=1 / 60)
    with np.errstate(all="raise"):
        doc["nodes"][0]["children"].append(0)
        _glb.write(path, doc, blob)
        assert not any(c["events"] for c in _foley.contacts(path))


def test_no_feet_or_no_animations(tmp_path):
    fixtures = Path(__file__).parent / "fixtures"
    assert _foley.contacts(fixtures / "two_tris.glb") == []
    rows = _foley.contacts(fixtures / "anim.glb")
    assert [row["name"] for row in rows] == ["Idle", "Walk"]
    assert all(not r["events"] and "foot" in r["message"] for r in rows)
    path = tmp_path / "broken.glb"
    path.write_bytes(b"unreadable")
    assert _foley.contacts(path) == []
