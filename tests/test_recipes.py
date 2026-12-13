"""Check complete agent recipes against the backend's real dry-run planner without loading weights."""

import pytest

from server import pipelines, presets, recipes
from server.library import ApiError


def test_character_prompt_and_generated_motion():
    sound = {
        "prompt": "one damp boot impact",
        "sync": "feet",
        "reference": "a" * 32,
        "strength": 0.4,
    }
    plan = recipes.build(
        "game-character",
        {
            "prompt": "traveller",
            "seed": 14,
            "disk": True,
            "preset": "faithful-hq",
            "motion_prompt": "Walk forward",
            "motion_seconds": 3.5,
            "sfx": sound,
            "profile": "unity",
        },
    )
    result = pipelines.start("", None, plan, dry_run=True)
    assert result["status"] == "planned"
    items = result["steps"]
    assert [s["step"] for s in items] == [
        "brief",
        "concepts",
        "prep",
        "canon",
        "prep",
        "trellis2",
        "clean",
        "remesh",
        "uv",
        "bake",
        "project",
        "rig_fit",
        "rig_skin",
        "motion",
        "anim",
        "validate",
        "export",
    ]
    rows = {s["id"]: s for s in items}
    assert rows["brief"]["params"]["category"] == "character"
    assert rows["concepts"]["params"] == {"generator": "krea", "disk": True, "n": 1, "seed": 14}
    assert rows["prep"]["params"] == {"pick": 0}
    assert rows["geometry"]["params"]["weights"] == "faithful"
    assert rows["bake"]["params"]["texture_size"] == 4096
    assert rows["motion"]["params"] == {"prompt": "Walk forward", "seconds": 3.5, "seed": 14}
    assert rows["animate"]["on"] == rows["motion"]["on"] == "skin"
    assert rows["animate"]["params"]["clips"] == [{"$version": "motion"}]
    assert rows["check"]["on"] == rows["export"]["on"] == "animate"
    assert rows["export"]["params"] == {"profile": "unity", "sfx": sound}


def test_fast_character_from_prepared_image():
    plan = recipes.build("game-character", {"canon": False, "footsteps": "wood"}, "001_prep")
    assert [s["step"] for s in plan] == [
        "trellis2",
        "clean",
        "remesh",
        "uv",
        "bake",
        "rig_fit",
        "rig_skin",
        "anim",
        "validate",
        "export",
    ]
    assert plan[0]["params"] == {"preset": "fast", "seed": 7}
    assert plan[-3]["params"]["clips"] == ["Idle_A", "Walk", "Jog"]
    assert plan[-1]["params"] == {"profile": "godot", "footsteps": "wood"}


def test_prop_with_alternate_generator_and_draft_textures():
    steps = recipes.build("game-prop", {"generator": "zimage", "prompt": "cart", "preset": "draft"})
    result = pipelines.start("", None, steps, dry_run=True)
    rows = {s["id"]: s for s in result["steps"]}
    assert rows["brief"]["params"]["category"] == "prop"
    assert rows["concepts"]["params"]["generator"] == "zimage"
    assert rows["geometry"]["params"]["pipeline_type"] == "512"
    assert rows["bake"]["params"]["texture_size"] == 1024
    assert rows["check"]["params"]["max_triangles"] == rows["remesh"]["params"]["faces"] == 10_000
    assert rows["check"]["on"] == rows["export"]["on"] == "bake"
    assert "skin" not in rows


@pytest.mark.parametrize("preset", presets.GENERATE)
def test_presets_and_existing_inputs(preset):
    plan = recipes.build("game-prop", {"prepare": True, "preset": preset}, "001_upload")
    assert plan[0]["step"] == "prep" and not plan[0]["params"]
    assert plan[1]["params"]["preset"] == preset
    plan = recipes.build("game-prop", {"pick": 2}, "003_concepts")
    assert plan[0]["step"] == "prep" and plan[0]["params"] == {"pick": 2}


def test_existing_motion_and_rig_variants():
    animated = recipes.build("animated-export", {"profile": "web"}, "013_anim")
    assert [s["step"] for s in animated] == ["validate", "export"]
    assert all(s["on"] == "input" for s in animated)
    fresh = recipes.build("animated-export", {"clips": ["Walk"]}, "010_rig_skin")
    assert fresh[0]["params"]["clips"] == ["Walk"]
    assert fresh[0]["on"] == "input" and fresh[-1]["on"] == "animate"
    kimodo = recipes.build("animated-export", {"motion_prompt": "Wave"}, "007_import_model")
    assert kimodo[0]["step"] == "motion" and kimodo[1]["on"] == "input"


@pytest.mark.parametrize(
    "options",
    [
        {"seed": True},
        {"seed": 2**31},
        {"prompt": ""},
        {"generator": "unsupported"},
        {"generator": "zimage", "disk": True},
        {"preset": "retexture"},
        {"profile": "print"},
        {"allow_restricted": True},
        {"canon": 1},
        {"clips": []},
        {"clips": ["Walk", "Walk"]},
        {"clips": [1]},
        {"clips": ["Walk"], "motion_prompt": "Run"},
        {"motion_seconds": 4},
        {"motion_prompt": "Run", "motion_seconds": 0.4},
        {"sfx": {"prompt": "test", "reference": "/tmp/a"}},
        {"sfx": {"prompt": "test", "seconds": 11}},
        {"sfx": {"prompt": "test", "sync": "feet"}, "footsteps": "grass"},
        {"sfx": {"prompt": "test", "unexpected": True}},
        {"sfx": {"prompt": "test", "strength": 0.3}},
    ],
)
def test_rejects_bad_parameters_before_generation(options):
    with pytest.raises(ApiError) as caught:
        recipes.build("game-character", {"prompt": "traveller"} | options)
    assert caught.value.status == 400


@pytest.mark.parametrize(
    "recipe,options,parent",
    [
        ("game-character", {}, None),
        ("unknown", {}, None),
        ("game-prop", {"prompt": "lamp"}, "001_prep"),
        ("game-prop", {"pick": 4}, "002_concepts"),
        ("game-prop", {"footsteps": "stone"}, "002_prep"),
        ("game-prop", {"sfx": {"prompt": "test", "sync": "feet"}}, "002_prep"),
        ("animated-export", {}, None),
        ("animated-export", {"motion_seconds": 1}, "001_anim"),
    ],
)
def test_rejects_wrong_inputs(recipe, options, parent):
    with pytest.raises(ApiError):
        recipes.build(recipe, options, parent)
