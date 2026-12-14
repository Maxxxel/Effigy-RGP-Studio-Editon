"""Run the normal scheduler and subprocess protocol with an echo replacing the heavy ML jobs."""

import time

import pytest

from server import jobs, library, pipelines, soundrefs
from server.library import ApiError


@pytest.fixture
def asset(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    monkeypatch.setattr(pipelines, "_runs", {})
    original = jobs.submit

    def echo(asset_id, step, parent, params):
        return original(asset_id, "_echo", parent, params)

    monkeypatch.setattr(jobs, "submit", echo)
    yield library.create_asset("Runner")["id"]
    pipelines.shutdown()
    with jobs.GPU:
        pass  # a cancelled child's final output cleanup finishes before leaving this library


def wait(run, *, started=False):
    deadline = time.monotonic() + 20
    while True:
        state = pipelines.status(run["pipeline_id"])
        if started and state["job_id"]:
            return state
        if state["status"] not in ("queued", "running"):
            assert not started, state
            return state
        assert time.monotonic() < deadline, state
        time.sleep(0.02)


def test_preflight_does_not_create_assets(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    plan = pipelines.start(
        "",
        None,
        [
            {"step": "brief"},
            {"step": "trellis2", "params": {"preset": "draft", "seed": 7}},
            {"step": "trellis2", "params": {"preset": "best"}},
        ],
        dry_run=True,
    )
    assert plan["status"] == "planned" and plan["pipeline_id"] is None
    assert plan["steps"][0]["on"] == "input"
    assert plan["steps"][1]["on"] == "s1"
    assert plan["steps"][1]["params"]["pipeline_type"] == "512"
    assert plan["steps"][1]["params"]["seed"] == 7
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "item",
    [
        {"step": "_echo"},
        {"step": "../brief"},
        {"step": "typo"},
        {"step": "brief", "params": []},
        {"step": "prep", "parameters": {}},
        {"step": "trellis2", "params": {"preset": "typo"}},
        {"step": "anim", "params": {"preset": "best"}},
        {"step": "anim", "params": {"clips": [{"$version": "s2"}]}},
        {"step": "anim", "params": {"clips": [{"$version": "s1", "bad": 1}]}},
        {"step": "prep", "params": {"seed": float("nan")}},
        {"step": "prep", "id": "s1"},
        {"step": "brief", "on": "future"},
        {"step": "anim", "id": "previous"},
    ],
)
def test_malformed_later_step_is_rejected_before_any_work(asset, item):
    with pytest.raises(ApiError) as exc:
        pipelines.start(asset, None, [{"step": "brief"}, item])
    assert exc.value.status == 400
    assert not pipelines.status_list(asset) and not pipelines.active()


def test_limits_and_missing_inputs(asset):
    for steps in ([], [{"step": "brief"}] * 65):
        with pytest.raises(ApiError):
            pipelines.start(asset, None, steps)
    with pytest.raises(ApiError):
        pipelines.start(asset, "005_anim", [{"step": "validate"}])
    with pytest.raises(ApiError):
        pipelines.status("gone")
    with pytest.raises(ApiError):
        pipelines.cancel("gone")


def test_steps_use_their_selected_versions_and_do_not_mutate_arguments(asset):
    prior = wait(pipelines.start(asset, None, [{"step": "brief"}]))["version"]
    steps = [
        {"id": "skin", "step": "rig_skin"},
        {"id": "wave", "step": "motion", "on": "input"},
        {"step": "anim", "on": "skin", "params": {"clips": [{"$version": "wave"}]}},
        {"step": "validate"},
        {"step": "export", "on": "s3", "params": {"profile": "godot"}},
    ]
    result = wait(pipelines.start(asset, prior, steps))
    assert result["status"] == "done" and result["job_id"] is None
    assert not pipelines.active(asset)
    _, skin, motion, anim, check, export = library.versions(asset)
    assert skin["parent"] == motion["parent"] == prior
    assert anim["parent"] == skin["version"]
    assert anim["params"]["clips"] == [motion["version"]]
    assert steps[2]["params"]["clips"] == [{"$version": "wave"}]
    assert check["parent"] == export["parent"] == anim["version"]
    assert result["version"] == export["version"]
    assert pipelines.status_list(asset)[0] == result
    assert pipelines.status_list("other") == []


def test_failed_job_keeps_completed_versions_and_clears_unreached_reference(asset):
    token = "f" * 32
    path = soundrefs.path(asset, token)
    path.parent.mkdir()
    path.write_bytes(b"unused")
    result = wait(
        pipelines.start(
            asset,
            None,
            [
                {"step": "brief"},
                {"step": "concepts", "params": {"fail": "missing_input"}},
                {"step": "export", "params": {"sfx": {"prompt": "bell", "reference": token}}},
            ],
        )
    )
    assert result["status"] == "failed"
    assert result["step_id"] == "s2"
    assert result["error"]["code"] == "missing_input"
    assert result["version"] == library.versions(asset)[0]["version"]
    assert [s["status"] for s in result["steps"]] == ["done", "failed", "skipped"]
    assert not path.exists() and not pipelines.active()


def test_deduplicate_and_cancel_only_owned_job(asset):
    steps = [{"step": "brief", "params": {"sleep": 10}}, {"step": "prep"}]
    with jobs.GPU:  # keep the unrelated job in the queue
        other, _ = jobs.submit(asset, "brief", None, {"sleep": 10})
        try:
            run = wait(pipelines.start(asset, None, steps), started=True)
            assert run["job_id"] != other.id
            assert pipelines.start(asset, None, steps)["pipeline_id"] == run["pipeline_id"]
            with pytest.raises(ApiError) as busy:
                pipelines.start(asset, None, [{"step": "brief"}])
            assert busy.value.status == 409 and pipelines.active(asset)
            stopped = pipelines.cancel(run["pipeline_id"])
            assert other.status == "queued"
            assert [s["status"] for s in stopped["steps"]] == ["cancelled", "skipped"]
            assert pipelines.cancel(run["pipeline_id"]) == stopped
        finally:
            jobs.cancel(other.id)
    assert library.versions(asset) == [] and not pipelines.active()


def test_submission_error_never_leaves_asset_busy(asset, monkeypatch):
    def fail(*args, **kwargs):
        raise ApiError(409, "missing_env", "install")

    monkeypatch.setattr(jobs, "submit", fail)
    result = wait(pipelines.start(asset, None, [{"step": "brief"}]))
    assert not pipelines.active()
    assert result["status"] == "failed" and result["error"]["code"] == "missing_env"


def test_shutdown_cancels_all_running_pipelines(asset):
    second = library.create_asset("Walker")["id"]
    runs = [
        pipelines.start(a, None, [{"step": "brief", "params": {"sleep": 5}}])
        for a in [asset, second]
    ]
    for run in runs:
        wait(run, started=True)
    pipelines.shutdown()
    assert all(wait(run)["status"] == "cancelled" for run in runs)
    assert not pipelines.active()


def test_cancelling_current_job_from_the_app_stops_the_chain(asset):
    with jobs.GPU:
        run = wait(
            pipelines.start(asset, None, [{"step": "brief"}, {"step": "concepts"}]), started=True
        )
        jobs.cancel(run["job_id"])
        result = wait(run)
    assert result["status"] == "cancelled"
    assert result["step_id"] == "s1"
    assert result["steps"][1]["status"] == "skipped"
    assert not pipelines.active(asset)
