"""Tests for replay: a recorded run, played again, must reproduce the same world.

Uses the StubSim and a fake Claude: free and fast. The real GUI replay is the same
code with ArmSim(gui=True) instead of the stub.
"""

from contextlib import contextmanager

import pytest
from fake_llm import FakeClient, reply, text, tool_use
from stub_sim import CUBE, StubSim

from armbench.domain import Vec3
from armbench.evals import checks as c
from armbench.evals.cases import EvalCase
from armbench.evals.report import readable_run
from armbench.evals.runner import run_case
from armbench.replay import load_recording, replay


@contextmanager
def stub_world(seed):
    yield StubSim()


def pick_and_place_script():
    """Fake Claude moves the stub's cube from (0.5, 0.0) to (0.4, 0.0)."""
    return [
        reply(tool_use("move_to", x=0.5, y=0.0, z=0.025)),
        reply(tool_use("grasp")),
        reply(tool_use("move_to", x=0.4, y=0.0, z=0.15)),
        reply(tool_use("release")),
        reply(text("Done.")),
    ]


def recorded_eval_run():
    """Record a run exactly as the eval suite saves it (runs/*.json)."""
    case = EvalCase(id="back", category="basic", instruction="move it back", checks=[c.completed()])
    result = run_case(
        case,
        "claude-haiku-5-5",
        seed=0,
        client=FakeClient(pick_and_place_script()),
        world=stub_world,
    )
    return readable_run(result)


# ---------- loading ----------


def test_load_an_eval_run():
    recording = load_recording(recorded_eval_run())
    assert recording.seed == 0
    assert [call.name for call in recording.calls] == ["move_to", "grasp", "move_to", "release"]
    assert recording.final_cube is None  # eval files don't carry a final state


def test_load_an_api_response_without_seed_gives_none():
    old_response = {"run": {"instruction": "go", "tool_calls": []}, "final_state": {"objects": {}}}
    assert load_recording(old_response).seed is None  # the CLI then asks for --seed


def test_anything_else_is_refused():
    with pytest.raises(ValueError, match="Not a recording"):
        load_recording({"hello": "world"})


# ---------- replaying ----------


def test_replay_reproduces_the_recorded_world():
    recording = load_recording(recorded_eval_run())
    result = replay(recording, StubSim())  # a FRESH world, same seed: no Claude involved

    assert result.matches
    assert all(step.matches for step in result.steps)
    assert result.final_state.objects[CUBE].position.x == pytest.approx(0.4)
    assert result.final_state.holding is None


def test_a_step_that_behaves_differently_is_reported():
    recording = load_recording(recorded_eval_run())
    recording.calls[1].was_error = True  # pretend the original grasp had FAILED

    result = replay(recording, StubSim())

    assert result.matches is False
    assert [step.index for step in result.steps if not step.matches] == [2]


def test_a_different_final_position_is_reported():
    recording = load_recording(recorded_eval_run())
    recording.final_cube = Vec3(x=0.6, y=0.0, z=0.025)  # 20 cm from where the replay ends

    result = replay(recording, StubSim())

    assert result.final_cube_error_m == pytest.approx(0.2)
    assert result.matches is False


def test_api_response_round_trip():
    """Call the API, save its answer, replay it on a fresh world: same final cube."""
    from fastapi.testclient import TestClient

    from armbench.api.app import app, get_client, get_world

    app.dependency_overrides[get_world] = lambda: stub_world
    app.dependency_overrides[get_client] = lambda: FakeClient(pick_and_place_script())
    try:
        response = TestClient(app).post("/tasks", json={"instruction": "move it back", "seed": 3})
    finally:
        app.dependency_overrides.clear()

    recording = load_recording(response.json())
    result = replay(recording, StubSim())

    assert recording.seed == 3
    assert result.final_cube_error_m == pytest.approx(0.0)
    assert result.matches
