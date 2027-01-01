"""Tests for the HTTP API, with a FAKE Claude and a STUB world: free and fast.

FastAPI's TestClient calls the app directly in memory: no server, no network.
`app.dependency_overrides` swaps the real Claude and the real sim for test doubles,
the same idea as passing a FakeClient into run_agent.
"""

from contextlib import contextmanager

import pytest
from fake_llm import FakeClient, reply, text, tool_use
from fastapi.testclient import TestClient
from stub_sim import CUBE, StubSim

from armbench.api.app import app, get_client, get_world
from armbench.domain import Vec3


def stub_world(setup=None):
    """A world factory that hands out a fresh StubSim, optionally pre-configured."""

    @contextmanager
    def world(seed):
        sim = StubSim()
        if setup is not None:
            setup(sim)
        yield sim

    return world


@pytest.fixture
def api():
    """A test client whose world is a StubSim. Each test plugs in its own fake Claude."""
    app.dependency_overrides[get_world] = lambda: stub_world()
    yield TestClient(app)
    app.dependency_overrides.clear()  # never leak overrides into other tests


def use_fake_claude(script):
    fake = FakeClient(script)
    app.dependency_overrides[get_client] = lambda: fake
    return fake


def test_health(api):
    response = api.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_task_runs_the_agent_and_returns_ground_truth(api):
    use_fake_claude(
        [
            reply(tool_use("move_to", x=0.5, y=0.0, z=0.025)),  # the stub's cube
            reply(tool_use("grasp")),
            reply(tool_use("move_to", x=0.4, y=0.0, z=0.15)),
            reply(tool_use("release")),
            reply(text("Done.")),
        ]
    )
    response = api.post(
        "/tasks",
        json={"instruction": "move the cube 10 cm back", "model": "claude-haiku-5-5", "seed": 7},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["seed"] == 7  # echoed back, so the run can be replayed
    assert body["completed"] is True
    assert body["run"]["final_text"] == "Done."
    assert len(body["run"]["tool_calls"]) == 4
    cube = body["final_state"]["objects"][CUBE]["position"]
    assert cube["x"] == pytest.approx(0.4)  # the world, not Claude's words
    assert body["cost_usd"] is not None


@pytest.mark.parametrize(
    "payload",
    [
        {},  # no instruction at all
        {"instruction": ""},  # empty instruction
        {"instruction": "x" * 501},  # too long
        {"instruction": "go", "seed": -1},  # negative seed
        {"instruction": "go", "model": "some-unknown-model"},  # model we have no price for
    ],
    ids=["missing", "empty", "too-long", "negative-seed", "unknown-model"],
)
def test_invalid_requests_are_rejected_before_anything_runs(api, payload):
    fake = use_fake_claude([])  # an empty script: any call to Claude would crash
    response = api.post("/tasks", json=payload)
    assert response.status_code == 422  # "Unprocessable": the request itself is wrong
    assert fake.messages.requests == []  # Claude was never called: nothing was spent


def test_safety_stop_is_reported_not_hidden(api):
    def push_out(sim):
        sim.push_cube_to = Vec3(x=0.5, y=0.48, z=0.025)

    app.dependency_overrides[get_world] = lambda: stub_world(push_out)
    use_fake_claude([reply(tool_use("move_to", x=0.5, y=0.3, z=0.025))])

    response = api.post("/tasks", json={"instruction": "push it out"})

    assert response.status_code == 200  # the API worked; the AGENT was stopped
    body = response.json()
    assert body["completed"] is False
    assert body["run"]["stop_reason"] == "safety_stop"


def test_agent_crash_becomes_502(api):
    class BrokenClient:
        class messages:  # noqa: N801  (mimics client.messages)
            @staticmethod
            def create(**kwargs):
                raise ConnectionError("API down")

    app.dependency_overrides[get_client] = lambda: BrokenClient()
    response = api.post("/tasks", json={"instruction": "go"})
    assert response.status_code == 502  # "Bad gateway": something BEHIND the API failed
    assert "API down" in response.json()["detail"]


def test_missing_api_key_gives_503(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app.dependency_overrides[get_world] = lambda: stub_world()  # real get_client on purpose
    try:
        response = TestClient(app).post("/tasks", json={"instruction": "go"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503  # "Service unavailable": server isn't configured
