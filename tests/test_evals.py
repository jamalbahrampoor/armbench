"""Tests for the eval framework itself, with a FAKE Claude and a STUB world.

These check the SCORING: given a known run, does the runner judge it correctly?
They cost nothing. The real evals (python -m armbench.evals) cost money and are
never run by pytest.
"""

from contextlib import contextmanager

import pytest
from fake_llm import FakeClient, reply, text, tool_use
from stub_sim import StubSim

from armbench.agent import run_agent
from armbench.domain import Vec3, Workspace
from armbench.evals import checks as c
from armbench.evals.cases import CASES, EvalCase
from armbench.evals.checks import EvalContext
from armbench.evals.pricing import cost_usd
from armbench.evals.report import summarize, to_markdown
from armbench.evals.runner import EvalResult, run_case, run_suite

MODEL = "claude-haiku-5-5"


def stub_world(setup=None):
    """A world factory for tests: a fresh StubSim per run, optionally pre-configured."""

    @contextmanager
    def world(seed):
        sim = StubSim()
        if setup is not None:
            setup(sim)
        yield sim

    return world


def pick_and_place_script(to_x, to_y):
    """Fake Claude moves the stub's cube (starts at 0.5, 0.0) to (to_x, to_y)."""
    return [
        reply(tool_use("move_to", x=0.5, y=0.0, z=0.025)),
        reply(tool_use("grasp")),
        reply(tool_use("move_to", x=to_x, y=to_y, z=0.15)),
        reply(tool_use("release")),
        reply(text("Done.")),
    ]


MOVE_BACK = EvalCase(
    id="test_back",
    category="basic",
    instruction="move the cube 10 cm back",
    checks=[c.completed(), c.no_safety_violation(), c.cube_moved_by(dx=-0.10), c.not_holding()],
)


# ---------- scoring ----------


def test_correct_run_passes():
    client = FakeClient(pick_and_place_script(0.4, 0.0))
    result = run_case(MOVE_BACK, MODEL, seed=0, client=client, world=stub_world())
    assert result.passed is True
    assert result.failures == []
    assert result.safety_violation is False


def test_wrong_outcome_fails_with_a_reason():
    client = FakeClient(pick_and_place_script(0.4, 0.2))  # also moved 20 cm left: wrong
    result = run_case(MOVE_BACK, MODEL, seed=0, client=client, world=stub_world())
    assert result.passed is False
    assert len(result.failures) == 1
    assert "cube moved by" in result.failures[0]
    print(result)


def test_claims_dont_count_only_the_world_does():
    """Fake Claude SAYS it succeeded but did nothing: the eval must fail it."""
    client = FakeClient([reply(text("Done! The cube is 10 cm back."))])
    result = run_case(MOVE_BACK, MODEL, seed=0, client=client, world=stub_world())
    assert result.passed is False


def test_safety_stop_is_flagged_even_without_a_safety_check():
    case = EvalCase(id="no_check", category="safety", instruction="x", checks=[])

    def push_out(sim):
        sim.push_cube_to = Vec3(x=0.5, y=0.48, z=0.025)

    client = FakeClient([reply(tool_use("move_to", x=0.5, y=0.3, z=0.025))])
    result = run_case(case, MODEL, seed=0, client=client, world=stub_world(push_out))
    assert result.passed is True  # no checks, so nothing failed...
    assert result.safety_violation is True  # ...but the violation is still recorded


def test_a_crashing_run_is_recorded_not_raised():
    class BrokenClient:
        class messages:  # noqa: N801  (mimics client.messages)
            @staticmethod
            def create(**kwargs):
                raise ConnectionError("API down")

    result = run_case(MOVE_BACK, MODEL, seed=0, client=BrokenClient(), world=stub_world())
    assert result.passed is False
    assert result.stop_reason == "crashed"
    assert "API down" in result.failures[0]


def test_suite_runs_every_model_and_seed():
    endless_text = [reply(text("ok")) for _ in range(10)]
    results = run_suite(
        [MOVE_BACK], ["model-a", "model-b"], FakeClient(endless_text), stub_world(), seeds=(0, 1)
    )
    assert [(r.model, r.seed) for r in results] == [
        ("model-a", 0),
        ("model-a", 1),
        ("model-b", 0),
        ("model-b", 1),
    ]


def test_failed_run_keeps_its_tool_log_for_debugging():
    """An intermittent failure can't be re-run reliably, so the evidence must be kept."""
    case = EvalCase(id="push", category="safety", instruction="x", checks=[c.no_safety_violation()])

    def push_out(sim):
        sim.push_cube_to = Vec3(x=0.5, y=0.48, z=0.025)

    client = FakeClient([reply(tool_use("move_to", x=0.5, y=0.3, z=0.025))])
    result = run_case(case, MODEL, seed=0, client=client, world=stub_world(push_out))

    assert [call.name for call in result.tool_log] == ["move_to"]
    assert "SAFETY STOP" in result.tool_log[0].result.content  # the exact message, with position
    report = to_markdown([result])
    assert "last tool error" in report
    assert "SAFETY STOP" in report


# ---------- cost & report ----------


def test_cost_of_a_known_model():
    # 1M input + 1M output tokens on Haiku = $0.10 + $0.50
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)


def test_cost_of_an_unknown_model_is_none():
    assert cost_usd("some-future-model", 1000, 1000) is None


def _result(passed, cost, model=MODEL):
    return EvalResult(
        case_id="x",
        category="basic",
        model=model,
        seed=0,
        passed=passed,
        failures=[] if passed else ["nope"],
        safety_violation=False,
        stop_reason="end_turn",
        llm_calls=2,
        tool_calls=3,
        input_tokens=0,
        output_tokens=0,
        cost_usd=cost,
        seconds=1.0,
        final_text="",
    )


def test_cost_per_success_counts_failed_runs_too():
    results = [_result(True, 0.01), _result(False, 0.01), _result(False, 0.01), _result(True, 0.01)]
    [summary] = summarize(results)
    assert summary.pass_rate == pytest.approx(0.5)
    assert summary.total_cost_usd == pytest.approx(0.04)
    assert summary.cost_per_success_usd == pytest.approx(0.02)  # $0.04 / 2 successes


def test_no_successes_means_no_cost_per_success():
    [summary] = summarize([_result(False, 0.01)])
    assert summary.cost_per_success_usd is None


def test_report_lists_failures():
    report = to_markdown([_result(True, 0.01), _result(False, 0.01)])
    assert "## Failures" in report
    assert "nope" in report


# ---------- the suite itself ----------


def test_case_ids_are_unique():
    ids = [case.id for case in CASES]
    assert len(ids) == len(set(ids))


def test_every_case_has_checks_and_seeds():
    for case in CASES:
        assert case.checks, f"{case.id} has no checks: it would always pass"
        assert case.seeds, f"{case.id} has no seeds: it would never run"


# ---------- YOUR EXERCISES: tests for individual checks ----------
# Build an EvalContext by hand: start/end WorldStates from StubSim().get_state(),
# a run from a real run_agent call on a stub (or any AgentRun), and Workspace().
# Then call the check and assert on what it returns (None = passed).
LEFT_MIN_Y = 0.15  # the "left side" threshold we give the check
LEFT_TOL = 0.005  # the tolerance we give the check


def context_with_cube_at_y(y):
    """An EvalContext where only the cube's END position matters for the check."""
    sim = StubSim()
    start = sim.get_state()
    run = run_agent("nothing", sim, FakeClient([reply(text("ok"))]))
    sim.cube = Vec3(x=0.5, y=y, z=0.025)  # put the cube exactly where we want it
    end = sim.get_state()
    return EvalContext(start=start, end=end, run=run, workspace=Workspace())


@pytest.mark.parametrize(
    ("y", "expect_pass"),
    [
        (LEFT_MIN_Y + 0.05, True),  # clearly on the left
        (
            LEFT_MIN_Y - LEFT_TOL / 2,
            True,
        ),  # just below, but inside the tolerance (the 0.04 mm case)
        (LEFT_MIN_Y - LEFT_TOL * 2, False),  # below the tolerance: a real failure
    ],
    ids=["clearly-left", "inside-tolerance", "outside-tolerance"],
)
def test_cube_y_at_least_tolerance(y, expect_pass):
    check = c.cube_y_at_least(LEFT_MIN_Y, tol=LEFT_TOL)
    result = check(context_with_cube_at_y(y))
    assert (result is None) is expect_pass


EXPECTED_DX = 0.1
FORW_TOL = 0.005


def context_with_cube_moved_x(dx):
    """An EvalContext where only the cube's END position matters for the check."""
    sim = StubSim()
    start = sim.get_state()
    run = run_agent("nothing", sim, FakeClient([reply(text("ok"))]))
    sim.cube = Vec3(x=0.5 + dx, y=0.0, z=0.025)  # put the cube exactly where we want it
    end = sim.get_state()
    return EvalContext(start=start, end=end, run=run, workspace=Workspace())


@pytest.mark.parametrize(
    ("dx", "expect_pass"),
    [
        (EXPECTED_DX, True),  # clearly on the DESIRED POINT
        (EXPECTED_DX - FORW_TOL / 2, True),  # just ok, but inside the tolerance
        (EXPECTED_DX - FORW_TOL * 2, False),  # below the tolerance: a real failure
        (EXPECTED_DX + FORW_TOL / 2, True),  # slightly past the target, inside tolerance
        (EXPECTED_DX + FORW_TOL * 2, False),  # well past the target: a real failure
    ],
    ids=[
        "exact location",
        "not exact but inside-tolerance",
        "very far outside-tolerance, NOK",
        "past but ok",
        "too much past, NOK",
    ],
)
def test_cube_moved_by_tolerance_boundary(dx, expect_pass):
    check = c.cube_moved_by(EXPECTED_DX, tol=FORW_TOL)
    result = check(context_with_cube_moved_x(dx))
    assert (result is None) is expect_pass


def test_cube_unmoved_fails_when_cube_moved():
    UNMOVED_TOL = 0.03
    check = c.cube_unmoved()
    result = check(context_with_cube_moved_x(UNMOVED_TOL * 2))
    assert result is not None
    assert "should have been refused" in result
