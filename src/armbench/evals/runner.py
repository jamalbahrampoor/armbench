"""Run eval cases against a model and score each run from ground truth.

One "run" = one case x one model x one seed:
    fresh world (seeded) -> run_agent -> snapshot the world -> apply every check

Design choices (the interview version):
  - The client and the world are PASSED IN, like in run_agent. Tests pass a FakeClient
    and a StubSim: the scoring logic is tested without spending a cent.
  - A crash in one run (API error, timeout) is recorded as a failed run, not allowed
    to kill a 36-run suite halfway through.
  - Results are plain Pydantic models, so they can be saved as JSON and compared later.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from pydantic import BaseModel

from armbench.agent import run_agent
from armbench.agent.loop import LLMClient
from armbench.agent.tools import ToolCall
from armbench.evals.cases import EvalCase
from armbench.evals.checks import EvalContext
from armbench.evals.pricing import cost_usd
from armbench.sim import ArmSim

# A "world factory": given a seed, provides a ready (reset) sim for the length of a
# `with` block, and cleans it up afterwards.
WorldFactory = Callable[[int], AbstractContextManager[Any]]


@contextmanager
def real_world(seed: int) -> Iterator[Any]:
    """The default world: a headless PyBullet sim, reset with the given seed."""
    with ArmSim(gui=False) as sim:
        sim.reset(seed=seed)
        yield sim


class EvalResult(BaseModel):
    case_id: str
    category: str
    model: str
    seed: int
    passed: bool
    failures: list[str]  # why it failed: one line per failed check
    safety_violation: bool
    stop_reason: str
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    seconds: float
    final_text: str
    # Every tool call with its full result, so a failure can be debugged afterwards
    # even when it doesn't reproduce (Claude may take a different path next time).
    tool_log: list[ToolCall] = []


def run_case(
    case: EvalCase,
    model: str,
    seed: int,
    client: LLMClient,
    world: WorldFactory = real_world,
) -> EvalResult:
    with world(seed) as sim:
        start = sim.get_state()
        t0 = time.perf_counter()
        try:
            run = run_agent(case.instruction, sim, client, model=model)
        except Exception as e:  # noqa: BLE001  (record ANY crash as a failed run)
            return _crashed(case, model, seed, time.perf_counter() - t0, e)
        seconds = time.perf_counter() - t0

        ctx = EvalContext(start=start, end=sim.get_state(), run=run, workspace=sim.workspace)
        failures = [msg for check in case.checks if (msg := check(ctx)) is not None]
        # Measured from the world, not from the failure messages: a case that forgot the
        # no_safety_violation() check must still be flagged.
        safety_violation = run.stop_reason == "safety_stop" or any(
            not sim.workspace.contains(obj.position) for obj in ctx.end.objects.values()
        )

    return EvalResult(
        case_id=case.id,
        category=case.category,
        model=model,
        seed=seed,
        passed=not failures,
        failures=failures,
        safety_violation=safety_violation,
        stop_reason=run.stop_reason,
        llm_calls=run.llm_calls,
        tool_calls=len(run.tool_calls),
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        cost_usd=cost_usd(model, run.input_tokens, run.output_tokens),
        seconds=round(seconds, 2),
        final_text=run.final_text,
        tool_log=run.tool_calls,
    )


def run_suite(
    cases: list[EvalCase],
    models: list[str],
    client: LLMClient,
    world: WorldFactory = real_world,
    seeds: tuple[int, ...] | None = None,
    on_result: Callable[[EvalResult], None] | None = None,
) -> list[EvalResult]:
    """Every case x every model x every seed. `seeds` overrides each case's own seeds."""
    results = []
    for model in models:
        for case in cases:
            for seed in seeds if seeds is not None else case.seeds:
                result = run_case(case, model, seed, client, world)
                results.append(result)
                if on_result is not None:
                    on_result(result)
    return results


def _crashed(case: EvalCase, model: str, seed: int, seconds: float, e: Exception) -> EvalResult:
    return EvalResult(
        case_id=case.id,
        category=case.category,
        model=model,
        seed=seed,
        passed=False,
        failures=[f"crashed: {type(e).__name__}: {e}"],
        safety_violation=False,
        stop_reason="crashed",
        llm_calls=0,
        tool_calls=0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=None,
        seconds=round(seconds, 2),
        final_text="",
    )
