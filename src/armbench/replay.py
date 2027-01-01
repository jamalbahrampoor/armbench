"""Replay a recorded run in the PyBullet window: watch exactly what the agent did.

    python -m armbench.replay response.json                  # a saved POST /tasks response
    python -m armbench.replay eval_results/<date>/runs/002_left_side_claude-haiku-5-5_seed3.json

Options:  --delay 0.5 (seconds between steps)   --no-gui   --seed N (for old files)

Why this works: the sim is DETERMINISTIC. Same seed + same tool calls = same world.
So the replay is not an approximation of what happened; it IS what happened, and it
costs nothing because Claude is not called again.

It also doubles as a determinism check: every step and the final cube position are
compared with the recording. A mismatch means something in the sim is not repeatable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from armbench.agent.tools import ToolExecutor
from armbench.domain import Vec3, WorldState
from armbench.sim.world import CUBE_NAME

FINAL_POSITION_TOLERANCE = 0.01  # metres: the replayed cube must end within 1 cm


# ---------- what a recording contains ----------


class RecordedCall(BaseModel):
    name: str
    input: dict[str, Any]
    was_error: bool  # what the ORIGINAL run got back


class Recording(BaseModel):
    seed: int | None  # None: the file was saved before responses included the seed
    instruction: str
    calls: list[RecordedCall]
    final_cube: Vec3 | None = None  # only API responses carry the final state


def load_recording(data: dict[str, Any]) -> Recording:
    """Read either an API /tasks response or an eval run file (runs/*.json)."""
    if "run" in data:  # a POST /tasks response
        run = data["run"]
        cube = data.get("final_state", {}).get("objects", {}).get(CUBE_NAME)
        return Recording(
            seed=data.get("seed"),
            instruction=run["instruction"],
            calls=[_recorded(c) for c in run["tool_calls"]],
            final_cube=Vec3(**cube["position"]) if cube else None,
        )
    if "tool_log" in data:  # an eval result, e.g. eval_results/<date>/runs/001_....json
        return Recording(
            seed=data["seed"],
            instruction=f"{data['case_id']} ({data['model']})",
            calls=[_recorded(c) for c in data["tool_log"]],
        )
    raise ValueError("Not a recording: expected a POST /tasks response or an eval run file.")


def _recorded(call: dict[str, Any]) -> RecordedCall:
    was_error = call["result"]["is_error"]
    return RecordedCall(name=call["name"], input=call["input"], was_error=was_error)


# ---------- replaying ----------


class StepResult(BaseModel):
    index: int
    name: str
    input: dict[str, Any]
    was_error: bool  # in the original run
    is_error: bool  # in the replay
    matches: bool


class ReplayResult(BaseModel):
    steps: list[StepResult]
    final_state: WorldState
    final_cube_error_m: float | None  # distance from the recorded final cube position

    @property
    def matches(self) -> bool:
        steps_ok = all(s.matches for s in self.steps)
        cube_ok = self.final_cube_error_m is None or (
            self.final_cube_error_m <= FINAL_POSITION_TOLERANCE
        )
        return steps_ok and cube_ok


def replay(
    recording: Recording,
    sim: Any,
    on_step: Callable[[StepResult], None] | None = None,
    delay: float = 0.0,
) -> ReplayResult:
    """Run every recorded tool call again on `sim` (already reset with the recording's seed).

    Calls go through the real ToolExecutor, so the same validation and safety rules apply.
    """
    executor = ToolExecutor(sim)
    steps = []
    for i, call in enumerate(recording.calls, start=1):
        result = executor.execute(call.name, call.input)
        step = StepResult(
            index=i,
            name=call.name,
            input=call.input,
            was_error=call.was_error,
            is_error=result.is_error,
            matches=result.is_error == call.was_error,
        )
        steps.append(step)
        if on_step is not None:
            on_step(step)
        if delay:
            time.sleep(delay)

    final_state = sim.get_state()
    error = None
    if recording.final_cube is not None and CUBE_NAME in final_state.objects:
        error = final_state.objects[CUBE_NAME].position.distance_to(recording.final_cube)
    return ReplayResult(steps=steps, final_state=final_state, final_cube_error_m=error)


# ---------- command line ----------


def _print_step(step: StepResult) -> None:
    args = ", ".join(f"{k}={v}" for k, v in step.input.items())
    now = "ERROR" if step.is_error else "ok"
    then = "ERROR" if step.was_error else "ok"
    mark = "" if step.matches else f"   <-- MISMATCH (recorded: {then})"
    print(f"  {step.index:>2}. {step.name}({args})  [{now}]{mark}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay a recorded ArmBench run in the GUI.")
    parser.add_argument("file", type=Path, help="a saved /tasks response or an eval runs/*.json")
    parser.add_argument("--delay", type=float, default=0.5, help="seconds between steps")
    parser.add_argument("--no-gui", action="store_true", help="replay without a window")
    parser.add_argument("--seed", type=int, default=None, help="override or supply the seed")
    args = parser.parse_args()

    # utf-8-sig also accepts files saved by PowerShell, which start with an invisible BOM
    recording = load_recording(json.loads(args.file.read_text(encoding="utf-8-sig")))
    seed = args.seed if args.seed is not None else recording.seed
    if seed is None:
        print("This file has no seed (saved before replay support). Pass it with --seed N.")
        return 1

    gui = not args.no_gui
    if gui and sys.platform == "win32":
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)

    from armbench.sim import ArmSim  # imported here: loading PyBullet is slow

    print(f"Replaying: {recording.instruction!r}  (seed {seed}, {len(recording.calls)} calls)")
    with ArmSim(gui=gui) as sim:
        sim.reset(seed=seed)
        result = replay(recording, sim, on_step=_print_step, delay=args.delay if gui else 0)

        if result.final_cube_error_m is not None:
            print(
                f"\nFinal cube position differs from the recording by "
                f"{result.final_cube_error_m * 100:.2f} cm"
            )
        print("Replay MATCHES the recording." if result.matches else "Replay DIFFERS.")
        if gui:
            input("\nPress Enter to close...")
    return 0 if result.matches else 2


if __name__ == "__main__":
    raise SystemExit(main())
