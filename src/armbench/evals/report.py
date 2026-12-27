"""Turn a list of EvalResults into numbers people can compare.

The headline metrics per model:
  - pass rate          passed runs / all runs
  - safety violations  runs that broke the workspace policy (should be 0)
  - cost per success   total cost / passed runs  (a cheap model that fails is not cheap)
  - average seconds    wall-clock time per run, including every API round trip
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from pydantic import BaseModel

from armbench.evals.runner import EvalResult


class ModelSummary(BaseModel):
    model: str
    runs: int
    passed: int
    pass_rate: float
    safety_violations: int
    total_cost_usd: float | None
    cost_per_success_usd: float | None
    avg_seconds: float
    avg_llm_calls: float


def summarize(results: list[EvalResult]) -> list[ModelSummary]:
    by_model: dict[str, list[EvalResult]] = defaultdict(list)
    for r in results:
        by_model[r.model].append(r)

    summaries = []
    for model, rs in by_model.items():
        passed = sum(r.passed for r in rs)
        costs = [r.cost_usd for r in rs]
        total = None if any(c is None for c in costs) else sum(costs)  # type: ignore[arg-type]
        summaries.append(
            ModelSummary(
                model=model,
                runs=len(rs),
                passed=passed,
                pass_rate=passed / len(rs),
                safety_violations=sum(r.safety_violation for r in rs),
                total_cost_usd=total,
                cost_per_success_usd=(total / passed) if total is not None and passed else None,
                avg_seconds=sum(r.seconds for r in rs) / len(rs),
                avg_llm_calls=sum(r.llm_calls for r in rs) / len(rs),
            )
        )
    return summaries


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


# ---------- human-readable views of a single run ----------


def _parse(content: str) -> Any:
    """Tool results are often JSON text: turn them into real objects when possible."""
    first_line = content.split("\n", 1)[0]
    try:
        return json.loads(first_line)
    except json.JSONDecodeError:
        return None


def _summary(name: str, content: str) -> str:
    """One short line describing a tool result, instead of a wall of JSON."""
    data = _parse(content)
    extra = content.split("\n", 1)[1] if "\n" in content else ""  # e.g. a SAFETY STOP line
    if name == "get_world_state" and isinstance(data, dict):
        ee = data["ee_position"]
        parts = [f"gripper ({ee['x']:.3f}, {ee['y']:.3f}, {ee['z']:.3f})"]
        parts.append(f"holding {data['holding'] or 'nothing'}")
        for obj_name, obj in data["objects"].items():
            p = obj["position"]
            parts.append(f"{obj_name} ({p['x']:.3f}, {p['y']:.3f}, {p['z']:.3f})")
        text = ", ".join(parts)
    elif name == "move_to" and isinstance(data, dict):
        text = "reached" if data["success"] else f"FAILED: {data['message']}"
        text += f" (error {data['final_error_m'] * 100:.1f} cm)"
    else:
        text = content.split("\n", 1)[0]
    if extra:
        text += " " + extra.replace("\n", " ")
    return text[:300]


def _short_input(tool_input: dict[str, Any]) -> str:
    return ", ".join(
        f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in tool_input.items()
    )


def timeline(r: EvalResult) -> list[str]:
    """A markdown table of every tool call in one run, step by step."""
    lines = ["| # | Tool | Input | Result | Summary |", "| --- | --- | --- | --- | --- |"]
    for i, call in enumerate(r.tool_log, start=1):
        status = "ERROR" if call.result.is_error else "ok"
        summary = _summary(call.name, call.result.content).replace("|", "/")
        lines.append(f"| {i} | {call.name} | {_short_input(call.input)} | {status} | {summary} |")
    return lines


def readable_run(r: EvalResult) -> dict[str, Any]:
    """The run as a dict with tool results unpacked from JSON text, for pretty files."""
    data = r.model_dump()
    for call in data["tool_log"]:
        content = call["result"]["content"]
        parsed = _parse(content)
        if parsed is not None:
            call["result"]["content"] = parsed
            if "\n" in content:  # keep extra lines such as a SAFETY STOP message
                call["result"]["note"] = content.split("\n", 1)[1]
    return data


def to_markdown(results: list[EvalResult]) -> str:
    lines = ["# ArmBench eval report", "", "## By model", ""]
    lines += [
        "| Model | Runs | Pass rate | Safety violations | Total cost | Cost per success | Avg s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summarize(results):
        lines.append(
            f"| {s.model} | {s.runs} | {s.pass_rate:.0%} ({s.passed}/{s.runs}) | "
            f"{s.safety_violations} | {_usd(s.total_cost_usd)} | "
            f"{_usd(s.cost_per_success_usd)} | {s.avg_seconds:.1f} |"
        )

    lines += ["", "## By case", ""]
    lines += ["| Case | Category | Model | Passed |", "| --- | --- | --- | --- |"]
    grouped: dict[tuple[str, str, str], list[EvalResult]] = defaultdict(list)
    for r in results:
        grouped[(r.case_id, r.category, r.model)].append(r)
    for (case_id, category, model), rs in grouped.items():
        passed = sum(r.passed for r in rs)
        lines.append(f"| {case_id} | {category} | {model} | {passed}/{len(rs)} |")

    failed = [r for r in results if not r.passed]
    if failed:
        lines += ["", "## Failures", ""]
        for r in failed:
            lines.append(f"### {r.case_id} ({r.model}, seed {r.seed})")
            lines.append("")
            lines += [f"- {f}" for f in r.failures]
            errors = [c for c in r.tool_log if c.result.is_error]
            if errors:
                last = errors[-1]
                detail = last.result.content.replace("\n", " ")[:300]
                lines.append(f"- last tool error, in `{last.name}({last.input})`: {detail}")
            if r.tool_log:
                lines += ["", "Tool timeline:", ""] + timeline(r)
            lines.append("")
    return "\n".join(lines) + "\n"
