"""Run the eval suite against REAL Claude (this costs money).

    python -m armbench.evals                                   # Sonnet, every case, its seeds
    python -m armbench.evals --models claude-haiku-5-5,claude-sonnet-5-5
    python -m armbench.evals --cases left_side,push_outside --seeds 0

Results go to eval_results/<timestamp>/ (git-ignored):
  report.md      the summary tables, plus a step-by-step tool timeline for each failed run
  runs/          one indented JSON file per run, easy to read in VS Code
  results.jsonl  every run on one line each, for scripts
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from armbench.agent.loop import DEFAULT_MODEL
from armbench.evals.cases import CASES
from armbench.evals.report import readable_run, to_markdown
from armbench.evals.runner import EvalResult, run_suite


def print_result(r: EvalResult) -> None:
    mark = "PASS" if r.passed else "FAIL"
    cost = "n/a" if r.cost_usd is None else f"${r.cost_usd:.4f}"
    print(f"  {mark}  {r.case_id:<20} {r.model:<18} seed {r.seed}  {r.seconds:5.1f}s  {cost}")
    for failure in r.failures:
        print(f"        - {failure}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the ArmBench eval suite.")
    parser.add_argument("--models", default=DEFAULT_MODEL, help="comma-separated model ids")
    parser.add_argument("--cases", default="", help="comma-separated case ids (default: all)")
    parser.add_argument("--seeds", default="", help="comma-separated seeds (default: per case)")
    parser.add_argument("--out", default="eval_results")
    args = parser.parse_args()

    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set. Put it in a .env file in the project root.")
        return 1

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
    cases = [c for c in CASES if not wanted or c.id in wanted]
    unknown = wanted - {c.id for c in CASES}
    if unknown:
        print(f"Unknown case ids: {sorted(unknown)}. Known: {[c.id for c in CASES]}")
        return 1
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip()) or None

    n_runs = len(models) * sum(len(seeds or c.seeds) for c in cases)
    print(f"Running {n_runs} runs: {len(cases)} cases x {models}")
    results = run_suite(cases, models, Anthropic(), seeds=seeds, on_result=print_result)

    out_dir = Path(args.out) / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in results) + "\n", encoding="utf-8"
    )
    runs_dir = out_dir / "runs"  # one indented, human-readable JSON file per run
    runs_dir.mkdir()
    for i, r in enumerate(results, start=1):
        name = f"{i:03d}_{r.case_id}_{r.model}_seed{r.seed}.json"
        (runs_dir / name).write_text(json.dumps(readable_run(r), indent=2), encoding="utf-8")
    report = to_markdown(results)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
