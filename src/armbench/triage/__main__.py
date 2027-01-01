"""Command line:  python -m armbench.triage reports/junit.xml [--model M] [--out triage.md]

Reads a JUnit report, asks Claude to diagnose the failures, prints a Markdown report.
Costs money only when there ARE failures (an all-green report never calls Claude).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from armbench.evals.pricing import PRICES, cost_usd
from armbench.triage.agent import DEFAULT_MODEL, run_triage, to_markdown
from armbench.triage.junit import load_junit


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose failing tests with Claude.")
    parser.add_argument("report", type=Path, help="JUnit XML file, e.g. reports/junit.xml")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(PRICES))
    parser.add_argument("--out", type=Path, help="Also write the Markdown report here")
    args = parser.parse_args()

    report = load_junit(args.report)
    print(f"{report.total} tests, {len(report.failures)} failing, {report.skipped} skipped.")

    client = None
    if report.failures:  # only import/create the real client when we need it
        import anthropic
        from dotenv import load_dotenv

        load_dotenv()
        client = anthropic.Anthropic()

    run = run_triage(report, args.repo, client, model=args.model)
    markdown = to_markdown(run)
    print(markdown)

    cost = cost_usd(args.model, run.input_tokens, run.output_tokens)
    if run.llm_calls:
        print(f"\nTokens in/out: {run.input_tokens}/{run.output_tokens}, cost ${cost:.4f}")
    if args.out:
        args.out.write_text(markdown, encoding="utf-8")
    return 0 if run.completed else 2


if __name__ == "__main__":
    raise SystemExit(main())
