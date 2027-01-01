"""Command line:

    python -m armbench.triage reports/junit.xml [--model M] [--out triage.md]
                              [--base main] [--no-diff] [--no-knowledge]

Reads a JUnit report, asks Claude to diagnose the failures, prints a Markdown report.
Costs money only when there ARE failures (an all-green report never calls Claude).
--no-diff / --no-knowledge turn the Sprint 5b tools off, so you can compare
"with" and "without" on the same planted bug (that's what 5c will automate).
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path

from dotenv import load_dotenv

from armbench.evals.pricing import PRICES, cost_usd
from armbench.triage.agent import DEFAULT_MODEL, run_triage, to_markdown
from armbench.triage.junit import load_junit
from armbench.triage.tools import git_diff


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose failing tests with Claude.")
    parser.add_argument("report", type=Path, help="JUnit XML file, e.g. reports/junit.xml")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(PRICES))
    parser.add_argument("--out", type=Path, help="Also write the Markdown report here")
    parser.add_argument("--base", default="main", help="Branch to diff against (CI: origin/main)")
    parser.add_argument("--no-diff", action="store_true", help="Don't offer recent_changes")
    parser.add_argument("--no-knowledge", action="store_true", help="Don't offer RAG search")
    args = parser.parse_args()

    load_dotenv()
    report = load_junit(args.report)
    print(f"{report.total} tests, {len(report.failures)} failing, {report.skipped} skipped.")

    client = changes = knowledge = None
    if report.failures:  # only create clients (and spend money) when there is work to do
        import anthropic

        client = anthropic.Anthropic()
        if not args.no_diff:
            changes = partial(git_diff, args.repo, args.base)
        folder = args.repo / "knowledge"
        if args.no_knowledge:
            pass
        elif not os.environ.get("VOYAGE_API_KEY"):
            print("VOYAGE_API_KEY not set: running without search_knowledge.")
        elif folder.is_dir():
            from armbench.rag import KnowledgeIndex, VoyageEmbedder

            knowledge = KnowledgeIndex.load_or_build(folder, args.repo, VoyageEmbedder())
            print(f"Knowledge base: {len(knowledge.chunks)} chunks from {folder}/")

    run = run_triage(
        report, args.repo, client, model=args.model, changes=changes, knowledge=knowledge
    )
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
