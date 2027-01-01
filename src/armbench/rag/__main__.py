"""Try the search by hand, without any agent:

    python -m armbench.rag "why is the workspace x limit 0.70?"

This is how you debug RAG: look at WHAT comes back and HOW it scores, before blaming
the LLM. Bad answers often come from bad retrieval, not from a bad model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from armbench.rag import KnowledgeIndex, VoyageEmbedder


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the knowledge/ folder by meaning.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=3, help="number of results")
    parser.add_argument("--folder", type=Path, default=Path("knowledge"))
    args = parser.parse_args()

    load_dotenv()
    index = KnowledgeIndex.load_or_build(args.folder, Path("."), VoyageEmbedder())
    print(f"{len(index.chunks)} chunks indexed.\n")
    for i, hit in enumerate(index.search(args.query, k=args.k), start=1):
        print(f"[{i}] score {hit.score:.3f}  {hit.chunk.source} > {hit.chunk.heading}")
        print("    " + hit.chunk.text[:300].replace("\n", "\n    ") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
