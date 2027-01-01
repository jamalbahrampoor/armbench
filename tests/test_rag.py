"""Tests for retrieval. Retrieval is tested BEFORE any LLM is involved: if the right
passage doesn't come back for a question, no model can give a grounded answer."""

from pathlib import Path

import pytest
from fake_embedder import FakeEmbedder

from armbench.rag import KnowledgeIndex, chunk_folder, chunk_markdown

SPEC = """# Workspace spec

## Workspace limits

x goes from 0.25 to 0.70 metres. The x limit keeps targets inside the reach.

## Objects

The cube is 5 cm wide and red.
"""

ISSUES = """# Known issues

## numpy missing in CI

ModuleNotFoundError numpy on Linux runners. Fix: add numpy to the dependencies.
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "spec.md").write_text(SPEC)
    (knowledge / "issues.md").write_text(ISSUES)
    return tmp_path


# ---------- chunking ----------


def test_one_chunk_per_section_with_context():
    chunks = chunk_markdown(SPEC, "knowledge/spec.md")
    assert [c.heading for c in chunks] == [
        "Workspace spec > Workspace limits",
        "Workspace spec > Objects",
    ]
    assert chunks[0].source == "knowledge/spec.md"
    assert chunks[0].for_embedding().startswith("knowledge/spec.md > Workspace spec")


def test_long_section_is_split_by_paragraph():
    paragraph = "word " * 200  # ~1000 chars
    chunks = chunk_markdown(f"## Big\n\n{paragraph}\n\n{paragraph}", "big.md")
    assert len(chunks) == 2
    assert all(c.heading.endswith("> Big") for c in chunks)


def test_folder_reads_every_markdown_file(repo):
    sources = {c.source for c in chunk_folder(repo / "knowledge", repo)}
    assert sources == {"knowledge/spec.md", "knowledge/issues.md"}


# ---------- search ----------


@pytest.mark.parametrize(
    "question, expected_heading",
    [
        ("what is the x limit of the workspace", "Workspace spec > Workspace limits"),
        ("ModuleNotFoundError numpy", "Known issues > numpy missing in CI"),
        ("how wide is the cube", "Workspace spec > Objects"),
    ],
)
def test_the_right_passage_ranks_first(repo, question, expected_heading):
    index = KnowledgeIndex.build(chunk_folder(repo / "knowledge", repo), FakeEmbedder())
    hits = index.search(question, k=3)
    assert hits[0].chunk.heading == expected_heading
    assert hits[0].score > hits[1].score


def test_search_returns_at_most_k(repo):
    index = KnowledgeIndex.build(chunk_folder(repo / "knowledge", repo), FakeEmbedder())
    assert len(index.search("cube", k=2)) == 2


# ---------- caching ----------


def test_unchanged_docs_reuse_the_cache(repo):
    embedder = FakeEmbedder()
    KnowledgeIndex.load_or_build(repo / "knowledge", repo, embedder)
    KnowledgeIndex.load_or_build(repo / "knowledge", repo, embedder)
    assert embedder.calls == 1  # the second load didn't embed anything


def test_changed_docs_rebuild_the_index(repo):
    embedder = FakeEmbedder()
    KnowledgeIndex.load_or_build(repo / "knowledge", repo, embedder)
    (repo / "knowledge" / "issues.md").write_text(ISSUES + "\n## New issue\n\nSomething new.\n")

    index = KnowledgeIndex.load_or_build(repo / "knowledge", repo, embedder)

    assert embedder.calls == 2
    assert "Known issues > New issue" in [c.heading for c in index.chunks]
