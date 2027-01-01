"""Tests for the CI triage agent. Free: fake repo in tmp_path, fake Claude."""

import shutil
import subprocess
from pathlib import Path

import pytest
from fake_llm import FakeClient, reply, text, tool_use

from armbench.triage import parse_junit, run_triage, to_markdown
from armbench.triage.tools import TriageTools, git_diff

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="4" failures="1" errors="1" skipped="1">
    <testcase classname="tests.test_math" name="test_add" time="0.01">
      <failure message="assert 5 == 4">def test_add():
&gt;       assert add(2, 2) == 4
E       assert 5 == 4
tests/test_math.py:5: AssertionError</failure>
    </testcase>
    <testcase classname="tests.test_math" name="test_sub" time="0.01"/>
    <testcase classname="tests.test_io" name="test_read[big]" time="0.01">
      <error message="ModuleNotFoundError: No module named 'numpy'">import numpy</error>
    </testcase>
    <testcase classname="tests.test_io" name="test_slow" time="0">
      <skipped message="slow"/>
    </testcase>
  </testsuite>
</testsuites>"""

ADD_FAILURE = "tests/test_math.py::test_add"


@pytest.fixture
def report():
    return parse_junit(JUNIT)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def add(a, b):\n    return a + b + 1\n")
    (tmp_path / "tests" / "test_math.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 2) == 4\n"
    )
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=secret\n")
    return tmp_path


@pytest.fixture
def tools(report, repo):
    return TriageTools(report, repo)


# ---------- junit parsing (plain code, no AI) ----------


def test_parse_counts(report):
    assert (report.total, len(report.failures), report.skipped, report.passed) == (4, 2, 1, 1)


def test_parse_failure_and_error(report):
    add, io = report.failures
    assert (add.test_id, add.kind, add.message) == (ADD_FAILURE, "failure", "assert 5 == 4")
    assert "tests/test_math.py:5" in add.details
    assert (io.test_id, io.kind) == ("tests/test_io.py::test_read[big]", "error")


# ---------- tools ----------


def test_read_file_shows_line_numbers(tools):
    result = tools.execute("read_file", {"path": "src/calc.py"})
    assert not result.is_error
    assert "    2|     return a + b + 1" in result.content


@pytest.mark.parametrize(
    "path, reason",
    [
        ("../outside.txt", "outside the repository"),
        (".env", "secret"),
        ("src/missing.py", "No such file"),
    ],
    ids=["path-traversal", "secret-file", "missing-file"],
)
def test_read_file_refusals(tools, path, reason):
    result = tools.execute("read_file", {"path": path})
    assert result.is_error
    assert reason in result.content


def test_search_code_finds_matches(tools):
    result = tools.execute("search_code", {"query": "RETURN A + B"})  # case-insensitive
    assert result.content == "src/calc.py:2: return a + b + 1"


def test_invalid_diagnosis_is_returned_as_error(tools):
    result = tools.execute("submit_diagnosis", {"test_ids": [ADD_FAILURE], "confidence": 2.0})
    assert result.is_error
    assert tools.diagnoses == []


def test_diagnosis_for_a_passing_test_is_refused(tools):
    diagnosis = valid_diagnosis(test_ids=["tests/test_math.py::test_sub"])
    result = tools.execute("submit_diagnosis", diagnosis)
    assert result.is_error
    assert "Not failing tests" in result.content


# ---------- the agent loop ----------


def valid_diagnosis(**overrides):
    return {
        "test_ids": [ADD_FAILURE],
        "category": "product_bug",
        "suspect_file": "src/calc.py",
        "suspect_line": 2,
        "explanation": "add() returns a + b + 1, so add(2, 2) is 5, not 4.",
        "suggested_fix": "Remove the '+ 1' in add().",
        "confidence": 0.9,
        **overrides,
    }


def test_agent_collects_the_diagnosis(report, repo):
    client = FakeClient(
        [
            reply(tool_use("list_failures")),
            reply(tool_use("get_failure", test_id=ADD_FAILURE)),
            reply(tool_use("read_file", path="src/calc.py")),
            reply(tool_use("submit_diagnosis", **valid_diagnosis())),
            reply(text("One product bug in add().")),
        ]
    )
    run = run_triage(report, repo, client)

    assert run.completed
    assert run.llm_calls == 5
    assert [d.category for d in run.diagnoses] == ["product_bug"]
    assert "src/calc.py:2" in to_markdown(run)


def test_all_green_report_never_calls_claude(repo):
    green = parse_junit('<testsuite><testcase classname="t" name="ok"/></testsuite>')
    run = run_triage(green, repo, client=None)  # None: would crash if it were used
    assert run.stop_reason == "no_failures"
    assert run.completed


def test_step_budget_stops_a_looping_agent(report, repo):
    client = FakeClient([reply(tool_use("list_failures")) for _ in range(3)])
    run = run_triage(report, repo, client, max_steps=3)
    assert run.stop_reason == "max_steps"
    assert not run.completed


# ---------- Sprint 5b: recent_changes and search_knowledge ----------


def test_optional_tools_are_hidden_when_not_provided(tools):
    names = [spec["name"] for spec in tools.specs()]
    assert "recent_changes" not in names
    assert "search_knowledge" not in names
    assert tools.execute("recent_changes", {}).is_error  # not offered, so not callable


def test_recent_changes_returns_the_diff(report, repo):
    diff = "-    return a + b\n+    return a + b + 1\n"
    tools = TriageTools(report, repo, changes=lambda: diff)
    assert "recent_changes" in [spec["name"] for spec in tools.specs()]
    assert tools.execute("recent_changes", {}).content == diff


def test_a_git_problem_becomes_a_tool_error(report, repo):
    def broken():
        raise RuntimeError("not a git repository")

    result = TriageTools(report, repo, changes=broken).execute("recent_changes", {})
    assert result.is_error
    assert "not a git repository" in result.content


def test_search_knowledge_cites_its_sources(report, repo):
    from fake_embedder import FakeEmbedder

    from armbench.rag import KnowledgeIndex, chunk_markdown

    doc = "# Calc spec\n\n## add\n\nadd(a, b) must return exactly a + b.\n"
    index = KnowledgeIndex.build(chunk_markdown(doc, "knowledge/calc.md"), FakeEmbedder())
    tools = TriageTools(report, repo, knowledge=index)

    result = tools.execute("search_knowledge", {"query": "what must add return"})

    assert not result.is_error
    assert "source: knowledge/calc.md" in result.content
    assert "exactly a + b" in result.content


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_diff_shows_only_this_branchs_changes(repo):
    """Integration test with REAL git: commit on main, branch, change a file."""

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=repo,
            check=True,
            capture_output=True,
        )

    git("init", "-b", "main")
    git("add", "src", "tests")  # not .env, like a real repo with a .gitignore
    git("commit", "-m", "start")
    git("switch", "-c", "feature")
    (repo / "src" / "calc.py").write_text("def add(a, b):\n    return a + b + 2\n")

    diff = git_diff(repo, base="main")

    assert "+    return a + b + 2" in diff
    assert "-    return a + b + 1" in diff
