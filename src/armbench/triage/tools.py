"""The triage agent's tools: look at failures, read code, search code, submit a diagnosis.

Same pattern as the robot agent (armbench.agent.tools): Pydantic input per tool, errors
returned to Claude as is_error results (never raised), every call recorded.

NEW idea here: a "submit" tool for STRUCTURED OUTPUT. Instead of parsing Claude's free
text, we give it a tool whose input schema IS our Diagnosis model. Claude fills the fields;
Pydantic validates them; invalid answers go back to Claude as an error to fix.

SECURITY (the interview question: "what can go wrong when an agent reads files?"):
  - Reads are confined to the repository root: "../../Users/jamal/.ssh" is refused.
  - Secret files (.env, keys) and .git are refused even inside the repo, because whatever
    the agent reads is sent to the LLM provider.
  - Output is size-limited, so one huge file can't blow the context window (or the bill).
  - The tools are READ-ONLY. A triage agent diagnoses; a human applies the fix.

SPRINT 5b: two tools that gave the agent what it was missing in the baseline run
(it blamed the tests for a bug planted in the code, because it couldn't tell which side
was "right"):
  - recent_changes: the git diff since the branch left main. "What changed?" is the first
    question a human engineer asks when CI goes red.
  - search_knowledge: RAG over knowledge/*.md (specs, safety policy, known issues).
Both are OPTIONAL (injected). Without a diff provider or an index, the tool is simply
not offered to Claude, so the agent still works offline and in tests.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, ValidationError

from armbench.triage.junit import TestReport

if TYPE_CHECKING:  # only for type hints: triage must not require the RAG packages
    from armbench.rag import KnowledgeIndex

MAX_LINES_PER_READ = 200
MAX_SEARCH_HITS = 20
SEARCH_DIRS = ("src", "tests")
BLOCKED_NAMES = {".env", ".git", ".venv", "id_rsa", "credentials.json"}
MAX_DIFF_CHARS = 12_000
DIFF_PATHS = ("src", "tests", "knowledge", "pyproject.toml")
KNOWLEDGE_HITS = 3

# ---------- the structured answer ----------

Category = Literal["product_bug", "test_bug", "environment", "flaky", "unknown"]


class Diagnosis(BaseModel):
    test_ids: list[str] = Field(
        min_length=1, description="The failing test ids this root cause explains"
    )
    category: Category = Field(
        description=(
            "product_bug = the code under test is wrong; test_bug = the test itself is wrong; "
            "environment = missing dependency, config, OS or CI problem; "
            "flaky = non-deterministic, passes on rerun; unknown = not enough evidence"
        )
    )
    suspect_file: str | None = Field(
        default=None, description="Repo-relative path of the file most likely at fault"
    )
    suspect_line: int | None = Field(default=None, ge=1)
    explanation: str = Field(min_length=10, description="Why it fails, citing the evidence")
    suggested_fix: str = Field(min_length=5, description="What a developer should change")
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(
        default_factory=list,
        description=(
            "What you based this on: files you read, 'git diff', and knowledge documents "
            "(e.g. knowledge/spec_workspace.md)"
        ),
    )


# ---------- tool inputs ----------


class NoInput(BaseModel):
    pass


class GetFailureInput(BaseModel):
    test_id: str


class ReadFileInput(BaseModel):
    path: str = Field(description="Repo-relative path, e.g. src/armbench/sim/world.py")
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class SearchCodeInput(BaseModel):
    query: str = Field(min_length=2, description="Plain text to find (case-insensitive)")


class SearchKnowledgeInput(BaseModel):
    query: str = Field(min_length=3, description="A question or topic, in plain words")


TOOL_INPUTS: dict[str, type[BaseModel]] = {
    "list_failures": NoInput,
    "get_failure": GetFailureInput,
    "read_file": ReadFileInput,
    "search_code": SearchCodeInput,
    "recent_changes": NoInput,
    "search_knowledge": SearchKnowledgeInput,
    "submit_diagnosis": Diagnosis,
}

OPTIONAL_TOOLS = {"recent_changes", "search_knowledge"}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "list_failures": "List every failing test: id, failure or error, and the one-line message.",
    "get_failure": "Full (trimmed) traceback of one failing test, by test_id.",
    "read_file": (
        f"Read lines of a file in the repository, with line numbers. "
        f"At most {MAX_LINES_PER_READ} lines per call. Paths are relative to the repo root."
    ),
    "search_code": (
        f"Find a text in the Python files under {', '.join(SEARCH_DIRS)}/. "
        f"Returns up to {MAX_SEARCH_HITS} matches as path:line: text."
    ),
    "recent_changes": (
        "The git diff of src/, tests/, knowledge/ and pyproject.toml since this branch left "
        "the base branch (committed and uncommitted). Call this FIRST: a test that used to "
        "pass usually fails because of something in this diff."
    ),
    "search_knowledge": (
        f"Search the project's knowledge base (specifications, safety policy, known issues) "
        f"by meaning. Returns the {KNOWLEDGE_HITS} most relevant passages with their source. "
        f"Use it to decide what the INTENDED behaviour is when code and tests disagree."
    ),
    "submit_diagnosis": (
        "Submit your diagnosis for one root cause. Call it once per distinct root cause; "
        "one diagnosis may cover several failing tests."
    ),
}


def git_diff(repo_root: Path, base: str = "main") -> str:
    """Diff of the working tree against the point where this branch left `base`.

    Why merge-base and not simply `git diff main`? If main moved on after you branched,
    `git diff main` would also show main's NEW changes (reversed), as if you had undone
    them. The merge-base is the commit your branch started from, so only YOUR changes show.
    (New files that were never `git add`-ed are not in a diff.)
    """

    def git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],  # a list, never a shell string: no shell injection possible
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"git {args[0]} failed")
        return proc.stdout

    start = git("merge-base", base, "HEAD").strip()
    return git("diff", start, "--", *DIFF_PATHS)


# ---------- execution ----------


class ToolResult(BaseModel):
    content: str
    is_error: bool = False


class ToolCall(BaseModel):
    name: str
    input: dict[str, Any]
    result: ToolResult


class TriageTools:
    def __init__(
        self,
        report: TestReport,
        repo_root: Path,
        changes: Callable[[], str] | None = None,
        knowledge: KnowledgeIndex | None = None,
    ) -> None:
        self.report = report
        self.root = repo_root.resolve()
        self.changes = changes
        self.knowledge = knowledge
        self.calls: list[ToolCall] = []
        self.diagnoses: list[Diagnosis] = []

    def available(self) -> list[str]:
        missing = set()
        if self.changes is None:
            missing.add("recent_changes")
        if self.knowledge is None:
            missing.add("search_knowledge")
        return [name for name in TOOL_INPUTS if name not in missing]

    def specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "input_schema": TOOL_INPUTS[name].model_json_schema(),
            }
            for name in self.available()
        ]

    def execute(self, name: str, raw_input: dict[str, Any]) -> ToolResult:
        result = self._run(name, raw_input)
        self.calls.append(ToolCall(name=name, input=raw_input, result=result))
        return result

    def _run(self, name: str, raw_input: dict[str, Any]) -> ToolResult:
        if name not in self.available():
            return ToolResult(content=f"Unknown tool: {name}", is_error=True)
        try:
            args = TOOL_INPUTS[name].model_validate(raw_input)
        except ValidationError as exc:
            return ToolResult(content=f"Invalid input: {exc}", is_error=True)
        return getattr(self, f"_{name}")(args)

    # --- one method per tool ---

    def _list_failures(self, _: NoInput) -> ToolResult:
        r = self.report
        if not r.failures:
            return ToolResult(content=f"All {r.total} tests passed (skipped: {r.skipped}).")
        lines = [f"{len(r.failures)} failing of {r.total} tests:"]
        lines += [f"- [{f.kind}] {f.test_id}: {f.message}" for f in r.failures]
        return ToolResult(content="\n".join(lines))

    def _get_failure(self, args: GetFailureInput) -> ToolResult:
        for failure in self.report.failures:
            if failure.test_id == args.test_id:
                return ToolResult(content=f"{failure.message}\n\n{failure.details}")
        return ToolResult(content=f"No failing test with id {args.test_id!r}", is_error=True)

    def _read_file(self, args: ReadFileInput) -> ToolResult:
        path = self._safe_path(args.path)
        if isinstance(path, ToolResult):
            return path
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = args.start_line
        end = min(args.end_line or len(lines), len(lines), start + MAX_LINES_PER_READ - 1)
        if start > len(lines):
            return ToolResult(content=f"{args.path} has only {len(lines)} lines", is_error=True)
        body = "\n".join(f"{n:>5}| {lines[n - 1]}" for n in range(start, end + 1))
        more = f"\n...({len(lines) - end} more lines)" if end < len(lines) else ""
        return ToolResult(content=f"{args.path} lines {start}-{end}:\n{body}{more}")

    def _search_code(self, args: SearchCodeInput) -> ToolResult:
        needle = args.query.lower()
        hits: list[str] = []
        for folder in SEARCH_DIRS:
            for path in sorted((self.root / folder).rglob("*.py")):
                text = path.read_text(encoding="utf-8", errors="replace")
                for n, line in enumerate(text.splitlines(), start=1):
                    if needle in line.lower():
                        rel = path.relative_to(self.root).as_posix()
                        hits.append(f"{rel}:{n}: {line.strip()}")
                        if len(hits) >= MAX_SEARCH_HITS:
                            return ToolResult(content="\n".join(hits) + "\n...(more hits)")
        return ToolResult(content="\n".join(hits) or f"No matches for {args.query!r}")

    def _recent_changes(self, _: NoInput) -> ToolResult:
        assert self.changes is not None
        try:
            diff = self.changes()
        except Exception as exc:  # git missing, not a repo, unknown base branch...
            return ToolResult(content=f"Could not get the diff: {exc}", is_error=True)
        if not diff.strip():
            return ToolResult(content="No changes in src/, tests/ or knowledge/ on this branch.")
        if len(diff) > MAX_DIFF_CHARS:
            diff = diff[:MAX_DIFF_CHARS] + f"\n...(diff trimmed, {len(diff)} chars total)"
        return ToolResult(content=diff)

    def _search_knowledge(self, args: SearchKnowledgeInput) -> ToolResult:
        assert self.knowledge is not None
        try:
            hits = self.knowledge.search(args.query, k=KNOWLEDGE_HITS)
        except Exception as exc:  # network or API problem: tell Claude, don't crash
            return ToolResult(content=f"Knowledge search failed: {exc}", is_error=True)
        if not hits:
            return ToolResult(content="The knowledge base is empty.")
        blocks = [
            f"[{i}] {h.chunk.heading} (source: {h.chunk.source}, score {h.score:.2f})\n"
            f"{h.chunk.text}"
            for i, h in enumerate(hits, start=1)
        ]
        return ToolResult(content="\n\n".join(blocks))

    def _submit_diagnosis(self, diagnosis: Diagnosis) -> ToolResult:
        known = {f.test_id for f in self.report.failures}
        unknown = [t for t in diagnosis.test_ids if t not in known]
        if unknown:
            return ToolResult(content=f"Not failing tests: {unknown}", is_error=True)
        self.diagnoses.append(diagnosis)
        return ToolResult(content=f"Diagnosis recorded ({len(self.diagnoses)} so far).")

    # --- security ---

    def _safe_path(self, relative: str) -> Path | ToolResult:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            return ToolResult(content="Refused: path is outside the repository", is_error=True)
        if any(part in BLOCKED_NAMES or part.startswith(".env") for part in path.parts):
            return ToolResult(content="Refused: secret or internal file", is_error=True)
        if not path.is_file():
            return ToolResult(content=f"No such file: {relative}", is_error=True)
        return path
