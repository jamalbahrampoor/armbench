"""Read a JUnit XML report (what `pytest --junitxml=...` and CI produce) into typed records.

This part is plain, deterministic Python, no AI. A good agent design keeps as much work
as possible in normal code and gives the LLM only what truly needs judgement.

Shape of a pytest JUnit report:

    <testsuites>
      <testsuite name="pytest" tests="57" failures="1" errors="0" skipped="2">
        <testcase classname="tests.test_sim" name="test_reset_is_deterministic" time="0.4">
          <failure message="AssertionError: assert 0.51 == 0.5">...full traceback...</failure>
        </testcase>
        <testcase classname="tests.test_api" name="test_health">   <- passed: no child
      </testsuite>
    </testsuites>

<failure> = an assertion failed.  <error> = the test crashed in setup/collection.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

MAX_DETAILS_CHARS = 4000  # tracebacks can be huge; keep the END, where the cause usually is


class TestFailure(BaseModel):
    __test__ = False  # tell pytest this is not a test class, despite the name

    test_id: str  # "tests/test_sim.py::test_reset_is_deterministic", same as pytest prints
    kind: Literal["failure", "error"]
    message: str
    details: str  # the traceback (trimmed)


class TestReport(BaseModel):
    __test__ = False

    total: int
    failures: list[TestFailure]
    skipped: int

    @property
    def passed(self) -> int:
        return self.total - len(self.failures) - self.skipped


def _test_id(classname: str, name: str) -> str:
    """'tests.test_sim' + 'test_x'  ->  'tests/test_sim.py::test_x'."""
    if not classname:
        return name
    return f"{classname.replace('.', '/')}.py::{name}"


def _trim(text: str) -> str:
    if len(text) <= MAX_DETAILS_CHARS:
        return text
    return "...(start trimmed)...\n" + text[-MAX_DETAILS_CHARS:]


def parse_junit(xml_text: str) -> TestReport:
    root = ET.fromstring(xml_text)
    total = skipped = 0
    failures: list[TestFailure] = []

    for case in root.iter("testcase"):
        total += 1
        test_id = _test_id(case.get("classname", ""), case.get("name", "?"))
        if case.find("skipped") is not None:
            skipped += 1
            continue
        for kind in ("failure", "error"):
            element = case.find(kind)
            if element is not None:
                failures.append(
                    TestFailure(
                        test_id=test_id,
                        kind=kind,
                        message=element.get("message", ""),
                        details=_trim(element.text or ""),
                    )
                )
                break

    return TestReport(total=total, failures=failures, skipped=skipped)


def load_junit(path: Path) -> TestReport:
    return parse_junit(path.read_text(encoding="utf-8"))
