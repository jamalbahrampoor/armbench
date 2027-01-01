"""CI failure triage agent: reads a JUnit report and diagnoses failing tests."""

from armbench.triage.agent import TriageRun, run_triage, to_markdown
from armbench.triage.junit import TestFailure, TestReport, load_junit, parse_junit
from armbench.triage.tools import Diagnosis, TriageTools

__all__ = [
    "Diagnosis",
    "TestFailure",
    "TestReport",
    "TriageRun",
    "TriageTools",
    "load_junit",
    "parse_junit",
    "run_triage",
    "to_markdown",
]
