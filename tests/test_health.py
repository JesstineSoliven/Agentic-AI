"""Tests for the deterministic parts: health rules, bot matching, tools and the evaluator.
None of these need a model or Ollama."""

import json

import pytest

from rpa_agent import config
from rpa_agent.health import calculate_health_metrics, classify_health, find_bot
from rpa_agent.reflexion import evaluate_answer
from rpa_agent.sample_data import write_sample_data

BOTS = ["CTL_A FX Rates Reconciliation", "CTL_B Payment Upload", "CTL_C Loan Report"]


@pytest.fixture
def sample_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_LOG", tmp_path / "audit_log.csv")
    monkeypatch.setattr(config, "RUNBOOK_DIR", tmp_path / "runbooks")
    write_sample_data()
    return tmp_path


@pytest.mark.parametrize("statuses, expected", [
    (["Success"] * 7 + ["Failed"] * 3, "CRITICAL"),
    (["Success"] * 10, "HEALTHY"),
    (["Success", "Failed"] + ["Success"] * 3 + ["Failed"] + ["Success"] * 4, "WARNING"),
    (["Success"] * 9 + ["Failed"], "WARNING"),            # last run failed
    (["Failed"] + ["Success"] * 9, "HEALTHY"),            # one old failure
])
def test_classify_health(statuses, expected):
    assert classify_health(calculate_health_metrics(statuses))[0] == expected


def test_metrics():
    m = calculate_health_metrics(["Success"] * 7 + ["Failed"] * 3)
    assert m["failures"] == 3
    assert m["consecutive_failures"] == 3
    assert m["success_rate_percent"] == 70.0


def test_metrics_empty():
    assert calculate_health_metrics([])["success_rate_percent"] is None


@pytest.mark.parametrize("query, expected", [
    ("fx rates bot", "CTL_A FX Rates Reconciliation"),
    ("ctl_b payment upload", "CTL_B Payment Upload"),
    ("the loan report", "CTL_C Loan Report"),
    ("ctl", None),               # ambiguous
    ("payroll", None),           # unknown
])
def test_find_bot(query, expected):
    assert find_bot(query, BOTS) == expected


def test_check_bot_health_tool(sample_data):
    from rpa_agent.tools import check_bot_health
    h = json.loads(check_bot_health.invoke({"bot_name": "fx rates"}))
    assert h["health"] == "CRITICAL"
    assert h["failed_run_ids"] == ["CTL_A-008", "CTL_A-009", "CTL_A-010"]


def test_unknown_bot_lists_available(sample_data):
    from rpa_agent.tools import check_bot_health
    h = json.loads(check_bot_health.invoke({"bot_name": "payroll"}))
    assert h["error"] == "bot_not_found"
    assert h["available_bots"] == BOTS


def test_evaluator_catches_wrong_status():
    health = {"CTL_C Loan Report": "WARNING"}
    evaluation = evaluate_answer("The loan report bot is healthy.", health)
    assert not evaluation["passed"]
    assert "CTL_C Loan Report is WARNING" in evaluation["feedback"]
    assert evaluate_answer("Status: WARNING, two recent failures.", health)["passed"]
