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
    truth = [{"bot_name": "CTL_C Loan Report", "health": "WARNING"}]
    assert not evaluate_answer("The loan report bot is healthy.", truth)["passed"]
    assert evaluate_answer("Status: WARNING, two recent failures.", truth)["passed"]


# ---------------- Planner (Python checks on the model's plan) ----------------
from rpa_agent.planner import TOOL_NAMES, ToolName, check_plan_execution, validate_plan  # noqa: E402
from typing import get_args  # noqa: E402


def test_planner_knows_every_tool():
    assert set(get_args(ToolName)) == set(TOOL_NAMES) | {"none"}


def test_validate_plan_drops_unknown_tools_and_caps_steps():
    raw = {"goal": "g", "steps": [{"tool": "restart_bot", "purpose": "x"}]
                                + [{"tool": "check_bot_health", "purpose": "y"}] * 10}
    plan = validate_plan(raw, "q")
    assert all(s["tool"] != "restart_bot" for s in plan["steps"])
    assert len(plan["steps"]) == 6


def test_validate_plan_empty_falls_back_to_default():
    plan = validate_plan({"goal": "", "steps": []}, "Is CTL_A ok?")
    assert plan["source"] == "default"
    assert plan["steps"][0]["tool"] == "check_bot_health"


def test_check_plan_execution():
    plan = {"steps": [{"tool": "check_bot_health"}, {"tool": "investigate_failure_causes"}, {"tool": "none"}]}
    check = check_plan_execution(plan, ["check_bot_health", "search_runbook"])
    assert check["executed"] == ["check_bot_health"]
    assert check["skipped"] == ["investigate_failure_causes"]
    assert check["unplanned"] == ["search_runbook"]


def test_validate_plan_drops_list_bots_when_bot_is_named():
    raw = {"goal": "g", "steps": [{"tool": "list_bots", "purpose": "a"},
                                  {"tool": "check_bot_health", "purpose": "b"}]}
    assert [s["tool"] for s in validate_plan(raw, "q")["steps"]] == ["check_bot_health"]


def test_validate_plan_keeps_list_bots_alone():
    raw = {"goal": "g", "steps": [{"tool": "list_bots", "purpose": "a"}, {"tool": "none", "purpose": "b"}]}
    assert [s["tool"] for s in validate_plan(raw, "q")["steps"]] == ["list_bots", "none"]


def test_validate_plan_puts_health_check_before_investigation():
    raw = {"goal": "g", "steps": [{"tool": "investigate_failure_causes", "purpose": "a"},
                                  {"tool": "check_bot_health", "purpose": "b"}]}
    assert [s["tool"] for s in validate_plan(raw, "q")["steps"]] == ["check_bot_health",
                                                                     "investigate_failure_causes"]
