"""Read-only tools the agent can call. The model sees only each tool's name, inputs and docstring."""

import json

import pandas as pd
from langchain_core.tools import tool

from . import config
from .health import calculate_health_metrics, classify_health, find_bot, load_audit_log
from .rag import get_runbook_retriever


def _bot_not_found(bot_name: str, df: pd.DataFrame) -> str:
    return json.dumps({"error": "bot_not_found", "bot_name": bot_name,
                       "available_bots": sorted(df["bot_name"].unique().tolist())})


def _resolve(bot_name: str) -> tuple[pd.DataFrame, str | None]:
    df = load_audit_log()
    return df, find_bot(bot_name, df["bot_name"].unique().tolist())


@tool
def list_bots() -> str:
    """List the names of all bots that appear in the audit log."""
    return json.dumps({"bots": sorted(load_audit_log()["bot_name"].unique().tolist())})


@tool
def get_recent_runs(bot_name: str, limit: int = 5) -> str:
    """Get the most recent runs of a bot from the audit log: run ID, start time, status and error message."""
    df, bot = _resolve(bot_name)
    if bot is None:
        return _bot_not_found(bot_name, df)
    runs = df[df["bot_name"] == bot].tail(limit)
    return json.dumps({
        "bot_name": bot,
        "runs": [{"run_id": r.run_id, "start_time": str(r.start_time),
                  "status": r.status, "error_message": r.error_message} for r in runs.itertuples()],
    })


@tool
def check_bot_health(bot_name: str) -> str:
    """Run a health check on a bot using its recent runs in the audit log.
    Returns HEALTHY, WARNING or CRITICAL, calculated by fixed Python rules, with the evidence."""
    df, bot = _resolve(bot_name)
    if bot is None:
        return _bot_not_found(bot_name, df)

    runs = df[df["bot_name"] == bot].tail(config.RUNS_TO_CHECK)
    metrics = calculate_health_metrics(runs["status"].tolist())
    health, rule = classify_health(metrics)
    failed = runs["status"].str.lower() != "success"
    last = runs.iloc[-1]
    return json.dumps({
        "bot_name": bot,
        "health": health,
        "rule": rule,
        **metrics,
        "failed_run_ids": runs.loc[failed, "run_id"].tolist(),
        "last_run": {"run_id": last.run_id, "start_time": str(last.start_time),
                     "status": last.status, "error_message": last.error_message},
    })


@tool
def investigate_failure_causes(bot_name: str) -> str:
    """Investigate why a bot is failing. Checks candidate causes (repeated error, recent start,
    shared problem with other bots, known runbook issue) against the audit log and runbooks.
    Use it after check_bot_health returns WARNING or CRITICAL."""
    df, bot = _resolve(bot_name)
    if bot is None:
        return _bot_not_found(bot_name, df)

    runs = df[df["bot_name"] == bot].tail(config.RUNS_TO_CHECK)
    is_failed = runs["status"].str.lower() != "success"
    failed_runs = runs[is_failed]
    if failed_runs.empty:
        return json.dumps({"bot_name": bot, "error": "no_recent_failures",
                           "message": "No failures in recent runs; nothing to investigate."})

    error_counts = failed_runs["error_message"].replace("", "(no error message)").value_counts()
    top_error, top_count = error_counts.index[0], int(error_counts.iloc[0])
    metrics = calculate_health_metrics(runs["status"].tolist())
    first_fail = failed_runs["start_time"].min()
    successes_before = int(((runs["start_time"] < first_fail) & ~is_failed).sum())

    fail_dates = failed_runs["start_time"].dt.date.unique().tolist()
    other_failures = df[(df["bot_name"] != bot)
                        & (df["status"].str.lower() != "success")
                        & (df["start_time"].dt.date.isin(fail_dates))]
    other_bots = sorted(other_failures["bot_name"].unique().tolist())

    runbook_hits = get_runbook_retriever().invoke(top_error)
    runbook_match = next((d for d in runbook_hits if top_error.lower() in d.page_content.lower()), None)

    # ToT: test several candidate causes against the evidence
    branches = [
        {
            "candidate": "Same error every time",
            "evidence": {"error_counts": error_counts.to_dict()},
            "status": "supported" if len(error_counts) == 1 and top_count >= 2 else "not_supported",
        },
        {
            "candidate": "Problem started recently, after a run of successes",
            "evidence": {"first_failure": str(first_fail), "successes_before_first_failure": successes_before,
                         "consecutive_failures": metrics["consecutive_failures"]},
            "status": "supported" if successes_before > 0 and metrics["consecutive_failures"] == len(failed_runs)
                      else "not_supported",
        },
        {
            "candidate": "Shared problem: other bots failed on the same days",
            "evidence": {"failure_dates": [str(d) for d in fail_dates], "other_bots_failing": other_bots},
            "status": "supported" if other_bots else "not_supported_by_audit_log",
        },
        {
            "candidate": "Known issue with a runbook fix",
            "evidence": {"error": top_error, "runbook": runbook_match.metadata["source"] if runbook_match else None},
            "status": "supported" if runbook_match else "no_matching_runbook_entry",
        },
    ]
    supported = [b["candidate"] for b in branches if b["status"] == "supported"]
    return json.dumps({
        "bot_name": bot,
        "branches": branches,
        "supported_causes": supported,
        "synthesis": (
            "Supported by the records: " + ("; ".join(supported) if supported else "none") + ". "
            "This is evidence, not proof of the root cause. "
            + ("Apply the runbook fix and monitor the next run." if runbook_match
               else "No runbook entry matches this error: escalate to the bot owner.")
        ),
    })


@tool
def search_runbook(query: str) -> str:
    """Search the support runbooks for causes, fixes and escalation steps related to the query,
    for example an error message. Returns matching text with its runbook file name."""
    results = get_runbook_retriever().invoke(query)
    return json.dumps([{"source": d.metadata["source"], "text": d.page_content} for d in results])


TOOLS = [list_bots, get_recent_runs, check_bot_health, investigate_failure_causes, search_runbook]
