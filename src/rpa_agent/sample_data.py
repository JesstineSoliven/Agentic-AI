"""Create an invented sample audit log and runbooks, so the demo runs anywhere.

To use real data, put your exported audit log CSV at config.AUDIT_LOG and your
runbook .md/.txt files in config.RUNBOOK_DIR instead of running this.
"""

from datetime import datetime, timedelta

import pandas as pd

from . import config

TIMEOUT = "Website timeout while extracting rates"
LOCKED = "Excel file is locked by another process"

SAMPLE_RUNS = {
    # CTL_A: last 3 runs failed in a row -> CRITICAL
    "CTL_A FX Rates Reconciliation": ["Success"] * 7 + ["Failed"] * 3,
    # CTL_B: all good -> HEALTHY
    "CTL_B Payment Upload": ["Success"] * 10,
    # CTL_C: two failures, but the last run worked -> WARNING
    "CTL_C Loan Report": ["Success", "Success", "Failed", "Success", "Success",
                          "Success", "Failed", "Success", "Success", "Success"],
}
SAMPLE_ERRORS = {
    "CTL_A FX Rates Reconciliation": TIMEOUT,
    "CTL_B Payment Upload": "",
    "CTL_C Loan Report": LOCKED,
}

RUNBOOKS = {
    "ctl_a_fx_rates.md": """# CTL_A FX Rates Reconciliation
Purpose: extracts published FX rates from the rates website and compares them with the rates interface file.
Schedule: daily at 07:00. Owner: Controllers RPA team.

## Error: Website timeout while extracting rates
Cause: the rates website is slow or unavailable.
Fix: open the rates website manually to confirm it loads. If it loads, rerun the bot once.
If the bot fails 3 times in a row, escalate to the bot owner and raise an incident.

## Error: Interface file not found
Cause: the upstream system did not drop the interface file in the input folder.
Fix: check the input folder and confirm the file name and date. Contact the upstream team if missing.
""",
    "common_errors.md": """# Common bot errors
## Error: Excel file is locked by another process
Cause: a user or a previous bot run left the workbook open.
Fix: ask users to close the file, end any stuck Excel process on the bot runner, then rerun.

## Error: Credential expired
Cause: the password stored for the bot account has expired.
Fix: ask the account owner to reset it, then update the stored credential. Do not share passwords in chat.

## Error: Bot runner disconnected
Cause: the bot runner machine is offline or the agent service stopped.
Fix: check the runner status in the control room and contact infrastructure support if it stays offline.
""",
    "escalation.md": """# Escalation guide
HEALTHY: no action needed.
WARNING: review the failed runs and apply the runbook fix. Monitor the next run.
CRITICAL: notify the bot owner the same day and raise an incident. Include the run IDs and error messages.
The support agent never restarts, stops or changes a bot; a person does that.
""",
}


def sample_audit_log() -> pd.DataFrame:
    rows = []
    start = datetime(2026, 12, 5, 7, 0)
    for bot, statuses in SAMPLE_RUNS.items():
        for day, status in enumerate(statuses):
            rows.append({
                "run_id": f"{bot.split()[0]}-{day + 1:03d}",
                "bot_name": bot,
                "start_time": (start + timedelta(days=day)).strftime("%Y-%m-%d %H:%M"),
                "status": status,
                "duration_min": 12 if status == "Success" else 4,
                "error_message": SAMPLE_ERRORS[bot] if status == "Failed" else "",
            })
    return pd.DataFrame(rows)


def write_sample_data(overwrite: bool = False) -> list[str]:
    """Write the sample files. Existing files are kept unless overwrite=True."""
    written = []
    config.RUNBOOK_DIR.mkdir(parents=True, exist_ok=True)
    if overwrite or not config.AUDIT_LOG.exists():
        sample_audit_log().to_csv(config.AUDIT_LOG, index=False)
        written.append(str(config.AUDIT_LOG))
    for name, text in RUNBOOKS.items():
        path = config.RUNBOOK_DIR / name
        if overwrite or not path.exists():
            path.write_text(text)
            written.append(str(path))
    return written
