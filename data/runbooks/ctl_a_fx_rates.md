# CTL_A FX Rates Reconciliation
Purpose: extracts published FX rates from the rates website and compares them with the rates interface file.
Schedule: daily at 07:00. Owner: Controllers RPA team.

## Error: Website timeout while extracting rates
Cause: the rates website is slow or unavailable.
Fix: open the rates website manually to confirm it loads. If it loads, rerun the bot once.
If the bot fails 3 times in a row, escalate to the bot owner and raise an incident.

## Error: Interface file not found
Cause: the upstream system did not drop the interface file in the input folder.
Fix: check the input folder and confirm the file name and date. Contact the upstream team if missing.
