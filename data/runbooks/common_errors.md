# Common bot errors
## Error: Excel file is locked by another process
Cause: a user or a previous bot run left the workbook open.
Fix: ask users to close the file, end any stuck Excel process on the bot runner, then rerun.

## Error: Credential expired
Cause: the password stored for the bot account has expired.
Fix: ask the account owner to reset it, then update the stored credential. Do not share passwords in chat.

## Error: Bot runner disconnected
Cause: the bot runner machine is offline or the agent service stopped.
Fix: check the runner status in the control room and contact infrastructure support if it stays offline.
