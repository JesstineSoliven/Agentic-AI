"""Application logging: operational events only (no questions, answers or tool arguments)."""

import logging
from time import monotonic
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from . import config

app_logger = logging.getLogger("rpa_support_agent")


def setup_logging(console: bool = True) -> None:
    if app_logger.handlers:
        return
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s | %(message)s")
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(config.LOG_FILE)]
    if console:
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(formatter)
        app_logger.addHandler(handler)


class OperationalEventLogger(BaseCallbackHandler):
    """Log model, tool and retriever events with durations, without logging any payloads."""

    def __init__(self) -> None:
        self.started_at: dict[str, float] = {}

    def _elapsed_ms(self, run_id: Any) -> int | None:
        started = self.started_at.pop(str(run_id), None)
        return round((monotonic() - started) * 1000) if started is not None else None

    def _start(self, event: str, run_id: Any, name: str) -> None:
        self.started_at[str(run_id)] = monotonic()
        app_logger.info("%s_started name=%s", event, name)

    def _finish(self, event: str, run_id: Any, status: str = "ok") -> None:
        app_logger.info("%s_finished status=%s duration_ms=%s", event, status, self._elapsed_ms(run_id))

    def _fail(self, event: str, run_id: Any, error: BaseException) -> None:
        # Only the error type: error messages can contain data
        app_logger.error("%s_failed error_type=%s duration_ms=%s",
                         event, type(error).__name__, self._elapsed_ms(run_id))

    # Model calls
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._start("llm", run_id, (serialized or {}).get("kwargs", {}).get("model", "chat_model"))

    def on_llm_end(self, response, *, run_id, **kwargs):
        self._finish("llm", run_id)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._fail("llm", run_id, error)

    # Tool calls
    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self._start("tool", run_id, (serialized or {}).get("name", "tool"))

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._finish("tool", run_id)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._fail("tool", run_id, error)

    # Runbook retrieval
    def on_retriever_start(self, serialized, query, *, run_id, **kwargs):
        self._start("retriever", run_id, "runbook_retriever")

    def on_retriever_end(self, documents, *, run_id, **kwargs):
        self._finish("retriever", run_id, status=f"ok documents={len(documents)}")

    def on_retriever_error(self, error, *, run_id, **kwargs):
        self._fail("retriever", run_id, error)
