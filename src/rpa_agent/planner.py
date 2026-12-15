"""Planner (plan-and-execute): the LLM writes a short step plan before any tool runs.
Python then checks the plan: only known tools, a limited number of steps, and a safe default if planning fails."""

from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .llm import get_llm
from .logging_setup import app_logger
from .tools import TOOLS

MAX_STEPS = 6
TOOL_NAMES = [t.name for t in TOOLS]

ToolName = Literal["list_bots", "get_recent_runs", "check_bot_health",
                   "investigate_failure_causes", "search_runbook", "none"]


class PlanStep(BaseModel):
    tool: ToolName = Field(description="The tool this step uses, or 'none' for a step without a tool.")
    purpose: str = Field(description="One short sentence: what this step finds out, naming the bot or error.")


class Plan(BaseModel):
    goal: str = Field(description="What the user wants to know, in one sentence.")
    steps: list[PlanStep] = Field(description=f"1 to {MAX_STEPS} steps, in order.")


PLANNER_PROMPT = """You are the planner for a read-only RPA bot support assistant.
Write a short plan to answer the user's latest question. Do not answer it yourself.

Available tools:
{tools}

Planning rules:
- Use only the tools listed. Use 'none' for the final step that writes the answer.
- Bot tools accept loose names such as "fx rates" and find the bot themselves. Plan list_bots ONLY when
  the user asks which bots exist or names no bot at all.
- To judge a bot's health, plan check_bot_health. It already returns the failed run IDs and the last error.
  Never judge health from the last run alone.
- Plan get_recent_runs only when the user asks for run details that the health check does not give.
- Plan investigate_failure_causes only "if the status is WARNING or CRITICAL", after check_bot_health.
- To find a fix, plan search_runbook with the error message.
- If the answer is already in the conversation, plan a single 'none' step.
- Keep it short: {max_steps} steps at most. The assistant can never restart, stop or change a bot."""


def _tool_catalog() -> str:
    return "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in TOOLS)


def _transcript(messages: list[BaseMessage], max_messages: int = 8) -> str:
    """Questions and answers only (no tool payloads), so follow-ups can be planned."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {m.content}")
        elif isinstance(m, AIMessage) and isinstance(m.content, str) and m.content.strip():
            lines.append(f"Assistant: {m.content.strip()[:600]}")
    return "\n".join(lines[-max_messages:])


def default_plan(question: str) -> dict[str, Any]:
    """Used when the model cannot produce a valid plan: the standard support checklist."""
    return {
        "goal": question,
        "source": "default",
        "steps": [
            {"tool": "check_bot_health", "purpose": "Identify the bot and check its health."},
            {"tool": "investigate_failure_causes", "purpose": "If WARNING or CRITICAL, test candidate causes."},
            {"tool": "search_runbook", "purpose": "Find the fix for the error in the runbooks."},
            {"tool": "none", "purpose": "Answer: status, evidence, likely cause, next step, source."},
        ],
    }


BOT_TOOLS = {"get_recent_runs", "check_bot_health", "investigate_failure_causes"}


def validate_plan(plan: Plan | dict, question: str) -> dict[str, Any]:
    """Python checks the model's plan, so the rules hold whatever the model wrote:
    - only known tools, at most MAX_STEPS steps, never empty;
    - no list_bots when a bot tool is planned (bot tools resolve loose names themselves);
    - check_bot_health always comes before investigate_failure_causes."""
    data = plan.model_dump() if isinstance(plan, BaseModel) else dict(plan)
    steps = [
        {"tool": s.get("tool") or "none", "purpose": str(s.get("purpose", "")).strip()}
        for s in data.get("steps") or []
        if (s.get("tool") or "none") in TOOL_NAMES + ["none"]
    ]
    tools = [s["tool"] for s in steps]
    if BOT_TOOLS & set(tools):
        steps = [s for s in steps if s["tool"] != "list_bots"]
        tools = [s["tool"] for s in steps]
    if "investigate_failure_causes" in tools:
        i = tools.index("investigate_failure_causes")
        if "check_bot_health" not in tools[:i]:
            steps = [s for s in steps if s["tool"] != "check_bot_health"]
            i = [s["tool"] for s in steps].index("investigate_failure_causes")
            steps.insert(i, {"tool": "check_bot_health", "purpose": "Check the bot's health first (required)."})
    steps = steps[:MAX_STEPS]
    if not steps:
        return default_plan(question)
    return {"goal": str(data.get("goal") or question).strip(), "source": "planner", "steps": steps}


def make_plan(messages: list[BaseMessage]) -> dict[str, Any]:
    question = next((str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)), "")
    try:
        planner = get_llm().with_structured_output(Plan)
        raw = planner.invoke([
            SystemMessage(content=PLANNER_PROMPT.format(tools=_tool_catalog(), max_steps=MAX_STEPS)),
            HumanMessage(content=f"Conversation so far:\n{_transcript(messages)}\n\n"
                                 f"Plan for the latest question: {question}"),
        ])
        plan = validate_plan(raw, question) if raw is not None else default_plan(question)
    except Exception as exc:
        app_logger.error("plan_failed error_type=%s", type(exc).__name__)
        plan = default_plan(question)
    app_logger.info("plan_created source=%s steps=%d", plan["source"], len(plan["steps"]))
    return plan


def format_plan(plan: dict[str, Any]) -> str:
    return "\n".join(f"{i}. {s['purpose']}" + (f" [{s['tool']}]" if s["tool"] != "none" else "")
                     for i, s in enumerate(plan["steps"], start=1))


def check_plan_execution(plan: dict[str, Any], tools_called: list[str]) -> dict[str, Any]:
    """Compare planned tools with the tools that actually ran. Skipping a conditional step
    (for example, no investigation for a HEALTHY bot) is expected, so this is information, not a failure."""
    planned = [s["tool"] for s in plan["steps"] if s["tool"] != "none"]
    return {
        "planned": planned,
        "executed": [t for t in planned if t in tools_called],
        "skipped": [t for t in planned if t not in tools_called],
        "unplanned": sorted({t for t in tools_called if t not in planned}),
    }
