"""The LangGraph agent (plan-and-execute): planner -> executor (agent <-> tools) -> answer, with memory."""

import json
from functools import lru_cache
from typing import Any

import langsmith as ls
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from . import config
from .llm import get_llm
from .planner import check_plan_execution, format_plan, make_plan
from .logging_setup import OperationalEventLogger, app_logger
from .reflexion import evaluate_answer, load_lessons, reflect_and_store
from .tools import TOOLS

SUPPORT_CHECKLIST = [
    "Identify the bot. If the name is unclear, call list_bots.",
    "Check health with check_bot_health. Its status is calculated by Python and is final.",
    "If the status is WARNING or CRITICAL, call investigate_failure_causes and report each candidate cause with its status.",
    "Find the fix with search_runbook using the error message, and name the runbook file.",
    "Recommend a next step. Never restart, stop or change a bot; say who should.",
]

SYSTEM_PROMPT = """You are a production support assistant for RPA bots. You can only READ information.

Follow this checklist, using the steps that apply to the question:
{checklist}

Rules:
- Report the health status exactly as check_bot_health returns it (HEALTHY, WARNING or CRITICAL).
- Never invent run IDs, dates, errors or causes. Use only tool results.
- "Not supported by the records" does not mean "proven false".
- Answer briefly: status, evidence, likely cause, suggested next step, source.

Lessons from earlier attempts (reminders only; tool results take priority):
{lessons}"""

PLAN_PROMPT = """

Plan for the current question (made by the planner):
Goal: {goal}
{steps}
Follow this plan in order. Skip a conditional step when its condition is not met, and add a step only
if the evidence requires it. Tool results take priority over the plan."""


class AgentState(MessagesState):
    plan: dict[str, Any]


def build_system_prompt(plan: dict[str, Any] | None = None) -> str:
    checklist = "\n".join(f"{i}. {step}" for i, step in enumerate(SUPPORT_CHECKLIST, start=1))
    lessons = "\n".join(f"- {item['lesson']}" for item in load_lessons()[-5:]) or "- (none yet)"
    prompt = SYSTEM_PROMPT.format(checklist=checklist, lessons=lessons)
    if plan:
        prompt += PLAN_PROMPT.format(goal=plan["goal"], steps=format_plan(plan))
    return prompt


@lru_cache(maxsize=1)
def get_agent() -> CompiledStateGraph:
    model_with_tools = get_llm().bind_tools(TOOLS)

    def planner_node(state: AgentState) -> dict:
        if not config.USE_PLANNER:
            return {"plan": None}
        return {"plan": make_plan(state["messages"])}

    def agent_node(state: AgentState) -> dict:
        system = SystemMessage(content=build_system_prompt(state.get("plan")))
        response = model_with_tools.invoke([system] + state["messages"])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "agent")
    builder.add_conditional_edges("agent", tools_condition)   # -> "tools" or END
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=MemorySaver())


def message_text(msg: BaseMessage) -> str:
    """A message's text, whether content is a string (Ollama) or a list of blocks (OpenAI)."""
    content = msg.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in ("text", "output_text"):
            parts.append(block.get("text", ""))
    return "".join(parts)


def run_agent(question: str, thread_id: str) -> dict[str, Any]:
    """Answer one question in a conversation thread, then verify the answer (Reflexion)."""
    agent = get_agent()
    thread_config = {"configurable": {"thread_id": thread_id}}
    before = len(agent.get_state(thread_config).values.get("messages", []))
    app_logger.info("question_received thread_id=%s", thread_id)

    try:
        with ls.tracing_context(
            enabled=config.TRACING_ENABLED,
            project_name=config.LANGSMITH_PROJECT,
            tags=["rpa-support", "poc"],
            metadata={"thread_id": thread_id, "agent_version": config.AGENT_VERSION},
        ):
            result = agent.invoke(
                {"messages": [HumanMessage(content=question)]},
                config={**thread_config, "recursion_limit": 25,
                        "run_name": "rpa_support_agent", "callbacks": [OperationalEventLogger()]},
            )
    except Exception as exc:
        app_logger.error("question_failed thread_id=%s error_type=%s", thread_id, type(exc).__name__)
        raise

    new_messages = result["messages"][before:]
    tool_calls = [c for m in new_messages if isinstance(m, AIMessage) for c in m.tool_calls]
    tools_used = [f"{c['name']}({json.dumps(c['args'])})" for c in tool_calls]
    plan = result.get("plan") or {"goal": question, "source": "planner off", "steps": []}
    plan_check = check_plan_execution(plan, [c["name"] for c in tool_calls])

    health_results = []
    for m in new_messages:
        if isinstance(m, ToolMessage) and m.name == "check_bot_health":
            try:
                data = json.loads(m.content)
            except (TypeError, json.JSONDecodeError):
                continue
            if "health" in data:
                health_results.append(data)

    answer = message_text(result["messages"][-1])
    evaluation = evaluate_answer(answer, health_results)
    lesson = None
    if not evaluation["passed"]:
        lesson = reflect_and_store(question, " ".join(evaluation["problems"]))
        verified = "; ".join(f"{h['bot_name']}: {h['health']}" for h in health_results)
        answer += f"\n\n⚠️ Verified status from the health check: {verified}"

    app_logger.info("question_answered thread_id=%s tools=%d evaluation=%s",
                    thread_id, len(tools_used), "passed" if evaluation["passed"] else "failed")
    return {"answer": answer, "plan": plan, "plan_check": plan_check, "tools_used": tools_used,
            "evaluation": evaluation, "lesson": lesson}


def conversation_trace(thread_id: str) -> list[str]:
    """The observable steps of a conversation: questions, tool calls, tool results and answers."""
    lines = []
    for m in get_agent().get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", []):
        if isinstance(m, HumanMessage):
            lines.append(f"USER: {m.content}")
        elif isinstance(m, AIMessage) and m.tool_calls:
            lines += [f"  MODEL selected tool: {c['name']}({c['args']})" for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            text = str(m.content)
            lines.append(f"  TOOL result [{m.name}]: {text[:200]}{'...' if len(text) > 200 else ''}")
        elif isinstance(m, AIMessage) and message_text(m):
            lines.append(f"  MODEL answer: {message_text(m)[:300]}")
    return lines
