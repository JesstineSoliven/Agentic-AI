"""Gradio web UI: bot health table, lessons learned, and the support chat."""

import json
import uuid

import gradio as gr
import pandas as pd

from . import config
from .agent import run_agent
from .planner import format_plan
from .reflexion import load_lessons
from .tools import check_bot_health, list_bots

HEALTH_ICON = {"HEALTHY": "🟢", "WARNING": "🟡", "CRITICAL": "🔴"}

EXAMPLES = [
    "Can you do a health check on the FX rates bot?",
    "Why is it failing and what should I do?",
    "Which run IDs failed? I need them for the incident.",
    "The loan report bot says the Excel file is locked. How do I fix it?",
]


def health_table() -> pd.DataFrame:
    rows = []
    for bot in json.loads(list_bots.invoke({}))["bots"]:
        h = json.loads(check_bot_health.invoke({"bot_name": bot}))
        rows.append({
            "Bot": bot,
            "Health": f"{HEALTH_ICON.get(h['health'], '⚪')} {h['health']}",
            "Success rate": f"{h['success_rate_percent']}%",
            "Last run": h["last_run"]["start_time"],
            "Last error": h["last_run"]["error_message"] or "-",
        })
    return pd.DataFrame(rows)


def lessons_markdown() -> str:
    lessons = load_lessons()[-5:]
    return "\n".join(f"- {item['lesson']}" for item in lessons) if lessons else "*No lessons yet.*"


NO_PLAN = "*Ask a question to see the planner's plan.*"


def plan_markdown(r: dict) -> str:
    plan, check = r["plan"], r["plan_check"]
    md = f"**Goal:** {plan['goal']}  \n*Source: {plan['source']}*\n\n" + format_plan(plan)
    md += f"\n\n**Executed:** {', '.join(check['executed']) or '-'}"
    if check["skipped"]:
        md += f"  \n**Skipped:** {', '.join(check['skipped'])}"
    if check["unplanned"]:
        md += f"  \n**Added during execution:** {', '.join(check['unplanned'])}"
    return md


def respond(message, chat_history, thread_id, plan_md):
    if not message or not message.strip():
        return "", chat_history, thread_id, lessons_markdown(), plan_md
    thread_id = thread_id or str(uuid.uuid4())      # one memory thread per conversation
    try:
        r = run_agent(message, thread_id)
        answer = r["answer"]
        plan_md = plan_markdown(r)
        if r["tools_used"]:
            answer += "\n\n---\n🔧 *Tools used:* " + ", ".join(f"`{t}`" for t in r["tools_used"])
        if r["evaluation"]["checked"]:
            answer += ("\n\n✅ *Status verified against the health check.*" if r["evaluation"]["passed"]
                       else f"\n\n📝 *Evaluator caught a mistake; lesson saved:* {r['lesson']}")
    except Exception as e:                           # e.g. Ollama not running
        answer = f"⚠️ Error: {type(e).__name__}: {e}"
    chat_history = chat_history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return "", chat_history, thread_id, lessons_markdown(), plan_md


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="RPA Support Agent") as demo:
        gr.Markdown("# 🤖 RPA Production Support Agent\n"
                    "Read-only assistant: plans its steps, checks bot health, investigates failures and finds fixes in the runbooks. "
                    f"It never restarts or changes a bot. *Model: {config.model_label()}*")
        thread_state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Bot health")
                health_df = gr.Dataframe(value=health_table, interactive=False, wrap=True)
                refresh_btn = gr.Button("🔄 Refresh")
                gr.Markdown("### 📋 Agent plan (last question)")
                plan_md = gr.Markdown(value=NO_PLAN)
                gr.Markdown("### Lessons learned (Reflexion)")
                lessons_md = gr.Markdown(value=lessons_markdown)

            with gr.Column(scale=3):
                chatbot = gr.Chatbot(type="messages", height=480, label="Support chat")
                msg = gr.Textbox(placeholder="e.g. Do a health check on the FX rates bot", show_label=False)
                with gr.Row():
                    send_btn = gr.Button("Send", variant="primary")
                    clear_btn = gr.Button("New conversation")
                gr.Examples(examples=EXAMPLES, inputs=msg)

        inputs = [msg, chatbot, thread_state, plan_md]
        outputs = [msg, chatbot, thread_state, lessons_md, plan_md]
        msg.submit(respond, inputs, outputs)
        send_btn.click(respond, inputs, outputs)
        clear_btn.click(lambda: ([], None, NO_PLAN), None, [chatbot, thread_state, plan_md])
        refresh_btn.click(lambda: (health_table(), lessons_markdown()), None, [health_df, lessons_md])
    return demo
