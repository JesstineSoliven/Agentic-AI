"""Gradio web UI: bot health table, lessons learned, and the support chat."""

import json
import uuid

import gradio as gr
import pandas as pd

from . import config
from .agent import run_agent
from .reflexion import learn_from_feedback, load_lessons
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
    return ("\n".join(f"- {item['lesson']} *({item.get('source', 'evaluator')})*" for item in lessons)
            if lessons else "*No lessons yet.*")


def save_feedback(feedback):
    if feedback and feedback.strip():
        try:
            learn_from_feedback(feedback)
        except Exception as e:
            return feedback, f"⚠️ Error: {type(e).__name__}: {e}"
    return "", lessons_markdown()


NO_PLAN = "*Ask a question to see the planner's plan.*"


def plan_markdown(r: dict) -> str:
    if r.get("guardrail_status", "approved") != "approved":
        return f"🛡️ *Blocked by guardrail before planning:* {r['guardrail_reason']}"
    return r["plan"] or NO_PLAN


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
        answer += f"\n\n*{r['tool_rounds']} tool rounds · {r['llm_calls']} model calls*"
        if not r["evaluation"]["passed"]:
            answer += f"\n\n📝 *Evaluator caught a mistake; lesson saved:* {r['lesson']}"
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
                    "Read-only assistant: plans its steps, checks bot health, investigates failures, finds fixes in the runbooks "
                    "and reviews its own evidence before answering. "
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
                feedback_box = gr.Textbox(placeholder="e.g. Always name the runbook file when you explain a fix",
                                          show_label=False)
                feedback_btn = gr.Button("Save feedback as a lesson")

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
        feedback_box.submit(save_feedback, feedback_box, [feedback_box, lessons_md])
        feedback_btn.click(save_feedback, feedback_box, [feedback_box, lessons_md])
    return demo
