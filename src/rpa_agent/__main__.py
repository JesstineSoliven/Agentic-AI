"""Command line: python -m rpa_agent <command>

  check            Preflight check before a demo: data, model, embeddings, tracing
  seed [--force]   Write the sample audit log and runbooks
  health           Print the health of every bot (no model needed)
  ask "question"   Ask one question (no memory: use chat or ui for follow-ups)
  chat             Interactive chat in the terminal, with conversation memory
  reflexion-demo   Seed a wrong answer, let the evaluator catch it, then re-ask
  reset-lessons    Delete saved Reflexion lessons (start the demo fresh)
  graph            Print the agent graph as Mermaid
  ui [--share]     Start the Gradio web UI (default)
"""

import argparse
import json
import sys
import uuid

from . import config
from .logging_setup import setup_logging


def _print_result(question: str, r: dict) -> None:
    from .planner import format_plan
    print(f"\n🧑 {question}")
    print(f"📋 Plan ({r['plan']['source']}): {r['plan']['goal']}")
    print("\n".join(f"   {line}" for line in format_plan(r["plan"]).splitlines()))
    if r["plan_check"]["skipped"] or r["plan_check"]["unplanned"]:
        print(f"   ↪ skipped: {r['plan_check']['skipped'] or '-'} | unplanned: {r['plan_check']['unplanned'] or '-'}")
    for t in r["tools_used"]:
        print(f"   🔧 {t}")
    print(f"🤖 {r['answer']}")
    if r["evaluation"]["checked"]:
        print("   ✅ Status verified against the health check" if r["evaluation"]["passed"]
              else f"   ⚠️ Evaluator: {r['evaluation']['problems']}\n   📝 Lesson saved: {r['lesson']}")


def cmd_seed(args) -> None:
    from .sample_data import write_sample_data
    written = write_sample_data(overwrite=args.force)
    print("\n".join(f"wrote {p}" for p in written) or "Sample data already present (use --force to overwrite).")


def cmd_health(args) -> None:
    from .ui import health_table
    print(health_table().to_string(index=False))


def cmd_check(args) -> None:
    ok = True

    def report(name: str, fn) -> None:
        nonlocal ok
        try:
            print(f"✅ {name}: {fn()}")
        except Exception as e:
            ok = False
            print(f"❌ {name}: {type(e).__name__}: {e}")

    def data():
        from .tools import list_bots
        bots = json.loads(list_bots.invoke({}))["bots"]
        runbooks = [p.name for p in config.RUNBOOK_DIR.glob("*") if p.suffix in {".md", ".txt"}]
        if not runbooks:
            raise RuntimeError(f"no runbooks in {config.RUNBOOK_DIR}")
        return f"{len(bots)} bots in {config.AUDIT_LOG.name}, {len(runbooks)} runbooks"

    def embeddings():
        from .rag import get_runbook_retriever
        hits = get_runbook_retriever().invoke("Excel file is locked")
        return f"{config.EMBEDDINGS_PROVIDER} OK, top hit: {hits[0].metadata['source']}"

    def model():
        from .agent import message_text
        from .llm import get_llm
        reply = get_llm().invoke("Reply with the single word: ready")
        return f"{config.model_label()} replied {message_text(reply)[:40]!r}"

    def tracing():
        return (f"ON (project '{config.LANGSMITH_PROJECT}')" if config.TRACING_ENABLED
                else "OFF (set LANGSMITH_API_KEY and LANGSMITH_TRACING=true in .env to enable)")

    report("Data", data)
    report("Runbook search", embeddings)
    report("Chat model", model)
    report("LangSmith tracing", tracing)
    print("\nAll good: ready to demo." if ok else "\nFix the ❌ items above before the demo.")
    sys.exit(0 if ok else 1)


def cmd_ask(args) -> None:
    from .agent import run_agent
    _print_result(args.question, run_agent(args.question, str(uuid.uuid4())))


def cmd_chat(args) -> None:
    from .agent import conversation_trace, run_agent
    thread_id = str(uuid.uuid4())
    print(f"RPA support agent ({config.model_label()}). Commands: /trace, /new, /quit")
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in {"/quit", "/exit"}:
            break
        if question == "/new":
            thread_id = str(uuid.uuid4())
            print("Started a new conversation.")
            continue
        if question == "/trace":
            print("\n".join(conversation_trace(thread_id)))
            continue
        try:
            _print_result(question, run_agent(question, thread_id))
        except Exception as e:
            print(f"⚠️ Error: {type(e).__name__}: {e}")


def cmd_reflexion_demo(args) -> None:
    from .agent import build_system_prompt, run_agent
    from .reflexion import evaluate_answer, load_lessons, reflect_and_store
    from .tools import check_bot_health

    question = "Is the loan report bot healthy?"
    flawed_answer = "CTL_C Loan Report is healthy: its last run succeeded."
    truth = json.loads(check_bot_health.invoke({"bot_name": "loan report"}))
    evaluation = evaluate_answer(flawed_answer, [truth])
    print("Attempt 1 answer :", flawed_answer)
    print("Calculated status:", truth["health"], "-", truth["rule"])
    print("Evaluation       :", evaluation)
    if not evaluation["passed"]:
        print("\n📝 Lesson saved:", reflect_and_store(question, " ".join(evaluation["problems"])))
    print(f"\nEpisodic memory ({len(load_lessons())} lessons) in {config.LESSONS_FILE}")
    print("\nLessons now in the agent's instructions:")
    print(build_system_prompt().split("Lessons from earlier attempts")[1])
    print("Attempt 2 (fresh conversation):")
    _print_result(question, run_agent(question, f"reflexion-{uuid.uuid4()}"))


def cmd_reset_lessons(args) -> None:
    from .reflexion import clear_lessons
    clear_lessons()
    print(f"Cleared {config.LESSONS_FILE}")


def cmd_graph(args) -> None:
    from .agent import get_agent
    print(get_agent().get_graph().draw_mermaid())


def cmd_ui(args) -> None:
    from .ui import build_ui
    print(f"Model: {config.model_label()} | tracing: {'ON' if config.TRACING_ENABLED else 'OFF'}")
    build_ui().launch(share=args.share, server_port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rpa_agent", description="RPA production support agent")
    parser.add_argument("-q", "--quiet", action="store_true", help="log to file only, not the console")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("seed", help="write the sample data")
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    p.set_defaults(func=cmd_seed)
    sub.add_parser("health", help="print bot health").set_defaults(func=cmd_health)
    sub.add_parser("check", help="preflight check").set_defaults(func=cmd_check)
    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)
    sub.add_parser("chat", help="terminal chat").set_defaults(func=cmd_chat)
    sub.add_parser("reflexion-demo", help="show the evaluator catching a mistake").set_defaults(
        func=cmd_reflexion_demo)
    sub.add_parser("reset-lessons", help="delete saved lessons").set_defaults(func=cmd_reset_lessons)
    sub.add_parser("graph", help="print the agent graph").set_defaults(func=cmd_graph)
    p = sub.add_parser("ui", help="start the web UI")
    p.add_argument("--share", action="store_true", help="create a public Gradio link")
    p.add_argument("--port", type=int, default=7860)
    p.set_defaults(func=cmd_ui)

    args = parser.parse_args()
    if args.command is None:
        args = parser.parse_args(["ui", *sys.argv[1:]])
    setup_logging(console=not args.quiet)
    args.func(args)


if __name__ == "__main__":
    main()
