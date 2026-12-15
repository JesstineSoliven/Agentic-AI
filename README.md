# RPA Support Agent (proof of concept)

A read-only AI assistant for production RPA bots. Ask it in plain English ("Is the FX rates bot healthy?") and it:

- **plans its steps** before acting (planner), and shows the plan,
- **checks bot health** from the Automation Anywhere audit log (CSV),
- **investigates why a bot is failing** by testing several candidate causes against the evidence,
- **finds the fix** in the support runbooks (RAG search),
- **remembers the conversation**, so follow-up questions work,
- **checks its own answers** and learns a lesson when it gets the health status wrong (Reflexion).

It never restarts, stops or changes a bot. By default everything runs locally through Ollama, so no data leaves the machine.

## How it works

```
Question → Planner (LLM writes a step plan) → Python checks the plan
                                         ↓
         Executor (LLM) → picks a tool → tool runs (Python) → result back to the executor
                ↑______________ repeats until it has enough evidence ______________|
                                         ↓
                    Answer → Evaluator (Python) checks the stated health status
                                         ↓ wrong?
                    Lesson saved → added to the agent's instructions next time
```

| Idea | Where |
|---|---|
| Python makes the decisions (health status), the LLM explains | [health.py](src/rpa_agent/health.py) |
| Planner: plan-and-execute, with Python rules on the plan | [planner.py](src/rpa_agent/planner.py) |
| Tools the agent can call | [tools.py](src/rpa_agent/tools.py) |
| Runbook search (Chroma + embeddings) | [rag.py](src/rpa_agent/rag.py) |
| Agent graph, checklist prompt, memory | [agent.py](src/rpa_agent/agent.py) |
| Evaluator and lessons learned | [reflexion.py](src/rpa_agent/reflexion.py) |
| Web UI | [ui.py](src/rpa_agent/ui.py) |
| Settings (from `.env`) | [config.py](src/rpa_agent/config.py) |

**The planner** writes a short plan (goal plus up to 6 steps, each naming a tool) using the conversation so far, so follow-up questions are planned correctly. Python then enforces the rules whatever the model wrote: only known tools, no `list_bots` when a bot is named (bot tools understand loose names), and the health check always before an investigation. If planning fails, the standard checklist is used as the plan. After the answer, the app shows which planned steps ran, were skipped (for example no investigation for a HEALTHY bot) or were added.

**Health rules** (fixed, in Python): last 3 runs all failed → CRITICAL; last run failed or 2+ failures in the last 10 runs → WARNING; otherwise HEALTHY.

## Setup

Requires Python 3.11+ and [Ollama](https://ollama.com) with two models:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env        # optional: OpenAI model, LangSmith tracing
python -m rpa_agent seed    # sample audit log + runbooks (invented data)
python -m rpa_agent check   # preflight: data, runbook search, model, tracing
```

## Commands

| Command | What it does |
|---|---|
| `python -m rpa_agent` / `ui` | Start the web UI at http://127.0.0.1:7860 |
| `check` | Preflight check before a demo |
| `health` | Health table for all bots (no LLM) |
| `ask "question"` | One question, prints tools used and the answer |
| `chat` | Terminal chat with memory (`/trace`, `/new`, `/quit`) |
| `reflexion-demo` | Seeds a wrong answer, the evaluator catches it, the agent re-answers with the lesson |
| `reset-lessons` | Clear saved lessons |
| `graph` | Agent graph as Mermaid |
| `seed --force` | Restore the sample data |

Add `-q` before the command to log to `data/support_agent.log` only.

## Demo script

1. `python -m rpa_agent check` to confirm everything is green.
2. `python -m rpa_agent reset-lessons` to start with no lessons.
3. `python -m rpa_agent ui` and open http://127.0.0.1:7860. Point out the health table: one bot in each state.
4. Ask the example questions in order, in one conversation:
   - *Can you do a health check on the FX rates bot?* (CRITICAL, investigation, runbook fix)
   - *Why is it failing and what should I do?* (follow-up uses memory)
   - *Which run IDs failed? I need them for the incident.*
   - *The loan report bot says the Excel file is locked. How do I fix it?* (runbook search)
5. Show Reflexion in a terminal: `python -m rpa_agent -q reflexion-demo`, then click **Refresh** in the UI to show the lesson.

## Using real data

- Put your exported audit log at `data/audit_log.csv`. If the column names differ, edit `COLUMN_MAP` in [config.py](src/rpa_agent/config.py).
- Put your runbooks (`.md` or `.txt`) in `data/runbooks/`, then restart the app.

## Configuration

All settings go in `.env` (see [.env.example](.env.example)). Never commit `.env`.

- `USE_PLANNER=false` turns the planner off: the agent follows the fixed checklist only, with one model call fewer per question.
- `USE_OPENAI=true` with `OPENAI_API_KEY` switches the chat model to OpenAI (`OPENAI_MODEL`).
- `EMBEDDINGS_PROVIDER=openai` switches runbook search embeddings to OpenAI.
- `LANGSMITH_API_KEY` with `LANGSMITH_TRACING=true` turns on LangSmith tracing.

## Tests

```bash
pytest
```

The tests cover the health rules, bot name matching, tools and the evaluator, and need no model.

## Proof-of-concept limits

- Speed: on a CPU-only machine `qwen2.5:7b` takes 30–150 s per model call, so one question can take a few minutes. Use a GPU, OpenAI, or `USE_PLANNER=false` for a faster live demo.
- Read-only by design. A person takes every action on a bot.
- Conversation memory is in-process and is lost when the app restarts. Lessons are saved to `data/reflexion_lessons.json`.
- The runbook index is rebuilt in memory at startup.
- The evaluator checks only the health status. Other facts in an answer are not verified.
- The sample data is invented.
