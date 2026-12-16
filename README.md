# RPA Support Agent (proof of concept)

A read-only AI assistant for production RPA bots. Ask it in plain English ("Is the FX rates bot healthy?") and it:

- **plans its steps** before acting (planner), and shows the plan,
- **checks bot health** from the Automation Anywhere audit log (CSV),
- **investigates why a bot is failing** by testing several candidate causes against the evidence,
- **finds the fix** in the support runbooks (RAG search),
- **remembers the conversation**, so follow-up questions work,
- **reviews the evidence after every tool result** before it answers (reflection),
- **checks the answer in code** before it is shown: health status, run IDs and runbook source,
- **learns lessons** from its own mistakes and from analyst feedback (Reflexion).

It never restarts, stops or changes a bot. By default everything runs locally through Ollama, so no data leaves the machine.

## How it works

```
Question → guardrails (request policy in Python, then an LLM scope check)
              ↓ approved                 ↘ blocked → reject (polite refusal; no plan, no tools)
           planner (LLM writes a short numbered plan)
              ↓
           agent (LLM follows the plan, calls the first tool; one tool call at a time)
              ↓
           tools (Python, read-only) → update_memory (working memory + observations)
              ↑                                  ↓
              └──── next tool ──── reflection (LLM checks the evidence against a checklist)
                                                 ↓ enough evidence
                                   finalize (Python checks the answer before it is shown)
                                                 ↓ wrong health status?
                                   lesson saved → given to the planner and agent next time

safety_stop: several tool calls at once, or the step limit reached → stop, nothing changed
```

The graph is a LangGraph `StateGraph` compiled with `MemorySaver`. Print it with `python -m rpa_agent graph`.

| Concept | How it is done |
|---|---|
| Guardrails | `guardrails_node` runs before the planner. A word-list policy blocks prompt-injection phrases, empty and overlong questions; then the model classifies the question as in or out of RPA support scope, with the recent conversation so follow-ups pass. Unclear output fails closed. |
| Planning | `planner_node` writes a short numbered plan before any tool runs. |
| ReAct execution | `agent` and `reflection` pick a tool, observe the result, then pick the next action. |
| RAG | Runbooks are embedded in Chroma; answers name the runbook file. |
| Deterministic rules | Python decides the health status; the model only explains it. |
| Short-term working memory | Graph state keeps this question's tool results (`memory`) and `observations`; reset for every question. |
| Conversation memory | `MemorySaver` keeps the chat per `thread_id`, so "it" refers to the right bot. |
| Reflection | After each tool result, `reflection` reviews the evidence before answering. |
| Reflexion | Evaluator mistakes and analyst feedback become lessons that later questions receive (`episodic_memory`). |
| Safety | Read-only tools, one tool call at a time, a `MAX_TOOL_ROUNDS` step limit, and the `finalize` check in code. |

| Idea | Where |
|---|---|
| Python makes the decisions (health status), the LLM explains | [health.py](src/rpa_agent/health.py) |
| Tools the agent can call | [tools.py](src/rpa_agent/tools.py) |
| Runbook search (Chroma + embeddings) | [rag.py](src/rpa_agent/rag.py) |
| Agent graph: nodes, working memory, reflection, routing, final check | [agent.py](src/rpa_agent/agent.py) |
| Evaluator, analyst feedback and lessons learned | [reflexion.py](src/rpa_agent/reflexion.py) |
| Web UI | [ui.py](src/rpa_agent/ui.py) |
| Settings (from `.env`) | [config.py](src/rpa_agent/config.py) |

**How to read [agent.py](src/rpa_agent/agent.py):** it follows the lecture notebook's sections in order: 1. graph state (short-term memory), 2. planner, agent and reflection nodes, 3. execute tools and update short-term memory, 4. routing, safety limits and the final check, 5. build and compile the graph, 6. run one question and evaluate it (Reflexion), 7. inspect the trace. The planner sees the recent conversation and the stored lessons, so follow-up questions ("why is it failing?") are planned for the right bot.

**The final check** (`finalize`, in Python) runs on every answer. The health status must match `check_bot_health`, every run ID must exist in the audit log, and a fix must name its runbook file. Anything missing is added under the answer as a ✔ note. If the draft got the health status wrong, the evaluator also saves a lesson.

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
| `chat` | Terminal chat with memory (`/trace`, `/feedback <text>`, `/new`, `/quit`) |
| `feedback "text"` | Save analyst feedback as a lesson for later questions |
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
6. Show analyst feedback: in the UI, type *Always say when to escalate* under **Lessons learned**, click **Save feedback as a lesson**, then start a new conversation and ask the Excel question again.
7. Show the trace: in `python -m rpa_agent chat`, ask a question, then type `/trace` to see the plan, observations, reflection and working memory.

## Using real data

- Put your exported audit log at `data/audit_log.csv`. If the column names differ, edit `COLUMN_MAP` in [config.py](src/rpa_agent/config.py).
- Put your runbooks (`.md` or `.txt`) in `data/runbooks/`, then restart the app.

## Configuration

All settings go in `.env` (see [.env.example](.env.example)). Never commit `.env`.

- `USE_GUARDRAILS=false` turns the model scope check off (one model call fewer per question). The request policy still runs.
- `USE_PLANNER=false` turns the planner off: the agent follows the fixed checklist only, with one model call fewer per question.
- `MAX_TOOL_ROUNDS` (default 5) is the safety limit: tool rounds per question, one tool call per round.
- `USE_OPENAI=true` with `OPENAI_API_KEY` switches the chat model to OpenAI (`OPENAI_MODEL`).
- `EMBEDDINGS_PROVIDER=openai` switches runbook search embeddings to OpenAI.
- `LANGSMITH_API_KEY` with `LANGSMITH_TRACING=true` turns on LangSmith tracing.

## Tests

```bash
pytest
```

The tests cover the health rules, bot name matching, tools, the evaluator, and the graph's Python nodes (working memory, routing, safety stop, final check). They need no model.

## Proof-of-concept limits

- The guardrails are a teaching example: a small model can misclassify a question, and the word list catches only the phrases it lists.
- Speed: each question uses several model calls (guardrail, planner, agent, one reflection per tool round). On a CPU-only machine `qwen2.5:7b` takes 30–150 s per model call, so one question can take a few minutes. Lower `MAX_TOOL_ROUNDS` to cap it. Use a GPU, OpenAI, or `USE_PLANNER=false` for a faster live demo.
- Read-only by design. A person takes every action on a bot.
- Conversation memory is in-process and is lost when the app restarts. Lessons are saved to `data/reflexion_lessons.json`.
- The runbook index is rebuilt in memory at startup.
- The final check verifies the health status, run IDs and runbook source. Other facts in an answer (dates, causes) are not verified.
- The sample data is invented.
