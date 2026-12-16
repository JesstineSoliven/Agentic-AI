"""Reflexion across questions.

Reflection (agent.py, reflection_node) reviews evidence DURING one question.
Reflexion learns ACROSS questions:

1. An evaluator checks an answer against the health status calculated by Python.
2. If the answer is wrong, the evaluator's feedback is turned into one short verbal lesson.
3. The lesson is stored in episodic memory (a JSON file, so it survives a restart).
4. Later questions receive the lessons in `episodic_memory` as reminders.

An analyst can also give feedback directly; it becomes a lesson the same way.
Model weights are never updated: the lessons are just text given to the model.
"""

import json
import re
from datetime import datetime

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from . import config
from .llm import get_llm
from .logging_setup import app_logger

llm = get_llm()

FALLBACK_LESSON = ("Always call check_bot_health and state its exact status (HEALTHY, WARNING or CRITICAL); "
                   "never judge health from the last run alone.")

# Evaluator feedback -> lesson
reflexion_prompt = ChatPromptTemplate.from_messages([
    ("system", "Write one short, actionable lesson for later RPA support answers. Ground it only in the "
               "evaluator feedback. Keep tool names and status values exactly. Do not invent rules."),
    ("human", "Question: {question}\nEvaluator feedback: {feedback}"),
])
reflexion_chain = reflexion_prompt | llm | StrOutputParser()

# Analyst feedback -> lesson
feedback_prompt = ChatPromptTemplate.from_messages([
    ("system", "Turn this analyst feedback into one short, actionable lesson for later RPA support answers. "
               "Keep tool names and rules exactly. Return the lesson only."),
    ("human", "{feedback}"),
])
feedback_chain = feedback_prompt | llm | StrOutputParser()


# ---------------- Episodic memory (the lessons file) ----------------

def load_lessons() -> list[dict[str, str]]:
    if not config.LESSONS_FILE.exists():
        return []
    return json.loads(config.LESSONS_FILE.read_text())


def save_lesson(lesson: str, source_feedback: str, source: str) -> None:
    lessons = load_lessons()
    if any(item["lesson"] == lesson for item in lessons):
        return
    lessons.append({
        "lesson": lesson,
        "source": source,                     # "evaluator" or "analyst"
        "source_feedback": source_feedback,
        "created": datetime.now().isoformat(timespec="seconds"),
    })
    config.LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.LESSONS_FILE.write_text(json.dumps(lessons, indent=2))
    app_logger.info("lesson_saved source=%s total_lessons=%d", source, len(lessons))


def clear_lessons() -> None:
    config.LESSONS_FILE.unlink(missing_ok=True)


# ---------------- Evaluator ----------------

def evaluate_answer(answer: str, health: dict[str, str]) -> dict[str, object]:
    """The answer must state every health status calculated by check_bot_health.
    `health` maps bot name -> status, as kept in the agent's working memory."""
    missing = {bot: status for bot, status in health.items()
               if not re.search(rf"\b{status}\b", answer, flags=re.IGNORECASE)}
    if not missing:
        return {"passed": True, "feedback": "The answer stated the calculated health status. No lesson is needed."}
    expected = "; ".join(f"{bot} is {status}" for bot, status in missing.items())
    return {
        "passed": False,
        "feedback": (f"The answer did not state the health status calculated by check_bot_health ({expected}). "
                     "The status must be copied exactly from the tool, not judged from the last run."),
    }


# ---------------- Feedback -> lesson ----------------

def learn_from_evaluator(question: str, feedback: str) -> str:
    """Turn evaluator feedback into a short lesson and store it in episodic memory."""
    try:
        lesson = reflexion_chain.invoke({"question": question, "feedback": feedback}).strip()
    except Exception:
        lesson = ""
    lesson = lesson or FALLBACK_LESSON
    save_lesson(lesson, feedback, source="evaluator")
    return lesson


def learn_from_feedback(feedback: str) -> str:
    """Turn analyst feedback into a short lesson and store it in episodic memory."""
    feedback = feedback.strip()
    try:
        lesson = feedback_chain.invoke({"feedback": feedback}).strip()
    except Exception:
        lesson = ""
    lesson = lesson or feedback          # if the model is unavailable, keep the analyst's own words
    save_lesson(lesson, feedback, source="analyst")
    return lesson
