"""Reflexion: a Python evaluator checks answers; mistakes become lessons in episodic memory."""

import json
import re
from datetime import datetime
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from . import config
from .llm import get_llm
from .logging_setup import app_logger

FALLBACK_LESSON = ("Always call check_bot_health and state its exact status (HEALTHY, WARNING or CRITICAL); "
                   "never judge health from the last run alone.")

REFLEXION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Write ONE short, actionable sentence: a lesson for future bot-support answers. "
               "Base it only on the evaluator feedback. Do not invent rules."),
    ("human", "Question: {question}\nEvaluator feedback: {feedback}"),
])


def load_lessons() -> list[dict[str, str]]:
    return json.loads(config.LESSONS_FILE.read_text()) if config.LESSONS_FILE.exists() else []


def save_lesson(lesson: str, feedback: str) -> None:
    lessons = load_lessons()
    if any(item["lesson"] == lesson for item in lessons):
        return
    lessons.append({"lesson": lesson, "source_feedback": feedback,
                    "created": datetime.now().isoformat(timespec="seconds")})
    config.LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.LESSONS_FILE.write_text(json.dumps(lessons, indent=2))


def clear_lessons() -> None:
    config.LESSONS_FILE.unlink(missing_ok=True)


def evaluate_answer(answer: str, health_results: list[dict[str, Any]]) -> dict[str, Any]:
    """The answer must state every health status that the Python health check calculated."""
    problems = [
        f"The answer about {h['bot_name']} did not state the calculated status {h['health']}."
        for h in health_results
        if not re.search(rf"\b{h['health']}\b", answer, flags=re.IGNORECASE)
    ]
    return {"passed": not problems, "problems": problems, "checked": len(health_results)}


def reflect_and_store(question: str, feedback: str) -> str:
    """Turn evaluator feedback into a one-sentence lesson and save it."""
    try:
        chain = REFLEXION_PROMPT | get_llm() | StrOutputParser()
        lesson = chain.invoke({"question": question, "feedback": feedback}).strip()
    except Exception:
        lesson = ""
    lesson = lesson or FALLBACK_LESSON
    save_lesson(lesson, feedback)
    app_logger.info("reflexion_lesson_saved total_lessons=%d", len(load_lessons()))
    return lesson
