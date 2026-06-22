"""Prompt construction for OmniMapBench evaluation."""

from __future__ import annotations

import json
from typing import Any

EXAMPLE_JSON_OUTPUT = {
    "thought": "Here write down your step-by-step reasoning to arrive at the final answer.",
    "answer": "[A]",
}

PROMPT_SUFFIX = (
    "\n\n---\n"
    "**Your Task:**\n"
    "Respond in a valid JSON format. The JSON object must contain two keys: `thought` (your reasoning) and `answer` (the final option letter(s) in a list, like `[A]` or `[B,C]`).\n\n"
    "**Example Response:**\n"
    "```json\n"
    f"{json.dumps(EXAMPLE_JSON_OUTPUT, indent=2)}\n"
    "```\n\n"
    "Your entire output must be a single JSON object inside a ```json ... ``` block.\n"
    "---\n"
    "Now, provide your response for the question following these rules."
)


def build_prompt(example: dict[str, Any]) -> str:
    question = example.get("question", "")
    choices = example.get("choices", []) or []
    return f"{question}\n" + "\n".join(map(str, choices)) + PROMPT_SUFFIX
