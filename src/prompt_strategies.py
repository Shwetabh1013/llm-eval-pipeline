"""
Builds prompts for multiple-choice eval items (HellaSwag/MMLU-shaped:
a query + N choices + a correct choice index) under three strategies.

Each strategy returns (prompt_text, expects_reasoning: bool) so the
caller knows whether to parse a "reasoning ... final answer: X" format
or a bare letter.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

LETTERS = string.ascii_uppercase


@dataclass
class Example:
    query: str
    choices: list[str]
    answer_index: int | None = None  # None for the item being asked about


def _format_choices(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


def _format_labeled_example(ex: Example) -> str:
    body = f"{ex.query}\n{_format_choices(ex.choices)}"
    answer_letter = LETTERS[ex.answer_index]
    return f"{body}\nAnswer: {answer_letter}"


def build_zero_shot_prompt(item: Example) -> tuple[str, bool]:
    prompt = (
        "Answer the following multiple-choice question. "
        "Respond with only the letter of the correct answer.\n\n"
        f"{item.query}\n{_format_choices(item.choices)}\nAnswer:"
    )
    return prompt, False


def build_few_shot_prompt(item: Example, shot_pool: list[Example], n: int) -> tuple[str, bool]:
    shots = shot_pool[:n]
    shot_blocks = "\n\n".join(_format_labeled_example(s) for s in shots)
    prompt = (
        "Answer each multiple-choice question. Respond with only the letter "
        "of the correct answer, following the pattern of the examples.\n\n"
        f"{shot_blocks}\n\n"
        f"{item.query}\n{_format_choices(item.choices)}\nAnswer:"
    )
    return prompt, False


def build_cot_prompt(item: Example, shot_pool: list[Example], n: int) -> tuple[str, bool]:
    """Chain-of-thought: a handful of worked examples (kept small since
    CoT exemplars are long), then ask the model to reason before answering."""
    shots = shot_pool[: min(n, 5)]  # cap CoT shots; full reasoning traces are token-heavy
    shot_blocks = "\n\n".join(
        f"{s.query}\n{_format_choices(s.choices)}\n"
        f"Reasoning: [worked reasoning here]\n"
        f"Final answer: {LETTERS[s.answer_index]}"
        for s in shots
    )
    prompt = (
        "Answer each multiple-choice question. Think step by step, then give "
        "your final answer as a single letter on its own line in the format "
        "'Final answer: X'.\n\n"
        f"{shot_blocks}\n\n"
        f"{item.query}\n{_format_choices(item.choices)}\nReasoning:"
    )
    return prompt, True


def build_prompt(strategy: str, item: Example, shot_pool: list[Example], n: int) -> tuple[str, bool]:
    if strategy == "zero_shot":
        return build_zero_shot_prompt(item)
    if strategy == "few_shot":
        return build_few_shot_prompt(item, shot_pool, n)
    if strategy == "cot":
        return build_cot_prompt(item, shot_pool, n)
    raise ValueError(f"Unknown strategy: {strategy}")


def parse_answer(completion: str, expects_reasoning: bool, n_choices: int) -> int | None:
    """Extract a choice index (0-based) from a completion.

    Only matches a standalone UPPERCASE letter (word-boundary, case-sensitive)
    so we don't false-positive on lowercase letters embedded in ordinary
    words (e.g. the 'a' in "answer") when the model rambles instead of
    emitting a bare letter.
    """
    valid_letters = LETTERS[:n_choices]
    text = completion.strip()

    if expects_reasoning:
        marker = "final answer:"
        idx = text.lower().rfind(marker)
        if idx != -1:
            text = text[idx + len(marker):].strip()

    pattern = r"\b([" + valid_letters + r"])\b"
    match = re.search(pattern, text)
    if match:
        return valid_letters.index(match.group(1))
    return None
