"""
Output guardrails layered on top of OllamaClient.generate():

  1. Determinism      -> enforced upstream via temperature=0/seed/top_p
  2. Stop-sequence     -> verify the completion actually respects `stop`;
                          Ollama enforces server-side but small models
                          occasionally overrun before the match lands
  3. Schema validation -> if a JSON schema is supplied, parse + validate
                          the completion; retry with a stricter
                          instruction on failure
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import jsonschema

from src.ollama_client import GenerationResult, OllamaClient


class GuardrailViolation(Exception):
    pass


@dataclass
class GuardedResult:
    result: GenerationResult
    parsed_json: dict | None
    attempts: int
    violations: list[str]


def _extract_json_block(text: str) -> str | None:
    """Pull the first {...} block out of a completion, tolerating
    markdown fences or leading/trailing chatter."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        return brace.group(0)
    return None


def enforce_stop_sequence(text: str, stop: list[str]) -> tuple[str, bool]:
    """Trim any content after the first stop sequence match.
    Returns (cleaned_text, violated) where violated=True means the
    model produced content past the stop marker before the server cut it."""
    for s in stop or []:
        idx = text.find(s)
        if idx != -1 and idx + len(s) < len(text):
            return text[: idx + len(s)], True
    return text, False


def generate_with_guardrails(
    client: OllamaClient,
    prompt: str,
    stop: list[str] | None = None,
    json_schema: dict | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 42,
    max_retries: int = 2,
) -> GuardedResult:
    violations: list[str] = []
    attempt = 0
    current_prompt = prompt

    while True:
        attempt += 1
        result = client.generate(
            prompt=current_prompt,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )

        cleaned_text, stop_violated = enforce_stop_sequence(result.text, stop or [])
        if stop_violated:
            violations.append(f"attempt {attempt}: overran stop sequence")
        result.text = cleaned_text

        parsed = None
        if json_schema is not None:
            block = _extract_json_block(cleaned_text)
            if block is None:
                violations.append(f"attempt {attempt}: no JSON object found")
            else:
                try:
                    parsed = json.loads(block)
                    jsonschema.validate(instance=parsed, schema=json_schema)
                except (json.JSONDecodeError, jsonschema.ValidationError) as e:
                    violations.append(f"attempt {attempt}: schema violation - {e}")
                    parsed = None

        schema_ok = json_schema is None or parsed is not None
        if schema_ok or attempt > max_retries:
            return GuardedResult(
                result=result,
                parsed_json=parsed,
                attempts=attempt,
                violations=violations,
            )

        # Retry with a stricter instruction appended
        current_prompt = (
            prompt
            + "\n\nIMPORTANT: Your previous response did not match the required "
            "JSON schema. Respond with ONLY a single valid JSON object, no "
            "prose, no markdown fences."
        )
