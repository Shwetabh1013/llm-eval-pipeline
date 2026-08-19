"""
FastAPI service exposing the pipeline's guardrails + generation logic as a
web API. Two endpoints:

  POST /v1/mc-answer  - multiple-choice question, guarded generation,
                         returns a structured, schema-validated JSON answer
  POST /v1/chat        - general-purpose free-form completion
  GET  /health          - liveness + Ollama connectivity check
"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.guardrails import generate_with_guardrails
from src.ollama_client import OllamaClient
from src.prompt_strategies import Example, build_prompt, parse_answer

MODEL_NAME = os.environ.get("MODEL_NAME", "mistral:7b-instruct-q4_K_M")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

app = FastAPI(
    title="Mistral-7B Eval Pipeline API",
    description="Guarded multiple-choice QA and general chat over a locally-served Mistral-7B.",
    version="1.0.0",
)

client = OllamaClient(model=MODEL_NAME, host=OLLAMA_HOST)


class MCAnswerRequest(BaseModel):
    query: str = Field(..., description="The question or context to complete")
    choices: list[str] = Field(..., min_length=2, max_length=8, description="Answer options")
    strategy: str = Field("zero_shot", description="zero_shot | few_shot | cot")
    few_shot_examples: list[dict] | None = Field(
        None, description="Optional list of {query, choices, answer_index} used as demonstrations"
    )
    max_tokens: int = Field(64, ge=1, le=512)


class MCAnswerResponse(BaseModel):
    predicted_index: int | None
    predicted_letter: str | None
    raw_completion: str
    attempts: int
    violations: list[str]
    latency_ms: float


class ChatRequest(BaseModel):
    prompt: str = Field(..., description="Free-form prompt")
    max_tokens: int = Field(256, ge=1, le=2048)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    raw: bool = Field(True, description="Bypass Ollama's chat-template wrapping; see ollama_client.py")


class ChatResponse(BaseModel):
    completion: str
    latency_ms: float
    ttft_ms: float


@app.get("/health")
def health():
    ok = client.is_available()
    if not ok:
        raise HTTPException(status_code=503, detail="Ollama backend not reachable")
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/v1/mc-answer", response_model=MCAnswerResponse)
def mc_answer(req: MCAnswerRequest):
    if req.strategy not in ("zero_shot", "few_shot", "cot"):
        raise HTTPException(status_code=400, detail="strategy must be zero_shot, few_shot, or cot")

    shot_pool = []
    if req.few_shot_examples:
        shot_pool = [
            Example(query=e["query"], choices=e["choices"], answer_index=e["answer_index"])
            for e in req.few_shot_examples
        ]
    if req.strategy != "zero_shot" and not shot_pool:
        raise HTTPException(status_code=400, detail=f"strategy={req.strategy} requires few_shot_examples")

    item = Example(query=req.query, choices=req.choices)
    n = len(shot_pool)
    prompt, expects_reasoning = build_prompt(req.strategy, item, shot_pool, n)

    t0 = time.perf_counter()
    guarded = generate_with_guardrails(
        client=client,
        prompt=prompt,
        stop=["\n\n", "\nComplete"],
        json_schema=None,
        max_tokens=req.max_tokens,
        temperature=0.0,
    )
    latency_ms = (time.perf_counter() - t0) * 1000

    pred = parse_answer(guarded.result.text, expects_reasoning, len(req.choices))
    letter = chr(65 + pred) if pred is not None else None

    return MCAnswerResponse(
        predicted_index=pred,
        predicted_letter=letter,
        raw_completion=guarded.result.text,
        attempts=guarded.attempts,
        violations=guarded.violations,
        latency_ms=round(latency_ms, 1),
    )


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not client.is_available():
        raise HTTPException(status_code=503, detail="Ollama backend not reachable")

    result = client.generate(
        prompt=req.prompt,
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        raw=req.raw,
    )
    return ChatResponse(
        completion=result.text,
        latency_ms=round(result.total_latency_ms, 1),
        ttft_ms=round(result.ttft_ms, 1),
    )
