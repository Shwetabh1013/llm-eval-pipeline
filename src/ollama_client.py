"""
Thin client around the local Ollama HTTP API.

Responsible for:
  - Sending generation requests with deterministic decoding params
  - Streaming responses token-by-token so we can measure TTFT / TPOT
  - Enforcing stop sequences at the client layer as a backstop
    (Ollama also supports server-side `stop`, we set both)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import requests

OLLAMA_HOST = "http://localhost:11434"


@dataclass
class GenerationResult:
    text: str
    prompt: str
    model: str
    ttft_ms: float          # time to first token
    total_latency_ms: float # time to full completion
    n_tokens: int            # output token count (from Ollama's eval_count)
    tpot_ms: float            # avg ms per output token (excluding TTFT)
    raw_chunks: list = field(default_factory=list)
    truncated: bool = False  # True if prompt had to be truncated to fit context


class OllamaClient:
    def __init__(self, model: str, host: str = OLLAMA_HOST, context_window: int = 8192):
        self.model = model
        self.host = host.rstrip("/")
        self.context_window = context_window

    def generate(
        self,
        prompt: str,
        stop: list[str] | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int = 42,
        top_p: float = 1.0,
        raw: bool = False,
    ) -> GenerationResult:
        """
        Streaming generate call. Determinism is enforced via temperature=0,
        a fixed seed, and top_p=1.0 (no nucleus sampling randomness).

        raw=True sends the prompt exactly as given, bypassing Ollama's
        default behavior of wrapping it in the model's chat/instruct
        template. Our prompts are engineered as plain-text continuations
        (e.g. ending in "...\\nAnswer:", expecting a direct completion) -
        with the default template wrapping, an instruct model like Mistral
        tends to treat the whole thing as a conversational question and
        "answer" by re-explaining/re-listing the options instead of just
        continuing the string. raw=True avoids that.

        Note: even with these settings, llama.cpp-backed servers are only
        deterministic *within* a fixed thread count -- log that separately
        if you need bit-exact repro.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "raw": raw,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "top_p": top_p,
                "stop": stop or [],
                "num_predict": max_tokens,
                "num_ctx": self.context_window,
            },
        }

        chunks = []
        t_start = time.perf_counter()
        t_first_token = None
        n_tokens = 0
        full_text = ""

        with requests.post(f"{self.host}/api/generate", json=payload, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                chunks.append(chunk)
                token_text = chunk.get("response", "")
                if token_text and t_first_token is None:
                    t_first_token = time.perf_counter()
                full_text += token_text
                if chunk.get("done"):
                    n_tokens = chunk.get("eval_count", n_tokens)
                    break

        t_end = time.perf_counter()

        if t_first_token is None:
            # No tokens generated at all (e.g. immediate stop match)
            t_first_token = t_end

        ttft_ms = (t_first_token - t_start) * 1000
        total_latency_ms = (t_end - t_start) * 1000
        gen_duration_ms = max(total_latency_ms - ttft_ms, 0.0)
        tpot_ms = gen_duration_ms / max(n_tokens - 1, 1) if n_tokens > 1 else gen_duration_ms

        return GenerationResult(
            text=full_text,
            prompt=prompt,
            model=self.model,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            n_tokens=n_tokens,
            tpot_ms=tpot_ms,
            raw_chunks=chunks,
        )

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.exceptions.RequestException:
            return False
