"""
Standalone latency profiler. Fires N repeated generations against a fixed
prompt and reports percentile stats for TTFT and TPOT.

Usage:
    python -m src.latency_profiler --model mistral:7b-instruct-q4_K_M \
        --prompt-file configs/sample_prompt.txt --n-runs 30 \
        --out results/latency_profile.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.ollama_client import OllamaClient


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else float("nan")


def profile(client: OllamaClient, prompt: str, n_runs: int, max_tokens: int = 128) -> dict:
    ttfts, tpots, totals, token_counts = [], [], [], []

    for _ in tqdm(range(n_runs), desc="profiling"):
        result = client.generate(prompt=prompt, max_tokens=max_tokens)
        ttfts.append(result.ttft_ms)
        tpots.append(result.tpot_ms)
        totals.append(result.total_latency_ms)
        token_counts.append(result.n_tokens)

    return {
        "model": client.model,
        "n_runs": n_runs,
        "avg_tokens_generated": float(np.mean(token_counts)) if token_counts else 0,
        "ttft_ms": {
            "p50": percentile(ttfts, 50),
            "p95": percentile(ttfts, 95),
            "p99": percentile(ttfts, 99),
            "mean": float(np.mean(ttfts)) if ttfts else float("nan"),
        },
        "tpot_ms": {
            "p50": percentile(tpots, 50),
            "p95": percentile(tpots, 95),
            "p99": percentile(tpots, 99),
            "mean": float(np.mean(tpots)) if tpots else float("nan"),
        },
        "total_latency_ms": {
            "p50": percentile(totals, 50),
            "p95": percentile(totals, 95),
            "p99": percentile(totals, 99),
            "mean": float(np.mean(totals)) if totals else float("nan"),
        },
        "raw": {"ttft_ms": ttfts, "tpot_ms": tpots, "total_latency_ms": totals},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--n-runs", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default="results/latency_profile.json")
    args = ap.parse_args()

    prompt = Path(args.prompt_file).read_text()
    client = OllamaClient(model=args.model)

    if not client.is_available():
        raise SystemExit(
            "Ollama server not reachable at http://localhost:11434 - "
            "run `ollama serve` (or confirm the app is running) first."
        )

    stats = profile(client, prompt, args.n_runs, args.max_tokens)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2))

    print(f"TTFT  p50={stats['ttft_ms']['p50']:.1f}ms  p95={stats['ttft_ms']['p95']:.1f}ms")
    print(f"TPOT  p50={stats['tpot_ms']['p50']:.1f}ms  p95={stats['tpot_ms']['p95']:.1f}ms")
    print(f"Saved full report to {out_path}")


if __name__ == "__main__":
    main()
