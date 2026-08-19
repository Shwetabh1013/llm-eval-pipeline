"""
Runs the full prompt-strategy x few-shot-n ablation grid against a local
Ollama model and writes per-condition results to CSV.

Usage:
    python -m src.run_ablation \
        --model mistral:7b-instruct-q4_K_M \
        --task hellaswag \
        --strategies zero_shot,few_shot,cot \
        --few-shot-n 2,5,10,25,50,100 \
        --n-samples 200 \
        --out results/ablation_hellaswag.csv

Requires data/{task}_shot_pool.jsonl and data/{task}_eval.jsonl - generate
these with scripts/prepare_hellaswag.py or scripts/prepare_mmlu.py first.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tiktoken
from tqdm import tqdm

from src.ollama_client import OllamaClient
from src.prompt_strategies import Example, build_prompt, parse_answer

# cl100k is not Mistral's actual tokenizer (which uses SentencePiece), but
# it's a reasonable proxy for estimating prompt length / truncation risk
# without pulling in the full Mistral tokenizer as a dependency.
_TOKENIZER = tiktoken.get_encoding("cl100k_base")

CONTEXT_WINDOW = 8192
RESERVED_FOR_COMPLETION = 64


def load_jsonl(path: Path) -> list[Example]:
    items = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(Example(query=row["query"], choices=row["choices"], answer_index=row.get("answer_index")))
    return items


def estimate_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text))


def run_condition(
    client: OllamaClient,
    strategy: str,
    n: int,
    eval_set: list[Example],
    shot_pool: list[Example],
    max_tokens: int,
) -> dict:
    correct = 0
    total = 0
    truncated_count = 0
    unparsed_count = 0
    ttfts, tpots = [], []

    for item in tqdm(eval_set, desc=f"{strategy} n={n}", leave=False):
        prompt, expects_reasoning = build_prompt(strategy, item, shot_pool, n)

        prompt_tokens = estimate_tokens(prompt)
        if prompt_tokens > CONTEXT_WINDOW - RESERVED_FOR_COMPLETION:
            truncated_count += 1
            # Ollama will silently truncate from the left on overflow;
            # we still send it and record that this condition ran degraded
        result = client.generate(prompt=prompt, max_tokens=max_tokens, raw=True, stop=["\n\n", "\nComplete"])
        ttfts.append(result.ttft_ms)
        tpots.append(result.tpot_ms)

        pred = parse_answer(result.text, expects_reasoning, len(item.choices))
        if pred is None:
            unparsed_count += 1
        elif item.answer_index is not None and pred == item.answer_index:
            correct += 1
        total += 1

    accuracy = correct / total if total else float("nan")
    return {
        "strategy": strategy,
        "few_shot_n": n,
        "n_samples": total,
        "accuracy": round(accuracy, 4),
        "unparsed_count": unparsed_count,
        "truncated_count": truncated_count,
        "avg_ttft_ms": round(float(np.mean(ttfts)), 1) if ttfts else None,
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 1) if ttfts else None,
        "avg_tpot_ms": round(float(np.mean(tpots)), 1) if tpots else None,
        "p95_tpot_ms": round(float(np.percentile(tpots, 95)), 1) if tpots else None,
    }


FIELDNAMES = [
    "strategy", "few_shot_n", "n_samples", "accuracy", "unparsed_count",
    "truncated_count", "avg_ttft_ms", "p95_ttft_ms", "avg_tpot_ms", "p95_tpot_ms",
]


def load_completed_conditions(out_path: Path) -> set[tuple[str, int]]:
    """Read whatever conditions are already in the output CSV from a prior
    (possibly interrupted) run, so we can skip redoing them."""
    if not out_path.exists():
        return set()
    done = set()
    with out_path.open() as f:
        for row in csv.DictReader(f):
            done.add((row["strategy"], int(row["few_shot_n"])))
    return done


def append_row(out_path: Path, row: dict, write_header: bool) -> None:
    with out_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, help="matches data/{task}_shot_pool.jsonl and data/{task}_eval.jsonl")
    ap.add_argument("--strategies", default="zero_shot,few_shot,cot")
    ap.add_argument("--few-shot-n", default="2,5,10,25,50,100",
                     help="shot counts to sweep for the few_shot/cot strategies; zero_shot ignores this")
    ap.add_argument("--n-samples", type=int, default=200, help="eval items per condition (from the eval set head)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/ablation.csv")
    ap.add_argument("--fresh", action="store_true",
                     help="ignore any existing --out file and start over instead of resuming")
    args = ap.parse_args()

    client = OllamaClient(model=args.model, context_window=CONTEXT_WINDOW)
    if not client.is_available():
        raise SystemExit(
            "Ollama server not reachable at http://localhost:11434 - "
            "run `ollama serve` (or confirm the app is running) first."
        )

    data_dir = Path(args.data_dir)
    shot_pool = load_jsonl(data_dir / f"{args.task}_shot_pool.jsonl")
    eval_set = load_jsonl(data_dir / f"{args.task}_eval.jsonl")[: args.n_samples]

    strategies = args.strategies.split(",")
    shot_ns = [int(x) for x in args.few_shot_n.split(",")]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.fresh and out_path.exists():
        out_path.unlink()

    completed = load_completed_conditions(out_path)
    if completed:
        print(f"Resuming {out_path}: {len(completed)} condition(s) already done, skipping those.")

    conditions = []
    for strategy in strategies:
        if strategy == "zero_shot":
            conditions.append((strategy, 0))
            continue
        for n in shot_ns:
            conditions.append((strategy, n))

    need_header = not out_path.exists() or out_path.stat().st_size == 0
    n_run = 0

    for strategy, n in conditions:
        if (strategy, n) in completed:
            continue
        row = run_condition(client, strategy, n, eval_set, shot_pool, args.max_tokens)
        append_row(out_path, row, write_header=need_header)
        need_header = False
        n_run += 1
        print(f"  [{n_run}] {row['strategy']:<10} n={row['few_shot_n']:<4} acc={row['accuracy']:.3f}  "
              f"p95_ttft={row['p95_ttft_ms']}ms  truncated={row['truncated_count']}")

    print(f"\nDone. {out_path} now has {len(completed) + n_run} total condition(s).")


if __name__ == "__main__":
    main()
