"""
Debug helper: prints raw model completions alongside parsed predictions
and true answers for a handful of HellaSwag items, plus the label
distribution in the eval set. Use this when accuracy looks implausibly
high (or low) to see whether the bug is in generation, parsing, or data.

Usage:
    python scripts/debug_hellaswag.py --model mistral:7b-instruct-q4_K_M --n 8
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Ensure the project root (parent of this scripts/ dir) is on sys.path so
# `from src...` imports resolve regardless of how this script is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ollama_client import OllamaClient
from src.prompt_strategies import Example, build_prompt, parse_answer


def load_jsonl(path: Path) -> list[Example]:
    items = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(Example(query=row["query"], choices=row["choices"], answer_index=row.get("answer_index")))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--strategy", default="zero_shot")
    ap.add_argument("--shot-n", type=int, default=0, help="few-shot count to use when --strategy is few_shot or cot")
    ap.add_argument("--raw", action="store_true", help="bypass Ollama's chat-template wrapping (see ollama_client.py)")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    eval_set = load_jsonl(data_dir / "hellaswag_eval.jsonl")
    shot_pool = load_jsonl(data_dir / "hellaswag_shot_pool.jsonl")

    labels = [it.answer_index for it in eval_set]
    print("=== Label distribution across full eval set ===")
    print(Counter(labels))
    print()

    client = OllamaClient(model=args.model)

    for item in eval_set[: args.n]:
        prompt, expects_reasoning = build_prompt(args.strategy, item, shot_pool, args.shot_n)
        result = client.generate(prompt=prompt, max_tokens=64, raw=args.raw)
        pred = parse_answer(result.text, expects_reasoning, len(item.choices))

        print("-" * 70)
        print(f"QUERY: {item.query[:120]}")
        for i, c in enumerate(item.choices):
            marker = " <-- TRUE" if i == item.answer_index else ""
            print(f"  {chr(65+i)}. {c[:80]}{marker}")
        print(f"RAW COMPLETION: {result.text!r}")
        print(f"PARSED PRED: {pred} ({chr(65+pred) if pred is not None else 'None'})")
        print(f"TRUE ANSWER: {item.answer_index} ({chr(65+item.answer_index) if item.answer_index is not None else 'None'})")
        print(f"MATCH: {pred == item.answer_index}")


if __name__ == "__main__":
    main()
