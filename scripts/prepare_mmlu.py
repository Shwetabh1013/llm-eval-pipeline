"""
Downloads MMLU (all subjects, 'all' config) via `datasets` and writes it
into the standardized JSONL schema the ablation harness expects.

Run once before run_ablation.py:
    pip install datasets
    python scripts/prepare_mmlu.py --n-shot-pool 150 --n-eval 200
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


def format_item(row) -> dict:
    return {
        "query": row["question"],
        "choices": row["choices"],
        "answer_index": int(row["answer"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shot-pool", type=int, default=150, help="examples drawn from dev/aux split for few-shot pool")
    ap.add_argument("--n-eval", type=int, default=200, help="examples drawn from test split for eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 'all' config concatenates every MMLU subject
    dev = load_dataset("cais/mmlu", "all", split="dev")
    test = load_dataset("cais/mmlu", "all", split="test")

    dev_idx = random.sample(range(len(dev)), min(args.n_shot_pool, len(dev)))
    test_idx = random.sample(range(len(test)), min(args.n_eval, len(test)))

    shot_pool = [format_item(dev[i]) for i in dev_idx]
    eval_set = [format_item(test[i]) for i in test_idx]

    (out_dir / "mmlu_shot_pool.jsonl").write_text(
        "\n".join(json.dumps(x) for x in shot_pool)
    )
    (out_dir / "mmlu_eval.jsonl").write_text(
        "\n".join(json.dumps(x) for x in eval_set)
    )

    print(f"Wrote {len(shot_pool)} shot-pool examples and {len(eval_set)} eval examples to {out_dir}/")


if __name__ == "__main__":
    main()
