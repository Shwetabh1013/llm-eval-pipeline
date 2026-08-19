"""
Downloads HellaSwag via the `datasets` library and writes it into the
standardized JSONL schema the ablation harness expects:

    {"query": str, "choices": [str, str, str, str], "answer_index": int}

Run once before run_ablation.py:
    pip install datasets
    python scripts/prepare_hellaswag.py --n-shot-pool 150 --n-eval 200
"""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


def format_item(row) -> dict:
    # HellaSwag context is split into ctx_a (scene) + ctx_b (partial sentence start)
    ctx = (row["ctx_a"] + " " + row["ctx_b"]).strip()
    query = f"Complete the sentence: {ctx}"
    choices = row["endings"]
    answer_index = int(row["label"]) if row["label"] != "" else None
    return {"query": query, "choices": choices, "answer_index": answer_index}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-shot-pool", type=int, default=150, help="examples drawn from train split for few-shot pool")
    ap.add_argument("--n-eval", type=int, default=200, help="examples drawn from validation split for eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_dataset("Rowan/hellaswag", split="train")
    val = load_dataset("Rowan/hellaswag", split="validation")

    train_idx = random.sample(range(len(train)), min(args.n_shot_pool, len(train)))
    val_idx = random.sample(range(len(val)), min(args.n_eval, len(val)))

    shot_pool = [format_item(train[i]) for i in train_idx]
    eval_set = [format_item(val[i]) for i in val_idx]

    (out_dir / "hellaswag_shot_pool.jsonl").write_text(
        "\n".join(json.dumps(x) for x in shot_pool)
    )
    (out_dir / "hellaswag_eval.jsonl").write_text(
        "\n".join(json.dumps(x) for x in eval_set)
    )

    print(f"Wrote {len(shot_pool)} shot-pool examples and {len(eval_set)} eval examples to {out_dir}/")


if __name__ == "__main__":
    main()
