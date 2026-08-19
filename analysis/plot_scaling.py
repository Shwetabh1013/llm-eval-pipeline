"""
Plots accuracy vs. few-shot n for each strategy from an ablation CSV,
and a second panel showing P95 TTFT vs. n to visualize the latency/
accuracy tradeoff as prompts grow.

Usage:
    python analysis/plot_scaling.py --csv results/ablation_hellaswag.csv --out results/scaling_curve.png
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results/scaling_curve.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for strategy, group in df.groupby("strategy"):
        group = group.sort_values("few_shot_n")
        ax1.plot(group["few_shot_n"], group["accuracy"] * 100, marker="o", label=strategy)
        ax2.plot(group["few_shot_n"], group["p95_ttft_ms"], marker="o", label=strategy)

    ax1.set_xlabel("Few-shot n")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy vs. few-shot count")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Few-shot n")
    ax2.set_ylabel("P95 TTFT (ms)")
    ax2.set_title("Latency vs. few-shot count")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()
