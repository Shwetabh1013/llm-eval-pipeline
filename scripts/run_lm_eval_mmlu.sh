#!/usr/bin/env bash
# Runs MMLU via lm-eval-harness against a local Ollama server.
set -euo pipefail

MODEL="${MODEL:-mistral:7b-instruct-q4_K_M}"
LIMIT="${LIMIT:-100}"   # remove/override for full eval; full MMLU test = ~14042 items, expect hours on CPU

# See run_lm_eval_hellaswag.sh for why this is separate from MODEL.
TOKENIZER="${TOKENIZER:-mistralai/Mistral-7B-Instruct-v0.2}"

mkdir -p results

lm_eval \
  --model local-completions \
  --model_args "model=${MODEL},base_url=http://localhost:11434/v1/completions,tokenizer=${TOKENIZER},num_concurrent=1,max_retries=3,tokenized_requests=False" \
  --tasks mmlu \
  --limit "${LIMIT}" \
  --output_path results/lm_eval_mmlu \
  --log_samples
