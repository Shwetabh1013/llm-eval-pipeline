#!/usr/bin/env bash
# Runs HellaSwag via lm-eval-harness against a local Ollama server.
# Ollama exposes an OpenAI-compatible endpoint at /v1, so we use
# lm-eval's `local-completions` model type rather than reimplementing scoring.
set -euo pipefail

MODEL="${MODEL:-mistral:7b-instruct-q4_K_M}"
LIMIT="${LIMIT:-100}"   # remove/override for full eval; full HellaSwag val = 10042 items

# lm-eval needs a real Hugging Face repo id to load a tokenizer for
# token counting. This is separate from MODEL (which is Ollama's tag,
# used for the actual /v1/completions calls) because Ollama tags like
# "mistral:7b-instruct-q4_K_M" contain a ":" that HF repo ids reject.
TOKENIZER="${TOKENIZER:-mistralai/Mistral-7B-Instruct-v0.2}"

mkdir -p results

lm_eval \
  --model local-completions \
  --model_args "model=${MODEL},base_url=http://localhost:11434/v1/completions,tokenizer=${TOKENIZER},num_concurrent=1,max_retries=3,tokenized_requests=False" \
  --tasks hellaswag \
  --limit "${LIMIT}" \
  --output_path results/lm_eval_hellaswag \
  --log_samples
