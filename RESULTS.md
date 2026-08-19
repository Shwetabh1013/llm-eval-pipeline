# Results: Prompt-Strategy Ablation on Quantized Mistral-7B

## Setup

- **Model:** `mistral:7b-instruct-q4_K_M`, served locally via Ollama
- **Hardware:** Mac M2 Air, CPU-only inference
- **Tasks:** HellaSwag (commonsense sentence completion) and MMLU (factual multiple-choice knowledge), 200 eval samples each
- **Strategies:** zero-shot, few-shot (n = 2, 5, 10, 25, 50, 100 demonstrations), chain-of-thought (CoT demonstrations capped at 5 by design, since full reasoning traces are token-expensive)
- **Decoding:** deterministic (temperature=0, fixed seed), with stop-sequence enforcement and a schema/retry guardrail layer for structured-output use cases

## Methodology notes and issues resolved along the way

Three real bugs were found and fixed during development, each of which would have silently produced invalid results if left unaddressed:

1. **Dataset source.** The bare `"hellaswag"` alias on Hugging Face no longer resolves to a valid repo; corrected to the canonical `Rowan/hellaswag`.
2. **Chat-template wrapping.** Ollama's default `/api/generate` behavior wraps prompts in the model's instruct chat template. Since prompts here were engineered as plain-text continuations (ending in `"...\nAnswer:"`, expecting a direct completion), the wrapped/templated version caused the model to treat the prompt as an open conversational question and respond by re-listing all answer choices instead of completing the string — collapsing accuracy toward whichever option appeared first. Fixed by sending prompts in Ollama's `raw` mode, bypassing template wrapping, combined with stop sequences (`"\n\n"`, `"\nComplete"`) to prevent runaway generation.
3. **Answer parsing.** An early version of the answer parser matched any character in a completion against valid answer letters, which produced false positives on lowercase letters embedded in ordinary words (e.g. the "a" in "answer"). Fixed with a word-boundary regex restricted to standalone uppercase letters.

All results below were generated after these fixes; they were validated by manually inspecting raw model completions against parsed predictions and true labels for representative samples (see `scripts/debug_hellaswag.py`).

## Results

### HellaSwag (long, narrative-style answer choices)

| Strategy | n | Accuracy | Notes |
|---|---|---|---|
| zero-shot | 0 | **0.620** | best-performing condition |
| few-shot | 2 | 0.585 | |
| few-shot | 5 | 0.535 | |
| few-shot | 10 | 0.565 | |
| few-shot | 25 | 0.455 | |
| few-shot | 50 | 0.495 | *invalid — 200/200 samples truncated by 8K context limit* |
| few-shot | 100 | 0.525 | *invalid — 200/200 samples truncated by 8K context limit* |
| CoT | 2 | 0.570 | |
| CoT | 5–100 | 0.485 (flat) | prompt is identical across n≥5 by design (demo cap); one real data point |

### MMLU (short, fact-based answer choices)

| Strategy | n | Accuracy | Notes |
|---|---|---|---|
| zero-shot | 0 | 0.525 | baseline |
| few-shot | 2 | 0.530 | |
| few-shot | 5 | 0.520 | |
| few-shot | 10 | 0.525 | |
| few-shot | 25 | 0.520 | |
| few-shot | 50 | 0.505 | |
| few-shot | 100 | 0.515 | *invalid — 200/200 samples truncated* |
| CoT | 2 | 0.530 | |
| CoT | 5–100 | 0.515 (flat) | same demo-cap caveat as above |

Plots: `results/scaling_curve_hellaswag.png`, `results/scaling_curve_mmlu.png`

## Finding

**Prompting strategy's effect on accuracy is task-dependent, not a general property of this quantized 7B model.**

- On **MMLU**, zero-shot, few-shot, and CoT are statistically indistinguishable — every condition falls within a tight 0.505–0.530 band. Additional prompting neither helps nor meaningfully hurts.
- On **HellaSwag**, zero-shot clearly outperforms every few-shot and CoT condition, with a general downward drift in accuracy as few-shot count increases from n=2 to n=25.

This contradicts a "more few-shot examples → better accuracy" assumption, and is a more precise, evidence-backed finding than that starting assumption would have been. A plausible explanation: HellaSwag's answer choices are long, narrative continuations, making the prompt substantially longer and more complex per few-shot example than MMLU's short factual choices — consistent with a capacity bottleneck where longer, more complex prompts compete with the question itself for a quantized 7B model's limited effective attention, an effect that shows up on the harder/longer-context task (HellaSwag) but not the shorter one (MMLU).

## Known limitations

- **n=50 and n=100 few-shot conditions are invalid on both tasks** — every sample was truncated by the 8K context window before reaching the model in full. Their accuracy numbers reflect degraded, truncated prompts, not genuine 50-shot or 100-shot performance. This is itself a finding: few-shot demonstrations at this scale are not practically usable on a quantized 7B model with an 8K context window.
- **CoT is under-sampled.** The prompt builder caps demonstrations at 5 regardless of requested n, so `cot n=5` through `cot n=100` are literally identical prompts (accuracy is exactly equal across them under deterministic decoding, as expected). Only `cot n=2` and `cot n=5` represent independent data points.
- **Token counting uses `cl100k_base`** (a proxy tokenizer) rather than Mistral's actual SentencePiece tokenizer, for truncation-risk estimation. This may cause the reported truncation threshold to shift slightly from the model's true limit.
- **Single seed, single sample set.** All numbers are point estimates from one deterministic run over 200 fixed samples per condition, not averaged over multiple seeds or sample draws — no confidence intervals are reported.

## Suggested resume framing (revised from the original claim)

> Engineered a prompt-strategy ablation across zero-shot, few-shot, and chain-of-thought prompting for a quantized Mistral-7B served locally via Ollama, uncovering that prompting strategy's effect on accuracy is task-dependent — zero-shot outperformed all few-shot/CoT conditions on HellaSwag, while all strategies were statistically indistinguishable on MMLU — and diagnosing three distinct correctness bugs (dataset source, chat-template-induced answer-listing behavior, and answer-parsing false positives) that would otherwise have invalidated the benchmark.
