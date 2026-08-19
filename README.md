# Mistral-7B Evaluation & Ablation Pipeline (CPU, via Ollama)

End-to-end pipeline for serving Mistral-7B locally with Ollama, running
prompt-strategy ablations (zero-shot / few-shot / chain-of-thought),
profiling inference latency (TTFT / TPOT, P95), and benchmarking on
HellaSwag and MMLU via `lm-eval-harness`.

## Key finding

Ran a 13-condition prompt-strategy ablation (zero-shot / few-shot / CoT) on
a quantized Mistral-7B across HellaSwag and MMLU. **Prompting strategy's
effect on accuracy is task-dependent, not a general property of the
model**: zero-shot outperformed every few-shot and CoT condition on
HellaSwag, while all strategies were statistically indistinguishable on
MMLU. Full writeup, methodology, and three real bugs found along the way
(including a chat-template artifact that produced a misleadingly perfect
100% accuracy result before being caught and fixed) are in
[RESULTS.md](RESULTS.md).

![HellaSwag scaling](results/scaling_curve_hellaswag.png)
![MMLU scaling](results/scaling_curve_mmlu.png)

## What this measures

1. **Output guardrails** — deterministic decoding, JSON-schema validation, stop-sequence enforcement, retry-on-violation.
2. **Prompt-strategy ablation** — accuracy of zero-shot vs. few-shot (configurable shot count) vs. chain-of-thought, on a task of your choice.
3. **Latency profiling** — TTFT (time-to-first-token) and TPOT (time-per-output-token), P50/P95/P99, across repeated calls.
4. **Standardized benchmarking** — HellaSwag and MMLU accuracy via `lm-eval-harness`, hitting Ollama's OpenAI-compatible endpoint.
5. **Scaling analysis** — accuracy delta as few-shot count `n` increases, to find where the model's context/attention capacity breaks down.

---

## 1. Setup

### Install Ollama

**macOS**
```bash
brew install ollama
# or download from https://ollama.com/download
```

**Linux**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows**
Download the installer from https://ollama.com/download — it installs a background service and a CLI (`ollama`) usable from PowerShell.

### Pull the model

```bash
ollama serve &          # start the server (skip if it's already running as a service)
ollama pull mistral:7b-instruct-q4_K_M
```

`Q4_K_M` is the right default for CPU: ~4.4GB, best speed/quality tradeoff at 4-bit. If you have 16GB+ RAM and want higher fidelity, `q5_K_M` also runs on CPU but ~30-40% slower.

### Python environment

```bash
cd mistral-eval-pipeline
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Sanity check

```bash
curl http://localhost:11434/api/tags
```
You should see `mistral:7b-instruct-q4_K_M` listed.

---

## 2. Project layout

```
mistral-eval-pipeline/
  src/
    ollama_client.py       # low-level client: streaming, determinism, TTFT/TPOT capture
    guardrails.py          # schema validation, stop-sequence enforcement, retries
    prompt_strategies.py   # zero-shot / few-shot / CoT prompt construction
    latency_profiler.py    # repeated-call profiling + percentile stats
    run_ablation.py        # orchestrates the full ablation grid -> CSV
  configs/
    tasks.yaml             # eval task definitions (dataset paths, answer keys)
    lm_eval_ollama.yaml    # lm-eval-harness model config for Ollama
  data/
    hellaswag_shot_pool.jsonl   # pool of labeled examples for few-shot construction
  scripts/
    run_lm_eval_hellaswag.sh
    run_lm_eval_mmlu.sh
  analysis/
    plot_scaling.py        # plots accuracy delta vs. n
  results/                 # all run outputs land here (CSV/JSON)
```

---

## 3. Running the ablation study (custom, not lm-eval-harness)

This answers: *"does few-shot scale, and where does it break?"*

```bash
python -m src.run_ablation \
  --model mistral:7b-instruct-q4_K_M \
  --task hellaswag \
  --strategies zero_shot,few_shot,cot \
  --few-shot-n 2,5,10,25,50,100 \
  --n-samples 200 \
  --out results/ablation_hellaswag.csv
```

- `--few-shot-n` sweeps shot count. At n=100 you are likely near/over Mistral-7B's 8K context window depending on example length — the script will log truncation events rather than fail silently, which is itself part of the "capacity bottleneck" story.
- `--n-samples` is the number of test items evaluated per condition (keep this small, e.g. 50-100, while iterating on CPU; a 200-sample x 6-shot-value x 3-strategy grid will take a while single-threaded on CPU — see the throughput note below).

Output CSV columns: `strategy, few_shot_n, n_samples, accuracy, avg_ttft_ms, p95_ttft_ms, avg_tpot_ms, p95_tpot_ms, truncated_count`.

## 4. Running latency profiling standalone

```bash
python -m src.latency_profiler \
  --model mistral:7b-instruct-q4_K_M \
  --prompt-file configs/sample_prompt.txt \
  --n-runs 30 \
  --out results/latency_profile.json
```

Reports P50/P95/P99 for TTFT and TPOT over `n-runs` repeated calls.

## 5. Running standardized benchmarks (lm-eval-harness) — ⚠️ known limitation

Ollama's OpenAI-compatible endpoint does **not** return real `logprobs`
(open issue: https://github.com/ollama/ollama/issues/16117). `lm-eval-harness`'s
default HellaSwag and MMLU tasks score via loglikelihood comparison across
candidate endings, which requires those logprobs — so they cannot produce
real numbers against Ollama right now, regardless of config. No amount of
`--model_args` tuning fixes this; it's a gap in what Ollama's API returns.

**Use `run_ablation.py` (Section 3/6 below) as your actual benchmark
instead** — it scores via direct generation (ask the model to output a
letter, parse it), which Ollama supports fine, and is what the rest of
this pipeline is built around anyway. Just be precise in any writeup that
your numbers are *generation-based accuracy*, not the classic
loglikelihood-ranked accuracy `lm-eval-harness` normally reports — a
legitimate, increasingly common eval methodology for instruction-tuned
models, but a different one worth naming explicitly.

If you specifically need official loglikelihood-based lm-eval-harness
numbers later, that requires swapping the backend to `llama.cpp`'s server
for that step (it has real OpenAI-compatible logprobs support) — a
separate, heavier setup not covered by the scripts here.

## 6. Running the full benchmark via run_ablation.py (both tasks)

## 6. Plotting the scaling curve

```bash
python analysis/plot_scaling.py --csv results/ablation_hellaswag.csv --out results/scaling_curve.png
```

---

## CPU throughput expectations

On a modern laptop CPU (8+ cores, AVX2), expect roughly 5-15 tokens/sec for Mistral-7B-Q4 depending on core count and RAM bandwidth. That means:
- TTFT: ~200ms-2s depending on prompt length (long few-shot prompts cost more prefill time — this is exactly the tradeoff the ablation is measuring).
- A 200-sample eval with short completions (HellaSwag is single-token-ish via loglikelihood scoring, so it's fast) takes minutes; MMLU with longer generations takes much longer.

If this is too slow for iteration, drop to `mistral:7b-instruct-q4_0` (faster, slightly lower quality) or reduce `--n-samples`/`--limit` while developing, then run the full sweep as a background/overnight job.
