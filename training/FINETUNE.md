# Fine-tuning runbook

Everything up to "the GPU step" is built and verified on this machine. The GPU
step itself has not been run anywhere — there is no trained adapter and no
fine-tuned model yet. This is the exact sequence to run it.

## What's already true (verified here, not on the GPU box)

- **Dataset**: `training/data/{train,eval}.jsonl`, 1,220 / 350 examples, every
  one passing `training/verify.py` and the leak checks against Set A/B.
  `manifest.json`: `train_sha256=07e7432b...`, `eval_sha256=d6838d67...`,
  `tool_schema_hash=ea34c831...` — if regenerating on the GPU box gives
  different hashes, the tool registry or HoloForge checkout differs from this
  machine's; stop and find out why before training on it.
- **Tokenization + masking** (`training/prepare_sft.py`): tested against the
  real `Qwen/Qwen2.5-7B-Instruct` tokenizer (`tests/test_training_sft.py`,
  7 tests). At `--max-len 8192` (matching `OllamaBackend`'s own `num_ctx`), all
  1,220/350 examples fit — sequence lengths run 4,896–6,023 tokens, because the
  system prompt + all 13 tool schemas alone cost ~4,850 tokens on *every*
  example (a real, if inefficient, fact about the production prompt — this
  trains on exactly what production shows the model, deliberately).
- **Baseline to beat**: `training/results/stock_qwen2.5-7b.summary.json` —
  stock `qwen2.5:7b-instruct`, next-step accuracy **172/457 = 37.6%**. Worst:
  `ask` (guessing instead of asking, 12/86 = 14%), `literature_fit` (0/50),
  every `recover_*` family (~0%). This is what a fine-tune needs to move, and
  by how much, to be worth keeping.

## Not verified: everything below this line

`training/train_lora.py` and `training/merge_and_export.py` are written
against documented `transformers`/`peft`/`bitsandbytes` behavior and have
**not been run** — this machine's GPU is 4GB. Read them before running them.

## 1. GPU box requirements

- Linux (`bitsandbytes` has no reliable Windows wheel).
- One GPU, **24GB VRAM recommended** (L4, A10, RTX 3090/4090, A100).
  16GB (T4) may work with gradient checkpointing but is untested — the long
  ~5,000-token sequences (mostly the fixed system+tools preamble) are the
  real memory driver, not model size.
- CUDA-enabled PyTorch, internet access (downloads the base model, ~15GB).

## 2. Setup

```bash
git clone <this repo> && cd holoagent   # or copy the checked-out tree
pip install -e ".[train]"
```

Also need a HoloForge checkout reachable via `HOLOFORGE_CODE_PATH` (same as
everywhere else in this project) — `prepare_sft.py` reads the real tool
registry and the digitized literature CSVs through it.

## 3. Rebuild and re-verify the dataset on the GPU box

```bash
python -m training.build_dataset
```

Compare `training/data/manifest.json`'s hashes to the ones above. Refuses to
write anything if verification fails, same as it did here.

## 4. Tokenize + mask

```bash
python -m training.prepare_sft --out training/sft
```

CPU-only, a minute or two. Prints per-split sequence-length stats and drop
counts (should be 0 drops at the default `--max-len 8192`).

## 5. Train

```bash
python -m training.train_lora --data training/sft --out training/adapter
```

Defaults: rank-16 LoRA, 3 epochs, effective batch size 16 (`--batch-size 1
--grad-accum 16`), lr 2e-4, bf16, gradient checkpointing, evaluates every 50
steps, keeps the best checkpoint by eval loss. ~1,220 train examples / batch
16 × 3 epochs ≈ 230 optimizer steps.

**Time and cost are genuinely not known** — nothing like this has run on real
hardware yet. Before committing to a full run: do a short smoke test first
(e.g. `--epochs 0.1`) to confirm it doesn't OOM and to see real seconds/step,
then extrapolate. Do not trust a time/cost estimate that wasn't measured this
way, including any estimate given in conversation before this file existed.

Saves only the LoRA adapter (small) to `training/adapter/adapter/`, plus
`run_config.json` for provenance.

## 6. Merge and convert to something Ollama can serve

```bash
python -m training.merge_and_export --adapter training/adapter/adapter --out training/merged
bash training/to_gguf.sh training/merged training/holoagent-qwen2.5-7b.gguf
ollama create holoagent-qwen2.5-7b -f training/Modelfile
```

## 7. Measure it — the step that decides whether any of this was worth it

```bash
OLLAMA_MODEL=holoagent-qwen2.5-7b python -m training.eval_next_step \
    --out training/results/finetuned.jsonl --model holoagent-qwen2.5-7b
```

Same held-out `eval.jsonl`, same scorer, same production prompt and tools —
a fair comparison against the recorded baseline (172/457 = 37.6%). Read the
`by_family` and `safety` breakdowns, not just `overall.rate`: a model that
raises the overall number while still fabricating `xs`/`ys` has not fixed the
thing this was for.

**Before treating it as the new default**: this next-step eval is synthetic
and templated (see `training/README.md`'s "Limits"). Re-run the real Set A/B
suite (`scripts/run_full_grading.py`) against it too, and compare against the
existing recorded baselines in `grading_results/` before changing
`OLLAMA_MODEL` in any deployed config. Improving on synthetic next-step
accuracy while regressing on Set A/B would be a real, not hypothetical,
failure mode — measure both before deciding.
