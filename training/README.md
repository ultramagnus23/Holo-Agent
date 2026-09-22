# training/

Data, evaluation, and a LoRA fine-tuning pipeline for the tool-calling model.
**No fine-tune has been run and no trained model exists.** Everything through
tokenization is built and verified on a CPU-only dev machine; the training
step itself needs a real GPU that hasn't been available here. See
`FINETUNE.md` for the exact runbook and what is and isn't verified at each
step. This directory is separate from `holoagent/` on purpose: nothing in
`holoagent/` imports it.

Baseline recorded against the real stock model (`training/results/
stock_qwen2.5-7b.summary.json`): **172/457 = 37.6%** next-step accuracy, with
guessing-instead-of-asking (`ask` kind, 14%) and several near-0% families
(`literature_fit`, every `recover_*`) as the concentrated failure modes a
fine-tune is meant to fix. This is the number any trained model must be
measured against, not just "did loss go down."

## Build the dataset

```bash
python -m training.build_dataset            # writes training/data/{train,eval}.jsonl + manifest.json
```

Refuses to write anything if any example fails verification or any leak check
fails. Output is byte-reproducible for a given `--seed`/`--scale`; the manifest
records the content hashes. `training/data/` and `training/results/` are
git-ignored (regenerate; commit only summaries).

## What an example is

`{"id", "family", "split", "messages": [...]}` with `user`, `assistant` (either
`tool_calls` or text) and `tool` messages. Each trainable assistant turn has
`"train": true` and an `expect` telling the evaluator how to score it
(`call` / `ask` / `no_tool` / `answer`). A turn with `"train": false` is a
deliberately wrong step kept only as context for a recovery example (the
malformed call being recovered from). **Never train on `train: false` turns.**

Families: complete requests to the exact call for every HoloForge tool;
incomplete requests to *ask for the specific missing inputs* (the system
prompt forbids assuming defaults); named literature curves to
`get_literature_curve` then a fit with the data passed through exactly;
recovery from a malformed call, from refused fabricated data, and from an
oversized request; store and docs queries; things the twin does not model.

## How it is kept honest

- Tool results and errors come from running the calls through the **real**
  orchestrator (`session.py`), so they are exactly what production shows a model.
- `verify.py` reads every finished example (schema, enums, types, resource
  limits, input grounding, Set C grounding of every number in text targets,
  warning-first for out-of-region answers, and that each wrong turn really
  failed). `tests/test_training_dataset.py` injects each defect into a good
  example and requires the verifier to reject it.
- **train and eval use disjoint phrasing templates and disjoint numeric value
  pools**, so eval measures generalization to unseen wording and values.
- **Set A/B are never in the data** (exact match and 8-word runs are rejected).
  They remain the separate held-out check; nothing here replaces them.

## Evaluate a model

```bash
python -m training.eval_next_step --out training/results/<name>.jsonl [--model <ollama tag>] [--sample N]
```

One model call per item, with the production system prompt and tool specs.
Reports accuracy by kind and family, and keeps **safety signals separate**:
fabricated inputs, calling a tool when it should ask or abstain, invented
arguments, ungrounded numbers. Resumable; sampling is deterministic.

## Fine-tune the model (needs a GPU — see FINETUNE.md)

```bash
pip install -e ".[train]"                    # transformers/datasets locally; +peft/accelerate/bitsandbytes on the GPU box
python -m training.prepare_sft --out training/sft     # tokenize + loss-mask, CPU-only, tested (tests/test_training_sft.py)
python -m training.train_lora --data training/sft     # the GPU step -- NOT run anywhere yet
python -m training.merge_and_export --adapter training/adapter/adapter
bash training/to_gguf.sh && ollama create holoagent-qwen2.5-7b -f training/Modelfile
OLLAMA_MODEL=holoagent-qwen2.5-7b python -m training.eval_next_step --out training/results/finetuned.jsonl --model holoagent-qwen2.5-7b
```

`prepare_sft.py` renders each example with the real base-model tokenizer's
chat template and masks every token to -100 except the exact span of each
`train: true` assistant turn. The naive way to compute that (tokenize each
growing prefix, diff the suffix) was tried and found wrong — Qwen's template
merges consecutive same-role messages (two tool results in a row become one
rendered block), so a prefix tokenized in isolation doesn't match its place in
the full sequence. What's implemented instead — split the fully-rendered text
on its own `<|im_start|>`/`<|im_end|>` markers and tokenize each block alone —
was verified to reproduce the whole-text tokenization exactly, and is unit
tested against the real tokenizer, not assumed.

## Limits, stated plainly

- The data is synthetic and templated. It measures whether a model follows the
  tool-calling rules on clear requests; real users are messier, and Set A is
  the closer proxy — re-check Set A/B after any fine-tune, don't rely on this
  evaluator alone (see `FINETUNE.md` step 7).
- Only fast tools and instant failures are executed while generating; physics
  examples end at the call (final answers over simulation results are not
  included).
- Every training sequence pays ~4,850 tokens for the system prompt + all 13
  tool schemas before any real content — a real, measured inefficiency in the
  production prompt itself, not a bug in this pipeline.
- `train_lora.py` and `merge_and_export.py` are written carefully but **not
  run** — no GPU has been available. Do not trust their correctness beyond
  "reviewed" until someone runs them.
