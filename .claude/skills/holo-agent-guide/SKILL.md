---
name: holo-agent-guide
description: Set up, run and test Holo-Agent (self-hosted reasoning agent around the HoloForge Part 2 twin, plus its own model training and vision tools). Use before changing code in this repo or running its training pipeline.
---

# Holo-Agent: working guide

## What it is

A twin-in-the-loop reasoning agent for computational holography. It wraps the HoloForge Part 2 differentiable model as tools, so every number in an answer comes from a tool call, not model recall. Orchestration runs on a local model through Ollama; no hosted API key is used.

It also has:
- `holoagent/lm/`: its own small-model pipeline (tokenizer, resumable ingest into token shards, a Llama-architecture model sized for a 4 GB GPU, a resumable trainer, a portable model folder for an external drive).
- `holoagent/domains/vision/`: 2D image tools and a small learned model for replay parameters.

## State

Phase 1 gate met (real self-hosted model drives the tool loop end to end). The training pipeline is built and tested; the 1 GB laptop trial has not been run on his machine yet. Default branch is `master`; recent work was pushed straight to it.

## Setup

```bash
pip install -e ".[dev]"
```

Anything beyond the fast suite needs a HoloForge Part 2 checkout with its requirements in the same environment:

```bash
pip install -r <HoloForge>/part2/code/requirements.txt
export HOLOFORGE_CODE_PATH=<HoloForge>/part2/code     # default is a Windows path on his laptop
```

## Tests

```bash
pytest              # fast suite, no compute
pytest -m slow      # real HoloForge simulations and a real local model, about 10 minutes
```

The live model test needs `ollama serve` and `ollama pull qwen2.5:7b-instruct`; it skips itself if no server answers on `localhost:11434`.

## Own-model pipeline

```bash
python -m holoagent.lm trial --self-test            # every stage, no data
python -m holoagent.lm plan --corpus-gb 250         # time and size projection
python -m holoagent.lm trial --source papers=<folder> --work <drive>/trial --gpu rtx3050-laptop-4gb
```

The full plan and timeline: `docs/LM_AND_VISION_PLAN.md`; next steps: `docs/NEXT_STEPS.md`.

## Rules for this repo

- His laptop GPU is an RTX 3050 with 4 GB of VRAM. Do not propose models or batch sizes that need more.
- The core (`orchestrator/`, `tools/`, `provenance/`, `eval/`) must not import from `domains/`. Domain code goes in a plugin package under `domains/`.
- `domains/holoforge/adapter.py` is the only place that imports HoloForge.
- An answer that is not backed by tool calls must fail the evidence validator; do not loosen it to make a test pass.

## Related repos

The index of all of Chaitanya's repos, with what each does and how they connect, is at https://github.com/ultramagnus23/ultramagnus23/blob/main/.claude/skills/ultramagnus23-repos/SKILL.md.

Last checked: 16 Dec 2026. If a command here fails, trust the README and CI over this file, then fix this file in the same PR.
