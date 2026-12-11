# Upgrade Audit & Proposal — HoloAgent

**Date:** 2026-09-17
**Scope:** Phase 0 (technical audit) + Phase 1 upgrade proposal, per the
"Upgrade From a Hyper-Niche Holography SLM Into a Stronger Scientific AI
Model" brief. No code, data, or model changes were made to produce this
document — it is audit-only, as instructed.

---

## 0. Headline correction to the brief's premise

The brief repeatedly asks about "the model's" parameter count, tokenizer,
training data, checkpoints, and pretraining/fine-tuning/distillation
status, and frames this as a question of *upgrading an existing custom
SLM*. Having read the code, that premise doesn't match what's in the
repository:

**There is no custom-trained HoloAgent model.** HoloAgent is a
tool-orchestration system. The "AI" component is a stock, off-the-shelf,
zero-shot **`qwen2.5:7b-instruct`** served locally via Ollama
(`holoagent/orchestrator/ollama_backend.py`). It has never been
fine-tuned, distilled, or pretrained for this project — there is no
training script, no dataset for supervised fine-tuning, no LoRA/PEFT
config, and no custom checkpoint anywhere in the repo. `grep`-ing the
tree for training code turns up nothing because none exists.

Architecturally, this is deliberate, not an oversight. Per
`docs/TRD.md` §1 and `docs/PRD.md` §2-3: **the LLM is never allowed to
state a physical quantity from its own weights.** It only *selects and
sequences tool calls*; every number in an answer must come from a typed
`ToolResult` produced by deterministic Python physics code
(`holoagent/domains/holoforge/`, `holoagent/domains/waveoptics/`), and a
runtime evidence validator (`Orchestrator._validate_and_finalize`,
backed by `holoagent/eval/set_c_provenance_audit.py`) parses every draft
answer and **blocks and replaces with a fixed abstention message** any
numeric token that doesn't trace to a real tool result from that session.
This was verified live to actually fire: `qwen2.5:7b-instruct` fabricated
a Brewster-angle value unprompted during Set B adversarial testing, and
the validator caught and blocked it (`tests/test_set_b_live_grading.py`,
documented `xfail`).

**Why this matters for "upgrading" the model:** the project's own
measured weak point is *not* physics knowledge or hallucination rate on
physics facts (that's structurally excluded from the trust boundary by
design and enforced by tests) — it's **tool-selection reliability**: the
model correctly called the tool a question needed only 6/21 times
(~29%) on already-answerable Set A questions in the latest full grading
run (`docs/NEXT_STEPS.md`, `grading_results/set_a_results.jsonl`).
Training a bigger model to "know more holography" would not target this
weakness at all — the holography knowledge already lives in verified
Python, not in the LLM. The real lever is agentic tool-calling
reliability from a small local model, plus the router and provenance
infrastructure around it.

This audit proceeds using the brief's own Phase 0 question list, but the
answers reflect this corrected architecture rather than inventing a
"base model" narrative that isn't in the code.

---

## 1. Phase 0 — factual audit

| # | Question | Answer (verified against the repo/environment, not assumed) |
|---|---|---|
| 1 | Base model | `qwen2.5:7b-instruct`, pulled via Ollama, used purely as the tool-calling orchestrator. Stock Alibaba Qwen2.5-7B-Instruct weights, unmodified. `AnthropicBackend` (`holoagent/orchestrator/backend.py`) exists as an alternative hosted-API backend but is not the default and has no API key configured here. |
| 2 | Exact parameter count | 7.62B (Qwen2.5-7B's published count). Not independently re-derived from weights in this audit — stated on the upstream model card; the repo does not compute or store this itself. |
| 3 | Architecture | Standard dense decoder-only transformer (Qwen2.5 family: GQA attention, RoPE, SwiGLU). Not a HoloAgent-specific architecture — it is whatever Ollama's `qwen2.5:7b-instruct` tag ships (quantized weights, `ollama list` reports 4.7 GB, consistent with a Q4_K_M-class quantization of a 7B model). |
| 4 | Tokenizer | Qwen2.5's own BPE tokenizer (~151K vocab). Not controlled or modified by this repo. |
| 5 | Context length supported | Upstream Qwen2.5-7B-Instruct supports up to 32K tokens (128K with YaRN scaling). **`OllamaBackend.step()` does not set `num_ctx` in its request body** (`holoagent/orchestrator/ollama_backend.py:113-121`) — it relies on Ollama's own default context window for the pulled tag, which is commonly far smaller (historically 2048-4096 unless the Modelfile overrides it) and was not verified against the actual running server in this audit. **This is an audit finding, not a claim**: the effective context length in production runs here is unconfirmed and should be checked with `ollama show qwen2.5:7b-instruct` before relying on long multi-tool sessions. |
| 6 | Pretrained / fine-tuned / distilled / combination | None of these apply to this project's own work — the model is used exactly as distributed, zero-shot, via prompting + tool-calling. All "training" investment in this repo has gone into the *tool layer and provenance/validation harness*, not the model. |
| 7 | Training data | None exists — there is no SFT/RLHF/preference dataset in the repo. `holoagent/eval/questions/set_a.jsonl` (51 questions) and `set_b.jsonl` (35 questions) are **evaluation** data, mined from real HoloForge development history, not training data. |
| 8 | Training scripts/configs | None exist in the repo. No `train.py`, no PEFT/LoRA config, no Trainer setup. |
| 9 | Inference framework | Ollama (llama.cpp-based runtime) via its local REST API (`http://localhost:11434/api/chat`), called with stdlib `urllib` — no vendor SDK. |
| 10 | Hardware available (this machine, verified live) | CPU: AMD Ryzen 7 5800HS. RAM: 15.4 GB total. GPU: NVIDIA RTX 3050 Laptop, **4096 MiB VRAM**. Free disk (C:): ~75 GB at audit time. `torch` 2.6.0+cu124 reports CUDA available. |
| 11 | Current VRAM/RAM requirement | `qwen2.5:7b-instruct`'s on-disk weight size is 4.7 GB (Q4-class quant) — this exceeds what comfortably fits with headroom in the 4 GB VRAM card, so some CPU/RAM offload by Ollama is likely; the actual GPU/CPU layer split was not inspected live in this audit (would need `ollama ps` / server logs during a real request). |
| 12 | Current inference speed | **Not directly measured in this audit** — the repo doesn't record pure token/s. Indirect signal only: the full 86-question live grading run took ~16.5 hours wall-clock (including a ~14 hour sleep gap) for combined LLM + real HoloForge simulation time per question (`docs/NEXT_STEPS.md`); individual question latencies in `grading_results/progress.log` range from ~20s to ~50,600s (one outlier spanning the laptop-sleep gap), but these conflate model latency with physics-simulation latency and cannot be decomposed from the log alone. Do not treat any of this as a tokens/sec figure. |
| 13 | Checkpoints | None — no custom checkpoint exists. Only the stock Ollama blob-store copy of `qwen2.5:7b-instruct` (and the unused `qwen2.5-coder:7b`, and `nomic-embed-text` — pulled but not wired into anything in this codebase, T12 uses plain keyword search, not embeddings). |
| 14 | Evaluation benchmarks | Three sets, all real and live-tested, not synthetic: **Set A** (51 grounded questions mined from real HoloForge Part 2 history — 6 `reproduced` live this session, 15 `documented_historical`, 30 `needs_phase_2_tool`), **Set B** (35 adversarial abstention questions across 4 escalation triggers), **Set C** (automated provenance/numeric-hallucination audit, run as both an offline grader and a runtime gate on every answer). A full live run against the real model + real HoloForge exists in `grading_results/` (verified: `set_a_results.jsonl` 51 lines, `set_b_results.jsonl` 35 lines). |
| 15 | Current weaknesses (measured, not speculated) | (a) Tool-selection accuracy on answerable Set A questions: 6/21 (~29%) — the clearest, most load-bearing finding in the repo right now. (b) Router (Tier A/B/C classification) is an unimplemented stub (`holoagent/router/router.py` raises `NotImplementedError`) — `out_of_scope` abstentions are under-counted as a direct consequence. (c) A documented, live-reproduced instruction-following failure: the model answered a general-optics question (Brewster angle) unprompted after correctly stating it was out of scope in the same turn — caught by the runtime validator, not prevented by the model itself. (d) A known Set C false positive on the validator's own block message (quoting the numbers it just rejected causes it to flag itself) — noted as unfixed in `docs/NEXT_STEPS.md` item 1. (e) `num_ctx` unconfigured (see row 5). (f) Two 4-tool-call-deep orchestrator loops in the grading log took 50600s and 518s respectively — worth profiling once decomposed timing exists, per (12). |
| 16 | Model/tool interaction | `Orchestrator._answer()` runs a bounded loop (`max_steps=12`): the model sees only a system prompt + provider-neutral `Turn` history + JSON-schema tool specs; each backend (`OllamaBackend`, `AnthropicBackend`) translates that into its own wire format. Tool calls execute against `holoagent/tools/registry.py`, results are recorded to a SQLite-backed `ProvenanceStore` with parent/child run-id chaining, and every draft final answer is re-checked against the full provenance chain before being returned. A failed/erroring/missing tool call escalates gracefully (a fixed bug this session per the README) rather than crashing the loop. |
| 17 | Implemented vs. planned | **Implemented:** all 12 HoloForge tools (T1-T12, Milestone 2, each honestly rescoped against real HoloForge capability — see `docs/tool_coverage_matrix.md`), the plugin domain architecture (Milestone 3), a second `waveoptics` domain with 17 tools across Milestones 4-6 (propagation, imaging/PSF-OTF, noise, two phase-retrieval algorithms — all validated against closed-form analytic references, not just "runs without erroring"), the runtime evidence-validator gate, and real Set A/B/C grading. **Not implemented:** the router (Tier A/B/C), 2D fields anywhere in `waveoptics` (1D-only throughout, by explicit convention), coherence theory, and Milestones 7-8 (a "full research agent" — explicitly described in the repo's own docs as multi-month scope, not attempted). |

**Test suite state (verified live in this audit):** `pytest` fast suite
(no live HoloForge/Ollama dependency): **145 passed, 27 deselected**
(the 27 are `slow`-marked and require a live HoloForge checkout +
running Ollama server — not run in this audit to avoid a multi-hour,
side-effecting invocation without being asked).

---

## 2. Phase 1 — identity check

The repo's own PRD/TRD already define the Tier A (grounded simulation)
/ Tier B (grounded literature) / Tier C (out-of-scope, routed out
honestly) split the brief asks for in Phase 1, and the "never-do list"
(PRD §3.4) already encodes the scientific-reasoning discipline the brief
describes (no fabricated numbers, no silent defaults, validity flags
never suppressed, no reproducibility claims without a run record). This
identity is sound and doesn't need re-deriving — it needs the
implementation gaps in §1 (router, tool-selection reliability) closed
so the identity is actually enforced end-to-end rather than partially.

---

## 3. Phase 2 — recommended upgrade path (evidence-based)

Given §1's findings, here is how the brief's ten candidate paths map
onto actual evidence in this repo:

**Recommended, in priority order:**

1. **Keep the tool-augmented architecture. Do not pretrain or broadly
   fine-tune for domain knowledge.** The measured failure mode (29%
   tool-selection accuracy) is an agentic-reliability problem, not a
   knowledge problem — the physics is already correct-by-construction
   in the tool layer. Training the LLM on holography facts would not
   move this number.
2. **Close the cheap, already-identified gaps first** (`docs/NEXT_STEPS.md`
   items 1-4): fix the Set C false positive on validator-block messages,
   audit/relabel the 30 `needs_phase_2_tool` Set A questions against the
   now-complete tool registry, tighten tool `description` fields and the
   system prompt specifically for the tools that were missed, and build
   the router. None of this touches the model and all of it is testable
   against the existing live suite. This is the highest-ROI, lowest-risk
   next step and should happen before any model change, so a future
   model swap can be measured against a clean baseline.
3. **Verify and fix `num_ctx`** (§1 row 5) before touching anything else
   — an unconfigured, possibly too-small context window could itself be
   silently truncating tool schemas or history in longer sessions and
   would confound any model-upgrade comparison.
4. **Evidence-gated local model upgrade** (TRD's own Phase 3/4 idea,
   now justified with real data): once (2)-(3) are done, re-run Set A/B
   and see whether 29% is a model-capability ceiling or a
   prompt/schema-engineering gap. If it persists, evaluate a modestly
   larger *dense* instruct model that still fits this specific hardware
   (4 GB VRAM, 15.4 GB RAM, ~75 GB free disk) — e.g. a Qwen2.5-14B-class
   model at 4-bit (~9 GB) — purely on measured Set A tool-selection
   accuracy, not on any assumption that "bigger is better." The TRD's
   own Phase 2/3 picks (DeepSeek-V4-Flash 284B, GLM-5.2 753B, or Kimi
   K3) are not feasible on this hardware and were already correctly
   ruled out in the README/TRD — this audit confirms that with live
   numbers (75 GB free disk, nowhere near the 500 GB the TRD's model
   table assumed).
5. **If (4) still underperforms: a targeted SFT/LoRA fine-tune on
   harvested tool-call traces** — this is literally the TRD's own Phase
   4 idea, and it is now well-justified because there's a real, specific,
   measured gap to close (tool selection) rather than a vague "make it
   smarter" goal. The repo already has the harness to generate this data:
   run Set A/B through `AnthropicBackend` (already implemented, unused
   by default) or another stronger reference model, harvest its correct
   tool-call decisions as (query, tool_calls) pairs, and fine-tune only
   the 7B model's tool-calling behavior on that — not physics facts, not
   general chat. This is a narrow, cheap fine-tune, not a broad
   retraining effort.
6. **Not recommended without further evidence:** full pretraining from
   scratch (no justification — this is not a data or capacity problem),
   broad distillation of general physics knowledge (the architecture
   deliberately keeps physics knowledge out of the model's trust
   boundary — distilling it back in would undermine R1/the never-do
   list), and embedding-based RAG for T12 (the corpus is ~750 lines
   across ~10 files; plain keyword search already gives exact,
   unparaphrased, verbatim citations, and this was an explicit, reasoned
   design decision in Milestone 2, not an oversight).

---

## 4. Phases 3-9 — deferred, per the brief's own "first task" instruction

The brief's Phase 3 (training corpus), Phase 4 (research workflow),
Phase 5 (tool-system hardening), Phase 6 (controlled expansion), Phase 7
(evaluation suite), and Phase 8 (scaling plan) are all downstream of the
Phase 2 decision above, and the brief's own "Phase 9 implementation
rules" and "First task" section are explicit that code/data/model
changes should not start until this audit is reviewed. Given §3's
conclusion — the real next steps are prompt/schema engineering, the
router, and a Set-C bugfix, none of which involve a new model or new
training data — Phases 3, 4, and 8 (corpus-building, research-workflow
training, and a from-scratch scaling plan) would be premature to start
now; they'd be solving a problem the evidence doesn't show HoloAgent
currently has.

**Concrete, scoped next milestones, in order, each independently
testable against the existing live suite:**

1. Fix Set C's false positive on its own block-message text (`docs/NEXT_STEPS.md` #1).
2. Relabel the 30 `needs_phase_2_tool` Set A questions against the now-complete registry (#2).
3. Tighten tool descriptions / system prompt for the tools implicated in the 15/21 misses; re-run Set A live and measure the delta (#3).
4. Implement the router (Tier A/B/C) — closes the `out_of_scope` under-count and is a prerequisite for Phase 6-style domain expansion (#4).
5. Verify/set `num_ctx` explicitly in `OllamaBackend`.
6. Only then: re-measure Set A tool-selection accuracy and decide, with real numbers, whether a local-model upgrade (§3.4) is actually warranted.

**Risks:** the largest risk is exactly the one the project's own README
already flags about itself — "the known pattern of generating projects
faster than finishing them" — and the brief's Phase 3-8 scope is large
enough to fall into that pattern again if started before the cheap,
already-identified fixes above are closed out.
