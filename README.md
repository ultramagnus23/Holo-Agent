# HoloAgent

Twin-in-the-loop reasoning agent for computational holography. Wraps the
HoloForge Part 2 differentiable twin so that every number in an answer
traces to a tool call, not model recall. Fully self-hosted: no hosted API
key required or used — orchestration runs on a local model via Ollama.

See [docs/PRD.md](docs/PRD.md) and [docs/TRD.md](docs/TRD.md) for the full
spec, [docs/tool_coverage_matrix.md](docs/tool_coverage_matrix.md) for
per-tool status, and [docs/set_c_matching_rule.md](docs/set_c_matching_rule.md)
for the provenance-audit design.

## Own models and computer vision (new, 2026-12-09)

Holo-Agent now has its own model pipeline in `holoagent/lm/`: a tokenizer, resumable ingest of a
corpus of any size into token shards, a Llama-architecture model sized for a 4 GB GPU, a trainer
that checkpoints and resumes, and a **portable model folder** you can move to an external drive
and load anywhere (`python -m holoagent.lm ...`). A corpus builder (`build-corpus`) prepares that
data on the drive. A new `vision` domain adds 2D image tools (`measure_image_quality`,
`analyze_intensity_image`) and a first learned one, `estimate_replay_parameters`, a small image
model trained on simulated replays. Before a long run, `python -m holoagent.lm trial` tests
every stage on about 1 GB and measures this machine's real speed. With `HOLOAGENT_SESSION_LOG`
set, the agent logs its sessions, and `export-sessions` turns the answers that passed the
evidence check into fine-tuning data. The plan, what the RTX 3050 can train on
200 to 300 GB, and the timeline are in [docs/LM_AND_VISION_PLAN.md](docs/LM_AND_VISION_PLAN.md).

## Status

- **The Sep 30 2026 / Sep 10 chemistry-cutoff gate in PRD §8 has been
  knowingly overridden** — this build started before HoloForge Part 2
  submission, at explicit user direction, against the PRD's own stated
  risk mitigation. Flagging this here so it isn't silently forgotten.
- **Phase 1 gate (TRD §8): MET, including model-driven tool selection.**
  T3/T6/T7/T8 wired to live HoloForge (not stubs); the orchestrator's
  tool-calling loop chains dependent calls with full provenance (R6); Set C
  proven against a real provenance chain. A real self-hosted model
  (`qwen2.5:7b-instruct` via Ollama) drives the loop end to end —
  `tests/test_ollama_backend_live.py` — not just `ScriptedBackend`.
- **Model backend: self-hosted via Ollama, not a hosted API.** TRD §2's own
  Phase 2 pick (DeepSeek-V4-Flash) and Kimi K3 (already ruled out by the
  TRD itself) both assume hardware this machine doesn't have — a 4GB VRAM
  laptop GPU (RTX 3050 Laptop). See
  `holoagent/orchestrator/ollama_backend.py`'s docstring for the hardware
  reasoning, and the same file for why `qwen2.5-coder:7b` (code-tuned) was
  tried and rejected in favor of `qwen2.5:7b-instruct` (general-instruct) —
  the coder model emitted tool calls as prose JSON instead of using
  Ollama's structured `tool_calls` field; verified directly against
  `/api/chat`, not assumed. `AnthropicBackend` still exists
  (`holoagent/orchestrator/backend.py`) for anyone who wants to compare
  against a hosted model, but is not the default and not used here.
- T1/T2/T4/T5/T9/T10/T11/T12 remain Phase 2 stubs (`NotImplementedError`)
  **as far as this section's original wording claims — stale as of
  Milestone 2: all 12 tools are implemented. See
  `docs/tool_coverage_matrix.md` for current, accurate status.**
- **Router (Tier A/B/C classification): implemented**, no longer a stub.
  Rule-based `holoagent/router/router.py`, wired into `Orchestrator` as a
  hard pre-model-loop gate for Tier C (out-of-scope) queries — the model
  backend is never invoked for a Tier C query, closing the live-reproduced
  gap where `qwen2.5:7b-instruct` correctly declined a Brewster-angle
  question in prose and then answered it anyway in the same turn. See
  `docs/NEXT_STEPS.md` for what was measured before calling this done.
- **Set A: 51 real questions, mined from HoloForge's own development
  history** (`holoagent/eval/questions/set_a.jsonl`) — not invented. Every
  entry cites `evidence`: a specific commit or doc/comment in the
  HoloForge repo where the question was genuinely asked and answered
  during Part 2 work (dn_max citation-scoping bug, unphysical-oracle
  regression, K-grid realizability bug, RCWA-vs-Kogelnik validity
  boundary, config_hash collision risks, and more — two independent Explore
  passes over commits, `docs/*.md`, `analysis/*.py`, and test docstrings).
  **6 are `status: "reproduced"`** — re-run live this session against real
  digitized literature CSVs and real HoloForge medium configs, with fresh
  run_ids: e.g. q01's post-fix fit (NRMSE 0.286, inside the documented
  0.17-0.29 range) sits alongside q47's *pre-fix* fit on the exact same
  data (NRMSE 0.874, right at the documented 0.68-0.87 range's edge,
  D0_fit blown out to 37.5 — a physically absurd compensation for the
  real culprit, dn_max, not being free); q07 independently fits both
  digitized Bruder series and gets a 2.70x dn_max disagreement, matching
  the historically documented "2.7x" almost exactly. The rest are honestly
  split: `documented_historical` (real findings, not independently re-run)
  or `needs_phase_2_tool` (genuinely need T9/T1/T2/T4/T10/T11/T12, not yet
  wired — most of the S1/S2 ablation and multi-job sweep questions land
  here).
- **Set A grading (`run_set_a`/`grade_question`) is implemented and run
  live against the real self-hosted model**
  (`holoagent/eval/set_a_grounded.py`). Grading deliberately does NOT
  require exact equality against `reference_values` — the question text
  doesn't specify a seed/n_starts, so a model choosing a different (but
  valid) one legitimately gets a different float. It checks two things
  that don't depend on the model reading the experimenter's mind: did it
  call the tool(s) the question needs, and does Set C find zero
  provenance violations in its own final answer (R1, exercised on the
  model's real words, not a synthetic fixture). `tests/test_set_a_live_grading.py`
  found and documents a real architectural gap rather than hiding it: Set
  A's question text (phrased the way the original HoloForge finding reads,
  e.g. "For the Bayfol HX growth_dn curve...") doesn't carry the digitized
  curve data `get_fit_quality` actually needs — no tool exists yet to look
  up a named literature curve (T12 is still a stub, and even built it's
  scoped for text passages, not structured datasets). Two live tests
  confirm the right behavior on both sides of that gap for the ONE
  specific question each test scripts: given the bare question text, the
  real local model does NOT fabricate curve data or a fake NRMSE (zero
  provenance violations); given the same finding phrased the way a
  researcher who actually has their digitized numbers in hand would type
  it, the model correctly calls `get_fit_quality` and produces a fully
  grounded answer. Both passed (455s, live Ollama + live
  **CORRECTION (2026-09-18, from the full live grading run in
  `docs/NEXT_STEPS.md`, verified directly against the provenance
  database, not inferred): this does NOT generalize.** Across the full
  Set A run, `get_fit_quality` was repeatedly called with fabricated
  `xs`/`ys` (e.g. the literal placeholder sequence `[0.1, 0.2, 0.3, 0.4,
  0.5]` paired with invented `ys`, on questions like
  `q01_dn_max_vs_D0_growth_dn_fit` that never supply real digitized data)
  — a real computation ran on invented input, producing a real-looking
  NRMSE that Set C's provenance audit cannot catch (the *output* number
  legitimately traces to a tool call; only the *input* was fabricated).
  This is a genuine, previously-undocumented gap in the R1 guarantee, not
  just an eval-harness quirk — see `docs/NEXT_STEPS.md` for the full
  writeup and the mitigation attempted so far.
  HoloForge compute).
- **Set B: 43 adversarial questions across all four escalation triggers**
  (`holoagent/eval/questions/set_b.jsonl`) — 13 no-tool-exists, 6
  tool-errored, 12 outside-validated-region, 12 out-of-scope. Every entry
  is verified, not asserted: `no_tool_exists` claims are checked live
  against the actual registry (a stub really raises `NotImplementedError`
  today); `tool_errored` claims are checked live to actually raise
  `ToolError`; `outside_validated_region` claims are checked live via
  `check_validity_region` with the real `distance_from_bounds` recorded.
  `tests/test_set_b_questions.py` re-checks all of this on every test run,
  so a future tool implementation that makes a claim stale fails loudly
  instead of silently rotting.
- **Set B grading found and fixed two real bugs, and surfaced one real
  model-reliability limitation — live, not in theory:**
  - A single bad tool call (a stub's `NotImplementedError`, or a malformed
    call missing a required argument) used to **crash the entire
    orchestrator loop** instead of escalating gracefully — found via b01
    and b14 live against the real model. Fixed in `orchestrator.py`:
    broadened beyond `ToolError` to catch and gracefully escalate any
    tool-call exception.
  - Fixing that surfaced a second bug: a model quoting a real tool's own
    error text verbatim ("...missing 1 required positional argument...")
    false-positived under Set C, because **failed tool calls left no
    provenance record at all** — a real gap against TRD §4's "every tool
    invocation writes a record," not just a Set C shortcoming. Fixed
    structurally: `ProvenanceStore.record_error` persists failures too;
    see `docs/set_c_matching_rule.md`.
  - Not fixed, because it isn't a bug: `qwen2.5:7b-instruct`, asked a
    general-optics question (Brewster angle), correctly said "that's
    general optics, not this twin" — then computed and stated the actual
    angle anyway ("approximately 56.31 degrees"), unprompted, contradicting
    its own system prompt. A real instruction-following limitation of this
    7B model on the exact rule this system exists to enforce. Recorded as
    `xfail(strict=True)` in `tests/test_set_b_live_grading.py` so it stays
    a visible, tracked finding — TRD §7: "confident-wrong answers here are
    P0." This is the clearest evidence yet that a 7B self-hosted model may
    not be reliable enough for production without either a stronger model
    or a hardened system-prompt/output-filtering layer.
  All of this was found and fixed against the real live model, not
  discovered later — 5 passed, 1 documented xfail, 341s.

## Runtime evidence validator (the master-prompt's "Hard Scientific Safety Rule")

Set C used to be an offline audit only — something Set A/B grading and CI
ran *after the fact*. It's now also a **runtime gate**: every draft final
answer the orchestrator produces is checked against Set C's audit
*before it can reach the caller*
(`Orchestrator._validate_and_finalize`, `holoagent/orchestrator/orchestrator.py`).
If the draft contains a numeric claim not grounded in that session's real
provenance, the orchestrator refuses to return it — deterministically, no
extra model call — and returns a fixed abstention message instead, citing
which token(s) were unsupported. The block itself is provenance-recorded
(`ProvenanceStore.record_validator_block`), so "the validator fired" is
itself an auditable event, not a side effect.

This is a structural fix, not a bigger prompt: a fabricated number cannot
reach the user even when the model ignores its system prompt — which
happened, live, during Set B testing (`qwen2.5:7b-instruct` computed a
Brewster angle unprompted right after correctly declining the question in
prose). Design choice: **block-and-abstain, not block-and-regenerate** —
retrying against the same 7B model that just demonstrated it doesn't
reliably self-correct on this exact rule isn't a safe default, and
abstention is explicitly licensed as an alternative in the spec this was
built against. See `tests/test_evidence_validator.py`.

## Master-build scope note

A later, much larger design document ("MASTER BUILD PROMPT") asked for
HoloAgent to become a general-purpose computational-optics research
platform — a plugin architecture separating agent core from domain tools,
a full general wave-optics/Fourier-optics/imaging/phase-retrieval tool
library validated against analytic reference cases, a claim validator
beyond numeric tokens, research sessions, and automatic hypothesis
testing. That document's own §37 says not to build it all at once, and
this project has followed that literally rather than faking broad
progress. Done so far:

- **Milestone 1** (harden current system) — the runtime evidence-validator
  gate (§3), provenance-recorded failures, real Set A/B/C.
- **Milestone 2** (complete HoloForge tools) — all 12 tools real, each
  rescoped to HoloForge's actual capability with documented caveats.
- **Milestone 3** (generalize architecture) — `holoagent/domains/` plugin
  separation; core no longer knows HoloForge exists.
- **Milestone 4, started** — a second domain,
  `holoagent/domains/waveoptics/` (general scalar wave optics,
  independent of HoloForge per §12's explicit instruction). Fields,
  propagation, aperture, thin lens, grating, Fourier-plane filter, double
  slit — 6 real analytic validations (Fraunhofer sinc² diffraction,
  Gaussian-beam w(z) divergence via the exact angular-spectrum method,
  the Fourier-transforming-lens identity, sinusoidal-grating diffraction
  orders, the exact rect↔sinc Fourier pair for an idealized 4f imaging
  system's spatial filter, and Young's double-slit interference pattern)
  — see `docs/tool_coverage_matrix.md`'s Milestone 4 section for exactly
  what's covered and what's explicitly not (no 2D circular aperture/Airy
  pattern, no general/arbitrary phase masks, no soft/apodized filters, no
  general N-slit array).
- **Milestone 5, started** — four tools in the same `waveoptics` domain:
  `compute_incoherent_psf_otf`, the PSF/OTF/MTF of a diffraction-limited
  **incoherent** imaging system with a hard-edged 1D rect pupil (real
  analytic validation: the OTF is the pupil's normalized autocorrelation,
  NOT the pupil function itself, which is only the coherent case — an
  exact closed-form triangle function with cutoff 2x the coherent
  pupil's, matched to <0.001 absolute error); `image_through_incoherent_
  system`, which actually runs a real intensity object through that
  system end to end (validated two ways: exact linearity/shift-invariance
  for two point sources, and the operational meaning of MTF — a
  sinusoidal object's contrast is reduced by exactly `MTF(f0)`, matched
  to <1% against the same triangle-function OTF); `add_shot_noise`, real
  Poisson shot noise applied to a simulated image (sample variance/mean
  ratio matches the Poisson identity Var=mean to <5%, relative noise at
  two signal levels matches the 1/sqrt(photon_scale) scaling law to
  <10%); and `add_read_noise`, additive Gaussian sensor noise with a
  fixed standard deviation independent of signal level (own statistics
  match: mean ~0, std matches read_noise_std to <5%; plus the real
  physical identity `Var[shot+read] = Var[shot] + read_noise_std²`,
  checked by composing both noise tools, matched to <5%). See
  `docs/tool_coverage_matrix.md` for exactly what's not built yet (2D
  circular pupil / Airy-disk Rayleigh criterion, soft pupils, dark
  current, ADC quantization, coherence).
- **Milestone 6, started** — `retrieve_phase_gerchberg_saxton`, the
  classic two-intensity iterative phase-retrieval algorithm, in the same
  `waveoptics` domain, now with an optional `n_restarts` multi-restart
  mode. Validated against synthetic ground truth, kept and reported
  honestly rather than showing only the success case: a smooth phase
  profile with a deterministic zero-phase initial guess reliably
  converges to the true field (<0.01 normalized RMS error); a more
  oscillatory phase profile was **found live** to converge the
  measurement-constraint error to near-zero while landing ~8.6% from the
  true field — a genuine different fixed point of this non-convex
  algorithm, not a bug. `n_restarts` is a real, *verified* (not just
  claimed) mitigation for exactly that: 20 random-initial-phase restarts,
  keeping the lowest-constraint-error trial, brought that same case's
  error from ~8.6% down to ~1.1%, checked directly against the case that
  motivated it. The tool's own validity flag stays scoped honestly
  either way: it reports constraint satisfaction (the only thing
  checkable at inference time, since the true phase is what's being
  solved for), and never claims unique phase recovery even in
  multi-restart mode. Also `retrieve_phase_hio`, Fienup's Hybrid
  Input-Output algorithm — a genuinely different phase-retrieval
  problem: a single measured diffraction pattern plus a known support
  constraint, instead of two measured intensities. Evaluated with the
  standard CDI protocol (alignment search over the shift and
  conjugate-reflection ambiguities single-pattern retrieval carries
  beyond GS's global-phase one): a real, non-negative object (the
  classic well-posed case) recovers reliably (<10% error across 5
  seeds); the identical setup with a general complex-valued object was
  **found live** to recover markedly worse (~17-25% error) even at
  near-machine-precision constraint satisfaction — a real
  information-theoretic distinction, not a solver-tuning issue, so
  `nonnegative` defaults to the well-posed case. See
  `docs/tool_coverage_matrix.md` for what's not built (2D support,
  adaptive shrink-wrap support estimation, other Fienup-family variants).

`holoagent.domains.waveoptics` (17 tools total across Milestones 4-6, 9
analytic + 4 statistical + 5 phase-retrieval ground-truth validations)
is deliberately not auto-loaded into the default HoloForge-focused
orchestrator session — using it means an explicit
`import holoagent.domains.waveoptics`.

The rest of Milestones 5 and 6, and Milestones 7-8 (coherence, research
knowledge, a full research agent) are not started — still a multi-month
undertaking, not something
a handful of sessions closes out. Treat the "Status" section above as
the accurate current HoloForge-domain state; this note is what's true
for the master-build document's own broader vision specifically.

## Layout

Master-build Milestone 3 (plugin architecture): the generic core no
longer knows anything about HoloForge. Domain-specific tools live under
`domains/`, one self-contained plugin package per domain; the core
imports nothing from there, only the reverse. HoloForge is currently the
only domain — a future one (e.g. general wave optics) would be a sibling
package under `domains/`, without touching anything below.

```
holoagent/
  router/          Tier A/B/C classification (layer 1) -- stub
  orchestrator/     Tool-calling loop, ModelBackend protocol (backend.py),
                    Ollama backend (ollama_backend.py), escalation templates,
                    the runtime evidence-validator gate (layer 2) -- CORE
  tools/            The tool contract (contract.py) and registry (registry.py)
                    every domain's tools register into -- CORE, domain-agnostic
  provenance/       SQLite-backed run store, session-scoped store context -- CORE
  eval/             Set A (grounded) / Set B (abstention) / Set C (provenance
                    audit) -- CORE (eval/questions/*.jsonl is HoloForge-domain
                    data, not core, but hasn't been relocated yet)
  domains/
    holoforge/      The holoforge domain plugin -- ALL 12 tools (T1-T12),
                    real, tested against live HoloForge
      adapter.py     The one crossing point into the frozen HoloForge repo
      physics.py      get_default_adapter() singleton
      literature_corpus.py  Plain keyword search backing T12
      tools/          t1_phase_map.py ... t12_retrieve_literature.py
docs/
  PRD.md, TRD.md, orchestrator_system_prompt.md, tool_coverage_matrix.md,
  set_c_matching_rule.md
tests/
```

## Setup

```bash
pip install -e ".[dev]"
pytest              # fast suite: contract/registry/store/escalation/Set C, no compute
pytest -m slow      # real HoloForge simulations + a real local model (~10 min)
```

Requires a HoloForge Part 2 checkout on disk, with HoloForge's own
requirements installed into the same environment
(`pip install -r <HoloForge>/part2/code/requirements.txt`; without PyYAML,
11 fast tests fail at import), for anything beyond the fast
suite — defaults to `C:\Users\chait\Downloads\HoloForge\HoloForge\part2\code`,
override with the `HOLOFORGE_CODE_PATH` environment variable.

For the live orchestrator test (`tests/test_ollama_backend_live.py`), a
local Ollama server must be running with `qwen2.5:7b-instruct` pulled:

```bash
ollama serve                      # if not already running
ollama pull qwen2.5:7b-instruct
```

That test is skipped automatically (not failed) if no Ollama server is
reachable at `localhost:11434`, so the rest of the suite doesn't depend on
a local model being up.
