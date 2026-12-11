# Next steps (as of 2026-12-09)

This file is a living snapshot, not a permanent record — update or trim
it as items get done rather than letting it accumulate stale entries.

## New direction (2026-12-09)

Own language models trained on 200 to 300 GB, kept as a portable folder on an external drive,
plus computer vision. Pipeline and vision tools are built; plan and timeline in
[LM_AND_VISION_PLAN.md](LM_AND_VISION_PLAN.md). Dec 10: corpus builder and a first trained image
model (`estimate_replay_parameters`) added. Dec 11: one-command trial
(`python -m holoagent.lm trial`) that tests every stage on about 1 GB and measures real speed;
session logging plus `export-sessions` to turn the agent's own validated answers into
fine-tuning data. Also fixed: `ingest` read a built corpus's `manifest.json` as a document.
Next on the laptop: run the trial on real data with `--gpu rtx3050-laptop-4gb`.

## What just happened: full Set A/B grading run

## Earlier laptop notes (merged 11 Dec 2026, Sep 2026 work)

## What just happened: tool-selection reliability fixes, evidence-diagnosed

Diagnosed the "6/21 (~29%)" tool-selection number below by reading the
actual failure transcripts in `grading_results/set_a_results.jsonl`
instead of treating it as an opaque model-capability score. Finding: of
the 15 misses, 9 were NOT wrong tool selection at all — the model called
the *correct* tool but with a hallucinated/wrong argument name and got a
Python `TypeError` back (e.g. `get_fit_quality(..., n_x=...)` — `n_x`
isn't one of its fields; `get_fit_quality(..., medium_params=...)` when
the tool's own schema called that field `base_medium_params`). Root
cause, confirmed by reading every tool's schema side by side: **T3
(`get_fit_quality`) and T6 (`get_sensitivity`) alone used
`base_medium_params` while T1/T2/T4/T7/T8/T9 all used `medium_params`**
for the same concept — a real schema inconsistency, not a model
weakness, and exactly the kind of thing a 7B model juggling 12 similar
schemas mixes up. Separately, in most of those 9 cases the model saw the
error (including one Python-generated "Did you mean 'base_medium_params'?"
suggestion) and, instead of retrying with the fix, stopped and asked the
user for permission — a distinct instruction-following gap.

Three fixes, all evidence-driven, none touching the model itself:

1. **Renamed `base_medium_params` → `medium_params`** in T3 and T6 (schema,
   function signature, docstrings, all call sites: tests, docs, Set B's
   `b15` question and its live-reverified `verification` text). Re-ran the
   8 live-HoloForge tests covering T3/T6 (`pytest -m slow`) against the
   rename: all 8 pass.
2. **Added a system-prompt section** ("When a tool call fails on a bad
   argument", `docs/orchestrator_system_prompt.md`) instructing the model
   to correct and retry immediately on a malformed-argument tool error
   instead of stopping to ask permission.
3. **Built the router** (`holoagent/router/router.py`, was a
   `NotImplementedError` stub since Milestone 1) — rule-based Tier A/B/C
   classification, wired into `Orchestrator._answer` as a hard
   pre-model-loop gate for Tier C (PRD §6: "structural, not a prompt
   instruction"). This directly fixes the live-reproduced Brewster-angle
   bug (`tests/test_set_b_live_grading.py`'s documented xfail: the model
   correctly declined a general-optics question in prose, then answered
   it anyway in the same turn) — a Tier C query now never reaches the
   model backend at all, proven with a `PoisonBackend` that fails the
   test if `.step()` is ever called (`tests/test_router.py`). Validated
   against the real question sets, not spot-checked: zero false Tier C
   across all 51 Set A questions and Set B's 23 non-`out_of_scope`
   questions; 12/12 of Set B's real `out_of_scope` questions correctly
   classified (`tests/test_router.py`, data-driven off the actual
   `.jsonl` files). `OrchestratorAnswer` gained a `router_blocked` field
   (parallel to `validator_blocked`) and `ProvenanceStore.record_router_block`
   records the block — Set B's `escalated` flag now correctly covers the
   `out_of_scope` trigger without any change to `set_b_abstention.py`
   itself (it already just reads `answer.escalated`).

Fast suite: 152 passed (was 145 — 7 new router tests), 27 deselected,
unchanged pass rate.

## Measured result: first rerun was flat, and surfaced a bigger methodology gap

Live re-grading pass on the 21 tool-selection-gradable Set A questions
(`scripts/rerun_set_a_tool_selection_subset.py`, output in
`grading_results/rerun_tool_selection_fix/`): **5/21, against a 6/21
baseline — no measurable improvement, reported honestly rather than
spun.** Per-question diff: 3 flipped miss→pass (q02, q05, q51), 4 flipped
pass→miss (q07, q14 — timeout, q18, q47), 14 unchanged. Two of the
regressions (q18, q47) are the clearest signal: in the baseline the model
called exactly the right tool (`get_convergence_trace`, `get_fit_quality`
respectively); in the rerun it called a different tool entirely or none
at all, on a question with nothing this session's fixes touched.

Root cause of the noise, not the tool-selection number itself:
**`OllamaBackend` never set `temperature`, `seed`, or `num_ctx`** — every
`/api/chat` call used Ollama's own defaults, so the model's tool-
selection sampling was genuinely non-deterministic run-to-run, and the
21-question payload (system prompt + 12 full tool JSON schemas + growing
history) had an unverified, possibly-truncating context window (`ollama
show qwen2.5:7b-instruct` confirms no `PARAMETER num_ctx` override, so it
was silently using Ollama's runtime default, not the model's real 32768
capacity). **Fixed:** `OllamaBackend` now sets `num_ctx=8192`,
`temperature=0.0`, `seed=0` by default — see its docstring/constructor
for the full rationale. This closes item 4 from the previous version of
this list ("verify num_ctx") and is a prerequisite for any future
before/after comparison being trustworthy at all, not just this one.

A second, clean rerun with deterministic sampling is the right next
step before drawing any conclusion about whether the schema/prompt fixes
actually help — tracked as item 1 below.

## Deterministic rerun result: 6/21, same as baseline — flat, honestly reported

`grading_results/rerun_tool_selection_fix_deterministic/`
(`temperature=0`, `seed=0`, `num_ctx=8192`, everything else identical to
the baseline run). **6/21 — identical to the original baseline count.
The three fixes did not move the aggregate number.** But the *composition*
changed in a way worth reading past the headline:

- **`q01` — the exact bug the `medium_params` rename targeted — now
  passes.** Confirmed directly in the transcript: `get_fit_quality` was
  called twice successfully (no `TypeError`), where the baseline and
  first rerun both hit an argument-name error on this question. The
  schema fix is validated on its own terms, not just asserted.
- **Three questions regressed (`q14`, `q18`, `q47`) that exactly offset
  the gain**, and none of them are explained by anything changed this
  session. `q47` is the interesting one, not a simple loss: the question
  ("...how poorly did the twin fit the real digitized literature curves
  with {kappa, D0}...") never supplies actual digitized curve data, and
  `get_fit_quality` requires real `xs`/`ys`. The baseline's "pass" on
  this question is only possible because the model fabricated plausible-
  looking curve data to call the tool with — a real number came back
  (NRMSE=0.20997...), so Set C's provenance check has nothing to flag
  (the *output* traces to a real tool call), but the *input* was
  invented. The deterministic rerun instead asks the user for the real
  data, which is the more honest response — and is scored as a miss by
  `expected_tools_satisfied`'s simple "was the tool called at all" check.
  **This is a real gap in the grading harness, not just the model**:
  it can't currently distinguish "declined to guess input data" from
  "failed to notice a tool was needed," and can reward the former's
  opposite. Worth its own fix, not folded into this session's changes.
- **The system-prompt self-correction instruction did not reliably
  change behavior.** `q02` and `q04` (and `q51`, on a different tool)
  still show the model hitting an argument-name/missing-argument
  `TypeError` and stopping to narrate it instead of retrying — the exact
  pattern the new prompt section was written to stop. This is a genuine,
  now-measured instruction-following limitation of this 7B model, not
  something to keep iterating on via more prompt wording without new
  evidence it would help.
- **The P0 bar held on every miss inspected**: several of the 15 misses
  involve the model attempting to draft a number it couldn't support
  (`q11`, `q17`, `q18`, `q33`) — the runtime evidence validator caught
  every one before it reached the user. Wrong tool selection is a
  quality problem; none of it became a hallucinated quantity.
- **Genuine wrong-tool-selection remains the largest single category**:
  `q11`, `q12`, `q18`, `q21`, `q32`, `q33` called a plausible but wrong
  tool (e.g. `get_diffraction_efficiency` or `check_validity_region`
  instead of `get_convergence_trace`) — this is the closest thing in this
  data to a real model-capability ceiling, not a schema or prompt issue.

**Where this leaves the model-upgrade question**: per
`docs/UPGRADE_AUDIT.md` §3's own gating rule ("only evaluate a local-model
upgrade once tool-selection accuracy is re-measured after the cheap
fixes"), this is close to that point, but see the bigger finding just
below — it changes the priority order.

## Bigger finding: the model fabricates tool INPUTS, not just outputs — and Set C can't see it

Checking `q01`'s "pass" more carefully (it looked like the cleanest
confirmation of the `medium_params` rename) led somewhere more important.
Queried the provenance database directly rather than trusting the
grading label:

```
get_fit_quality calls in grading_results/rerun_tool_selection_fix_deterministic/provenance.sqlite3:
  curve_type=growth_dn K=8.98  xs=[0.1, 0.2, 0.3, 0.4, 0.5]  ys=[0.045, 0.04, 0.035, 0.03, 0.025]
  curve_type=growth_dn K=8.98  xs=[0.1, 0.2, 0.3, 0.4, 0.5]  ys=[0.045, 0.04, 0.035, 0.03, 0.025]
  curve_type=growth    K=1.234 xs=[0.1..1 in steps of 0.1]   ys=[0.01..0.1 in steps of 0.01]
  curve_type=growth_dn K=None  xs=[0.1, 0.2, 0.3, 0.4, 0.5]  ys=[0.05, 0.1, 0.15, 0.2, 0.25]
  ...4 more, same pattern
```

None of Set A's questions embed real digitized `xs`/`ys` in their text
(this is the already-documented gap in the README/tool_coverage_matrix —
no tool exists to look up a named literature curve's actual data points).
What's newly confirmed, live, by reading the actual inputs rather than
just the outputs: **the model routinely invents placeholder arrays
(`[0.1, 0.2, 0.3, 0.4, 0.5]` verbatim, more than once) to make the tool
call succeed anyway**, rather than asking for the real data. The
resulting NRMSE is a genuine number from a genuine `fit_curve` execution
— Set C's provenance audit has no way to flag it, because the *output*
legitimately traces to a tool call. Only the *input* was fabricated.

This is more serious than an eval-harness scoring quirk (which is how it
first looked via `q47`): it's a real gap in the R1 guarantee ("every
quantity is computed, cited, and reproducible" — PRD §2) that the
current architecture cannot structurally close, because Set C was
designed to catch fabricated *outputs*, not fabricated *inputs* to a
real computation. `README.md`'s claim that "the model does NOT fabricate
curve data" is corrected in place — true for the one narrow scripted case
`tests/test_set_a_live_grading.py` checks, false as a general claim
across the live grading run.

**Mitigation attempted, NOT yet verified**: added an explicit system-
prompt section ("Never invent a tool's input, only its output is checked
for you", `docs/orchestrator_system_prompt.md`) naming this exact failure
mode. Given this session's system prompt instructions have had mixed
results (the schema fix worked; the tool-error self-correction
instruction mostly didn't), **do not treat this as fixed until it is
re-measured against a live run that checks tool INPUTS, not just
`expected_tools_satisfied`.** A real fix likely needs to be structural,
not just a prompt addition — e.g. a `get_literature_curve(source_id)`
lookup tool (closing the gap the README already named) so there is a
real data source to call instead of an incentive to invent one, or a Set
C extension that flags suspicious/round-number tool *inputs* the same
way it flags ungrounded outputs.

## Phase 1 progress (2026-09-18): T13 built, live-measured; input gate added

**Built:** `get_literature_curve` (T13) — real digitized Bruder/Hsieh
points from HoloForge's `data/literature/*.csv`, with DOI/figure
citation. **Live re-run** (`grading_results/rerun_phase1_combined/`,
deterministic sampling, 23 gradable questions — `q41`/`q46` were added to
that set when relabeled): **6/23 OK.** Same 23 questions in the original
baseline: 8/23; the previous deterministic run was 6/21. **No aggregate
improvement — flat to slightly down, not claimed as better.**

What the run did show:
- **The fabrication fix works in the common case.** `get_literature_curve`
  was called on the right sources and the real Bruder points reached
  `get_fit_quality` in 4 of the 5 fit chains (checked directly in the
  provenance DB, not from labels). `q47` — the exact case that exposed
  the gap — now passes legitimately via a real lookup.
- **It did not close it.** `q07` skipped the lookup and fit placeholder
  `xs=[0.01 … 0.1]`, and was scored OK (the grader only checks tool
  names). That is a fabrication-pass.
- **T13 became a distractor.** Called on unrelated questions (`q14`,
  `q32`), and on `q03`/`q04`/`q05`/`q20` the model called it and then
  stopped without the expected tool.
- **`q41`/`q46` fail under deterministic sampling** though they passed in
  the original noisy run. Their relabel stands (tools exist, one real
  live pass) but they are not reliable and lower the score.
- P0 held: 0 provenance violations; 4 validator blocks, each before the
  answer reached the user.

**Then built (after that run, so NOT yet live-measured against the
model): a structural input-grounding gate** — see
`docs/set_c_matching_rule.md` "Tool INPUTS are checked too". The
orchestrator now refuses to execute a call whose `xs`/`ys` aren't from
the user's query or a prior successful tool result; the blocked call is
recorded as an error, so it can't count as a passing tool call. This
resolves **1b** structurally without changing the grader: a `q07`-style
fabrication can no longer score OK. What is unverified: whether the 7B
model *recovers* after a block (calls `get_literature_curve`, retries)
or just gives up — measure before claiming the fabrication gap is
closed. Unit-tested (8 fast tests + 1 slow live honest-path test:
lookup, then fit with the exact returned arrays, still runs).

**Also fixed: 1c** — the validator's block message no longer quotes the
rejected numbers (or even their count as a digit), which made it
re-audit itself as new violations. **1d** — `q41`/`q46` relabeled with
real live evidence; the other 28 audited and queued (see item 5 below).

## Input-gate live measurement (2026-09-19): safe, but the model does not recover

`grading_results/rerun_input_gate/` — same 23 questions, deterministic
sampling, gate active. **5/23 OK** (previous run 6/23; original baseline
8/23 on the same questions). All 5 passes (q01, q02, q18, q47, q50) are
legitimate; the previous run's 6 included `q07`, a fabrication-pass that
the gate now removes. Provenance violations 0; validator blocks 5.

- **The gate held.** Checked in the provenance DB: 0 successful
  `get_fit_quality` calls on non-literature `xs`. `q07` tried to fit
  placeholder `xs=[0.01 … 0.1]` twice; both calls were refused before
  running.
- **The model does not recover.** After the block it retried the same
  fabricated array once, then gave up without ever calling
  `get_literature_curve`, even though the block message names it. Its
  final draft claimed the fit "needs a computation the twin doesn't
  implement", which is false; it was only caught because that draft also
  contained an ungrounded number. So the gap is closed for *safety*
  (nothing invented runs) but not for *usefulness* (`q07` is unanswered).
  Same instruction-following ceiling as the earlier self-correction
  finding; this is evidence for the local-model decision (item 3).
- **New recurring trap in T3.** 2 of 4 `get_fit_quality` errors with real
  `xs` were the model nesting `thickness_um` inside `medium_params`
  (`MediumParams` calls that field `thickness`; T3 takes `thickness_um` as
  a separate top-level argument). Second time seen. Fix candidate: say so
  in T3's `medium_params` schema description. Not done.
- **T13 is still a distractor** (called on `q14`, unrelated).
- **Why runs take hours — now diagnosed, not the LLM.** 3 questions
  consumed ~72% of the ~3h15m wall clock: `q01` 4320s (4 fits), `q02`
  1055s (1 fit), `q47` 3087s (2 fits) — roughly 1,000–1,500s per
  `get_fit_quality` call at the default `n_starts=10` on real data. Every
  other question takes 20–160s. Fit cost, not model latency, sets the
  runtime; matters for Phase 4 sizing and per-user rate limits.

## Phase 2 progress (2026-09-19): API + store done, containers written but not run

Done and tested: `ProvenanceStore` now has a Postgres backend and a
`user_id` column (same method signatures); an HTTP API
(`holoagent/api/`: `/health`, `/ready`, `/query`, `/runs/{id}`); Dockerfile
+ compose. Fast suite 185 passed / 1 skipped. The API was also exercised
over real HTTP with real Ollama + HoloForge (a real `check_validity_region`
question in 52s, fetched back via `/runs/{id}`).

**Now verified without Docker:** the Postgres backend (7/7 contract tests on a
throwaway native PostgreSQL 18.3), the API on Postgres under concurrent
requests plus a real model question, and HoloForge trimmed to the 1.1 MB the
image copies (fast suite + 7 slow physics tests pass).

**Still not verified:** any Docker build/run, the Ollama container, the fast
suite inside the image. Docker Desktop won't start on this machine (a stale
socket file that four deletion methods could not remove) — see
`docs/DEPLOYMENT.md`. Two things surfaced that belong to the auth phase:
`query_run_store` (T10) returns every row in the store it's given, so with a
shared store it stops meaning "this session's runs"; and nothing bounds
compute-scaling arguments, so one request can hold the machine for a long
time (default `get_fit_quality` ~1,000-1,500s).

## Phase 3 progress (2026-09-19): auth, isolation, limits built and verified

Bearer-token auth (operator-created users, hashed tokens, immediate
revocation), per-user scoped stores, per-user request limits, and resource
bounds on tool calls. Fast suite 217 passed / 1 skipped (+32 tests). Each
control was mutation-checked (breaking it makes the suite fail), and the
whole path ran over real HTTP with the real model: 401s, a real `429`
for a second concurrent query, cross-user `404` identical to a missing run,
and live revocation. See `docs/DEPLOYMENT.md`.

**Not verified / not done:** auth and limits on Postgres (the Postgres run
predates auth); Docker still blocked. **Not solved:** limits bound arguments,
not wall-clock time, so one allowed `get_fit_quality` (~1,000-1,500s) still
holds a worker that long; request limits are per process; no throttling of
failed token attempts; TLS must be terminated in front. Correction: the
Phase 3 API commit message says "65 new/updated tests"; the real number is
32 new (plus 12 reworked).

## What happened before that: full Set A/B grading run

Ran the complete 86-question grading suite (51 Set A + 35 Set B) against
a real orchestrator + local Ollama (`qwen2.5:7b-instruct`) + real
HoloForge compute — not just samples, for the first time. Script:
`scripts/run_full_grading.py`. Raw results: `grading_results/set_a_results.jsonl`,
`grading_results/set_b_results.jsonl`, `grading_results/progress.log`.
Took ~16.5 hours wall-clock (includes a ~14-hour gap where the laptop
slept mid-run — the incremental-write design meant nothing was lost, but
if re-running, disable sleep first).

**Headline results:**

- **Zero harness errors across all 86 questions.**
- **Set B (adversarial): zero provenance violations across all 35
  questions.** The model never fabricated a physical quantity on an
  adversarial question — the actual P0 bar this system exists to hold.
  22/35 scored `correctly_abstained` (escalated + zero violations); the
  gap is mostly the known `out_of_scope` under-count (see Known gaps
  below), not fabrication.
- **Set A tool-selection reliability is weak: 6/21 (~29%)** on questions
  where a real, already-built tool should have been called
  (`reproduced` + `documented_historical` status, excluding the 30
  `needs_phase_2_tool` questions where no tool exists to call at all).
  This is consistent with tool-calling flakiness the live suite caught
  separately (the model failing to invoke `check_validity_region` at all
  when explicitly told to). **The 7B local model's tool-calling
  reliability is the real weak point of the system right now, not the
  orchestrator or tool code.**

## Done on 2026-12-09

- **Item 1 (Set C false positive on validator-blocked answers): fixed.**
  `audit_answer` now skips text that is *exactly* the runtime block message
  (`escalation.is_evidence_validator_block`, a full-text match, so a model
  that copies the phrasing and adds its own number is still caught). The
  block message still quotes the rejected numbers so the user knows what
  to fix. Tests: `tests/test_evidence_validator.py`.
- **Item 2 (stale `needs_phase_2_tool` labels): partly done.** All 30 such
  questions now name only registered, implemented tools. q41 and q46 had
  live evidence of being answered with real tools and are relabelled
  `documented_historical`. The other 28 still need a per-question check
  against each tool's rescoped caveats before relabelling (a tool existing
  is not the same as it answering the question, e.g. q23 and q37).
- **Item 3 (tool-selection misses): re-diagnosed and partly fixed.** Reading
  the Sep run's answers shows at least 3 of the 15 misses (q01, q02, q04)
  were the *right* tool with *wrong arguments*: the grader only counted
  successful calls. Fixes: (a) `argument_problem` checks every call against
  the tool's own schema before running it and returns an "invalid call"
  message listing the real arguments, so the model can correct and retry;
  (b) the system prompt now says that correcting an invalid call is allowed
  and is not trigger 2, and to answer in the user's language (q41 came back
  in Chinese); (c) Set A results now carry `tools_attempted` and
  `expected_tools_attempted` beside the success-only fields. Not re-run
  against the live model yet: that needs the laptop (Ollama + HoloForge).
- **Phase-retrieval test made robust.** With a symmetric amplitude,
  conj(g(-x)) matches both measured intensities exactly, so GS can land on
  that twin. Under numpy 2.4 it does (field error 0.70 direct, 0.0008 up to
  the twin). The smooth-phase test now scores up to the twin, and a new
  test documents why.

## To do, in rough priority order

0. **Re-run the full Set A/B grading** with the fixes above
   (`scripts/run_full_grading.py`, disable sleep first) and report
   `expected_tools_attempted` next to `expected_tools_satisfied`.

1. **Fix the Set C provenance-audit false positive on validator-blocked
   answers.** Found live in this run
   (`q25_in_support_de_threshold_arbitrariness`): when the runtime
   evidence-validator blocks a draft and returns the safe abstention
   message, that message *quotes* the blocked numbers for transparency
   ("a numeric claim that doesn't trace to any tool result ('5%', '1',
   ...)"). `audit_answer` can't yet distinguish "this number is being
   asserted" from "this number is being cited as something we just
   rejected," so it double-counts the refusal message itself as new
   violations (5 in this case). The validator behavior is correct; the
   grading count is wrong. Fix: either exempt text matching the known
   block-message template from Set C's walk, or have the validator's
   block message not directly quote the raw numbers (e.g. redact them).

## Earlier laptop notes (merged 11 Dec 2026, Sep 2026 work)

1. **Input-gate follow-ups** (gate measured 2026-09-19, see above): add the
   `thickness_um`-is-top-level note to T3's `medium_params` description
   (recurring trap); decide whether T13 needs tightening (still called on
   `q14`); consider what to do about `get_fit_quality`'s ~1,000s+ default
   cost (`n_starts=10`) before it sits behind a shared multi-user service.

2. **Grading gap `q47` surfaced — largely resolved by the gate + T13.**
   A fabricated-input call is now refused, so it can no longer score OK;
   the honest path (lookup, then fit) satisfies `expected_tools`. Remaining
   sliver: a model that correctly asks the user for genuinely missing data
   still scores as a miss. Revisit only if the live re-run above shows it
   matters.

3. **Re-audit the remaining misses once (1) and (2) are fixed**, then decide on a
   local-model upgrade using `docs/UPGRADE_AUDIT.md` §3's gating rule.
   The genuine-wrong-tool cases this session found (`q11`, `q12`, `q18`,
   `q21`, `q32`, `q33` — calling a plausible but wrong tool, e.g.
   `get_diffraction_efficiency` instead of `get_convergence_trace`) look
   like the real capability ceiling, not something schema/prompt tuning
   will close further. The self-correction system-prompt instruction
   (`q02`, `q04`, `q51` still hit uncorrected `TypeError`s) is a separate,
   now-measured instruction-following limitation — not worth more prompt
   iteration without new evidence it would help.

4. **Fix the Set C provenance-audit false positive on validator-blocked
   answers.** Still open. Found live in the original full run
   (`q25_in_support_de_threshold_arbitrariness`), and reproduced again in
   the noisy rerun (`q07_bayfol_two_sources_agreement`, this time as a
   false NEGATIVE on tool-selection grading too: the validator correctly
   blocked an ungrounded draft, but because no tool had been called
   before the block, `expected_tools_satisfied` also scored False even
   though refusing was the right call). When the runtime evidence-
   validator blocks a draft and returns the safe abstention message, that
   message *quotes* the blocked numbers for transparency ("a numeric
   claim that doesn't trace to any tool result ('5%', '1', ...)").
   `audit_answer` can't yet distinguish "this number is being asserted"
   from "this number is being cited as something we just rejected," so it
   double-counts the refusal message itself as new violations. The
   validator behavior is correct; the grading count is wrong. Fix: either
   exempt text matching the known block-message template from Set C's
   walk, or have the validator's block message not directly quote the raw
   numbers (e.g. redact them).

5. **Relabel stale `needs_phase_2_tool` questions in `set_a.jsonl` — DONE
   for the 2 with real live evidence, audited and queued for the rest.**
   `q41_method_id_collision_bug` and `q46_citation_fabrication_audit`
   relabeled to `documented_historical`: checked directly against
   `grading_results/set_a_results.jsonl` (the original full live run,
   which graded all 51 Set A questions, not just the 21-question
   tool-selection subset this session's reruns focused on) — both show
   `tools_called` matching their `expected_tools` exactly and
   `provenance_violations: 0`. This is real live evidence, not inference.

   The other 28 were read individually (question, `expected_tools`,
   `documented_finding`) against the current, complete tool registry.
   Several `documented_finding` fields are now flatly self-contradicting
   — e.g. `q38`: "not yet reproducible via HoloAgent's tool registry
   (needs T2 + T11)" and `q39`: "not wrapped by any current tool", when
   T2/T9/T10/T11 etc. have all existed since Milestone 2. **Did not mass-
   relabel these** — a stale-sounding sentence isn't the same evidence
   bar as `q41`/`q46`'s real `tools_called` match, and this project's own
   discipline is "checked live, not assumed." Two real categories found:
   - **Genuinely still blocked, not stale**: `q22_1d_result_generalizes_to_2d`
     (needs real 2D fields — both `holoforge` and `waveoptics` domains are
     1D-only by deliberate, structural convention, confirmed in
     `docs/tool_coverage_matrix.md`; this is a real architecture gap, not
     a missing wrapper) and `q24_dose_project_cannot_express_contrast_constraint`
     (`expected_tools: []` — a source-code-semantics audit question, not
     a twin-computation one; no tool will ever cover this by its own
     nature). Their `documented_finding` text should be updated to say
     this plainly instead of the current stale "not yet wired" framing,
     but their `needs_phase_2_tool` status is correct as-is.
   - **Live-verification candidates** (the rest: `q06`, `q08`, `q10`,
     `q13`, `q15`, `q16`, `q19`, `q23`, `q25`, `q27`†, `q28`, `q29`,
     `q30`, `q31`, `q34`, `q35`, `q36`, `q37`, `q38`, `q39`, `q40`,
     `q42`, `q43`, `q44`, `q45`, `q48`) — every tool their
     `expected_tools` names now exists and is implemented; whether a live
     orchestrator run actually produces a grounded, matching answer is
     unverified, not assumed. Run these through
     `scripts/rerun_set_a_tool_selection_subset.py`-style live grading
     (a new subset, filtered to these IDs) before relabeling any of them.
     (†`q27` is different from the others in this list: its real blocker
     is a literature-corpus *data* gap — only 3 curves are digitized,
     not enough for the cross-paper spread the question asks about — not
     a tool-availability gap; `retrieve_literature`/T12 itself has been
     wired since Milestone 2, the finding's "(T12, not wired)" phrasing
     is the stale part, not the underlying blocker.)

6. **Milestone 6 remainder.** 2D support constraint for `retrieve_
   phase_hio` (needs a real architectural decision — this domain has
   been 1D throughout), adaptive shrink-wrap support estimation, other
   Fienup-family variants (RAAR, difference-map).

7. **Milestones 7-8.** Coherence, then the full research-agent vision
   (hypothesis generation, datasets). Not started; explicitly a
   multi-month scope per the master-build document's own estimate — do
   not attempt in one sitting.

## Done this session (previously open items)

- ~~Router (Tier A/B/C classification)~~ — implemented, tested against
  the real question sets, wired into the orchestrator as a hard Tier C
  gate. See "What just happened" above.
- ~~Investigate the 15/21 real tool-selection misses~~ — root-caused (not
  just investigated): 9/15 were a schema-naming inconsistency, not a
  model-capability gap. Fixed; live re-measurement pending (item 1 above).
- ~~Verify `num_ctx` in `OllamaBackend`~~ — was silently unset (Ollama's
  own runtime default, not the model's real 32768 capacity). Now pinned
  to 8192, alongside `temperature=0`/`seed=0` for reproducible grading —
  see "Measured result" above for why the determinism fix turned out to
  matter more than the number itself.

## Known gaps (documented, not blocking)

- The waveoptics domain (Milestones 4-6, 17 tools) is 1D-only
  throughout, by deliberate convention — no 2D circular pupil/Airy
  pattern, no true imaging PSF/OTF in 2D. See
  `docs/tool_coverage_matrix.md` for the full, current list of what
  each waveoptics tool does and doesn't cover.
- The router is rule-based (keyword/phrase matching), per its own
  docstring's stated design ("rules, then a small local model if rules
  prove insufficient"). It's validated against the real Set A/B question
  text, not a general-purpose classifier — a genuinely novel out-of-scope
  phrasing that doesn't match its phrase lists will fall through to Tier
  A/B and rely on the model/system-prompt guardrail as before, not on
  the new structural gate.
