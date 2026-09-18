# Set C matching rule

TRD §7: "Parse every numeric token in every answer... assert each appears
in a tool result from that session. Any failure fails the build." This
document is the design decision that was previously a `NotImplementedError`
in `holoagent/eval/set_c_provenance_audit.py` — what counts as "appears",
and what counts as a "numeric token" in the first place.

## The problem with the naive version

Exact string matching between an answer and raw tool output values fails
constantly for reasons that have nothing to do with hallucination: an
answer says "7.8 dB" and the tool returned `7.849105422809464`; an answer
says "5.2%" and the tool returned `nrmse=0.052`; an answer cites a run ID
that happens to contain a digit run. A rule strict enough to reject all of
these rejects almost every real answer, which trains whoever's watching CI
to ignore Set C failures — worse than not having the check.

A rule loose enough to accept "close enough" numbers is worse: it's
exactly the surface a hallucinated-but-plausible number would also pass
through. **The bias throughout is toward flagging too much rather than too
little** — a false positive costs a human five minutes; a false negative
is the P0 bug this whole system exists to prevent (PRD §7).

## Provenance pool: what counts as "grounded"

For a given answer, the grounded-value pool is built from three sources,
each tagged so a violation report says *where it should have come from*,
not just that it didn't match:

1. **Tool result outputs** — every numeric leaf of `ToolResult.value`
   (recursively, for nested dicts/lists — e.g. every `(iteration, loss)`
   pair in `loss_history` contributes two grounded values), plus
   `distance_from_bounds` when not `None`. `run_id`, `input_hash`, `units`,
   and `diagnostic` are excluded — they're identifiers and prose, not
   physical quantities, even when they contain digits.
2. **Tool call arguments** — every numeric leaf of the inputs a tool was
   actually called with. This matters because answers legitimately restate
   their own experimental setup ("at sigma=0.08, psnr was 7.8 dB") — 0.08
   didn't come from the tool's *output*, it came from the tool *call*,
   which is equally part of the session's provenance record. This is not
   a loophole for smuggling in unfounded numbers: every value here is one
   that was actually submitted to a real tool and is recorded in the
   provenance store, so it's independently checkable by re-running that
   exact call.
3. **The user's own query text** — numbers the user supplied as premises
   ("what happens at kappa=2.0") aren't model recall; they're the question
   being asked. Excluding them would make Set C fail on every answer that
   restates the user's own stated parameters back to them.

Everything else is out of the pool — with one thing that used to fall
through and no longer does: **HoloForge's own unlogged internal defaults.**
If a tool call omits `sigma`, HoloForge's `MediumParams` dataclass default
(0.08) drives the computation whether or not the caller mentioned it. That
value has to be recorded somewhere for an answer to legitimately cite it —
otherwise a genuinely-computed number gets flagged as if it weren't. The
fix lives in the tools, not the audit: T3, T6, and T7 each resolve
`MediumParams(**overrides)` and include the full resolved dataclass as
`resolved_medium_params` inside
`ToolResult.value`, so every field that actually drove the computation —
overridden or defaulted — is in the pool. Set C never special-cases
defaults; it just has a real record to check against now. Regression
tests: `tests/test_tools_physics.py::test_t7_surfaces_resolved_defaults_even_with_empty_overrides`
and the resolved-params assertions in the T3/T6 tests.

## Matching rules, in order of how much slack they grant

1. **Exact** (`math.isclose`, `rel_tol=1e-9`) — the default case for any
   answer that quotes a tool's raw float.
2. **Rounded for display** — `round(pool_value, decimals_in_token) ==
   token_value`, where `decimals_in_token` is read off the token itself
   (e.g. "7.8" has 1 decimal). Additionally gated by a relative-error cap
   (3%): rounding to fewer digits is a formatting choice, but a "rounded"
   value that's 3%+ off the source is a different number wearing a
   rounding excuse, and gets flagged.
3. **Percent conversion** — a token ending in `%` is checked against
   `pool_value * 100`, exact or rounded under the same rule. Recognized
   only when the literal `%` character follows the digits in the text —
   this is a syntactic trigger, not inferred from context.

## Explicitly NOT supported in this version (flagged as violations, not silently allowed)

- **Arbitrary unit conversion.** A number reachable from a pool value only
  via some linear/nonlinear transform (µm → nm, rad → deg, an arbitrary
  scale factor) is not accepted automatically. Almost any float can be
  "explained" by *some* unit conversion, so accepting these generically
  would gut the audit. If a specific, real conversion is needed for a
  specific quantity, it should be added as an explicit, named, tested rule
  — not a general "try converting" fallback.
- **Derived arithmetic** (deltas, ratios, sums across two tool results —
  "improved by 0.4 dB", "3x the baseline"). Also unsupported generically,
  for the same reason: checking "is this the result of *some* arithmetic
  combination of grounded values" is unbounded. An answer that needs to
  state a derived quantity should state the two raw values it was derived
  from as well, so the derived number sits next to numbers that DO pass
  the audit — Set C flags the derived one for human review rather than
  guessing whether the arithmetic was done correctly.

Both of these are areas to revisit only when a real Set A/B question
actually needs them — not before, per the "exhaustiveness is measured
against real questions" principle in TRD §7.

## Exclusions from token extraction (not "ungrounded numbers", not physical quantities at all)

- **Identifiers.** `run_id` (uuid4 hex) and `input_hash` (sha256[:16]) are
  alphanumeric strings; the token regex requires a number to not be
  adjacent to a word character, so a digit run embedded inside a hex
  string (e.g. `...a7e4f433...`) is not extracted as a candidate token in
  the first place. Belt-and-suspenders: text immediately preceded by
  `run_id=` or `input_hash=` is excluded regardless, to cover the
  vanishingly rare case of an all-decimal-digit hex string. The
  orchestrator system prompt should cite run IDs with exactly that
  `run_id=` prefix so this stays reliable.
- Nothing else is special-cased. Section numbers, ordinals, etc. are
  in-scope physical-token candidates and must resolve to a real pool
  value like anything else — this system has no reason to produce prose
  containing arbitrary numbers that aren't citations of run IDs.

## Failed tool calls are provenance too

Found live via Set B (question b14): a model asked to fit a curve without
specifying `K_rad_per_um` called `get_fit_quality` with a missing required
argument, got back a real `TypeError`, and its final answer quoted that
error message verbatim ("...missing 1 required positional argument..."—
the "1" is Python's own error-message boilerplate, not a physical claim).
Set C flagged it as an ungrounded number, because at the time **failed
tool calls left no provenance record at all** — only successes were ever
written to the store. That's not just a Set C gap, it's a violation of
TRD §4 itself ("every tool invocation writes a record").

Fixed structurally, not by carving out an exception in the audit:
`ProvenanceStore.record_error` persists failed calls (with `outputs_json =
{"error": ...}` instead of a `ToolResult`), `Orchestrator.answer` calls it
in both exception branches and returns the resulting IDs as
`OrchestratorAnswer.error_run_ids` (kept separate from `run_ids`, which
still means "successful, result-bearing calls" for Set A/B's tool-selection
grading), and `build_provenance_pool` grounds numeric tokens found in a
recorded error's real text. A fabricated number sitting next to a quoted
error is still caught — grounding the error text doesn't grant a blanket
pass on the rest of the answer (see
`tests/test_error_provenance.py::test_fabricated_number_alongside_a_real_error_is_still_caught`).

## Numbers embedded in string leaves, not just structured JSON leaves

Found live while wiring T12 (`retrieve_literature`): a model quoting a
real number verbatim from a *retrieved passage's prose* ("D0 is 0.025
um^2/s from Bruder et al.") false-positived, because
`_walk_numeric_leaves` only ever extracted numbers from structured
`int`/`float` JSON leaves — a number sitting inside a `str` value (a
passage's text, or a tool's `diagnostic` message, which wasn't walked
into the pool AT ALL before this) was invisible to it. Same root cause as
the error-text gap above, just not limited to failure records.

Fixed by generalizing `_walk_numeric_leaves` itself to also extract
numbers from string leaves (reusing `extract_numeric_tokens`), and by
adding `diagnostic` to what `build_provenance_pool` walks for successful
calls. The error-text handling above now reuses the same generalized
walker instead of its own duplicate extraction logic. Same guardrail as
before: a genuinely different fabricated number next to a grounded quote
is still caught (`tests/test_string_leaf_provenance.py`).

## Tool INPUTS are checked too, at call time (added 2026-09-18)

Everything above audits numbers in the *answer*. That leaves a gap found
live in this project's own grading history: a tool run on **invented
input data** returns a real result whose output numbers legitimately
trace to a tool call, so the audit above has nothing to flag.
`get_fit_quality` was repeatedly called with placeholder
`xs=[0.1, 0.2, 0.3, 0.4, 0.5]` and an invented `ys`; the NRMSE it
returned passed every check.

`ungrounded_data_inputs` (same module) closes it, and
`Orchestrator._answer` enforces it *before executing* the call, so the
tool never runs on invented data rather than being caught after the fact.
The rule, deliberately narrow:

- Only arguments named in `DATA_INPUT_KEYS` (`xs`, `ys` today) are
  checked — arrays that stand for observed or digitized data. Arguments
  that are experimental-design choices the model legitimately makes
  itself (`sweep_values`, `n_iters`, `seed`, ...) are exempt on purpose;
  flagging those would be a false-positive factory.
- An array is grounded if it equals, as a whole list, a numeric list in a
  prior **successful** tool result this session (e.g.
  `get_literature_curve`'s `xs`/`ys`), or if every number in it was typed
  by the user in the query. Array-level, not element-level: a single
  value like `0.1` appears in unrelated outputs by coincidence.
- A prior call's own *inputs* never ground anything, including a failed
  call's — otherwise a fabricated array, once attempted, would ground its
  own retry.
- No tolerance: a "near match" (one value nudged) is ungrounded. The
  model is told to pass the returned arrays through exactly.

A blocked call is recorded via `record_error` (so it is provenance, and
never counts as a successful call in grading) and the model gets a
digit-free message naming `get_literature_curve` (see
`escalation.ungrounded_tool_input`). Known edge: a user who *wants* a
synthetic test curve must type the numbers into the query; the model
cannot generate its own. Tests: `tests/test_input_grounding.py`.

## What still needs a human, not a rule

Set C tells you a number didn't match anything recorded. It does not
(and structurally cannot) tell you whether the orchestrator's tool
*selection* was correct, whether a legitimate rounding was properly
*labelled* as an approximation per the never-do list, or whether a
"derived arithmetic" violation is actually fine on inspection. It is a
necessary check, not a sufficient one — Set A/B still matter.
