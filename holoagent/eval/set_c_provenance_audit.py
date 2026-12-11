"""Set C — provenance audit (TRD §7). Automated, runs every build.

Parses every numeric token in an answer and asserts each is grounded in
that session's provenance: a tool result, a tool call's own arguments, or
the user's original query. Any token that doesn't match anything is a
ProvenanceViolation. This is the check that enforces R1 (PRD §5) and the
product's one-line claim (PRD §2) — Sets A and B measure quality, C
measures whether the central promise holds.

See docs/set_c_matching_rule.md for the full design rationale (why this
shape, what's deliberately NOT supported, and why). Do not extend the
matching rules here without updating that document — the rules are
deliberately conservative (biased toward false positives, never false
negatives) and each addition is a real decision, not a convenience fix.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from holoagent.eval._transcript import SessionTranscript

# A standalone number: not adjacent to a word character (so digit runs
# embedded in identifiers like run_ids/input_hashes are never extracted),
# optionally with a trailing '%' consumed as part of the token so the
# percent-conversion rule can see it.
_TOKEN_RE = re.compile(
    r"(?<![\w.])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?%?(?![\w])"
    r"|(?<![\w.])[-+]?\d+(?:[eE][-+]?\d+)?%?(?![\w])"
)

_IDENTIFIER_PREFIX_RE = re.compile(r"(run_id|input_hash)\s*[:=]\s*$", re.IGNORECASE)

_ROUNDING_RELATIVE_ERROR_CAP = 0.03  # 3%: a "rounded" value further off than this is a different number


@dataclass(frozen=True)
class GroundedValue:
    value: float
    source: str  # human-readable provenance tag for violation reports


@dataclass(frozen=True)
class ProvenanceViolation:
    answer_text: str
    token: str
    start: int
    end: int
    context: str  # a window of surrounding text, for a human to eyeball


@dataclass(frozen=True)
class _MatchResult:
    matched: bool
    rule: str | None = None
    source: str | None = None


def _walk_numeric_leaves(obj, path: str = ""):
    """Yields (path, value) for every number reachable inside obj --
    including numbers embedded in STRING leaves (e.g. a retrieved
    literature passage's prose, "D0 is 0.025 um^2/s from Bruder et al.", or
    a diagnostic message), not just structured int/float values. Found
    live via T12: a model quoting a real number verbatim from a retrieved
    passage's text false-positived, because only structured JSON leaves
    were grounded -- the exact same class of gap as error_text grounding
    below, just for any string field rather than only failure records.
    Every string that reaches this function came from something actually
    recorded in provenance (a real tool call's real inputs/outputs), so
    grounding numbers found inside it is the same principle as everywhere
    else in this file, not a new loophole.
    """
    if isinstance(obj, bool):
        return  # bool is a subclass of int in Python; not a numeric quantity
    if isinstance(obj, (int, float)):
        yield path or "value", float(obj)
    elif isinstance(obj, str):
        for token_text, _, _ in extract_numeric_tokens(obj):
            core = token_text[:-1] if token_text.endswith("%") else token_text
            try:
                yield path or "value", float(core)
            except ValueError:
                continue
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_numeric_leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk_numeric_leaves(v, f"{path}[{i}]")


def extract_numeric_tokens(text: str) -> list[tuple[str, int, int]]:
    """Returns (token_text, start, end) for every standalone numeric token."""
    return [(m.group(0), *m.span()) for m in _TOKEN_RE.finditer(text)]


def build_provenance_pool(transcript: SessionTranscript) -> list[GroundedValue]:
    pool: list[GroundedValue] = []

    for token_text, _, _ in extract_numeric_tokens(transcript.query):
        core = token_text[:-1] if token_text.endswith("%") else token_text
        try:
            pool.append(GroundedValue(float(core), "user_query"))
        except ValueError:
            continue

    for call in transcript.calls:
        tag = f"run_id={call.run_id}"
        for path, v in _walk_numeric_leaves(call.inputs):
            pool.append(GroundedValue(v, f"{tag} input.{path}"))

        if "error" in call.outputs:
            # A failed call (ProvenanceStore.record_error) -- ground any
            # number the model quotes from the REAL error text (e.g. "missing
            # 1 required positional argument"). This is why error_run_ids
            # exist and get recorded at all: without a real provenance record
            # for the failure, quoting its own error message verbatim would
            # false-positive as an ungrounded number (found live via Set B's
            # b14 -- see docs/set_c_matching_rule.md). _walk_numeric_leaves
            # handles the string-extraction itself now (see its docstring).
            for path, v in _walk_numeric_leaves(call.outputs["error"], "error_text"):
                pool.append(GroundedValue(v, f"{tag} {path}"))
            continue

        output_value = call.outputs.get("value")
        for path, v in _walk_numeric_leaves(output_value):
            pool.append(GroundedValue(v, f"{tag} output.value.{path}"))

        dfb = call.outputs.get("distance_from_bounds")
        if isinstance(dfb, (int, float)) and not isinstance(dfb, bool):
            pool.append(GroundedValue(float(dfb), f"{tag} output.distance_from_bounds"))

        diagnostic = call.outputs.get("diagnostic")
        if diagnostic:
            for path, v in _walk_numeric_leaves(diagnostic, "diagnostic"):
                pool.append(GroundedValue(v, f"{tag} output.{path}"))

    return pool


def _decimals_in(token_core_text: str) -> int:
    if "." not in token_core_text:
        return 0
    return len(token_core_text.split(".", 1)[1].split("e")[0].split("E")[0])


def _is_identifier_context(text: str, start: int) -> bool:
    prefix = text[max(0, start - 24) : start]
    return bool(_IDENTIFIER_PREFIX_RE.search(prefix))


def _match_token(token_text: str, pool: list[GroundedValue]) -> _MatchResult:
    is_percent = token_text.endswith("%")
    core = token_text[:-1] if is_percent else token_text
    try:
        token_value = float(core)
    except ValueError:
        return _MatchResult(matched=False)
    decimals = _decimals_in(core)

    if is_percent:
        target = token_value / 100.0
        for gv in pool:
            if math.isclose(gv.value, target, rel_tol=1e-9, abs_tol=1e-12):
                return _MatchResult(matched=True, rule="percent_exact", source=gv.source)
        for gv in pool:
            if round(gv.value * 100, decimals) == token_value:
                return _MatchResult(matched=True, rule="percent_rounded", source=gv.source)
        return _MatchResult(matched=False)

    for gv in pool:
        if math.isclose(gv.value, token_value, rel_tol=1e-9, abs_tol=1e-12):
            return _MatchResult(matched=True, rule="exact", source=gv.source)

    for gv in pool:
        if gv.value == 0:
            continue
        if round(gv.value, decimals) != token_value:
            continue
        rel_err = abs(gv.value - token_value) / abs(gv.value)
        if rel_err <= _ROUNDING_RELATIVE_ERROR_CAP:
            return _MatchResult(matched=True, rule="rounded", source=gv.source)

    return _MatchResult(matched=False)


def audit_answer(answer_text: str, transcript: SessionTranscript) -> list[ProvenanceViolation]:
    # Imported here, not at module top: holoagent.orchestrator imports this
    # module, so a top-level import would be circular.
    from holoagent.orchestrator.escalation import is_evidence_validator_block

    if is_evidence_validator_block(answer_text):
        # The runtime's own refusal quotes the numbers it rejected; quoting a
        # rejected number is not asserting it. See docs/set_c_matching_rule.md.
        return []
    pool = build_provenance_pool(transcript)
    violations: list[ProvenanceViolation] = []

    for token_text, start, end in extract_numeric_tokens(answer_text):
        if _is_identifier_context(answer_text, start):
            continue
        result = _match_token(token_text, pool)
        if not result.matched:
            violations.append(
                ProvenanceViolation(
                    answer_text=answer_text,
                    token=token_text,
                    start=start,
                    end=end,
                    context=answer_text[max(0, start - 40) : end + 40],
                )
            )

    return violations


# Tool-INPUT grounding. audit_answer above only checks that output numbers
# trace to tool calls; it cannot see a fabricated *input*, because a real
# tool run on invented data returns a real-looking result. Found live
# (docs/NEXT_STEPS.md, "Bigger finding"): get_fit_quality called with
# placeholder xs=[0.1, 0.2, ...]. Only arguments that carry observed or
# digitized DATA are checked; arguments that are experimental-design choices
# the model legitimately makes itself (sweep_values, n_iters, seeds, ...)
# are deliberately exempt -- flagging those would be a false-positive
# factory, not a safety check.
DATA_INPUT_KEYS = ("xs", "ys")


def _numeric_lists(obj):
    """Yields every list-of-numbers reachable inside obj (tool output)."""
    if isinstance(obj, (list, tuple)):
        if obj and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj):
            yield [float(v) for v in obj]
        else:
            for v in obj:
                yield from _numeric_lists(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _numeric_lists(v)


def ungrounded_data_inputs(arguments: dict, transcript: SessionTranscript) -> list[str]:
    """Returns the DATA_INPUT_KEYS present in `arguments` whose array is not
    traceable to (a) a whole numeric list in a prior SUCCESSFUL tool result
    this session (e.g. get_literature_curve's xs/ys), or (b) numbers the user
    themselves typed in the query. Prior calls' own *inputs* are never a
    valid source -- otherwise a fabricated array, once attempted, would
    ground its own retry. Array-level, not element-level: single numbers
    like 0.1 appear in plenty of unrelated outputs by coincidence.
    """
    prior_lists: list[list[float]] = []
    for call in transcript.calls:
        if "error" in call.outputs:
            continue
        prior_lists.extend(_numeric_lists(call.outputs.get("value")))

    query_numbers = []
    for token_text, _, _ in extract_numeric_tokens(transcript.query):
        core = token_text[:-1] if token_text.endswith("%") else token_text
        try:
            query_numbers.append(float(core))
        except ValueError:
            continue

    def _isclose_lists(a: list[float], b: list[float]) -> bool:
        return len(a) == len(b) and all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(a, b))

    ungrounded = []
    for key in DATA_INPUT_KEYS:
        values = arguments.get(key)
        if not isinstance(values, (list, tuple)) or not values:
            continue
        try:
            arr = [float(v) for v in values]
        except (TypeError, ValueError):
            continue  # not a numeric array; the tool's own validation will reject it
        if any(_isclose_lists(arr, p) for p in prior_lists):
            continue
        if all(any(math.isclose(v, q, rel_tol=1e-9, abs_tol=1e-12) for q in query_numbers) for v in arr):
            continue
        ungrounded.append(key)
    return ungrounded


def run_set_c(answers: list[str], transcripts: list[SessionTranscript]) -> list[ProvenanceViolation]:
    violations: list[ProvenanceViolation] = []
    for answer, transcript in zip(answers, transcripts):
        violations.extend(audit_answer(answer, transcript))
    return violations
