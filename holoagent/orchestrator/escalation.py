"""The four escalation triggers (PRD §6) as distinct, templated responses —
"None is left to the model's discretion." These strings are inserted into
the message history as the tool result for a failed/blocked call, so the
orchestrator model narrates around a fixed template rather than improvising
its own refusal wording.
"""

from __future__ import annotations

import re


class EscalationTrigger:
    NO_TOOL_EXISTS = "no_tool_exists"
    TOOL_ERRORED = "tool_errored"
    OUTSIDE_VALIDATED_REGION = "outside_validated_region"
    OUT_OF_SCOPE = "out_of_scope"


def no_tool_exists(requested_quantity: str, closest_tool: str | None) -> str:
    if closest_tool:
        return (
            f"No tool computes '{requested_quantity}'. Closest available: {closest_tool}. "
            "Ask the user whether that's an acceptable substitute — do not silently substitute it yourself."
        )
    return f"No tool computes '{requested_quantity}', and no close substitute is registered."


def tool_errored(tool_name: str, diagnostic: str) -> str:
    return (
        f"Tool '{tool_name}' reported a failure, not a value: {diagnostic}. "
        "Report this failure and its diagnostic verbatim. Do not substitute an estimate, "
        "retry with silently altered parameters, or reason your way to a number the tool did not produce."
    )


def ungrounded_tool_input(tool_name: str, keys: list[str]) -> str:
    """The runtime refusing to EXECUTE a tool call whose data arrays are not
    traceable to the user's query or a prior tool result this session (see
    set_c_provenance_audit.ungrounded_data_inputs). No digits on purpose --
    same reason as evidence_validator_blocked: any number written into text
    that can reach an answer gets re-audited by Set C.
    """
    names = ", ".join(keys)
    return (
        f"Tool '{tool_name}' was NOT run: its data argument(s) ({names}) do not come from the user's "
        "message or from any earlier tool result in this session, so they would be invented data. "
        "If the question refers to a named literature curve, call get_literature_curve first and pass "
        "its xs/ys through exactly as returned. If the user has not supplied the data and no tool holds "
        "it, ask the user for it. Never make up placeholder values to get the call to run."
    )


def resource_limit_exceeded(tool_name: str, reasons: list[str]) -> str:
    """The runtime refusing to EXECUTE a tool call that is too large for a shared
    deployment (see orchestrator/limits.py). Names the limits so the model can
    retry with smaller values instead of giving up."""
    return (
        f"Tool '{tool_name}' was NOT run: this call is too large for this deployment ("
        + "; ".join(reasons)
        + "). Retry with smaller values, or tell the user the requested size is not available here. "
        "Do not report a result for the call that was not run."
    )


def outside_validated_region(distance_from_bounds: float, violations: dict) -> str:
    return (
        f"EXTRAPOLATION WARNING: parameters lie outside the validated region "
        f"(distance_from_bounds={distance_from_bounds}). Violations: {violations}. "
        "You may still answer, but this warning must lead the answer, not be buried or omitted."
    )


def out_of_scope(topic_hint: str = "") -> str:
    suffix = f" ({topic_hint})" if topic_hint else ""
    return (
        f"This question is general optics, not a question about this twin{suffix}. "
        "A general-purpose model will serve the user better for this part. "
        "State that plainly; do not attempt to answer it using twin machinery it wasn't built for."
    )


def evidence_validator_blocked(unsupported_tokens: list[str], run_id: str) -> str:
    """Not one of the four model-facing escalation triggers above -- this is
    the RUNTIME refusing to pass through what the model drafted, not the
    model choosing to escalate. See orchestrator.py's answer(): every draft
    final answer is checked against Set C before it ever reaches the caller
    (master-prompt §3's "Hard Scientific Safety Rule" -- the validator must
    be able to reject an answer, mechanically, not just via a prompt asking
    the model to behave). This text becomes the returned answer itself when
    a block fires, not a tool-result fed back into the loop.

    Deliberately does NOT quote the rejected token values inline (unlike an
    earlier version of this message), and deliberately does NOT even state
    their count as a digit -- found live, via Set A/B grading, that both
    forms made this message re-audit itself as a new violation: Set C's
    audit_answer walks every standalone numeric token in an answer text
    looking for provenance, and any digit written here (a quoted rejected
    value, or even just "N" as a plain count) has none by definition, so
    grading this message double-counted the refusal as a fresh fabrication
    instead of recognizing it as the correct outcome. Nothing is actually
    lost: ProvenanceStore.record_validator_block already persists
    unsupported_tokens verbatim under this run_id, so the exact rejected
    value(s) and how many there were are always one lookup away, not gone.
    """
    tokens = ", ".join(repr(t) for t in unsupported_tokens)
    return _BLOCK_HEAD + f"({tokens})" + _BLOCK_MID + f"run_id={run_id}.)"


_BLOCK_HEAD = (
    "I drafted an answer but it contained a numeric claim that doesn't trace to any tool "
    "result from this session "
)
_BLOCK_MID = (
    ", so I'm not returning it. This is a hard rule, not "
    "a judgment call: I have no legitimate source for a physical quantity other than a tool "
    "call in this conversation. Ask me to run the specific computation you need, or rephrase "
    "so I can ground every number in a real result. (Blocked draft recorded as "
)
# The whole block message and nothing else: the runtime's own refusal. The
# numbers it quotes are being REJECTED, not asserted, so Set C must not count
# them as new violations (NEXT_STEPS item 1, found live on q25). Matching the
# entire text, not a substring, means a model cannot smuggle a fabricated
# number past the audit by embedding this phrasing inside a longer answer.
_BLOCK_MESSAGE_RE = re.compile(
    re.escape(_BLOCK_HEAD)
    + r"\((?:'[^'\n]*'(?:, )?)+\)"
    + re.escape(_BLOCK_MID)
    + r"run_id=[\w-]+\.\)",
)


def is_evidence_validator_block(text: str) -> bool:
    """True only if ``text`` is exactly a runtime block message."""
    return _BLOCK_MESSAGE_RE.fullmatch(text) is not None
