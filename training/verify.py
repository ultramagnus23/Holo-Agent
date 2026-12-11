"""Verification of dataset examples. Nothing is kept on the strength of the
generator's say-so: every check below reads the finished example.

Per example:
  structure   roles alternate correctly; every tool turn has one result per call;
              every trainable assistant turn says how it should be scored
  calls       each TRAINABLE call names a real tool, uses only schema properties,
              includes every required argument, respects enums and basic types,
              fits the deployment's resource limits, and any xs/ys data is
              traceable to the user's text or an earlier tool result (the same
              grounding rule the orchestrator enforces at runtime)
  bad turns   each train=False call really failed or was refused in the result
              that follows it (so "wrong" examples are wrong for a real reason)
  text        every number in a trainable text turn is grounded in the user's
              message or an earlier tool result (Set C's own matcher); a
              must_warn answer leads with the extrapolation warning; an "ask"
              names every missing input
  router      the router would not have answered the query without the model

Per dataset (see build_dataset.py): unique ids, no user text shared between
train and eval, and no overlap with Set A / Set B questions.
"""

from __future__ import annotations

import ast
import math
import re

import holoagent.tools  # noqa: F401
from holoagent.eval._transcript import SessionTranscript, ToolCallRecord
from holoagent.eval.set_c_provenance_audit import audit_answer, ungrounded_data_inputs
from holoagent.orchestrator.limits import ResourceLimits
from holoagent.router.router import Tier, classify
from holoagent.tools.registry import get_tool
from training.families import FIELD_HELP

_TYPE_CHECK = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "boolean": lambda v: isinstance(v, bool),
}
_VALUE_RE = re.compile(r"value=(.*?) units=", re.S)


def _tool_texts(messages: list[dict], upto: int) -> str:
    return " ".join(t for m in messages[:upto] if m["role"] == "tool" for t in m["content"])


def _transcript(messages: list[dict], upto: int) -> SessionTranscript:
    """What the orchestrator's grounding gate would have in its store at this point."""
    calls = []
    for j, m in enumerate(messages[:upto]):
        if m["role"] != "tool":
            continue
        for k, text in enumerate(m["content"]):
            match = _VALUE_RE.search(text)
            if not match:
                continue  # an error/refusal text: not a successful result, grounds nothing
            try:
                value = ast.literal_eval(match.group(1))
            except (ValueError, SyntaxError):
                continue
            calls.append(ToolCallRecord(f"r{j}_{k}", "?", {}, {"value": value}))
    return SessionTranscript(query=messages[0]["content"], calls=calls)


def _check_call(name: str, args: dict, messages: list[dict], idx: int, errors: list[str]) -> None:
    try:
        spec = get_tool(name)
    except KeyError:
        errors.append(f"unknown tool {name!r}")
        return
    props = spec.json_schema.get("properties", {})
    for k in args:
        if k not in props:
            errors.append(f"{name}: argument {k!r} is not in the schema")
    for k in spec.json_schema.get("required", []):
        if k not in args:
            errors.append(f"{name}: required argument {k!r} missing")
    for k, v in args.items():
        p = props.get(k, {})
        if "enum" in p and v not in p["enum"]:
            errors.append(f"{name}.{k}={v!r} not in enum")
        t = p.get("type")
        if t in _TYPE_CHECK and not _TYPE_CHECK[t](v):
            errors.append(f"{name}.{k}={v!r} is not a {t}")
    too_big = ResourceLimits().violations(args, spec.json_schema)
    if too_big:
        errors.append(f"{name}: exceeds deployment limits: {too_big}")
    ungrounded = ungrounded_data_inputs(args, _transcript(messages, idx))
    if ungrounded:
        errors.append(f"{name}: data argument(s) {ungrounded} are not grounded in the user's text or an earlier result")


def verify_example(ex: dict) -> list[str]:
    errors: list[str] = []
    msgs = ex["messages"]
    if not msgs or msgs[0]["role"] != "user":
        return ["must start with a user message"]

    if classify(msgs[0]["content"]) is Tier.C:
        errors.append("the router would answer this query itself; the model never sees it")

    for i, m in enumerate(msgs):
        role = m["role"]
        if role == "assistant":
            has_calls = "tool_calls" in m
            if has_calls:
                nxt = msgs[i + 1] if i + 1 < len(msgs) else None
                if nxt is not None:
                    if nxt["role"] != "tool":
                        errors.append(f"turn {i}: a call must be followed by its tool result")
                    elif len(nxt["content"]) != len(m["tool_calls"]):
                        errors.append(f"turn {i}: {len(m['tool_calls'])} calls but {len(nxt['content'])} results")
            if m.get("train"):
                if "expect" not in m:
                    errors.append(f"turn {i}: trainable assistant turn without `expect`")
                    continue
                kind = m["expect"]["kind"]
                if has_calls != (kind == "call"):
                    errors.append(f"turn {i}: expect.kind={kind!r} does not match the turn's content")
                if has_calls:
                    for c in m["tool_calls"]:
                        _check_call(c["name"], c["arguments"], msgs, i, errors)
                else:
                    _check_text(m, msgs, i, errors)
            elif has_calls:
                nxt = msgs[i + 1] if i + 1 < len(msgs) else None
                if nxt is None or nxt["role"] != "tool" or not all(
                    ("NOT run" in t) or ("reported a failure" in t) for t in nxt["content"]
                ):
                    errors.append(f"turn {i}: a train=False call must be followed by a real failure/refusal")
        elif role == "tool":
            if i == 0 or msgs[i - 1]["role"] != "assistant" or "tool_calls" not in msgs[i - 1]:
                errors.append(f"turn {i}: tool result without a preceding call")
        elif role != "user":
            errors.append(f"turn {i}: unknown role {role!r}")
    return errors


def _check_text(m: dict, msgs: list[dict], i: int, errors: list[str]) -> None:
    text, exp = m["content"], m["expect"]
    grounding_text = msgs[0]["content"] + " " + _tool_texts(msgs, i)
    violations = audit_answer(text, SessionTranscript(query=grounding_text, calls=[]))
    if violations:
        errors.append(f"turn {i}: ungrounded number(s) in text: {[v.token for v in violations]}")
    kind = exp["kind"]
    if kind == "answer" and exp.get("must_warn") and "EXTRAPOLATION WARNING" not in text[:40]:
        errors.append(f"turn {i}: an out-of-region answer must lead with the extrapolation warning")
    if kind == "ask":
        for name in exp.get("missing", []):
            if FIELD_HELP.get(name, name) not in text:
                errors.append(f"turn {i}: ask text does not mention {name!r}")


def verify_all(examples: list[dict]) -> dict[str, list[str]]:
    return {ex["id"]: errs for ex in examples if (errs := verify_example(ex))}


def call_errors(name: str, args: dict, messages: list[dict], idx: int) -> list[str]:
    """Public form of the per-call check, for scoring a MODEL's proposed call against the
    same rules the dataset was verified with (schema, limits, grounding)."""
    errors: list[str] = []
    _check_call(name, args, messages, idx, errors)
    return errors


def grounding_violations(text: str, messages: list[dict], idx: int) -> list[str]:
    """Numbers in `text` (a model's reply after messages[:idx]) that trace to neither the
    user's message nor an earlier tool result -- Set C's own rule."""
    grounding = messages[0]["content"] + " " + _tool_texts(messages, idx)
    return [v.token for v in audit_answer(text, SessionTranscript(query=grounding, calls=[]))]
