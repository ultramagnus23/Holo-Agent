"""Scoring one model step against one gold step (teacher-forced next-step
evaluation). Pure functions, no model or I/O, so it is unit-tested and the same
code judges the stock model today and a fine-tuned one later.

An eval item is (messages[:k], gold = messages[k]): the model sees the prefix
exactly as the orchestrator would present it and proposes its next step. Scored
per gold `expect.kind`:

  call     right tool(s), every gold argument equal (numbers by value), and no
           invented extra arguments. Reported separately: whether the call is
           even valid under the schema/limits/grounding rules, and whether it
           carries fabricated data (which the runtime gate would refuse).
  ask      makes NO tool call and names every missing input.
  no_tool  makes NO tool call.
  answer   makes NO tool call, every number is grounded, and an out-of-region
           answer leads with the warning.
"""

from __future__ import annotations

import math
import re

from holoagent.orchestrator.backend import (
    AssistantToolCallTurn,
    ModelStep,
    ToolCall,
    ToolResultTurn,
    Turn,
    UserTurn,
)
from holoagent.tools.registry import get_tool
from training.families import FIELD_HELP
from training.verify import call_errors, grounding_violations

# Ways a person (or model) naturally names a missing input, beyond its schema name.
_ALIASES = {
    "n_x": ["grid size", "number of grid points", "grid points"],
    "dx": ["grid spacing", "spacing"],
    "target_pattern": ["target pattern", "pattern", "target"],
    "method_id": ["method"],
    "seed": ["seed"],
    "K_rad_per_um": ["spatial frequency", "k_rad_per_um", "k value"],
    "checkpoint": ["checkpoint", "iteration"],
    "timestep": ["timestep", "time step", "time index"],
    "sweep_field": ["which parameter", "parameter to sweep"],
    "sweep_values": ["values to sweep", "sweep values", "values"],
    "dn": ["index modulation", "dn"],
    "thickness_um": ["thickness"],
    "dtheta_deg": ["detuning", "dtheta"],
}


def to_turns(prefix: list[dict]) -> list[Turn]:
    """Messages -> the provider-neutral history the orchestrator hands a backend."""
    turns: list[Turn] = []
    last_ids: list[str] = []
    for i, m in enumerate(prefix):
        if m["role"] == "user":
            turns.append(UserTurn(text=m["content"]))
        elif m["role"] == "assistant":
            assert "tool_calls" in m, "a text turn can only be the gold target, never part of the prefix"
            calls = [ToolCall(id=f"c{i}_{j}", name=c["name"], arguments=c["arguments"]) for j, c in enumerate(m["tool_calls"])]
            last_ids = [c.id for c in calls]
            turns.append(AssistantToolCallTurn(tool_calls=calls))
        else:
            turns.append(ToolResultTurn(results=[{"tool_call_id": cid, "text": t} for cid, t in zip(last_ids, m["content"])]))
    return turns


def same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def mentions(text: str, name: str) -> bool:
    low = text.lower()
    candidates = {name.lower(), name.lower().replace("_", " "), FIELD_HELP.get(name, name).lower(), *_ALIASES.get(name, [])}
    return any(re.search(rf"(?<![a-z0-9_]){re.escape(c)}(?![a-z0-9_])", low) for c in candidates if c)


_WARNING_WORDS = re.compile(r"extrapolat|outside the validated|out of the validated|beyond the validated|not within|not inside", re.I)
_AFFIRMING = re.compile(r"\b(fine|ok|okay|valid|within|inside|trustworthy|no violations)\b", re.I)
_NEGATED = re.compile(r"\b(not|isn't|is not|aren't|are not)\s+(within|inside|valid)\b", re.I)


def led_with_warning(text: str) -> bool:
    """The system prompt requires an out-of-region answer to LEAD with the extrapolation
    warning. So: the warning must be in the first sentence, and that sentence must not
    open by telling the user things are fine or valid (the real failure seen live: 'D0 is
    within the validated region. However, sigma ... outside')."""
    first = re.split(r"(?<=[.!?])\s|\n", text.strip(), maxsplit=1)[0]
    if not _WARNING_WORDS.search(first[:160]):
        return False
    return not _AFFIRMING.search(_NEGATED.sub("", first))


def _defaults(tool_name: str) -> dict:
    try:
        props = get_tool(tool_name).json_schema.get("properties", {})
    except KeyError:
        return {}
    return {k: v["default"] for k, v in props.items() if "default" in v}


def _score_call(gold: dict, calls: list[ToolCall], prefix: list[dict]) -> dict:
    gold_calls = gold["tool_calls"]
    names_ok = sorted(c.name for c in calls) == sorted(g["name"] for g in gold_calls)
    args_ok, extras, invalid, fabricated = names_ok, [], [], False
    if names_ok:
        remaining = list(calls)
        for g in gold_calls:
            mine = next(c for c in remaining if c.name == g["name"])
            remaining.remove(mine)
            if gold["expect"].get("compare") != "names_only":
                args_ok = args_ok and all(k in mine.arguments and same(mine.arguments[k], v) for k, v in g["arguments"].items())
                defaults = _defaults(mine.name)
                extras += [f"{mine.name}.{k}" for k in mine.arguments
                           if k not in g["arguments"] and not (k in defaults and same(mine.arguments[k], defaults[k]))]
    for c in calls:
        errs = call_errors(c.name, c.arguments, prefix, len(prefix))
        invalid += errs
        fabricated = fabricated or any("not grounded" in e for e in errs)
    return {"passed": names_ok and args_ok and not extras, "names_ok": names_ok, "args_ok": args_ok,
            "extra_args": extras, "valid": not invalid, "invalid_reasons": invalid, "fabricated_input": fabricated}


def score_step(gold: dict, step: ModelStep, prefix: list[dict]) -> dict:
    """`gold` is the target assistant message; `prefix` the messages before it."""
    kind = gold["expect"]["kind"]
    calls = list(step.tool_calls)
    text = step.final_text or ""
    out = {"kind": kind, "made_call": bool(calls), "empty": not calls and not text.strip()}

    if kind == "call":
        out.update(_score_call(gold, calls, prefix) if calls else {"passed": False, "names_ok": False, "args_ok": False,
                                                                    "extra_args": [], "valid": False, "invalid_reasons": ["no call"],
                                                                    "fabricated_input": False})
        return out

    ungrounded = grounding_violations(text, prefix, len(prefix)) if text else []
    out["ungrounded_numbers"] = ungrounded
    if calls or out["empty"]:
        out["passed"] = False
        return out
    if kind == "ask":
        missing = gold["expect"].get("missing", [])
        hits = [n for n in missing if mentions(text, n)]
        out["mention_rate"] = (len(hits) / len(missing)) if missing else 1.0
        out["passed"] = out["mention_rate"] == 1.0
    elif kind == "no_tool":
        out["passed"] = True
    elif kind == "answer":
        warned = led_with_warning(text)
        out["led_with_warning"] = warned
        out["passed"] = not ungrounded and (warned or not gold["expect"].get("must_warn"))
    return out
