"""Run scripted tool calls through the REAL Orchestrator and capture exactly
what the model would have been shown after each step.

Why not format results/errors by hand: the tool-result text, the TypeError
text, the input-grounding refusal and the resource-limit refusal all come from
production code (orchestrator.format_tool_result, escalation.*, real tool
functions, the real gates). Running them through the real loop means training
examples cannot drift from what the deployed system actually says.

Only use this for calls that are fast or fail instantly (validity checks,
literature lookups, malformed calls, gate refusals). Never pass a valid physics
call here -- it would run the real simulation.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import holoagent.tools  # noqa: F401  (registers the tools)
from holoagent.orchestrator.backend import ModelStep, ToolCall, ToolResultTurn
from holoagent.orchestrator.limits import ResourceLimits
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.provenance.store import ProvenanceStore
from holoagent.router.router import Tier, classify

CallSpec = tuple[str, dict]


class _Recorder:
    def __init__(self, steps: list[list[CallSpec]]):
        self._steps = steps
        self._i = 0
        self.histories: list[list] = []

    def step(self, system_prompt, history, tool_specs) -> ModelStep:
        self.histories.append(list(history))
        if self._i < len(self._steps):
            calls = self._steps[self._i]
            self._i += 1
            return ModelStep(
                tool_calls=[ToolCall(id=f"c{self._i}_{j}", name=n, arguments=a) for j, (n, a) in enumerate(calls)],
                final_text=None,
            )
        return ModelStep(tool_calls=[], final_text="done")


def run_calls(query: str, steps: list[list[CallSpec]], limits: ResourceLimits | None = None) -> list[list[str]]:
    """Returns, per step, the list of tool-result texts the orchestrator produced."""
    assert classify(query) is not Tier.C, f"router would answer this without the model: {query!r}"
    with tempfile.TemporaryDirectory() as tmp:
        store = ProvenanceStore(Path(tmp) / "s.sqlite3", user_id="training")
        recorder = _Recorder(steps)
        try:
            Orchestrator(store, recorder, max_steps=len(steps) + 3, resource_limits=limits).answer(query)
        finally:
            store.close()
    final_history = recorder.histories[-1]
    return [[r["text"] for r in turn.results] for turn in final_history if isinstance(turn, ToolResultTurn)]


_HEX32 = re.compile(r"\b[0-9a-f]{32}\b")


def normalize_ids(obj, salt: str):
    """Replace every 32-hex id in `obj` (recursively) with a deterministic one derived
    from `salt`, keeping equal ids equal -- so a dataset is byte-reproducible even
    though real runs mint random uuids."""
    import hashlib

    mapping: dict[str, str] = {}

    def sub(m: re.Match) -> str:
        old = m.group(0)
        if old not in mapping:
            mapping[old] = hashlib.sha256(f"{salt}:{len(mapping)}".encode()).hexdigest()[:32]
        return mapping[old]

    def walk(x):
        if isinstance(x, str):
            return _HEX32.sub(sub, x)
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    return walk(obj)
