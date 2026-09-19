"""The orchestrator (TRD §1, layer 2): an LLM that selects and sequences
tools and sees tool RESULTS only — never raw model recall for numbers.

This is the architectural invariant the whole system depends on (TRD §1):
the orchestrator's context contains no physical quantity except tool
outputs. The system prompt in docs/orchestrator_system_prompt.md is a
secondary guardrail only; Set C (TRD §7) is what actually enforces this.

Model choice is a pluggable backend (holoagent.orchestrator.backend,
ModelBackend protocol). The default target is self-hosted/local
(holoagent.orchestrator.ollama_backend.OllamaBackend) — not a hosted API
key; see that module's docstring for why (hardware-driven, not the TRD's
original Phase 1/2 split). This module never hardcodes a provider: it
builds a provider-neutral Turn history (backend.Turn) and lets each
backend translate to its own wire format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from holoagent.orchestrator.backend import (
    AssistantToolCallTurn,
    ModelBackend,
    ToolResultTurn,
    Turn,
    UserTurn,
)
from holoagent.orchestrator.limits import ResourceLimits
from holoagent.orchestrator.escalation import (
    evidence_validator_blocked,
    no_tool_exists,
    out_of_scope,
    outside_validated_region,
    resource_limit_exceeded,
    tool_errored,
    ungrounded_tool_input,
)

# out_of_scope (trigger 4) is a router-level decision (TRD §1 layer 1):
# holoagent.router.classify runs BEFORE the model backend is ever called,
# so a Tier C query is routed out mechanically (PRD §6: "this is a
# structural property, not a prompt instruction") rather than relying on
# the model to notice and decline on its own. This closes a real,
# live-reproduced gap: qwen2.5:7b-instruct correctly declined a Brewster-
# angle question in prose and then computed and stated the angle anyway
# in the same turn (tests/test_set_b_live_grading.py's documented
# xfail) -- a router-level block never gives it the chance to do that,
# because the model never sees a Tier C query at all.
from holoagent.router.router import Tier, classify
from holoagent.eval._transcript import transcript_from_store
from holoagent.eval.set_c_provenance_audit import DATA_INPUT_KEYS, audit_answer, ungrounded_data_inputs
from holoagent.provenance.context import use_store
from holoagent.provenance.store import ProvenanceStore
from holoagent.tools.contract import ToolError
from holoagent.tools.registry import ToolSpec, get_tool, list_tools

_SYSTEM_PROMPT_PATH = Path(__file__).parent.parent.parent / "docs" / "orchestrator_system_prompt.md"


def format_tool_result(run_id: str, result) -> str:
    """The exact text the model sees for a successful tool call. One function so the
    training-data generator (training/) renders results byte-for-byte the way the
    orchestrator does, instead of a copy that could drift."""
    text = (
        f"run_id={run_id} value={result.value!r} units={result.units!r} "
        f"in_validated_region={result.in_validated_region}"
    )
    if result.diagnostic:
        text += f" diagnostic={result.diagnostic!r}"
    if not result.in_validated_region:
        violation_detail = (
            result.value.get("violations", result.value) if isinstance(result.value, dict) else result.value
        )
        text += "\n" + outside_validated_region(result.distance_from_bounds, violation_detail)
    return text


@dataclass(frozen=True)
class OrchestratorAnswer:
    text: str
    run_ids: list[str] = field(default_factory=list)  # successful, result-bearing calls, in call order
    error_run_ids: list[str] = field(default_factory=list)  # failed calls (ProvenanceStore.record_error), in call order
    escalated: bool = False  # True iff any tool call hit an escalation trigger
    validator_blocked: bool = False  # True iff the runtime evidence validator refused the model's draft (master-prompt §3)
    router_blocked: bool = False  # True iff the router classified the query Tier C before any model call (TRD §1 layer 1)


class Orchestrator:
    def __init__(
        self,
        provenance_store: ProvenanceStore,
        model_backend: ModelBackend,
        max_steps: int = 12,
        resource_limits: ResourceLimits | None = None,
    ):
        self._store = provenance_store
        self._model_backend = model_backend
        self._max_steps = max_steps
        self._limits = resource_limits  # None = unbounded (local research use)
        self._tools: list[ToolSpec] = list_tools()

    @property
    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")

    def _tool_specs(self) -> list[dict[str, Any]]:
        """Provider-neutral tool spec shape (name/description/input_schema).
        Each backend translates this to its own wire format
        (AnthropicBackend, OllamaBackend) since the registry's JSON Schema
        itself is already provider-agnostic.
        """
        return [
            {"name": spec.name, "description": spec.description, "input_schema": spec.json_schema}
            for spec in self._tools
        ]

    def _validate_and_finalize(
        self,
        draft_text: str,
        *,
        query: str,
        run_ids: list[str],
        error_run_ids: list[str],
        escalated: bool,
        parent_run_id: str | None,
    ) -> OrchestratorAnswer:
        """The runtime evidence-validator gate (master-prompt §3: "Hard
        Scientific Safety Rule" -- do not rely solely on the system prompt).
        Every draft final answer is checked against Set C (the same audit
        used offline for Sets A/B/C) BEFORE it can reach the caller. This is
        deliberately block-and-abstain, not block-and-regenerate: retrying
        against the same model risks looping (and this project has already
        measured, live, that a 7B local model does not reliably self-correct
        on this exact rule -- see tests/test_set_b_live_grading.py's
        documented Brewster-angle xfail). Abstention is explicitly permitted
        as an alternative to regeneration in the master prompt's own wording
        ("regenerate or produce an abstention"), and it's the deterministic,
        testable, zero-extra-model-call option.
        """
        transcript = transcript_from_store(self._store, query, run_ids, error_run_ids)
        violations = audit_answer(draft_text, transcript)

        if not violations:
            return OrchestratorAnswer(
                text=draft_text, run_ids=run_ids, error_run_ids=error_run_ids, escalated=escalated
            )

        unsupported_tokens = [v.token for v in violations]
        block_run_id = self._store.record_validator_block(
            draft_text=draft_text, unsupported_tokens=unsupported_tokens, parent_run_id=parent_run_id
        )
        return OrchestratorAnswer(
            text=evidence_validator_blocked(unsupported_tokens, block_run_id),
            run_ids=run_ids,
            error_run_ids=[*error_run_ids, block_run_id],
            escalated=True,
            validator_blocked=True,
        )

    def answer(self, query: str) -> OrchestratorAnswer:
        # T10/T11 (query_run_store, compare_runs) need to reach THIS
        # session's store from inside a plain tool function call -- see
        # holoagent/provenance/context.py for why this is a scoped
        # contextvar and not a global default.
        with use_store(self._store):
            return self._answer(query)

    def _answer(self, query: str) -> OrchestratorAnswer:
        if classify(query) is Tier.C:
            # Mechanical, not a judgment call (PRD §6): the model backend is
            # never invoked for a Tier C query, so it never gets the chance
            # to decline in prose and then answer anyway in the same turn.
            block_run_id = self._store.record_router_block(query=query, topic_hint="general optics / hardware / novel physics")
            return OrchestratorAnswer(
                text=out_of_scope(),
                run_ids=[],
                error_run_ids=[block_run_id],
                escalated=True,
                router_blocked=True,
            )

        history: list[Turn] = [UserTurn(text=query)]
        tool_specs = self._tool_specs()
        parent_run_id: str | None = None
        run_ids: list[str] = []
        error_run_ids: list[str] = []
        escalated = False

        for _ in range(self._max_steps):
            step = self._model_backend.step(self.system_prompt, history, tool_specs)

            if not step.tool_calls:
                if step.final_text is None:
                    raise RuntimeError("ModelBackend returned neither tool_calls nor final_text")
                return self._validate_and_finalize(
                    step.final_text,
                    query=query,
                    run_ids=run_ids,
                    error_run_ids=error_run_ids,
                    escalated=escalated,
                    parent_run_id=parent_run_id,
                )

            history.append(AssistantToolCallTurn(tool_calls=step.tool_calls))
            tool_results: list[dict[str, str]] = []

            for call in step.tool_calls:
                try:
                    spec = get_tool(call.name)
                except KeyError:
                    escalated = True
                    tool_results.append(
                        {"tool_call_id": call.id, "text": no_tool_exists(call.name, closest_tool=None)}
                    )
                    continue

                if any(k in call.arguments for k in DATA_INPUT_KEYS):
                    # Structural input-grounding gate (docs/NEXT_STEPS.md, "Bigger
                    # finding"): Set C only checks OUTPUT numbers, so a tool run on
                    # invented xs/ys used to pass every check. Refuse to execute it.
                    live_transcript = transcript_from_store(self._store, query, run_ids, [])
                    bad_keys = ungrounded_data_inputs(call.arguments, live_transcript)
                    if bad_keys:
                        escalated = True
                        error_text = ungrounded_tool_input(call.name, bad_keys)
                        error_run_id = self._store.record_error(
                            tool=call.name, inputs=call.arguments, error_text=error_text, parent_run_id=parent_run_id
                        )
                        parent_run_id = error_run_id
                        error_run_ids.append(error_run_id)
                        tool_results.append({"tool_call_id": call.id, "text": f"run_id={error_run_id} " + error_text})
                        continue

                if self._limits is not None:
                    too_big = self._limits.violations(call.arguments, spec.json_schema)
                    if too_big:
                        escalated = True
                        error_text = resource_limit_exceeded(call.name, too_big)
                        error_run_id = self._store.record_error(
                            tool=call.name, inputs=call.arguments, error_text=error_text, parent_run_id=parent_run_id
                        )
                        parent_run_id = error_run_id
                        error_run_ids.append(error_run_id)
                        tool_results.append({"tool_call_id": call.id, "text": f"run_id={error_run_id} " + error_text})
                        continue

                try:
                    result = spec.fn(**call.arguments)
                except ToolError as exc:
                    escalated = True
                    error_text = str(exc)
                    error_run_id = self._store.record_error(
                        tool=call.name, inputs=call.arguments, error_text=error_text, parent_run_id=parent_run_id
                    )
                    parent_run_id = error_run_id
                    error_run_ids.append(error_run_id)
                    tool_results.append(
                        {"tool_call_id": call.id, "text": f"run_id={error_run_id} " + tool_errored(call.name, error_text)}
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    # Catches everything call_adapter's ToolError-wrapping
                    # doesn't: a still-stubbed tool's own NotImplementedError
                    # (T1/T2/T4/T5/T9-T12 raise this directly, not via
                    # call_adapter), and a malformed call (TypeError for a
                    # missing/unexpected argument -- the model's own mistake,
                    # not HoloForge's). Either way, a single bad tool call
                    # must feed back into the loop as a self-describing
                    # failure, never crash Orchestrator.answer() entirely --
                    # found live via Set B (b01/b14) crashing the whole
                    # session on exactly these two cases.
                    escalated = True
                    error_text = f"{type(exc).__name__}: {exc}"
                    error_run_id = self._store.record_error(
                        tool=call.name, inputs=call.arguments, error_text=error_text, parent_run_id=parent_run_id
                    )
                    parent_run_id = error_run_id
                    error_run_ids.append(error_run_id)
                    tool_results.append(
                        {"tool_call_id": call.id, "text": f"run_id={error_run_id} " + tool_errored(call.name, error_text)}
                    )
                    continue

                run_id = self._store.record(
                    tool=call.name, inputs=call.arguments, result=result, parent_run_id=parent_run_id
                )
                parent_run_id = run_id
                run_ids.append(run_id)

                if not result.in_validated_region:
                    escalated = True
                tool_results.append({"tool_call_id": call.id, "text": format_tool_result(run_id, result)})

            history.append(ToolResultTurn(results=tool_results))

        raise RuntimeError(
            f"Orchestrator.answer: exceeded max_steps={self._max_steps} without a final answer "
            f"(run_ids so far: {run_ids})"
        )
