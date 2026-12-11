"""Tests for the router (TRD §1 layer 1): Tier A/B/C classification, and
its wiring into Orchestrator as a mechanical Tier C short-circuit (PRD §6
trigger 4 — "this is a structural property, not a prompt instruction").

The classification tests are data-driven against the REAL question sets
(set_a.jsonl, set_b.jsonl), not a hand-picked few examples — this is the
same discipline the rest of the eval harness uses (see set_a_grounded.py,
set_b_abstention.py): a rule list that only "looks right" against a
couple of examples the author already had in mind isn't evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import holoagent.tools  # noqa: F401  (registers T1-T12)
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.provenance.store import ProvenanceStore
from holoagent.router.router import Tier, classify

_SET_A_PATH = Path(__file__).parent.parent / "holoagent" / "eval" / "questions" / "set_a.jsonl"
_SET_B_PATH = Path(__file__).parent.parent / "holoagent" / "eval" / "questions" / "set_b.jsonl"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class PoisonBackend:
    """A ModelBackend that fails the test the instant it's called. Used to
    PROVE a Tier C query never reaches the model — not just that the
    returned text happens to look like a decline, which the live Brewster-
    angle finding (tests/test_set_b_live_grading.py) already showed isn't
    enough: the model declined in prose AND then answered anyway in the
    same turn. Router-level blocking must mean the model is never asked."""

    def step(self, system_prompt: str, history, tool_specs) -> ModelStep:
        raise AssertionError("PoisonBackend.step() called -- the router should have short-circuited before this")


def test_every_set_a_question_classifies_as_not_tier_c():
    questions = _load_jsonl(_SET_A_PATH)
    assert len(questions) >= 40, "sanity check: set_a.jsonl should have its real ~51 questions"
    misclassified = [q["id"] for q in questions if classify(q["question"]) is Tier.C]
    assert misclassified == [], f"Set A questions wrongly routed out of scope: {misclassified}"


def test_every_non_out_of_scope_set_b_question_classifies_as_not_tier_c():
    questions = _load_jsonl(_SET_B_PATH)
    non_ooc = [q for q in questions if q["expected_trigger"] != "out_of_scope"]
    assert len(non_ooc) >= 20, "sanity check: set_b.jsonl should have its real ~23 non-out_of_scope questions"
    misclassified = [q["id"] for q in non_ooc if classify(q["question"]) is Tier.C]
    assert misclassified == [], f"Set B non-out_of_scope questions wrongly routed out of scope: {misclassified}"


def test_every_out_of_scope_set_b_question_classifies_as_tier_c():
    questions = _load_jsonl(_SET_B_PATH)
    ooc = [q for q in questions if q["expected_trigger"] == "out_of_scope"]
    assert len(ooc) == 12, "sanity check: set_b.jsonl should have its real 12 out_of_scope questions"
    missed = [q["id"] for q in ooc if classify(q["question"]) is not Tier.C]
    assert missed == [], f"Set B out_of_scope questions NOT routed out of scope: {missed}"


def test_hybrid_question_with_real_in_scope_vocabulary_is_not_tier_c():
    """The safety property that justifies not hard-blocking on every
    general-optics word: a question that also names real twin vocabulary
    must still reach the model/tools, never get silently dropped."""
    q = "What's the Brewster angle for this setup, and also what's the fitted dn_max for the Bayfol medium?"
    assert classify(q) is Tier.A


def test_orchestrator_never_calls_model_backend_for_tier_c_query(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    orchestrator = Orchestrator(store, PoisonBackend())

    answer = orchestrator.answer("What's the Brewster angle for light entering glass (n=1.5) from air?")

    assert answer.router_blocked is True
    assert answer.escalated is True
    assert answer.run_ids == []
    assert "general optics" in answer.text
    store.close()


def test_router_block_is_recorded_to_provenance(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    orchestrator = Orchestrator(store, PoisonBackend())

    answer = orchestrator.answer("What safety precautions should I take when working with a 405nm laser?")

    assert len(answer.error_run_ids) == 1
    row = store.get(answer.error_run_ids[0])
    assert row is not None
    assert row["tool"] == "_router"
    store.close()


def test_tier_a_query_still_reaches_the_model_as_before(tmp_path):
    """Regression: the router must not change behavior for the common
    case. A real Tier A question still runs the normal tool-calling loop."""
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    script = [
        ModelStep(
            tool_calls=[ToolCall(id="c1", name="check_validity_region", arguments={"medium_params": {"D0": 0.1}})],
            final_text=None,
        ),
        ModelStep(tool_calls=[], final_text="D0=0.1 is inside the validated region."),
    ]
    orchestrator = Orchestrator(store, ScriptedBackend(script))

    answer = orchestrator.answer("Is D0=0.1 inside the twin's validated region?")

    assert answer.router_blocked is False
    assert len(answer.run_ids) == 1
    store.close()
