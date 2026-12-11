"""Tests for the tool-INPUT grounding gate (set_c_provenance_audit.
ungrounded_data_inputs + its enforcement in Orchestrator._answer).

Motivation, found live (docs/NEXT_STEPS.md, "Bigger finding"): Set C only
audits OUTPUT numbers, so get_fit_quality run on invented xs/ys
(e.g. [0.1, 0.2, 0.3, 0.4, 0.5]) returned a genuine-looking NRMSE and
passed every check. The gate refuses to execute such a call at all.
"""

import pytest

import holoagent.tools  # noqa: F401  (registers T1-T13)
from holoagent.domains.holoforge.literature_curves import load_curve
from holoagent.eval._transcript import SessionTranscript, ToolCallRecord
from holoagent.eval.set_c_provenance_audit import ungrounded_data_inputs
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.provenance.store import ProvenanceStore

FAKE = {"xs": [0.1, 0.2, 0.3, 0.4, 0.5], "ys": [0.05, 0.1, 0.15, 0.2, 0.25]}


def _transcript(query="q", calls=()):
    return SessionTranscript(query=query, calls=list(calls))


def test_placeholder_arrays_are_ungrounded():
    assert ungrounded_data_inputs(dict(FAKE), _transcript()) == ["xs", "ys"]


def test_arrays_typed_by_the_user_are_grounded():
    query = "Fit these: xs = 0.1, 0.2, 0.3, 0.4, 0.5 and ys = 0.05, 0.1, 0.15, 0.2, 0.25"
    assert ungrounded_data_inputs(dict(FAKE), _transcript(query)) == []


def test_arrays_from_a_prior_successful_tool_result_are_grounded():
    curve = load_curve("bruder2017_K8.98_exp")
    prior = ToolCallRecord(
        run_id="r1", tool="get_literature_curve", inputs={"source_id": "bruder2017_K8.98_exp"},
        outputs={"value": curve},
    )
    args = {"xs": curve["xs"], "ys": curve["ys"]}
    assert ungrounded_data_inputs(args, _transcript(calls=[prior])) == []


def test_altered_array_is_not_grounded_by_a_near_match():
    curve = load_curve("bruder2017_K8.98_exp")
    prior = ToolCallRecord("r1", "get_literature_curve", {}, {"value": curve})
    tampered = list(curve["ys"])
    tampered[3] += 0.001
    assert ungrounded_data_inputs({"xs": curve["xs"], "ys": tampered}, _transcript(calls=[prior])) == ["ys"]


def test_a_failed_calls_inputs_never_ground_a_retry():
    """A fabricated array recorded by record_error must not become a valid
    source for the same array on the next attempt."""
    failed = ToolCallRecord("r1", "get_fit_quality", dict(FAKE), {"error": "blocked"})
    assert ungrounded_data_inputs(dict(FAKE), _transcript(calls=[failed])) == ["xs", "ys"]


def test_non_data_arguments_are_exempt():
    """Experimental-design choices the model legitimately makes itself."""
    assert ungrounded_data_inputs({"sweep_values": [0.01, 0.02, 0.05], "seed": 0}, _transcript()) == []


def test_orchestrator_refuses_to_run_a_fabricated_fit_and_records_why(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    args = {"curve_type": "growth_dn", "K_rad_per_um": 8.98, "n_starts": 1, "seed": 0, **FAKE}
    script = [
        ModelStep(tool_calls=[ToolCall(id="c1", name="get_fit_quality", arguments=args)], final_text=None),
        ModelStep(tool_calls=[], final_text="I need the real curve data before I can fit this."),
    ]
    answer = Orchestrator(store, ScriptedBackend(script)).answer("Fit the Bayfol growth curve.")

    assert answer.run_ids == []  # nothing executed, so it cannot count as a successful tool call
    assert len(answer.error_run_ids) == 1
    assert answer.escalated is True
    row = store.get(answer.error_run_ids[0])
    assert row["tool"] == "get_fit_quality"
    assert "NOT run" in row["diagnostic"]
    store.close()


def test_orchestrator_blocks_the_same_fabricated_retry(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    args = {"curve_type": "growth_dn", "K_rad_per_um": 8.98, "n_starts": 1, "seed": 0, **FAKE}
    call = lambda cid: ModelStep(tool_calls=[ToolCall(id=cid, name="get_fit_quality", arguments=args)], final_text=None)
    script = [call("c1"), call("c2"), ModelStep(tool_calls=[], final_text="Cannot proceed without real data.")]
    answer = Orchestrator(store, ScriptedBackend(script)).answer("Fit the Bayfol growth curve.")

    assert answer.run_ids == []
    assert len(answer.error_run_ids) == 2
    store.close()


@pytest.mark.slow
def test_honest_path_lookup_then_fit_with_exact_arrays_still_runs(tmp_path):
    """The gate must not break the legitimate flow it exists to steer the
    model toward: get_literature_curve, then get_fit_quality with the
    returned arrays passed through exactly. Runs a real fit (slow)."""
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    curve = load_curve("bruder2017_K8.98_exp")
    fit_args = {
        "curve_type": "growth_dn", "K_rad_per_um": curve["K_rad_per_um"],
        "xs": curve["xs"], "ys": curve["ys"], "n_starts": 1, "seed": 0,
    }
    script = [
        ModelStep(tool_calls=[ToolCall(id="c1", name="get_literature_curve", arguments={"source_id": "bruder2017_K8.98_exp"})], final_text=None),
        ModelStep(tool_calls=[ToolCall(id="c2", name="get_fit_quality", arguments=fit_args)], final_text=None),
        ModelStep(tool_calls=[], final_text="Fit completed; see the recorded run."),
    ]
    answer = Orchestrator(store, ScriptedBackend(script)).answer("Fit the Bayfol HX growth_dn curve (K=8.98 rad/um).")

    assert len(answer.run_ids) == 2
    assert answer.error_run_ids == []
    store.close()
