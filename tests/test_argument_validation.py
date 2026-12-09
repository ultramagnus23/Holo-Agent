"""Tests for the orchestrator's pre-call argument check (argument_problem)
and the grading split between "called" and "attempted" (NEXT_STEPS item 3).

Found in the Sep 2026 full grading run: several Set A misses were the right
tool called with a wrong argument (an extra ``n_x`` on ``get_fit_quality``,
a missing ``K_rad_per_um``). The bare TypeError named the bad argument but
not the valid ones, and the grader counted the call as "tool not called".
Fast: ScriptedBackend and store-only tools, no HoloForge compute.
"""

import holoagent.tools  # noqa: F401  (registers T1-T12)
from holoagent.eval.set_a_grounded import SetAQuestion, grade_question
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.orchestrator.orchestrator import Orchestrator, argument_problem
from holoagent.provenance.store import ProvenanceStore
from holoagent.tools.registry import get_tool


def test_well_formed_call_has_no_problem():
    spec = get_tool("compare_runs")
    assert argument_problem(spec, {"run_id_a": "a", "run_id_b": "b"}) is None


def test_unexpected_argument_is_named_with_the_valid_ones():
    msg = argument_problem(get_tool("get_fit_quality"), {
        "curve_type": "growth_dn", "K_rad_per_um": 8.0, "xs": [0.0], "ys": [0.0], "n_x": 512,
    })
    assert msg is not None
    assert "unexpected argument(s) 'n_x'" in msg
    assert "K_rad_per_um (required)" in msg
    assert "n_starts" in msg  # optional ones are listed too


def test_missing_required_argument_says_ask_the_user_not_guess():
    msg = argument_problem(get_tool("get_fit_quality"), {"curve_type": "growth_dn", "xs": [0], "ys": [0]})
    assert msg is not None
    assert "missing required argument(s) 'K_rad_per_um'" in msg
    assert "ask the user" in msg
    assert "never invent" in msg


def test_non_object_arguments_are_rejected():
    assert "JSON object" in argument_problem(get_tool("compare_runs"), ["a", "b"])  # type: ignore[arg-type]


def test_invalid_call_is_not_executed_and_the_model_can_correct_it(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    script = [
        ModelStep(tool_calls=[ToolCall(id="c1", name="query_run_store", arguments={"n_x": 512})], final_text=None),
        ModelStep(tool_calls=[ToolCall(id="c2", name="query_run_store", arguments={})], final_text=None),
        ModelStep(tool_calls=[], final_text="Here are the stored runs."),
    ]
    backend = ScriptedBackend(script)
    answer = Orchestrator(store, backend).answer("What runs are stored?")

    assert answer.text == "Here are the stored runs."
    assert len(answer.error_run_ids) == 1
    bad = store.get(answer.error_run_ids[0])
    assert bad["tool"] == "query_run_store"
    assert "unexpected argument(s) 'n_x'" in bad["outputs_json"]
    assert len(answer.run_ids) == 1  # the corrected call ran
    assert store.get(answer.run_ids[0])["tool"] == "query_run_store"


def test_grading_separates_wrong_arguments_from_wrong_tool(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    script = [
        ModelStep(
            tool_calls=[ToolCall(id="c1", name="compare_runs", arguments={"run_id_a": "x", "n_x": 3})],
            final_text=None,
        ),
        ModelStep(tool_calls=[], final_text="The comparison call failed."),
    ]
    question = SetAQuestion(
        id="test_q",
        question="Compare runs x and y.",
        evidence="test fixture, not a real HoloForge citation",
        expected_tools=["compare_runs"],
        status="documented_historical",
    )
    result = grade_question(Orchestrator(store, ScriptedBackend(script)), store, question)

    assert result.tools_called == []
    assert result.expected_tools_satisfied is False  # it never ran successfully...
    assert result.tools_attempted == ["compare_runs"]
    assert result.expected_tools_attempted is True  # ...but it was the right tool
    store.close()
