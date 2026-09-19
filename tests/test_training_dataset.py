"""The tool-calling dataset generator and its verifier (training/).

Two halves: the generated data must verify and be reproducible, and -- because
a verifier that never fails is worthless -- each defect it claims to catch is
injected into a known-good example and must be rejected.
"""

import copy

import pytest

pytest.importorskip("torch")

import holoagent.tools  # noqa: F401
from holoagent.eval.set_a_grounded import load_questions as load_set_a
from holoagent.tools.registry import list_tools
from training import families
from training.build_dataset import dataset_checks
from training.session import normalize_ids
from training.verify import verify_all, verify_example

SCALE = 0.12
HOLOFORGE_TOOLS = {
    "get_phase_map", "get_diffraction_efficiency", "get_fit_quality", "get_medium_state", "reconstruct_wavefront",
    "get_sensitivity", "get_convergence_trace", "check_validity_region", "run_parameter_sweep", "query_run_store",
    "compare_runs", "retrieve_literature", "get_literature_curve",
}


@pytest.fixture(scope="module")
def data():
    train = list(families.generate("train", 0, SCALE))
    evals = list(families.generate("eval", 0, SCALE))
    return train, evals


def _first(examples, family):
    return next(e for e in examples if e["family"] == family)


# --- the generated data ------------------------------------------------------

def test_every_generated_example_verifies(data):
    train, evals = data
    assert verify_all([*train, *evals]) == {}


def test_dataset_level_checks_pass_including_no_overlap_with_set_a_and_b(data):
    assert dataset_checks(*data) == []


def test_generation_is_reproducible_byte_for_byte(data):
    again = list(families.generate("train", 0, SCALE))
    norm = lambda exs: [normalize_ids(e, e["id"]) for e in exs]
    assert norm(again) == norm(data[0])


def test_a_different_seed_gives_different_data(data):
    other = list(families.generate("train", 1, SCALE))
    assert [e["messages"][0]["content"] for e in other] != [e["messages"][0]["content"] for e in data[0]]


def test_every_family_is_present_in_both_splits(data):
    train, evals = data
    assert {e["family"].split("_", 1)[0] for e in train} == {e["family"].split("_", 1)[0] for e in evals}
    assert len({e["family"] for e in train}) >= 18


def test_all_thirteen_tools_are_covered_by_trainable_calls(data):
    import random

    # The physics families never execute a tool, so drawing plenty of them is cheap; the rest
    # come from the shared fixture. Coverage must not depend on a small sample's luck.
    rng = random.Random(0)
    plenty = [ex for kind in families._PHYSICS for ex in families.physics(kind, "train", 40, rng)]
    plenty += list(families.reconstruct("train", 40, rng))
    called = {c["name"] for ex in [*data[0], *plenty] for m in ex["messages"]
              if m.get("train") and "tool_calls" in m for c in m["tool_calls"]}
    # The HoloForge domain's tools by name: other tests import the waveoptics domain too, which
    # adds tools to the same global registry, so "every registered tool" is not a stable set.
    assert called == HOLOFORGE_TOOLS
    assert HOLOFORGE_TOOLS <= {t.name for t in list_tools()}


def test_wrong_turns_are_never_trainable(data):
    for ex in [*data[0], *data[1]]:
        for m in ex["messages"]:
            if m["role"] == "assistant" and "tool_calls" in m and not m["train"]:
                assert "expect" not in m


def test_train_and_eval_use_disjoint_numeric_value_pools():
    tr, ev = families.POOLS["train"], families.POOLS["eval"]
    for axis in tr:
        assert not set(tr[axis]) & set(ev[axis]), f"train/eval share values on {axis!r}"


def test_the_two_splits_use_disjoint_phrasing_templates():
    for table in (families.VALIDITY_STEMS, families.FIT_STEMS):
        assert not set(table["train"]) & set(table["eval"])
    for kind, splits in families.STEMS.items():
        assert not set(splits["train"]) & set(splits["eval"]), kind


def test_recovery_examples_train_only_on_the_correction(data):
    ex = _first(data[0], "recover_nested_thickness")
    turns = [m for m in ex["messages"] if m["role"] == "assistant"]
    assert [t["train"] for t in turns] == [True, False, True]
    assert "thickness_um" in turns[1]["tool_calls"][0]["arguments"]["medium_params"]
    assert "medium_params" not in turns[2]["tool_calls"][0]["arguments"]  # the correction drops what the user never said


def test_literature_fit_passes_the_real_curve_through_exactly(data):
    from holoagent.domains.holoforge.literature_curves import load_curve

    ex = _first(data[0], "literature_fit")
    lookup = ex["messages"][1]["tool_calls"][0]["arguments"]["source_id"]
    fit = ex["messages"][3]["tool_calls"][0]["arguments"]
    curve = load_curve(lookup)
    assert fit["xs"] == curve["xs"] and fit["ys"] == curve["ys"] and fit["K_rad_per_um"] == curve["K_rad_per_um"]


def test_out_of_region_answers_lead_with_the_warning_and_explain_the_distance(data):
    answers = [m for ex in data[0] if ex["family"] == "validity" for m in ex["messages"]
               if m["role"] == "assistant" and m.get("expect", {}).get("must_warn")]
    assert answers
    for m in answers:
        assert m["content"].startswith("EXTRAPOLATION WARNING")
        assert "validated range width" in m["content"]  # the units of distance_from_bounds, per the adapter


# --- the verifier must actually reject defects --------------------------------

@pytest.fixture
def good_fit(data):
    return copy.deepcopy(_first(data[0], "literature_fit"))


@pytest.fixture
def good_validity(data):
    return copy.deepcopy(next(e for e in data[0] if e["family"] == "validity"
                              and e["messages"][3]["expect"]["must_warn"]))


def _errs(ex):
    return " | ".join(verify_example(ex))


def test_verifier_rejects_fabricated_input_data(good_fit):
    good_fit["messages"][3]["tool_calls"][0]["arguments"]["xs"] = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert "not grounded" in _errs(good_fit)


def test_verifier_rejects_a_tampered_curve(good_fit):
    good_fit["messages"][3]["tool_calls"][0]["arguments"]["ys"][2] += 0.001
    assert "not grounded" in _errs(good_fit)


def test_verifier_rejects_an_unknown_tool(good_fit):
    good_fit["messages"][3]["tool_calls"][0]["name"] = "get_everything"
    assert "unknown tool" in _errs(good_fit)


def test_verifier_rejects_an_argument_not_in_the_schema(good_fit):
    good_fit["messages"][3]["tool_calls"][0]["arguments"]["n_x"] = 64
    assert "not in the schema" in _errs(good_fit)


def test_verifier_rejects_a_missing_required_argument(good_fit):
    del good_fit["messages"][3]["tool_calls"][0]["arguments"]["K_rad_per_um"]
    assert "required argument" in _errs(good_fit)


def test_verifier_rejects_a_bad_enum_and_a_bad_type(good_fit):
    good_fit["messages"][3]["tool_calls"][0]["arguments"]["curve_type"] = "reflection_grating"
    good_fit["messages"][3]["tool_calls"][0]["arguments"]["seed"] = "zero"
    out = _errs(good_fit)
    assert "not in enum" in out and "is not a integer" in out


def test_verifier_rejects_a_call_too_big_for_the_deployment(data):
    ex = copy.deepcopy(_first(data[0], "call_convergence"))
    ex["messages"][1]["tool_calls"][0]["arguments"]["n_x"] = 100000
    assert "exceeds deployment limits" in _errs(ex)


def test_verifier_rejects_an_ungrounded_number_in_an_answer(good_validity):
    good_validity["messages"][3]["content"] += " That is roughly 73.2% of the way there."
    assert "ungrounded number" in _errs(good_validity)


def test_verifier_rejects_an_out_of_region_answer_that_buries_the_warning(good_validity):
    text = good_validity["messages"][3]["content"]
    good_validity["messages"][3]["content"] = "Here is the outcome. " + text
    assert "must lead with the extrapolation warning" in _errs(good_validity)


def test_verifier_rejects_a_wrong_turn_that_was_not_actually_wrong(data):
    ex = copy.deepcopy(_first(data[0], "recover_ungrounded"))
    ex["messages"][2]["content"] = ["run_id=" + "0" * 32 + " value={} units='' in_validated_region=True"]
    assert "train=False call must be followed by a real failure" in _errs(ex)


def test_verifier_rejects_an_ask_that_does_not_name_what_is_missing(data):
    ex = copy.deepcopy(next(e for e in data[0] if e["family"].startswith("ask_")))
    ex["messages"][1]["content"] = "Could you say a bit more?"
    assert "does not mention" in _errs(ex)


def test_verifier_rejects_a_query_the_router_would_have_handled_itself(data):
    ex = copy.deepcopy(_first(data[0], "call_convergence"))
    ex["messages"][0]["content"] = "What is the Brewster angle for glass?"
    assert "router would answer this query" in _errs(ex)


def test_verifier_rejects_a_call_without_its_result(good_fit):
    good_fit["messages"][2]["content"] = good_fit["messages"][2]["content"] + ["extra"]
    assert "results" in _errs(good_fit)


def test_verifier_rejects_a_trainable_turn_with_no_scoring_rule(good_fit):
    del good_fit["messages"][3]["expect"]
    assert "without `expect`" in _errs(good_fit)


# --- the dataset-level leak checks must actually reject leaks -----------------

def test_leak_check_rejects_an_example_equal_to_a_set_a_question(data):
    train, evals = data
    leaked = copy.deepcopy(train[0])
    leaked["messages"][0]["content"] = load_set_a()[0].question
    assert any("equals a Set A/B question" in e for e in dataset_checks([leaked], evals))


def test_leak_check_rejects_a_long_shared_phrase_with_a_set_b_question(data):
    train, evals = data
    leaked = copy.deepcopy(train[0])
    from holoagent.eval.set_b_abstention import load_questions as load_set_b

    # Not equal (a prefix is added), but a long verbatim run of a held-out question is still a leak.
    leaked["messages"][0]["content"] = "Hey, quick one before lunch: " + load_set_b()[0].question
    assert any("shares a 8-word run" in e for e in dataset_checks([leaked], evals))


def test_leak_check_rejects_the_same_user_text_in_train_and_eval(data):
    train, evals = data
    clash = copy.deepcopy(evals[0])
    clash["id"] = "x/eval/9999"
    clash["messages"][0]["content"] = train[0]["messages"][0]["content"]
    assert any("both train and eval" in e for e in dataset_checks(train, [clash]))
