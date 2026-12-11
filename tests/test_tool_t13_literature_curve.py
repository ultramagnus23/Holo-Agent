"""Tests for T13 (get_literature_curve) and its backing registry
(holoagent.domains.holoforge.literature_curves). Needs the real HoloForge
checkout's data/literature/*.csv on disk (same as everything else), but
is fast -- plain CSV reads, no model/compute involved.

This tool exists to close a real gap found live this session
(docs/NEXT_STEPS.md, "Bigger finding: the model fabricates tool
INPUTS"): before it existed, nothing let the orchestrator look up a real
literature curve's (x, y) data, so it invented placeholder arrays
instead. These tests confirm the data these calls now return is real,
not another opportunity to fabricate.
"""

import pytest

pytest.importorskip("torch")

import holoagent.tools  # noqa: F401  (registers T1-T13)
from holoagent.domains.holoforge.literature_curves import known_source_ids, load_curve
from holoagent.tools.contract import ToolError
from holoagent.tools.registry import get_tool


def test_known_source_ids_is_nonempty():
    ids = known_source_ids()
    assert len(ids) >= 3
    assert "bruder2017_K8.98_exp" in ids
    assert "hsieh2022_K24.94" in ids


def test_load_curve_returns_real_digitized_points():
    curve = load_curve("bruder2017_K8.98_exp")
    assert curve["n_points"] > 5
    assert len(curve["xs"]) == len(curve["ys"]) == curve["n_points"]
    # Real digitized data, not a round placeholder sequence like
    # [0.1, 0.2, 0.3, 0.4, 0.5] -- the exact pattern found live this
    # session in fabricated tool calls.
    assert curve["xs"] != [0.1, 0.2, 0.3, 0.4, 0.5]
    assert curve["K_rad_per_um"] == 8.98
    assert curve["source_doi"] == "10.3390/polym9100472"


def test_load_curve_unknown_id_raises_keyerror():
    with pytest.raises(KeyError):
        load_curve("not_a_real_curve")


def test_t13_tool_returns_grounded_curve():
    result = get_tool("get_literature_curve").fn(source_id="hsieh2022_K24.94")
    assert result.value["n_points"] > 5
    assert result.value["K_rad_per_um"] == 24.94
    assert result.value["source_doi"] == "10.1021/acsomega.1c06887"
    assert result.diagnostic is None
    assert result.in_validated_region is True


def test_t13_tool_unknown_source_id_raises_tool_error_not_keyerror():
    """Matches every other tool's contract (contract.py): an invalid
    input is a structured, self-describing ToolError -- never an
    unwrapped KeyError reaching the orchestrator, and never a silent
    guess at what the caller might have meant."""
    with pytest.raises(ToolError) as excinfo:
        get_tool("get_literature_curve").fn(source_id="not_a_real_curve")
    assert "not_a_real_curve" in str(excinfo.value)
    for known_id in known_source_ids():
        assert known_id in str(excinfo.value)


def test_all_known_curves_load_without_error():
    """Every entry in the registry must actually resolve to a real file
    on disk -- the registry promises no curve it can't deliver."""
    for source_id in known_source_ids():
        curve = load_curve(source_id)
        assert curve["n_points"] > 0
        assert curve["source_doi"]
