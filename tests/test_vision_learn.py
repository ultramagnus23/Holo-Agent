"""Simulated replays, the replay model bundle, and the estimate_replay_parameters tool."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import holoagent.domains.vision  # noqa: F401  (registers the vision tools)
from holoagent.domains.vision import metrics
from holoagent.domains.vision.replay import ReplayParams, make_dataset, render

BASE = ReplayParams(
    period_px=8.0, orientation_deg=30.0, visibility_set=0.8, blur_px=0.0, speckle=0.0,
    photons=1e6, read_noise=0.0, waist_frac=10.0, phase=0.0, speckle_grain_px=2.0,
)


def test_clean_replay_has_the_set_period_orientation_and_visibility() -> None:
    img = render(BASE, 64, np.random.default_rng(1))
    period, angle, _ = metrics.fringe_period(img)
    assert period == pytest.approx(8.0, rel=0.08)
    assert min(abs(angle - 30.0), 180 - abs(angle - 30.0)) < 4.0
    vis = (np.percentile(img, 99.5) - np.percentile(img, 0.5)) / (np.percentile(img, 99.5) + np.percentile(img, 0.5))
    assert vis == pytest.approx(0.8, abs=0.06)


def test_blur_lowers_recorded_visibility_by_the_stated_factor() -> None:
    p = replace(BASE, blur_px=1.5)
    assert p.visibility == pytest.approx(0.8 * np.exp(-2 * np.pi**2 * 1.5**2 / 64), rel=1e-9)
    img = render(p, 64, np.random.default_rng(2))
    vis = (np.percentile(img, 99.5) - np.percentile(img, 0.5)) / (np.percentile(img, 99.5) + np.percentile(img, 0.5))
    assert vis == pytest.approx(p.visibility, abs=0.06)


def test_full_speckle_has_contrast_near_one() -> None:
    p = replace(BASE, visibility_set=0.0, speckle=1.0)
    img = render(p, 128, np.random.default_rng(3))
    assert metrics.speckle_contrast(img) == pytest.approx(1.0, abs=0.15)


def test_dataset_is_reproducible_from_its_seed() -> None:
    a, la, _ = make_dataset(4, 32, seed=7)
    b, lb, _ = make_dataset(4, 32, seed=7)
    assert np.array_equal(a, b) and np.array_equal(la, lb)


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from holoagent.domains.vision.learn import train

    out = tmp_path_factory.mktemp("rv") / "replay-tiny"
    train(out, n_train=400, n_val=100, size=32, epochs=2, batch=64, seed=0, device="cpu")
    return out


def test_bundle_round_trips_and_detects_tampering(tiny_bundle: Path, tmp_path: Path) -> None:
    import shutil

    from holoagent.domains.vision.learn import load, verify

    assert verify(tiny_bundle) == []
    moved = tmp_path / "moved"
    shutil.copytree(tiny_bundle, moved)
    m1, m2 = load(tiny_bundle), load(moved)
    img = render(replace(BASE, period_px=6.0), 32, np.random.default_rng(0))
    assert m1.predict(img) == m2.predict(img)
    with (moved / "model.safetensors").open("r+b") as fh:
        fh.seek(-4, 2)
        fh.write(b"\x00\x01\x02\x03")
    assert verify(moved) == ["hash mismatch model.safetensors"]
    with pytest.raises(ValueError, match="failed its check"):
        load(moved)


def test_tool_returns_values_with_errors_and_flags_resampling(tiny_bundle: Path) -> None:
    from holoagent.tools.registry import get_tool

    tool = get_tool("estimate_replay_parameters").fn
    img = render(replace(BASE, period_px=6.0), 32, np.random.default_rng(0))
    r = tool(image=img.tolist(), model_path=str(tiny_bundle))
    v = r.value
    assert {"period_px", "orientation_deg", "visibility", "blur_px", "speckle_strength", "photons_per_pixel"} <= set(v)
    assert "period_rel_median" in v["typical_error_on_simulated_images"]
    big = render(replace(BASE, period_px=12.0), 64, np.random.default_rng(0))
    r2 = tool(image=big.tolist(), model_path=str(tiny_bundle))
    assert not r2.in_validated_region
    assert "resampled" in (r2.diagnostic or "")


def test_tool_reports_a_missing_model(tmp_path: Path) -> None:
    from holoagent.tools.contract import ToolError
    from holoagent.tools.registry import get_tool

    with pytest.raises(ToolError, match="no trained replay model"):
        get_tool("estimate_replay_parameters").fn(image=np.ones((16, 16)).tolist(), model_path=str(tmp_path))


def test_shipped_replay_model_is_intact_and_reads_a_clean_replay() -> None:
    from holoagent.domains.vision.learn import DEFAULT_BUNDLE, load, verify
    from holoagent.tools.registry import get_tool

    assert verify(DEFAULT_BUNDLE) == []
    m = load(DEFAULT_BUNDLE)
    assert m.meta["validation"]["period_rel_median"] < 0.1
    p = replace(BASE, period_px=10.0, orientation_deg=60.0, photons=2000.0, waist_frac=1.0)
    v = get_tool("estimate_replay_parameters").fn(image=render(p, 64, np.random.default_rng(5)).tolist()).value
    assert v["period_px"] == pytest.approx(10.0, rel=0.15)
    assert min(abs(v["orientation_deg"] - 60.0), 180 - abs(v["orientation_deg"] - 60.0)) < 6.0
