"""Vision domain: every metric checked against a case with a known answer."""

import numpy as np
import pytest

import holoagent.domains.vision  # noqa: F401  (registers the vision tools)
from holoagent.domains.vision import metrics
from holoagent.tools.contract import MissingParameterError, ToolError
from holoagent.tools.registry import get_tool


def _speckle(n=256, seed=0):
    rng = np.random.default_rng(seed)
    return np.abs(np.fft.fft2(np.exp(2j * np.pi * rng.random((n, n))))) ** 2


def _fringe(n=128, period=8.0, axis=1):
    y, x = np.mgrid[:n, :n]
    c = x if axis == 1 else y
    return 1 + np.cos(2 * np.pi * c / period)


def test_identical_images():
    img = _fringe()
    r = get_tool("measure_image_quality").fn(image=img.tolist(), reference=img.tolist())
    assert r.value["identical"] is True and r.value["psnr_db"] is None
    assert r.value["ssim"] == pytest.approx(1.0)
    assert r.value["nmse"] == 0.0
    assert r.value["pearson"] == pytest.approx(1.0)


def test_psnr_matches_known_noise():
    rng = np.random.default_rng(1)
    ref = rng.random((128, 128))
    noisy = ref + rng.normal(0, 0.05, ref.shape)
    expected = 10 * np.log10((ref.max() - ref.min()) ** 2 / np.mean((noisy - ref) ** 2))
    assert metrics.psnr(noisy, ref, float(ref.max() - ref.min())) == pytest.approx(expected)
    assert metrics.ssim(noisy, ref, 1.0) < metrics.ssim(ref, ref, 1.0)


def test_brightness_scale_is_normalized_away():
    ref = _fringe() + 0.5
    r = get_tool("measure_image_quality").fn(image=(3.0 * ref).tolist(), reference=ref.tolist())
    assert r.value["nmse"] == pytest.approx(0.0, abs=1e-20)
    assert r.value["pearson"] == pytest.approx(1.0)


def test_fully_developed_speckle_has_unit_contrast():
    assert metrics.speckle_contrast(_speckle()) == pytest.approx(1.0, abs=0.02)
    assert metrics.speckle_contrast(np.ones((32, 32))) == 0.0


@pytest.mark.parametrize("period,axis,angle", [(8.0, 1, 0.0), (16.0, 1, 0.0), (8.0, 0, 90.0)])
def test_fringe_period_and_orientation(period, axis, angle):
    r = get_tool("analyze_intensity_image").fn(image=_fringe(period=period, axis=axis).tolist(), pixel_pitch_um=6.4)
    assert r.value["fringe_period_px"] == pytest.approx(period, rel=1e-6)
    assert r.value["fringe_orientation_deg"] == pytest.approx(angle)
    assert r.value["fringe_period_um"] == pytest.approx(period * 6.4)
    assert r.diagnostic is None


def test_speckle_has_no_dominant_fringe():
    r = get_tool("analyze_intensity_image").fn(image=_speckle(64).tolist())
    assert r.diagnostic is not None


def test_energy_share_in_roi():
    img = np.zeros((32, 32))
    img[8:16, 8:16] = 1.0
    img[0, 0] = 64.0  # same energy as the square
    r = get_tool("analyze_intensity_image").fn(image=img.tolist(), roi=[8, 16, 8, 16])
    assert r.value["energy_share_in_roi"] == pytest.approx(0.5)


def test_loads_npy_and_pgm(tmp_path):
    img = (_fringe() * 100).astype(np.uint8)
    np.save(tmp_path / "a.npy", img)
    (tmp_path / "a.pgm").write_bytes(b"P5\n# test\n128 128\n255\n" + img.tobytes())
    a = get_tool("analyze_intensity_image").fn(image_path=str(tmp_path / "a.npy"))
    b = get_tool("analyze_intensity_image").fn(image_path=str(tmp_path / "a.pgm"))
    assert a.value["fringe_period_px"] == b.value["fringe_period_px"] == pytest.approx(8.0)


def test_input_errors():
    tool = get_tool("analyze_intensity_image").fn
    with pytest.raises(MissingParameterError):
        tool()
    with pytest.raises(ToolError, match="2D"):
        tool(image=[1.0, 2.0, 3.0])
    with pytest.raises(ToolError, match="negative"):
        tool(image=(-_fringe()).tolist())
    with pytest.raises(ToolError, match="shape"):
        get_tool("measure_image_quality").fn(image=_fringe(64).tolist(), reference=_fringe(128).tolist())
