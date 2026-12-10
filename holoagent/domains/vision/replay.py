"""Simulated camera captures of a hologram replay, with the parameters that made them.

This is step 2 of the computer-vision plan ("simulate to label"): images whose every
parameter is known, so a model can learn to read those parameters back from a real camera
image with no hand labelling.

Image model (one 2D intensity image, ``size`` x ``size`` pixels)::

    fringes   1 + V cos(2 pi (x cos t + y sin t) / period + phase)
    envelope  Gaussian beam of waist ``waist_frac * size``, centre jittered
    speckle   (1 - s) + s * S, S fully developed speckle (mean 1, contrast 1)
    defocus   Gaussian blur of width ``blur_px`` (applied to the whole optical image)
    camera    Poisson photon noise at ``photons`` per pixel at the mean, plus read noise

The labels are the quantities a camera image can actually carry:

* ``period_px`` and ``orientation_deg`` of the fringes;
* ``visibility``: the fringe visibility *as recorded*, ``V exp(-2 pi^2 blur^2 / period^2)``,
  because blur lowers it and nothing in the image can undo that;
* ``blur_px``, ``speckle`` (``s`` above, about the speckle contrast before blur), and
  ``log10_photons`` (exposure).

Everything is numpy and seeded, so a dataset is reproducible from its seed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

LABELS = ("log_period", "cos2t", "sin2t", "visibility", "blur_px", "speckle", "log10_photons")

RANGES = {
    "period_px": (4.0, 24.0),
    "visibility_set": (0.1, 1.0),
    "blur_px": (0.0, 2.0),
    "speckle": (0.0, 1.0),
    "photons": (20.0, 5000.0),
    "read_noise": (0.0, 3.0),
    "waist_frac": (0.5, 1.2),
}


@dataclass(frozen=True)
class ReplayParams:
    period_px: float
    orientation_deg: float
    visibility_set: float
    blur_px: float
    speckle: float
    photons: float
    read_noise: float
    waist_frac: float
    phase: float
    speckle_grain_px: float

    @property
    def visibility(self) -> float:
        """Fringe visibility as the camera records it (after blur)."""
        return float(self.visibility_set * np.exp(-2 * np.pi**2 * self.blur_px**2 / self.period_px**2))

    def labels(self) -> np.ndarray:
        t = np.radians(2 * self.orientation_deg)
        return np.array(
            [
                np.log(self.period_px),
                np.cos(t),
                np.sin(t),
                self.visibility,
                self.blur_px,
                self.speckle,
                np.log10(self.photons),
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["visibility"] = self.visibility
        return d


def sample_params(rng: np.random.Generator) -> ReplayParams:
    lo, hi = RANGES["period_px"]
    plo, phi = RANGES["photons"]
    return ReplayParams(
        period_px=float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
        orientation_deg=float(rng.uniform(0, 180)),
        visibility_set=float(rng.uniform(*RANGES["visibility_set"])),
        blur_px=float(rng.uniform(*RANGES["blur_px"])),
        speckle=float(rng.uniform(*RANGES["speckle"])),
        photons=float(np.exp(rng.uniform(np.log(plo), np.log(phi)))),
        read_noise=float(rng.uniform(*RANGES["read_noise"])),
        waist_frac=float(rng.uniform(*RANGES["waist_frac"])),
        phase=float(rng.uniform(0, 2 * np.pi)),
        speckle_grain_px=float(rng.uniform(1.5, 4.0)),
    )


def _gauss_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    n0, n1 = img.shape
    f0 = np.fft.fftfreq(n0)[:, None]
    f1 = np.fft.fftfreq(n1)[None, :]
    h = np.exp(-2 * np.pi**2 * sigma**2 * (f0**2 + f1**2))
    out: np.ndarray = np.real(np.fft.ifft2(np.fft.fft2(img) * h))
    return out


def speckle_pattern(size: int, grain_px: float, rng: np.random.Generator) -> np.ndarray:
    """Fully developed speckle: |circular-Gaussian field through a round pupil|^2, mean 1."""
    field = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    f0 = np.fft.fftfreq(size)[:, None]
    f1 = np.fft.fftfreq(size)[None, :]
    pupil = np.hypot(f0, f1) <= 1.0 / (2.0 * grain_px)
    s = np.abs(np.fft.ifft2(np.fft.fft2(field) * pupil)) ** 2
    out: np.ndarray = s / s.mean()
    return out


def render(p: ReplayParams, size: int = 64, rng: np.random.Generator | None = None) -> np.ndarray:
    """Noisy camera image (photon counts divided by ``photons``, so the mean is about 1)."""
    rng = rng or np.random.default_rng(0)
    y, x = np.mgrid[0:size, 0:size].astype(float)
    t = np.radians(p.orientation_deg)
    fr = 1 + p.visibility_set * np.cos(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / p.period_px + p.phase)
    c = size / 2 + rng.uniform(-0.1, 0.1, 2) * size
    w = p.waist_frac * size
    env = np.exp(-((x - c[1]) ** 2 + (y - c[0]) ** 2) / (w * w))
    sp = (1 - p.speckle) + p.speckle * speckle_pattern(size, p.speckle_grain_px, rng)
    optical = _gauss_blur(fr * sp, p.blur_px) * env
    optical = np.maximum(optical, 0) / max(optical.mean(), 1e-12)
    counts = rng.poisson(optical * p.photons) + rng.normal(0, p.read_noise, optical.shape)
    img: np.ndarray = (counts / p.photons).astype(np.float32)
    return img


def make_dataset(n: int, size: int = 64, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[ReplayParams]]:
    """``(images [n, size, size], labels [n, len(LABELS)], params)``, reproducible from ``seed``."""
    rng = np.random.default_rng(seed)
    imgs = np.empty((n, size, size), dtype=np.float32)
    labs = np.empty((n, len(LABELS)), dtype=np.float32)
    ps = []
    for i in range(n):
        p = sample_params(rng)
        imgs[i] = render(p, size, rng)
        labs[i] = p.labels()
        ps.append(p)
    return imgs, labs, ps
