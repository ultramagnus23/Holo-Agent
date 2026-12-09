"""Image measurements used in holographic display work, numpy only.

* ``psnr``, ``nmse``, ``ssim``, ``pearson``: reconstruction against a target.
* ``speckle_contrast``: std / mean of intensity; 1 for fully developed speckle, 0 for a
  perfectly uniform field.
* ``fringe_period``: dominant spatial period from the 2D power spectrum (DC removed).
* ``efficiency_in_roi``: share of total energy that lands inside a region of interest.

SSIM follows Wang et al. 2004 with a Gaussian window (sigma 1.5, 11 px) and the standard
constants K1 = 0.01, K2 = 0.03 on the given data range.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def nmse(img: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sum((img - ref) ** 2) / max(np.sum(ref**2), 1e-30))


def psnr(img: np.ndarray, ref: np.ndarray, data_range: float) -> float:
    mse = float(np.mean((img - ref) ** 2))
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(data_range**2 / mse))


def ssim(img: np.ndarray, ref: np.ndarray, data_range: float) -> float:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    f = lambda x: gaussian_filter(x, 1.5, truncate=3.5)  # noqa: E731  (11-px window)
    mu_x, mu_y = f(img), f(ref)
    sxx = f(img * img) - mu_x**2
    syy = f(ref * ref) - mu_y**2
    sxy = f(img * ref) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2)
    return float(np.mean(num / den))


def pearson(img: np.ndarray, ref: np.ndarray) -> float:
    a, b = img.ravel() - img.mean(), ref.ravel() - ref.mean()
    d = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / d) if d > 0 else float("nan")


def speckle_contrast(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    v = img[mask] if mask is not None else img.ravel()
    m = float(np.mean(v))
    return float(np.std(v) / m) if m > 0 else float("nan")


def fringe_period(img: np.ndarray) -> tuple[float, float, float]:
    """(period in pixels, orientation in degrees, share of AC power in the peak)."""
    a = img - img.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    p = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    p[cy, cx] = 0
    total = float(p.sum())
    if total <= 0:
        return float("nan"), float("nan"), 0.0
    iy, ix = np.unravel_index(int(np.argmax(p)), p.shape)
    fy = (iy - cy) / a.shape[0]
    fx = (ix - cx) / a.shape[1]
    f = float(np.hypot(fx, fy))
    # peak share counts the symmetric pair and its immediate neighbours
    share = 0.0
    for sy, sx in ((iy, ix), (2 * cy - iy, 2 * cx - ix)):
        share += float(p[max(sy - 1, 0) : sy + 2, max(sx - 1, 0) : sx + 2].sum())
    return (1.0 / f if f > 0 else float("inf")), float(np.degrees(np.arctan2(fy, fx)) % 180), min(share / total, 1.0)


def efficiency_in_roi(img: np.ndarray, roi: tuple[int, int, int, int]) -> float:
    r0, r1, c0, c1 = roi
    tot = float(img.sum())
    return float(img[r0:r1, c0:c1].sum() / tot) if tot > 0 else float("nan")


def entropy_bits(img: np.ndarray, bins: int = 256) -> float:
    h, _ = np.histogram(img, bins=bins)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())
