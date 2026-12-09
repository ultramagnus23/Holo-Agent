"""analyze_intensity_image: measurements of one intensity image with no target."""

from __future__ import annotations

import numpy as np

from holoagent.domains.vision import metrics
from holoagent.domains.vision.io import load_image
from holoagent.tools._util import compute_input_hash, new_run_id
from holoagent.tools.contract import ToolError, ToolResult
from holoagent.tools.registry import register

SCHEMA = {
    "type": "object",
    "properties": {
        "image": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "2D intensity image, as rows of numbers"},
        "image_path": {"type": "string", "description": "Path to the image instead (.npy, or .pgm; .png/.tif need Pillow)"},
        "pixel_pitch_um": {"type": "number", "description": "Camera or SLM pixel pitch in micrometres, to report the fringe period in micrometres too"},
        "roi": {"type": "array", "items": {"type": "integer"}, "description": "Region of interest [row_start, row_end, col_start, col_end] for the energy share"},
    },
    "required": [],
    "additionalProperties": False,
}


@register(
    name="analyze_intensity_image",
    json_schema=SCHEMA,
    description=(
        "Measure one 2D intensity image (e.g. a camera capture of a hologram replay): mean, contrast, "
        "speckle contrast, dynamic range, entropy, the dominant fringe period and orientation from the "
        "power spectrum, and the share of energy inside an optional region of interest."
    ),
    source_module="vision.metrics",
)
def analyze_intensity_image(
    image: list | None = None,
    image_path: str | None = None,
    pixel_pitch_um: float | None = None,
    roi: list | None = None,
) -> ToolResult:
    inputs = dict(image=image, image_path=image_path, pixel_pitch_um=pixel_pitch_um, roi=roi)
    input_hash = compute_input_hash(inputs)
    img = load_image(image, image_path, "image")
    if np.any(img < 0):
        raise ToolError("intensity image has negative values; pass intensity, not field amplitude or phase")
    period, angle, share = metrics.fringe_period(img)
    lo, hi = float(np.percentile(img, 1)), float(np.percentile(img, 99))
    val = {
        "mean": float(img.mean()),
        "michelson_contrast": float((img.max() - img.min()) / (img.max() + img.min())) if img.max() + img.min() > 0 else float("nan"),
        "speckle_contrast": metrics.speckle_contrast(img),
        "dynamic_range_p99_p1": hi / lo if lo > 0 else float("inf"),
        "entropy_bits": metrics.entropy_bits(img),
        "fringe_period_px": period,
        "fringe_orientation_deg": angle,
        "fringe_peak_power_share": share,
        "shape": list(img.shape),
    }
    if pixel_pitch_um is not None:
        val["fringe_period_um"] = period * float(pixel_pitch_um)
    if roi is not None:
        if len(roi) != 4:
            raise ToolError("roi must be [row_start, row_end, col_start, col_end]")
        val["energy_share_in_roi"] = metrics.efficiency_in_roi(img, tuple(int(x) for x in roi))
    periodic = share >= 0.2
    return ToolResult(
        value=val,
        units="intensity units of the input; period in px (and um if pitch given); angles in degrees",
        in_validated_region=True,
        distance_from_bounds=None,
        run_id=new_run_id(),
        input_hash=input_hash,
        diagnostic=None if periodic else "no dominant fringe: the period is the strongest spectral peak, not a clear grating",
    )
