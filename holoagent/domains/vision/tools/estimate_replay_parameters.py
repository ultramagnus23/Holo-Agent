"""estimate_replay_parameters: read replay parameters off a camera image with the learned model."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from holoagent.domains.vision.io import load_image
from holoagent.tools._util import compute_input_hash, new_run_id
from holoagent.tools.contract import ToolError, ToolResult
from holoagent.tools.registry import register

SCHEMA = {
    "type": "object",
    "properties": {
        "image": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "2D intensity image, as rows of numbers"},
        "image_path": {"type": "string", "description": "Path to the image instead (.npy, or .pgm; .png/.tif need Pillow)"},
        "model_path": {"type": "string", "description": "Folder of a trained replay model; default is the bundled replay-v1 or $HOLOAGENT_REPLAY_MODEL"},
    },
    "required": [],
    "additionalProperties": False,
}


@lru_cache(maxsize=4)
def _model(path: str):  # type: ignore[no-untyped-def]
    from holoagent.domains.vision.learn import load

    return load(path)


def _default_path() -> Path:
    from holoagent.domains.vision.learn import DEFAULT_BUNDLE

    return Path(os.environ.get("HOLOAGENT_REPLAY_MODEL", DEFAULT_BUNDLE))


@register(
    name="estimate_replay_parameters",
    json_schema=SCHEMA,
    description=(
        "Estimate, from one camera image of a hologram replay, the fringe period and orientation, the recorded "
        "fringe visibility, the defocus blur, the speckle strength and the exposure (photons per pixel), using a "
        "small image model trained on simulated replays. Each value comes with the model's typical error on "
        "held-out simulated images; real captures will be worse."
    ),
    source_module="vision.learn",
)
def estimate_replay_parameters(
    image: list | None = None,
    image_path: str | None = None,
    model_path: str | None = None,
) -> ToolResult:
    inputs = dict(image=image, image_path=image_path, model_path=model_path)
    input_hash = compute_input_hash(inputs)
    img = load_image(image, image_path, "image")
    if np.any(img < -1e-6 * max(float(np.abs(img).max()), 1.0)) and img.mean() <= 0:
        raise ToolError("image has a non-positive mean; pass an intensity image")
    path = Path(model_path) if model_path else _default_path()
    if not (path / "bundle.json").exists():
        raise ToolError(f"no trained replay model at {path}; train one with python -m holoagent.domains.vision.learn train")
    try:
        m = _model(str(path.resolve()))
    except ValueError as e:
        raise ToolError(str(e)) from e
    est = m.predict(img)
    meta = m.meta
    lo, hi = meta["training_ranges"]["period_px"]
    size = int(meta["input_size"])
    crop = min(img.shape)
    period = est["period_px"] * crop / size  # back to the input image's pixels
    out_of_range = []
    if not (lo <= est["period_px"] <= hi):
        out_of_range.append("period")
    if crop != size:
        out_of_range.append(f"image resampled from {crop} px to {size} px")
    val = {
        "period_px": period,
        "orientation_deg": est["orientation_deg"],
        "visibility": est["visibility"],
        "blur_px": est["blur_px"] * crop / size,
        "speckle_strength": est["speckle"],
        "photons_per_pixel": est["photons"],
        "typical_error_on_simulated_images": meta["validation"],
        "model": {"path": str(path), "format": meta["format"], "trained_on": "simulated replays only"},
    }
    return ToolResult(
        value=val,
        units="period and blur in input pixels; orientation in degrees; visibility and speckle 0 to 1",
        in_validated_region=not out_of_range,
        distance_from_bounds=None,
        run_id=new_run_id(),
        input_hash=input_hash,
        diagnostic=None if not out_of_range else "outside the training conditions: " + "; ".join(out_of_range),
    )
