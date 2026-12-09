"""measure_image_quality: compare a recorded or reconstructed image with its target."""

from __future__ import annotations

import numpy as np

from holoagent.domains.vision import metrics
from holoagent.domains.vision.io import load_image
from holoagent.tools._util import call_adapter, compute_input_hash, new_run_id
from holoagent.tools.contract import ToolError, ToolResult
from holoagent.tools.registry import register

SCHEMA = {
    "type": "object",
    "properties": {
        "image": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "2D image to score, as rows of numbers"},
        "image_path": {"type": "string", "description": "Path to the image instead (.npy, or .pgm; .png/.tif need Pillow)"},
        "reference": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "2D target image, same shape"},
        "reference_path": {"type": "string", "description": "Path to the target image instead"},
        "normalize": {"type": "boolean", "description": "Scale both images to equal mean before comparing (default true). Holographic reconstructions differ from targets by an overall brightness factor."},
    },
    "required": [],
    "additionalProperties": False,
}


@register(
    name="measure_image_quality",
    json_schema=SCHEMA,
    description=(
        "Score a 2D image (a reconstruction or a camera capture) against its target image: PSNR (dB), "
        "SSIM, normalized mean-square error, Pearson correlation, and the speckle contrast of each. "
        "Give each image inline or as a file path."
    ),
    source_module="vision.metrics",
)
def measure_image_quality(
    image: list | None = None,
    image_path: str | None = None,
    reference: list | None = None,
    reference_path: str | None = None,
    normalize: bool = True,
) -> ToolResult:
    inputs = dict(image=image, image_path=image_path, reference=reference, reference_path=reference_path, normalize=normalize)
    input_hash = compute_input_hash(inputs)
    img = load_image(image, image_path, "image")
    ref = load_image(reference, reference_path, "reference")
    if img.shape != ref.shape:
        raise ToolError(f"image {img.shape} and reference {ref.shape} differ in shape")
    if normalize and img.mean() > 0:
        img = img * (ref.mean() / img.mean())
    rng = float(ref.max() - ref.min()) or 1.0
    p = call_adapter("psnr", metrics.psnr, img, ref, rng)
    val = {
        "psnr_db": None if p == float("inf") else p,
        "identical": p == float("inf"),
        "ssim": call_adapter("ssim", metrics.ssim, img, ref, rng),
        "nmse": metrics.nmse(img, ref),
        "pearson": metrics.pearson(img, ref),
        "speckle_contrast_image": metrics.speckle_contrast(img),
        "speckle_contrast_reference": metrics.speckle_contrast(ref),
        "shape": list(img.shape),
        "normalized": bool(normalize),
    }
    flat = float(np.std(ref)) == 0.0
    return ToolResult(
        value=val,
        units="psnr in dB; ssim, nmse, pearson, speckle contrast dimensionless",
        in_validated_region=not flat,
        distance_from_bounds=None,
        run_id=new_run_id(),
        input_hash=input_hash,
        diagnostic="reference image is constant: SSIM and Pearson are not meaningful" if flat else None,
    )
