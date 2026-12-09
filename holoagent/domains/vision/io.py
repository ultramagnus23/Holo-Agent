"""Load a 2D image for a vision tool.

Large images do not belong inline in JSON, so tools accept either ``image`` (a 2D list) or
``path`` (a ``.npy`` array or a binary ``.pgm`` file; PNG and TIFF through Pillow when it is
installed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from holoagent.tools.contract import MissingParameterError, ToolError


def _read_pgm(p: Path) -> np.ndarray:
    data = p.read_bytes()
    parts: list[bytes] = []
    i = 0
    while len(parts) < 4:
        while data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while data[i : i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j : j + 1].isspace():
            j += 1
        parts.append(data[i:j])
        i = j
    magic, w, h, mx = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    if magic != b"P5":
        raise ToolError(f"{p.name}: only binary PGM (P5) is supported")
    i += 1
    dt = np.uint8 if mx < 256 else np.dtype(">u2")
    return np.frombuffer(data[i:], dtype=dt, count=w * h).reshape(h, w).astype(float)


def load_image(image: list | None, path: str | None, name: str = "image") -> np.ndarray:
    if image is None and path is None:
        raise MissingParameterError(name)
    if image is not None and path is not None:
        raise ToolError(f"give either {name} or {name}_path, not both")
    if image is not None:
        arr = np.asarray(image, dtype=float)
    else:
        p = Path(str(path)).expanduser()
        if not p.exists():
            raise ToolError(f"no such file: {p}")
        suf = p.suffix.lower()
        if suf == ".npy":
            arr = np.load(p, allow_pickle=False).astype(float)
        elif suf == ".pgm":
            arr = _read_pgm(p)
        else:
            try:
                from PIL import Image
            except ImportError as exc:
                raise ToolError(f"{p.name}: reading {suf} needs Pillow; save the image as .npy instead") from exc
            arr = np.asarray(Image.open(p).convert("F"), dtype=float)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., :3] @ np.array([0.299, 0.587, 0.114])
    if arr.ndim != 2:
        raise ToolError(f"{name} must be a 2D image, got shape {arr.shape}")
    if min(arr.shape) < 8:
        raise ToolError(f"{name} is too small ({arr.shape}); need at least 8x8 pixels")
    if not np.all(np.isfinite(arr)):
        raise ToolError(f"{name} contains NaN or infinite values")
    return arr
