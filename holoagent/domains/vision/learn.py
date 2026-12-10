"""Step 3 of the computer-vision plan: a small image model trained on simulated replays.

The model reads a camera image of a hologram replay and predicts the parameters in
:mod:`holoagent.domains.vision.replay` (fringe period and orientation, recorded visibility,
defocus blur, speckle strength and exposure). It is trained only on simulated images, whose
labels are exact, and it is stored as a portable folder in the same style as the language
model bundle::

    replay-model/
      bundle.json          format, labels, input size, label scaling, validation errors, hashes
      model.safetensors    weights

``validation`` in ``bundle.json`` holds the error of each output on held-out simulated
images, and the error of the classical spectral estimate on the same images for the period,
so every prediction can be reported with its expected error. On real camera images the error
will be larger: the gap is measured once captures exist.

Command line::

    python -m holoagent.domains.vision.learn train --out models/replay-v1 --n-train 20000
    python -m holoagent.domains.vision.learn verify --bundle models/replay-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from holoagent.domains.vision import metrics
from holoagent.domains.vision.replay import LABELS, RANGES, make_dataset
from holoagent.lm.safetensors_io import load_file, save_file

FORMAT = "holoagent-vision-bundle/1"


def features(img: np.ndarray) -> np.ndarray:
    """Two input channels: the normalised image and its normalised log power spectrum.

    The spectrum channel puts the fringe frequency at a fixed place in the input, which a
    small network reads far more easily than the fringes themselves.
    """
    a = img.astype(np.float64)
    m = a.mean()
    a = a / m - 1.0 if m > 0 else a - a.mean()
    s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2)
    s = (s - s.mean()) / (s.std() + 1e-9)
    a = a / (a.std() + 1e-9)
    return np.stack([a, s]).astype(np.float32)


class ReplayNet(nn.Module):
    def __init__(self, size: int = 64, n_out: int = len(LABELS), width: int = 32):
        super().__init__()
        w = width

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.GELU(), nn.Conv2d(o, o, 3, stride=2, padding=1), nn.GELU()
            )

        self.body = nn.Sequential(block(2, w), block(w, 2 * w), block(2 * w, 2 * w))
        side = size // 8
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2 * w * side * side, 256), nn.GELU(), nn.Linear(256, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(self.body(x))
        return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode(y: np.ndarray) -> dict[str, np.ndarray]:
    """Network outputs (in label units) to readable quantities."""
    return {
        "period_px": np.exp(y[:, 0]),
        "orientation_deg": (np.degrees(np.arctan2(y[:, 2], y[:, 1])) / 2) % 180,
        "visibility": np.clip(y[:, 3], 0, 1),
        "blur_px": np.clip(y[:, 4], 0, None),
        "speckle": np.clip(y[:, 5], 0, 1),
        "photons": 10 ** y[:, 6],
    }


def _angle_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b) % 180
    out: np.ndarray = np.minimum(d, 180 - d)
    return out


def evaluate(pred: dict[str, np.ndarray], true: dict[str, np.ndarray]) -> dict[str, float]:
    """Typical errors: median relative error for scale quantities, median absolute otherwise."""
    return {
        "period_rel_median": float(np.median(np.abs(pred["period_px"] / true["period_px"] - 1))),
        "period_rel_p90": float(np.percentile(np.abs(pred["period_px"] / true["period_px"] - 1), 90)),
        "orientation_deg_median": float(np.median(_angle_err(pred["orientation_deg"], true["orientation_deg"]))),
        "visibility_abs_median": float(np.median(np.abs(pred["visibility"] - true["visibility"]))),
        "blur_px_abs_median": float(np.median(np.abs(pred["blur_px"] - true["blur_px"]))),
        "speckle_abs_median": float(np.median(np.abs(pred["speckle"] - true["speckle"]))),
        "photons_rel_median": float(np.median(np.abs(pred["photons"] / true["photons"] - 1))),
    }


@dataclass
class TrainReport:
    out: str
    n_train: int
    n_val: int
    epochs: int
    seconds: float
    validation: dict[str, float]
    classical: dict[str, float]


def train(
    out: str | Path,
    n_train: int = 20000,
    n_val: int = 2000,
    size: int = 64,
    epochs: int = 12,
    batch: int = 128,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "auto",
    log: Any = None,
) -> TrainReport:
    t0 = time.time()
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    torch.manual_seed(seed)
    imgs, y, _ = make_dataset(n_train, size, seed)
    vimgs, vy, _ = make_dataset(n_val, size, seed + 10_000)
    x = torch.from_numpy(np.stack([features(i) for i in imgs]))
    vx = torch.from_numpy(np.stack([features(i) for i in vimgs]))
    mu, sd = y.mean(0), y.std(0) + 1e-6
    yt = torch.from_numpy((y - mu) / sd)
    net = ReplayNet(size).float().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((n_train + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gen = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_train, generator=gen)
        tot = 0.0
        for i in range(0, n_train, batch):
            idx = perm[i : i + batch]
            loss = nn.functional.mse_loss(net(x[idx].to(dev)), yt[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach().item() * len(idx)
        if log:
            log(f"epoch {ep + 1}/{epochs} train loss {tot / n_train:.4f}")
    net.eval()
    with torch.no_grad():
        vp = np.concatenate([net(vx[i : i + 512].to(dev)).cpu().numpy() for i in range(0, n_val, 512)])
    pred = _decode(vp * sd + mu)
    true = _decode(vy)
    val = evaluate(pred, true)
    # classical baseline on the same images: the spectral peak used by analyze_intensity_image
    cp = np.array([metrics.fringe_period(i)[0] for i in vimgs])
    ca = np.array([metrics.fringe_period(i)[1] for i in vimgs])
    classical = {
        "period_rel_median": float(np.median(np.abs(cp / true["period_px"] - 1))),
        "period_rel_p90": float(np.percentile(np.abs(cp / true["period_px"] - 1), 90)),
        "orientation_deg_median": float(np.median(_angle_err(ca, true["orientation_deg"]))),
    }
    secs = time.time() - t0
    save(out, net.cpu(), size, mu, sd, val, classical, {"n_train": n_train, "n_val": n_val, "epochs": epochs, "seed": seed, "seconds": round(secs, 1), "device": str(dev)})
    return TrainReport(str(out), n_train, n_val, epochs, secs, val, classical)


def save(
    out: str | Path,
    net: ReplayNet,
    size: int,
    mu: np.ndarray,
    sd: np.ndarray,
    validation: dict[str, float],
    classical: dict[str, float],
    training: dict[str, Any],
) -> Path:
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "model.safetensors.tmp"
    save_file({k: v.detach().float().contiguous() for k, v in net.state_dict().items()}, tmp, metadata={"format": "pt"})
    os.replace(tmp, d / "model.safetensors")
    meta = {
        "format": FORMAT,
        "kind": "replay-parameter-regressor",
        "labels": list(LABELS),
        "input_size": size,
        "width": net.body[0][0].out_channels,
        "label_mean": [float(v) for v in mu],
        "label_std": [float(v) for v in sd],
        "training_ranges": RANGES,
        "validation": validation,
        "classical_baseline": classical,
        "training": training,
        "files": {"model.safetensors": _sha256(d / "model.safetensors")},
        "note": "Trained on simulated replays only. Errors are on held-out simulated images; expect larger errors on real captures.",
    }
    (d / "bundle.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return d


@dataclass
class ReplayModel:
    net: ReplayNet
    meta: dict[str, Any]

    @property
    def size(self) -> int:
        return int(self.meta["input_size"])

    def predict(self, img: np.ndarray) -> dict[str, float]:
        img = np.asarray(img, dtype=np.float64)
        if img.shape != (self.size, self.size):
            img = center_resample(img, self.size)
        x = torch.from_numpy(features(img)[None])
        with torch.no_grad():
            y = self.net(x).numpy()
        y = y * np.asarray(self.meta["label_std"]) + np.asarray(self.meta["label_mean"])
        return {k: float(v[0]) for k, v in _decode(y).items()}


def center_resample(img: np.ndarray, size: int) -> np.ndarray:
    """Centre crop to a square, then area-average or repeat to ``size`` (no extra dependency)."""
    h, w = img.shape
    s = min(h, w)
    a = img[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
    if s == size:
        return a
    idx = (np.arange(size + 1) * s / size).astype(int)
    out = np.empty((size, size))
    for i in range(size):
        for j in range(size):
            blk = a[idx[i] : max(idx[i + 1], idx[i] + 1), idx[j] : max(idx[j + 1], idx[j] + 1)]
            out[i, j] = blk.mean()
    return out


def verify(directory: str | Path) -> list[str]:
    d = Path(directory)
    meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    problems = []
    for name, h in meta.get("files", {}).items():
        p = d / name
        if not p.exists():
            problems.append(f"missing {name}")
        elif _sha256(p) != h:
            problems.append(f"hash mismatch {name}")
    return problems


def load(directory: str | Path) -> ReplayModel:
    d = Path(directory)
    problems = verify(d)
    if problems:
        raise ValueError(f"bundle {d} failed its check: {'; '.join(problems)}")
    meta = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ValueError(f"{d} is not a {FORMAT} bundle")
    net = ReplayNet(meta["input_size"], len(meta["labels"]), meta.get("width", 32)).float()
    net.load_state_dict({k: torch.as_tensor(v).float() for k, v in load_file(d / "model.safetensors").items()})
    net.eval()
    return ReplayModel(net, meta)


DEFAULT_BUNDLE = Path(__file__).parent / "models" / "replay-v1"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holoagent.domains.vision.learn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--out", required=True)
    p.add_argument("--n-train", type=int, default=20000)
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p = sub.add_parser("verify")
    p.add_argument("--bundle", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        rep = train(a.out, a.n_train, a.n_val, a.size, a.epochs, seed=a.seed, device=a.device, log=print)
        print(json.dumps(rep.__dict__, indent=1))
        return 0
    problems = verify(a.bundle)
    print("bundle is intact" if not problems else "\n".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
