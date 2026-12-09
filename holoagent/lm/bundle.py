"""The portable model folder.

A bundle is one self-contained folder. Copy it to an external drive, another laptop or a
server and it loads the same way, because every path inside it is relative and every file
is listed with its SHA-256::

    my-model/
      bundle.json              format, model kind, training summary, file hashes
      config.json              Hugging Face Llama config
      model.safetensors        weights (Hugging Face Llama names)
      generation_config.json
      tokenizer.json, vocab.json, merges.txt, tokenizer_config.json
      training/                checkpoints, optimizer state, logs (optional; delete to ship)

``load_bundle`` checks the hashes before loading, so a bad copy fails loudly.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from holoagent.lm.model import CausalLM, ModelConfig
from holoagent.lm.safetensors_io import load_file, save_file
from holoagent.lm.tokenizer import BPETokenizer

FORMAT = "holoagent-model-bundle/1"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bundle(
    directory: str | Path,
    model: CausalLM,
    tokenizer: BPETokenizer,
    *,
    training: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.float32,
) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg
    files = tokenizer.save(d)
    weights = {k: v.to(dtype) for k, v in model.hf_state_dict().items()}
    tmp = d / "model.safetensors.tmp"
    save_file(weights, tmp, metadata={"format": "pt"})
    os.replace(tmp, d / "model.safetensors")
    hf = cfg.to_hf(tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id)
    hf["torch_dtype"] = str(dtype).replace("torch.", "")
    (d / "config.json").write_text(json.dumps(hf, indent=1))
    (d / "generation_config.json").write_text(
        json.dumps({"bos_token_id": tokenizer.bos_id, "eos_token_id": tokenizer.eos_id, "pad_token_id": tokenizer.pad_id})
    )
    files += ["model.safetensors", "config.json", "generation_config.json"]
    meta = {
        "format": FORMAT,
        "kind": "causal-lm",
        "architecture": "llama",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_params": cfg.n_params(),
        "model_config": hf,
        "training": training or {},
        "files": {f: _sha256(d / f) for f in files},
    }
    tmpm = d / "bundle.json.tmp"
    tmpm.write_text(json.dumps(meta, indent=1))
    os.replace(tmpm, d / "bundle.json")
    return d


@dataclass
class Bundle:
    path: Path
    model: CausalLM
    tokenizer: BPETokenizer
    meta: dict[str, Any]


def verify_bundle(directory: str | Path) -> list[str]:
    """Problems found (empty list means the bundle is intact)."""
    d = Path(directory)
    if not (d / "bundle.json").exists():
        return ["bundle.json is missing"]
    meta = json.loads((d / "bundle.json").read_text())
    problems = []
    if meta.get("format") != FORMAT:
        problems.append(f"unknown format {meta.get('format')}")
    for f, h in meta.get("files", {}).items():
        p = d / f
        if not p.exists():
            problems.append(f"{f} is missing")
        elif _sha256(p) != h:
            problems.append(f"{f} does not match its recorded hash")
    return problems


def load_bundle(directory: str | Path, device: str = "cpu", verify: bool = True) -> Bundle:
    d = Path(directory)
    if verify:
        problems = verify_bundle(d)
        if problems:
            raise ValueError("bundle check failed: " + "; ".join(problems))
    meta = json.loads((d / "bundle.json").read_text())
    cfg = ModelConfig.from_hf(json.loads((d / "config.json").read_text()))
    model = CausalLM(cfg).float()  # float32 even if another module changed torch's default dtype
    model.load_hf_state_dict({k: v.float() for k, v in load_file(d / "model.safetensors").items()})
    model.to(device).eval()
    return Bundle(d, model, BPETokenizer.load(d), meta)
