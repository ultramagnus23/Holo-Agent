"""Streaming trainer with checkpoint and resume.

The run lives inside a bundle folder (see :mod:`holoagent.lm.bundle`). Every
``save_every`` steps it writes the current weights as a loadable bundle and the optimizer
state under ``training/``, so a run can stop at any time (power cut, laptop closed, disk
moved) and continue with ``resume=True``. Training data streams from memory-mapped shards,
so the corpus size is limited by disk, not memory.

On a CUDA GPU it trains in bfloat16 autocast where the card supports it (Ampere and newer,
which includes the RTX 3050) and float16 with loss scaling otherwise.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from holoagent.lm.bundle import write_bundle
from holoagent.lm.corpus import TokenStream
from holoagent.lm.model import CausalLM, ModelConfig
from holoagent.lm.safetensors_io import load_file
from holoagent.lm.tokenizer import BPETokenizer


@dataclass
class TrainConfig:
    max_steps: int = 10_000
    micro_batch: int = 4
    grad_accum: int = 8
    seq_len: int = 1024
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 20
    save_every: int = 500
    seed: int = 0
    gradient_checkpointing: bool = True
    device: str = "auto"
    extra: dict[str, Any] = field(default_factory=dict)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    frac = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * frac))


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _optimizer(model: CausalLM, cfg: TrainConfig) -> torch.optim.AdamW:
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        fused=False,
    )


@torch.no_grad()
def evaluate(model: CausalLM, stream: TokenStream, cfg: TrainConfig, device: torch.device, ctx: Any) -> float:
    model.eval()
    rng = np.random.default_rng(12345)  # same validation windows every time
    losses = []
    for _ in range(cfg.eval_batches):
        b = torch.from_numpy(stream.batch(cfg.micro_batch, cfg.seq_len, rng)).to(device)
        with ctx:
            _, loss = model(b[:, :-1], b[:, 1:])
        assert loss is not None
        losses.append(float(loss))
    model.train()
    return float(np.mean(losses))


def train(
    shards: str | Path,
    bundle_dir: str | Path,
    tokenizer: BPETokenizer,
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    *,
    resume: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    bundle_dir = Path(bundle_dir)
    state_dir = bundle_dir / "training"
    state_dir.mkdir(parents=True, exist_ok=True)
    device = _device(cfg.device)
    torch.manual_seed(cfg.seed)
    train_s = TokenStream(shards, "train")
    try:
        val_s: TokenStream | None = TokenStream(shards, "val")
    except ValueError:
        val_s = None
    if train_s.vocab_size != tokenizer.vocab_size or model_cfg.vocab_size != tokenizer.vocab_size:
        raise ValueError("tokenizer, shards and model must share one vocabulary size")
    if cfg.seq_len > model_cfg.max_position_embeddings:
        raise ValueError("seq_len exceeds the model's max_position_embeddings")

    model = CausalLM(model_cfg).float().to(device)  # float32 even if HoloForge set float64 as default
    model.gradient_checkpointing = cfg.gradient_checkpointing
    opt = _optimizer(model, cfg)
    step = 0
    tokens_seen = 0
    best_val = float("inf")
    state_file = state_dir / "state.json"
    if resume and state_file.exists():
        st = json.loads(state_file.read_text())
        model.load_hf_state_dict({k: v.to(device) for k, v in load_file(bundle_dir / "model.safetensors").items()})
        opt.load_state_dict(torch.load(state_dir / "optimizer.pt", map_location=device, weights_only=True))
        step, tokens_seen, best_val = st["step"], st["tokens_seen"], st.get("best_val", float("inf"))
        log(f"resumed at step {step} ({tokens_seen:,} tokens seen)")

    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    ctx: Any = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_cuda else torch.autocast("cpu", enabled=False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)
    rng = np.random.default_rng(cfg.seed + step)
    log_path = state_dir / "log.jsonl"
    t0 = time.time()
    tok_window = 0

    def save(final: bool = False) -> None:
        summary = {
            "step": step,
            "tokens_seen": tokens_seen,
            "best_val": best_val,
            "train_config": asdict(cfg),
            "shards": os.path.relpath(Path(shards).resolve(), bundle_dir.resolve()),
            "final": final,
        }
        write_bundle(bundle_dir, model, tokenizer, training=summary)
        tmp = state_dir / "optimizer.pt.tmp"
        torch.save(opt.state_dict(), tmp)
        os.replace(tmp, state_dir / "optimizer.pt")
        tmp2 = state_dir / "state.json.tmp"
        tmp2.write_text(json.dumps(summary, indent=1))
        os.replace(tmp2, state_file)

    model.train()
    while step < cfg.max_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(cfg.grad_accum):
            b = torch.from_numpy(train_s.batch(cfg.micro_batch, cfg.seq_len, rng)).to(device, non_blocking=True)
            with ctx:
                _, loss = model(b[:, :-1], b[:, 1:])
            assert loss is not None
            scaler.scale(loss / cfg.grad_accum).backward()
            loss_acc += loss.detach().item() / cfg.grad_accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        step += 1
        n_tok = cfg.micro_batch * cfg.seq_len * cfg.grad_accum
        tokens_seen += n_tok
        tok_window += n_tok
        rec: dict[str, Any] = {"step": step, "loss": round(loss_acc, 4), "lr": lr_at(step - 1, cfg)}
        if step % 10 == 0 or step == 1:
            dt = time.time() - t0
            rec["tokens_per_s"] = round(tok_window / max(dt, 1e-9))
            t0, tok_window = time.time(), 0
        if val_s is not None and (step % cfg.eval_every == 0 or step == cfg.max_steps):
            vl = evaluate(model, val_s, cfg, device, ctx)
            rec["val_loss"] = round(vl, 4)
            best_val = min(best_val, vl)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if "tokens_per_s" in rec or "val_loss" in rec:
            log(json.dumps(rec))
        if step % cfg.save_every == 0:
            save()
    save(final=True)
    return {"step": step, "tokens_seen": tokens_seen, "best_val": best_val, "bundle": str(bundle_dir)}
