"""Compute planner: how long a training run takes on a given GPU, before you start it.

Training cost for a decoder is about ``6 * N * D`` floating-point operations (N parameters,
D tokens). Achieved throughput is a fraction of the GPU's peak; the default fraction is a
typical figure for small models and should be replaced with the tokens/second the trainer
reports in its first minutes (``train.py`` prints it).
"""

from __future__ import annotations

from dataclasses import dataclass

from holoagent.lm.model import PRESETS, ModelConfig

# Peak dense bf16/fp16 tensor throughput, FLOP/s. Laptop parts vary with power limits.
GPUS: dict[str, float] = {
    "rtx3050-laptop-4gb": 16e12,
    "rtx3060-12gb": 51e12,
    "rtx4090-24gb": 165e12,
    "a100-40gb": 312e12,
    "h100-80gb": 989e12,
}
VRAM_GB: dict[str, float] = {
    "rtx3050-laptop-4gb": 4,
    "rtx3060-12gb": 12,
    "rtx4090-24gb": 24,
    "a100-40gb": 40,
    "h100-80gb": 80,
}


@dataclass(frozen=True)
class RunPlan:
    preset: str
    n_params: int
    tokens: float
    days: float
    chinchilla_tokens: float
    chinchilla_days: float
    train_memory_gb: float
    fits: bool


def train_memory_gb(cfg: ModelConfig, micro_batch: int, seq_len: int, checkpointing: bool = True) -> float:
    """Rough peak memory: fp32 weights, grads and two Adam moments, plus bf16 activations."""
    n = cfg.n_params()
    states = n * 16  # weights 4 + grads 4 + adam 8 bytes
    per_layer_act = micro_batch * seq_len * cfg.hidden_size * 2 * (2 if checkpointing else 18)
    logits = micro_batch * seq_len * cfg.vocab_size * 4 * 2
    act = per_layer_act * cfg.num_hidden_layers + logits
    return (states + act) / 1e9 + 0.5  # CUDA context and allocator slack


def plan(
    corpus_gb: float,
    gpu: str = "rtx3050-laptop-4gb",
    bytes_per_token: float = 4.0,
    mfu: float = 0.3,
    epochs: float = 1.0,
    micro_batch: int = 4,
    seq_len: int = 1024,
) -> list[RunPlan]:
    peak = GPUS[gpu]
    tokens = corpus_gb * 1e9 / bytes_per_token * epochs
    out = []
    for name, cfg in PRESETS.items():
        n = cfg.n_params()
        rate = peak * mfu
        sec = 6 * n * tokens / rate
        chin = 20 * n
        mem = train_memory_gb(cfg, micro_batch, min(seq_len, cfg.max_position_embeddings))
        out.append(
            RunPlan(name, n, tokens, sec / 86400, chin, 6 * n * chin / rate / 86400, mem, mem <= VRAM_GB[gpu])
        )
    return out
