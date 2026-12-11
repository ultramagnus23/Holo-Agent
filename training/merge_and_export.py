"""Merge a trained LoRA adapter into the base model's full-precision weights.

    python -m training.merge_and_export --adapter training/adapter/adapter --out training/merged

**Not run** -- there is no trained adapter yet (see training/train_lora.py).
Needs enough RAM/VRAM to hold the base model in fp16/bf16 (a 7B model is
~15GB in bf16) -- do this on the same GPU box, right after training, rather
than moving the adapter somewhere smaller.

This produces a full Hugging Face model directory, not something Ollama can
load directly. See training/to_gguf.sh for the remaining conversion via
llama.cpp -- that part is documented as commands to run, not scripted here,
since it depends on a separate repo (llama.cpp) this project does not vendor.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", type=Path, default=Path("training/adapter/adapter"))
    ap.add_argument("--out", type=Path, default=Path("training/merged"))
    args = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.out), safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base_model).save_pretrained(str(args.out))
    print(f"merged fp16 model written to {args.out} -- next: training/to_gguf.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
