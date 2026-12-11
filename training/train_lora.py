"""LoRA fine-tune on the prepared dataset (training/prepare_sft.py's output).

    python -m training.train_lora --data training/sft --out training/adapter

**Needs a CUDA GPU with ~12-16GB+ free VRAM and has NOT been run** -- this
machine's GPU is 4GB. Written carefully against documented `transformers` /
`peft` / `bitsandbytes` behavior and reviewed, but "written carefully" is not
"verified": the loss-masking it trains on (training/prepare_sft.py) IS
verified against the real tokenizer (tests/test_training_sft.py); this
script's own correctness (does loss actually drop, does the adapter load
back, does the resulting behavior change) can only be confirmed by running it
on a real GPU. Do that before trusting a checkpoint it produces.

Loads the base model 4-bit (bitsandbytes NF4, bf16 compute) via `peft`, trains
a LoRA adapter (rank 16 by default, standard Qwen2 attention+MLP projections),
and saves ONLY the adapter (a few hundred MB) -- merging into full-precision
weights for Ollama is a separate step, training/merge_and_export.py, so a
training run's output stays small and a bad merge doesn't cost a re-run.

Only assistant turns marked "train": true contributed a label in
prepare_sft.py; everything else in a batch is -100 and does not enter the loss
(HF's cross-entropy loss ignores -100 by construction, not a convention this
file re-implements).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Collator:
    """Right-pads input_ids (with the tokenizer's pad token) and labels (with
    -100, so padding never enters the loss) to the longest sequence in a batch."""

    pad_token_id: int

    def __call__(self, features: list[dict]) -> dict:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention_mask = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("training/sft"))
    ap.add_argument("--out", type=Path, default=Path("training/adapter"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    from datasets import load_from_disk
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        print("no CUDA GPU visible -- this script trains on a GPU, not CPU. Aborting rather than hanging for hours.", file=sys.stderr)
        return 1

    set_seed(args.seed)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    if manifest["base_model"] != args.base_model:
        print(f"--base-model {args.base_model!r} does not match the tokenizer training/prepare_sft.py used "
              f"({manifest['base_model']!r}) -- the token ids in {args.data} were produced for THAT tokenizer. "
              "Re-run prepare_sft.py with --base-model matching this run, or pass --base-model to match it.", file=sys.stderr)
        return 1

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token  # Qwen2.5 has no dedicated pad token; standard practice

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
    )
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=quant, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            # The standard Qwen2(.5) attention + MLP projections -- every linear layer a LoRA
            # fine-tune normally targets for this architecture family.
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()

    train_ds = load_from_disk(str(args.data / "train"))
    eval_ds = load_from_disk(str(args.data / "eval"))

    args.out.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out / "checkpoints"),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            seed=args.seed,
            report_to=[],
        ),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(pad_token_id=tokenizer.pad_token_id),
    )
    trainer.train()

    model.save_pretrained(str(args.out / "adapter"))  # LoRA weights only, small
    tokenizer.save_pretrained(str(args.out / "adapter"))
    (args.out / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print(f"adapter saved to {args.out / 'adapter'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
