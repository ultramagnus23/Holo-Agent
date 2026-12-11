"""Command line: ``python -m holoagent.lm <command>``.

Typical run with the corpus and the model on an external drive mounted at ``/mnt/holo``::

    python -m holoagent.lm plan --corpus-gb 250
    python -m holoagent.lm build-corpus --source papers=/mnt/holo/raw/papers:3 \\
        --source code=/mnt/holo/raw/code --source web=/mnt/holo/raw/web --out /mnt/holo/corpus
    python -m holoagent.lm tokenizer --source /mnt/holo/corpus --out /mnt/holo/tokenizer
    python -m holoagent.lm ingest --source /mnt/holo/corpus --tokenizer /mnt/holo/tokenizer --out /mnt/holo/shards
    python -m holoagent.lm train --shards /mnt/holo/shards --tokenizer /mnt/holo/tokenizer \\
        --bundle /mnt/holo/models/holo-base --preset base --max-steps 200000
    python -m holoagent.lm generate --bundle /mnt/holo/models/holo-base --prompt "Diffraction efficiency"
    python -m holoagent.lm verify --bundle /mnt/holo/models/holo-base

Before the long run, test every stage on about 1 GB and measure this machine's speed::

    python -m holoagent.lm trial --source papers=/mnt/holo/raw/papers --work /mnt/holo/trial --gpu rtx3050-laptop-4gb

Every command can be stopped and re-run: ingest skips finished files and train resumes from
the last checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from holoagent.lm import plan as planmod
from holoagent.lm.model import PRESETS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holoagent.lm")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="estimate run time and memory per model size")
    p.add_argument("--corpus-gb", type=float, required=True)
    p.add_argument("--gpu", default="rtx3050-laptop-4gb", choices=sorted(planmod.GPUS))
    p.add_argument("--bytes-per-token", type=float, default=4.0)
    p.add_argument("--mfu", type=float, default=0.3, help="achieved share of peak throughput")

    p = sub.add_parser("build-corpus", help="clean, deduplicate and weight sources into one corpus folder (resumable)")
    p.add_argument("--source", action="append", required=True, help="name=path or name=path:weight; repeat")
    p.add_argument("--out", required=True)
    p.add_argument("--shard-mb", type=float, default=256.0)
    p.add_argument("--min-chars", type=int, default=200)
    p.add_argument("--text-field", default="text")
    p.add_argument("--max-gb", type=float, default=None, help="stop after reading this much (for a trial)")

    p = sub.add_parser("tokenizer", help="train the BPE tokenizer on a sample of the corpus")
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--sample-mb", type=float, default=50.0)
    p.add_argument("--every", type=int, default=1, help="use every n-th document for the sample")

    p = sub.add_parser("ingest", help="tokenize the corpus into shards (resumable)")
    p.add_argument("--source", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--val-fraction", type=float, default=0.005)
    p.add_argument("--text-field", default="text", help="field holding the text in .jsonl files")
    p.add_argument("--max-gb", type=float, default=None, help="stop after this much input (for a trial)")

    p = sub.add_parser("train", help="train or resume a model into a bundle folder")
    p.add_argument("--shards", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--preset", default="small", choices=sorted(PRESETS))
    p.add_argument("--max-steps", type=int, default=10_000)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-checkpointing", action="store_true")
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")

    p = sub.add_parser("generate", help="sample text from a bundle")
    p.add_argument("--bundle", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--device", default="cpu")

    p = sub.add_parser("verify", help="check every file of a bundle against its recorded hash")
    p.add_argument("--bundle", required=True)

    p = sub.add_parser("export-sessions", help="turn logged agent sessions into fine-tuning data")
    p.add_argument("--log", action="append", required=True, help="session log file or folder; repeat")
    p.add_argument("--out", required=True)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--only-clean", action="store_true", help="drop sessions that escalated")

    p = sub.add_parser("trial", help="run every stage on about 1 GB and measure real speed")
    p.add_argument("--source", action="append", default=[], help="name=path or name=path:weight; repeat")
    p.add_argument("--work", required=True, help="folder for the trial (cleared at the start)")
    p.add_argument("--max-gb", type=float, default=1.0)
    p.add_argument("--preset", default="nano", choices=sorted(PRESETS))
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--device", default="auto")
    p.add_argument("--gpu", default=None, choices=sorted(planmod.GPUS), help="for the utilisation figure")
    p.add_argument("--corpus-gb", type=float, default=250.0, help="full-run size for the projection")
    p.add_argument("--llama-cpp", default=None, help="llama.cpp folder, to test GGUF conversion")
    p.add_argument("--no-transformers", action="store_true", help="skip the transformers load check")
    p.add_argument("--self-test", action="store_true", help="add a small synthetic source (no data needed)")

    a = ap.parse_args(argv)

    if a.cmd == "plan":
        rows = planmod.plan(a.corpus_gb, a.gpu, a.bytes_per_token, a.mfu)
        print(f"{a.corpus_gb:g} GB of text ≈ {rows[0].tokens / 1e9:.1f} B tokens at {a.bytes_per_token} bytes/token, on {a.gpu}")
        print(f"{'model':8} {'params':>8} {'one pass':>12} {'compute-optimal':>22} {'memory':>9}")
        for r in rows:
            fit = "fits" if r.fits else "too big"
            print(
                f"{r.preset:8} {r.n_params / 1e6:7.0f}M {r.days:10.1f} d "
                f"{r.chinchilla_tokens / 1e9:8.1f} B tok, {r.chinchilla_days:5.1f} d {r.train_memory_gb:6.1f} GB {fit}"
            )
        return 0

    if a.cmd == "build-corpus":
        from holoagent.lm.build_corpus import Filters, Source, build_corpus

        rep = build_corpus(
            [Source.parse(x) for x in a.source],
            a.out,
            Filters(min_chars=a.min_chars),
            shard_mb=a.shard_mb,
            text_field=a.text_field,
            max_gb=a.max_gb,
        )
        print(json.dumps({"out": str(rep.out), "shards": rep.shards, "gb": round(rep.bytes / 1e9, 3), "pdftotext": rep.pdftotext, "per_source": rep.per_source}, indent=1))
        if not rep.pdftotext:
            print("pdftotext was not found, so PDFs were skipped; install poppler to include them", file=sys.stderr)
        return 0

    if a.cmd == "tokenizer":
        from holoagent.lm.corpus import sample_text
        from holoagent.lm.tokenizer import BPETokenizer

        tok = BPETokenizer.train(sample_text(a.source, int(a.sample_mb * 1e6), a.every), a.vocab_size)
        tok.save(a.out)
        print(f"tokenizer with {tok.vocab_size} tokens saved to {a.out}")
        return 0

    if a.cmd == "ingest":
        from holoagent.lm.corpus import ingest
        from holoagent.lm.tokenizer import BPETokenizer

        rep = ingest(
            a.source,
            a.out,
            BPETokenizer.load(a.tokenizer),
            shard_tokens=a.shard_tokens,
            val_fraction=a.val_fraction,
            text_field=a.text_field,
            max_bytes=int(a.max_gb * 1e9) if a.max_gb else None,
        )
        print(json.dumps({**rep.__dict__, "bytes_per_token": round(rep.bytes_per_token, 3)}, indent=1))
        return 0

    if a.cmd == "train":
        from holoagent.lm.tokenizer import BPETokenizer
        from holoagent.lm.train import TrainConfig, train

        tok = BPETokenizer.load(a.tokenizer)
        mcfg = replace(PRESETS[a.preset], vocab_size=tok.vocab_size)
        tcfg = TrainConfig(
            max_steps=a.max_steps,
            micro_batch=a.micro_batch,
            grad_accum=a.grad_accum,
            seq_len=min(a.seq_len, mcfg.max_position_embeddings),
            lr=a.lr,
            save_every=a.save_every,
            eval_every=a.eval_every,
            device=a.device,
            gradient_checkpointing=not a.no_checkpointing,
        )
        print(json.dumps(train(a.shards, a.bundle, tok, mcfg, tcfg, resume=not a.fresh)))
        return 0

    if a.cmd == "generate":
        import torch

        from holoagent.lm.bundle import load_bundle

        b = load_bundle(a.bundle, a.device)
        ids = torch.tensor([b.tokenizer.encode(a.prompt, add_bos=True)], device=a.device)
        out = b.model.generate(ids, a.max_new_tokens, a.temperature, eos_id=b.tokenizer.eos_id)
        print(b.tokenizer.decode(out[0].tolist()))
        return 0

    if a.cmd == "verify":
        from holoagent.lm.bundle import verify_bundle

        problems = verify_bundle(a.bundle)
        print("bundle is intact" if not problems else "\n".join(problems))
        return 1 if problems else 0

    if a.cmd == "export-sessions":
        from holoagent.lm.finetune_data import export_sessions

        rep = export_sessions(a.log, a.out, val_fraction=a.val_fraction, only_clean=a.only_clean)
        print(json.dumps(rep.__dict__, indent=1))
        return 0

    if a.cmd == "trial":
        from holoagent.lm.trial import run_trial

        rep = run_trial(
            a.source,
            a.work,
            max_gb=a.max_gb,
            preset=a.preset,
            steps=a.steps,
            micro_batch=a.micro_batch,
            seq_len=a.seq_len,
            vocab_size=a.vocab_size,
            device=a.device,
            gpu=a.gpu,
            corpus_gb=a.corpus_gb,
            llama_cpp=a.llama_cpp,
            check_transformers=not a.no_transformers,
            self_test=a.self_test,
        )
        return 0 if rep.ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
