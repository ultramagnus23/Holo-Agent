"""Build, verify and write the tool-calling dataset.

    python -m training.build_dataset [--out training/data] [--seed 0] [--scale 1.0]

Writes train.jsonl, eval.jsonl and manifest.json. Refuses to write anything if
any example fails verification or the dataset-level checks fail. Output is
byte-reproducible for a given (seed, scale, tool schemas): the manifest records
the hashes so a later run can prove it evaluated the same data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import holoagent.tools  # noqa: F401
from holoagent.eval.set_a_grounded import load_questions as load_set_a
from holoagent.eval.set_b_abstention import load_questions as load_set_b
from holoagent.tools.registry import list_tools
from training.families import generate
from training.session import normalize_ids
from training.verify import verify_all

NGRAM = 8


def _tokens(text: str) -> list[str]:
    return re.sub(r"\d+(\.\d+)?", "#", text.lower()).replace("'", "").split()


def _ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    t = _tokens(text)
    return {tuple(t[i : i + n]) for i in range(len(t) - n + 1)}


def _norm(text: str) -> str:
    return " ".join(_tokens(text))


def dataset_checks(train: list[dict], evals: list[dict]) -> list[str]:
    errors: list[str] = []
    ids = [e["id"] for e in (*train, *evals)]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        errors.append(f"duplicate ids: {dup[:5]}")

    train_users = {e["messages"][0]["content"] for e in train}
    shared = train_users & {e["messages"][0]["content"] for e in evals}
    if shared:
        errors.append(f"{len(shared)} user message(s) appear in both train and eval, e.g. {sorted(shared)[0]!r}")

    held_out = [q.question for q in load_set_a()] + [q.question for q in load_set_b()]
    held_norm = {_norm(q) for q in held_out}
    held_grams = set().union(*(_ngrams(q) for q in held_out))
    for e in (*train, *evals):
        u = e["messages"][0]["content"]
        if _norm(u) in held_norm:
            errors.append(f"{e['id']}: user message equals a Set A/B question")
        elif _ngrams(u) & held_grams:
            errors.append(f"{e['id']}: shares a {NGRAM}-word run with a Set A/B question: {sorted(_ngrams(u) & held_grams)[0]}")
    return errors


def _write(path: Path, examples: list[dict]) -> str:
    body = "".join(json.dumps(normalize_ids(e, e["id"]), sort_keys=True) + "\n" for e in examples)
    path.write_text(body, encoding="utf-8", newline="\n")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def schema_hash() -> str:
    blob = json.dumps({t.name: t.json_schema for t in list_tools()}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("training/data"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args(argv)

    train = list(generate("train", args.seed, args.scale))
    evals = list(generate("eval", args.seed, args.scale))
    print(f"generated {len(train)} train and {len(evals)} eval examples; verifying ...", flush=True)

    failures = verify_all([*train, *evals])
    problems = [f"{k}: {v}" for k, v in failures.items()] + dataset_checks(train, evals)
    if problems:
        print(f"REFUSING TO WRITE: {len(problems)} problem(s)", file=sys.stderr)
        for p in problems[:25]:
            print("  -", p[:300], file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": args.seed, "scale": args.scale, "tool_schema_hash": schema_hash(),
        "train_sha256": _write(args.out / "train.jsonl", train),
        "eval_sha256": _write(args.out / "eval.jsonl", evals),
        "counts": {s: dict(Counter(e["family"] for e in ex)) for s, ex in (("train", train), ("eval", evals))},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {args.out}/ (train {manifest['train_sha256'][:12]}, eval {manifest['eval_sha256'][:12]}); all examples verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
