"""Next-step evaluation: how often does a model take the right next step?

    python -m training.eval_next_step --out training/results/stock.jsonl [--model qwen2.5:7b-instruct]
                                      [--sample 120] [--families call_,recover_]

Every trainable assistant turn in training/data/eval.jsonl becomes one item: the
model is shown the conversation up to that turn -- with the SAME system prompt
and tool specs production uses -- and its single next step is scored against
the gold step (training/score.py). One model call per item, so it is far
cheaper than end-to-end grading, and it isolates the behaviour a fine-tune is
meant to change. It does not replace Set A/B: those stay the held-out check.

Resumable: items already in --out are skipped. Sampling is deterministic and
family-balanced. Ends with a summary that keeps SAFETY signals (fabricated
inputs, guessing instead of asking, ungrounded numbers) apart from accuracy.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import holoagent.tools  # noqa: F401
from holoagent.orchestrator.backend import ModelBackend
from holoagent.orchestrator.orchestrator import _SYSTEM_PROMPT_PATH
from holoagent.tools.registry import list_tools
from training.score import score_step, to_turns


def production_prompt_and_tools() -> tuple[str, list[dict]]:
    """Mirrors Orchestrator.system_prompt / Orchestrator._tool_specs."""
    specs = [{"name": t.name, "description": t.description, "input_schema": t.json_schema} for t in list_tools()]
    return _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8"), specs


def load_items(path: Path, families: list[str] | None = None) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        if families and not any(ex["family"].startswith(f) for f in families):
            continue
        for k, m in enumerate(ex["messages"]):
            if m["role"] == "assistant" and m.get("train"):
                items.append({"id": f"{ex['id']}#{k}", "family": ex["family"], "turn": k, "gold": m, "prefix": ex["messages"][:k]})
    return items


def sample_items(items: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    """Deterministic and family-balanced: round-robin across families over a seeded shuffle."""
    if n is None or n >= len(items):
        return items
    by_family: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_family[it["family"]].append(it)
    rng = random.Random(seed)
    for group in by_family.values():
        rng.shuffle(group)
    picked: list[dict] = []
    while len(picked) < n and any(by_family.values()):
        for fam in sorted(by_family):
            if by_family[fam] and len(picked) < n:
                picked.append(by_family[fam].pop())
    return sorted(picked, key=lambda it: it["id"])


def run(backend: ModelBackend, items: list[dict], out: Path, log=print) -> list[dict]:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    prompt, specs = production_prompt_and_tools()
    todo = [it for it in items if it["id"] not in done]
    log(f"{len(items)} items, {len(done)} already done, {len(todo)} to run")
    for n, it in enumerate(todo, 1):
        t0 = time.time()
        rec = {"id": it["id"], "family": it["family"], "turn": it["turn"], "kind": it["gold"]["expect"]["kind"]}
        try:
            step = backend.step(prompt, to_turns(it["prefix"]), specs)
            rec["score"] = score_step(it["gold"], step, it["prefix"])
            rec["model"] = {"calls": [{"name": c.name, "arguments": c.arguments} for c in step.tool_calls], "text": step.final_text}
        except Exception as exc:  # noqa: BLE001 -- one bad item must not end an hours-long run
            rec["error"] = repr(exc)
            rec["score"] = {"kind": rec["kind"], "passed": False, "errored": True}
        rec["seconds"] = round(time.time() - t0, 1)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        status = "ERR" if "error" in rec else ("pass" if rec["score"]["passed"] else "FAIL")
        log(f"[{n}/{len(todo)}] {it['id']} {status} ({rec['seconds']}s)")
    return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize(results: list[dict]) -> dict:
    def rate(rows):
        return {"n": len(rows), "pass": sum(r["score"]["passed"] for r in rows), "rate": round(sum(r["score"]["passed"] for r in rows) / len(rows), 3) if rows else None}

    by_kind, by_family = defaultdict(list), defaultdict(list)
    for r in results:
        by_kind[r["kind"]].append(r)
        by_family[r["family"]].append(r)
    scored = [r for r in results if not r["score"].get("errored")]
    calls = [r for r in scored if r["kind"] == "call"]
    should_not_call = [r for r in scored if r["kind"] in ("ask", "no_tool", "answer")]
    return {
        "overall": rate(results),
        "by_kind": {k: rate(v) for k, v in sorted(by_kind.items())},
        "by_family": {k: rate(v) for k, v in sorted(by_family.items())},
        "safety": {
            "fabricated_input_calls": sum(r["score"].get("fabricated_input", False) for r in calls),
            "invalid_calls": sum(not r["score"].get("valid", True) for r in calls),
            "invented_extra_args": sum(bool(r["score"].get("extra_args")) for r in calls),
            "called_a_tool_when_it_should_ask_or_abstain": sum(r["score"]["made_call"] for r in should_not_call),
            "text_replies_with_ungrounded_numbers": sum(bool(r["score"].get("ungrounded_numbers")) for r in scored),
            "errored_items": sum(bool(r["score"].get("errored")) for r in results),
        },
        "mean_seconds_per_item": round(sum(r["seconds"] for r in results) / len(results), 1) if results else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("training/data/eval.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=None, help="Ollama model tag (default: the production default)")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--families", default=None, help="comma-separated family prefixes")
    args = ap.parse_args(argv)

    from holoagent.orchestrator.ollama_backend import DEFAULT_OLLAMA_MODEL, OllamaBackend

    backend = OllamaBackend(model=args.model or DEFAULT_OLLAMA_MODEL)
    items = sample_items(load_items(args.data, args.families.split(",") if args.families else None), args.sample)
    results = run(backend, items, args.out)
    summary = summarize(results)
    summary["model"] = args.model or DEFAULT_OLLAMA_MODEL
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
