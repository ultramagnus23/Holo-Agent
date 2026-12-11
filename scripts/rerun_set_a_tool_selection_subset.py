"""Re-run the 21 Set A questions whose tool-selection accuracy is directly
gradable (status in {"reproduced", "documented_historical"} -- excludes
the 30 "needs_phase_2_tool" questions, which have no tool to call at all)
against a real orchestrator + local Ollama model + real HoloForge compute.

Purpose: measure the delta from three fixes made in this session against
the documented 6/21 (~29%) baseline (docs/NEXT_STEPS.md,
grading_results/set_a_results.jsonl):

1. Renamed T3/T6's `base_medium_params` argument to `medium_params`, matching
   every other tool -- a live-reproduced cause of several of the original
   15 misses (the model calling the right tool with a hallucinated/wrong
   field name and getting a TypeError instead of a result).
2. Added a system-prompt instruction telling the model to self-correct
   and retry immediately on a malformed-argument tool error instead of
   stopping to ask permission -- the pattern behind most of those same
   misses (see t3_fit_quality.py/t6_sensitivity.py docstrings and
   docs/orchestrator_system_prompt.md's "When a tool call fails on a bad
   argument" section).
3. Added holoagent.router.classify as a Tier A/B/C gate ahead of the
   model loop -- doesn't affect Set A directly (no Set A question is
   Tier C), but included for a fair apples-to-apples orchestrator state.

Writes to a SEPARATE output directory from the original baseline
(grading_results/) so that baseline stays intact for comparison --
overwriting it would destroy the "before" side of the before/after this
script exists to produce.

Usage:
    python scripts/rerun_set_a_tool_selection_subset.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from holoagent.eval.set_a_grounded import load_questions as load_set_a
from holoagent.eval.set_a_grounded import grade_question as grade_set_a_question
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.orchestrator.ollama_backend import OllamaBackend
from holoagent.provenance.store import ProvenanceStore

_GRADABLE_STATUSES = {"reproduced", "documented_historical"}


def _already_graded_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["question_id"])
    return ids


def _append_result(path: Path, result) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(result)) + "\n")


def run(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    set_a_out = out_dir / "set_a_results.jsonl"
    log_path = out_dir / "progress.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    store = ProvenanceStore(out_dir / "provenance.sqlite3")
    backend = OllamaBackend()

    all_questions = load_set_a()
    questions = [q for q in all_questions if q.status in _GRADABLE_STATUSES]
    already = _already_graded_ids(set_a_out)

    log(
        f"Starting tool-selection-subset re-grading run: {len(questions)} gradable questions "
        f"({len(already)} already graded, resuming)"
    )

    n_ok = 0
    for i, q in enumerate(questions, 1):
        if q.id in already:
            continue
        t0 = time.time()
        orchestrator = Orchestrator(provenance_store=store, model_backend=backend, max_steps=6)
        result = grade_set_a_question(orchestrator, store, q)
        _append_result(set_a_out, result)
        elapsed = time.time() - t0
        status = "ERROR" if result.error else ("OK" if result.expected_tools_satisfied else "TOOLS_NOT_SATISFIED")
        if status == "OK":
            n_ok += 1
        log(f"[{i}/{len(questions)}] {q.id} -- {status} ({elapsed:.1f}s)")

    log(f"Re-grading run complete. This run's OK count: {n_ok} (see file for full cumulative total).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).parent.parent / "grading_results" / "rerun_tool_selection_fix",
    )
    args = parser.parse_args()
    run(args.out_dir)
