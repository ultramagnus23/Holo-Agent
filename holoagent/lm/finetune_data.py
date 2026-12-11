"""Turn the agent's own logged sessions into fine-tuning data.

The orchestrator can log every answered query (``Orchestrator(session_log=...)`` or
``$HOLOAGENT_SESSION_LOG``). Each line holds the query, every tool call with its result
text, and the final answer, plus whether the evidence validator passed it.

:func:`export_sessions` keeps only sessions whose final answer passed the validator (so
every number in the answer came from a real tool result), removes duplicates, splits by a
hash of the query so the same question never lands in both splits, and writes:

* ``train.jsonl`` and ``val.jsonl``: chat examples (``messages`` and ``tools``) in the layout
  most fine-tuning tools take, with tool calls as ``{"type": "function", ...}`` entries.
  Each line also has a ``text`` field: the same conversation in a plain tagged form that the
  in-house tokenizer and :mod:`holoagent.lm.build_corpus` can read directly.
* ``stats.json``: counts kept and dropped, by reason.

The system prompt is not copied into every example: it is long and the same each time.
Its SHA-256 is recorded so a mismatch with the current prompt is visible.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT = "holoagent-session/1"


def iter_sessions(paths: Iterable[str | Path]) -> Iterator[dict[str, Any]]:
    """Session records from one or more log files or folders of ``*.jsonl``."""
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(rec, dict) and rec.get("format") == FORMAT:
                        yield rec


def drop_reason(rec: dict[str, Any], only_clean: bool = False) -> str | None:
    """Why a session is not used for training, or ``None`` to keep it."""
    if rec.get("outcome") != "answered":
        return f"outcome_{rec.get('outcome')}"
    turns = rec.get("turns") or []
    if not turns or turns[-1].get("role") != "assistant" or not turns[-1].get("text"):
        return "no_final_answer"
    if not any(t.get("role") == "assistant" and t.get("tool_calls") for t in turns):
        return "no_tool_call"
    if only_clean and rec.get("escalated"):
        return "escalated"
    return None


def to_chat(rec: dict[str, Any]) -> dict[str, Any]:
    """One session as ``{"messages": [...], "tools": [...]}``."""
    msgs: list[dict[str, Any]] = []
    for t in rec["turns"]:
        role = t["role"]
        if role == "user":
            msgs.append({"role": "user", "content": t["text"]})
        elif role == "assistant" and t.get("tool_calls"):
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], sort_keys=True)},
                        }
                        for c in t["tool_calls"]
                    ],
                }
            )
        elif role == "tool":
            for r in t["results"]:
                msgs.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": r["text"]})
        elif role == "assistant":
            msgs.append({"role": "assistant", "content": t["text"]})
    return {"messages": msgs, "tools": list(rec.get("tools", []))}


def to_text(chat: dict[str, Any]) -> str:
    """Plain tagged rendering for the in-house tokenizer (no chat template needed)."""
    out = []
    for m in chat["messages"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                out.append(f"<|call|>{c['function']['name']} {c['function']['arguments']}")
        elif m["role"] == "tool":
            out.append(f"<|result|>{m['content']}")
        else:
            out.append(f"<|{m['role']}|>{m['content']}")
    return "\n".join(out) + "\n<|end|>"


_RUN_ID = re.compile(r"run_id=\S+")


def _key(chat: dict[str, Any]) -> str:
    """Duplicate key; run ids differ between otherwise identical sessions, so they are masked."""
    body = json.dumps(chat["messages"], sort_keys=True)
    return hashlib.sha256(_RUN_ID.sub("run_id=*", body).encode()).hexdigest()


def _is_val(query: str, val_fraction: float) -> bool:
    h = int.from_bytes(hashlib.sha1(query.strip().lower().encode()).digest()[:8], "little")
    return (h / 2**64) < val_fraction


@dataclass
class ExportReport:
    read: int
    train: int
    val: int
    duplicates: int
    dropped: dict[str, int]
    system_prompts: list[str]


def export_sessions(
    logs: Iterable[str | Path],
    out: str | Path,
    *,
    val_fraction: float = 0.1,
    only_clean: bool = False,
) -> ExportReport:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    dropped: Counter[str] = Counter()
    prompts: set[str] = set()
    n_read = dup = 0
    counts = {"train": 0, "val": 0}
    with open(out / "train.jsonl.tmp", "w", encoding="utf-8") as ft, open(
        out / "val.jsonl.tmp", "w", encoding="utf-8"
    ) as fv:
        for rec in iter_sessions(logs):
            n_read += 1
            why = drop_reason(rec, only_clean)
            if why:
                dropped[why] += 1
                continue
            chat = to_chat(rec)
            k = _key(chat)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            prompts.add(rec.get("system_prompt_sha256", ""))
            split = "val" if _is_val(rec["query"], val_fraction) else "train"
            row = {**chat, "text": to_text(chat), "system_prompt_sha256": rec.get("system_prompt_sha256")}
            (fv if split == "val" else ft).write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split] += 1
    for split in ("train", "val"):
        (out / f"{split}.jsonl.tmp").replace(out / f"{split}.jsonl")
    rep = ExportReport(n_read, counts["train"], counts["val"], dup, dict(dropped), sorted(prompts))
    (out / "stats.json").write_text(json.dumps(rep.__dict__, indent=1))
    return rep
