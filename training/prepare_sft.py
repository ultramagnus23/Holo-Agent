"""Convert the verified dataset (training/data/*.jsonl) into tokenized,
loss-masked training examples for a specific base model's tokenizer.

    python -m training.prepare_sft --base-model Qwen/Qwen2.5-7B-Instruct \\
        --train training/data/train.jsonl --eval training/data/eval.jsonl \\
        --out training/sft

CPU-only, no GPU needed -- this only downloads the (small) tokenizer, never
model weights, so it runs fine on a dev machine before any cloud GPU is
rented. Requires `pip install -e ".[train]"` (transformers + datasets).

## Why not "tokenize each growing prefix and diff"

The obvious approach -- tokenize messages[:k], tokenize messages[:k+1],
take the new suffix as message k's span -- is WRONG for this chat template
and was caught empirically, not assumed away: Qwen's template merges
consecutive same-role messages (two tool results in a row render as ONE
<|im_start|>user...<|im_end|> block, not two), and a message rendered in
isolation does not know a same-role neighbor is coming, so it closes its
block where the full render does not. Tokenizing the truncated text then
disagrees with the full text at that exact boundary.

## What this does instead (verified against the real tokenizer)

1. Build the full HF-style message list for one example: a system message
   (the real production prompt, so training matches what Orchestrator
   actually shows), then the example's own turns, exploding a `tool` turn's
   list of result texts into one HF `{"role": "tool", ...}` entry per call
   (they render back into a single merged block -- this project's dataset
   schema never places two dataset-level tool turns back to back without an
   assistant turn between them, so merging never crosses a dataset-turn
   boundary; asserted per example, not assumed).
2. Render the WHOLE conversation to text once via apply_chat_template.
3. Split that text on the literal `<|im_start|>...<|im_end|>\\n` markers.
   Confirmed empirically: concatenating each block's own tokenization
   reproduces byte-for-byte the token ids of tokenizing the whole text in
   one call (Qwen's `<|im_start|>`/`<|im_end|>` are real vocabulary special
   tokens, so they tokenize the same regardless of context) -- so no
   boundary artifact survives splitting this way.
4. Each block corresponds 1:1, in order, to (system, then) the example's own
   messages. A block is trainable (labels = its own token ids) iff its
   message is an assistant turn with "train": true; every other block
   (system, user, tool, and any "train": false turn) is masked with -100.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_BLOCK_RE = re.compile(r"<\|im_start\|>.*?<\|im_end\|>\n", re.S)


def to_hf_messages(messages: list[dict]) -> list[dict]:
    """Dataset schema -> the role-dict list apply_chat_template expects.
    Explodes a `tool` turn's list of result texts into one entry per call,
    matched by position to the preceding assistant turn's tool_calls."""
    out: list[dict] = []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "tool":
            prev_calls = out[-1]["tool_calls"]
            assert len(prev_calls) == len(m["content"]), "one result per call, in order"
            for call, text in zip(prev_calls, m["content"]):
                out.append({"role": "tool", "name": call["function"]["name"], "content": text})
        elif "tool_calls" in m:
            out.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]],
                }
            )
        else:
            out.append({"role": "assistant", "content": m["content"]})
    return out


def tool_specs() -> list[dict]:
    """The real production tool registry, in the OpenAI/HF function-calling shape."""
    import holoagent.tools  # noqa: F401  (registers the tools)
    from holoagent.tools.registry import list_tools

    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.json_schema}}
        for t in list_tools()
    ]


def production_system_prompt() -> str:
    from holoagent.orchestrator.orchestrator import _SYSTEM_PROMPT_PATH

    return _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


def prepare_example(ex: dict, tokenizer, tools: list[dict], system_prompt: str, max_len: int) -> dict | None:
    """Returns {"input_ids", "labels", "id", "family"}, or None if it does not
    fit in max_len (the caller counts and reports drops -- never silent)."""
    hf_messages = [{"role": "system", "content": system_prompt}, *to_hf_messages(ex["messages"])]
    full_text = tokenizer.apply_chat_template(hf_messages, tools=tools, tokenize=False, add_generation_prompt=False)
    blocks = _BLOCK_RE.findall(full_text)

    if "".join(blocks) != full_text:
        raise ValueError(f"{ex['id']}: the rendered text is not fully covered by <|im_start|>..<|im_end|> blocks")
    if len(blocks) != len(hf_messages):
        raise ValueError(
            f"{ex['id']}: expected {len(hf_messages)} rendered blocks (one per message, given this dataset never "
            f"places two tool turns back to back), got {len(blocks)} -- a chat-template assumption broke, "
            "investigate before trusting any label produced by this file"
        )

    input_ids: list[int] = []
    labels: list[int] = []
    for i, block in enumerate(blocks):
        ids = tokenizer(block, add_special_tokens=False)["input_ids"]
        trainable = i > 0 and ex["messages"][i - 1]["role"] == "assistant" and ex["messages"][i - 1].get("train", False)
        input_ids.extend(ids)
        labels.extend(ids if trainable else [-100] * len(ids))

    if not any(l != -100 for l in labels):
        raise ValueError(f"{ex['id']}: no trainable tokens at all -- every example must teach the model something")
    if len(input_ids) > max_len:
        return None
    return {"input_ids": input_ids, "labels": labels, "id": ex["id"], "family": ex["family"]}


def prepare_split(path: Path, tokenizer, tools: list[dict], system_prompt: str, max_len: int, log=print) -> list[dict]:
    examples = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out, dropped = [], []
    for ex in examples:
        row = prepare_example(ex, tokenizer, tools, system_prompt, max_len)
        (out if row is not None else dropped).append(row or ex["id"])
    if dropped:
        log(f"{path.name}: dropped {len(dropped)}/{len(examples)} example(s) over max_len={max_len}: {dropped[:5]}{'...' if len(dropped) > 5 else ''}")
    lens = [len(r["input_ids"]) for r in out]
    trainable_tokens = sum(sum(1 for l in r["labels"] if l != -100) for r in out)
    log(f"{path.name}: {len(out)} examples kept, seq len min/mean/max = {min(lens)}/{sum(lens) // len(lens)}/{max(lens)}, {trainable_tokens} trainable tokens")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train", type=Path, default=Path("training/data/train.jsonl"))
    ap.add_argument("--eval", type=Path, default=Path("training/data/eval.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("training/sft"))
    # Matches OllamaBackend's own num_ctx default (holoagent/orchestrator/ollama_backend.py) --
    # training on what production actually shows the model, not an arbitrary smaller window.
    # Found live while testing this file: the system prompt + all 13 tool schemas alone are
    # ~4,850 tokens, so a smaller max_len drops nearly every example, including the shortest ones.
    ap.add_argument("--max-len", type=int, default=8192)
    args = ap.parse_args(argv)

    from datasets import Dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tools, prompt = tool_specs(), production_system_prompt()

    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in (("train", args.train), ("eval", args.eval)):
        rows = prepare_split(path, tokenizer, tools, prompt, args.max_len)
        Dataset.from_list(rows).save_to_disk(str(args.out / name))
    (args.out / "manifest.json").write_text(
        json.dumps({"base_model": args.base_model, "max_len": args.max_len}, indent=2), encoding="utf-8"
    )
    print(f"wrote {args.out}/train, {args.out}/eval")
    return 0


if __name__ == "__main__":
    sys.exit(main())
