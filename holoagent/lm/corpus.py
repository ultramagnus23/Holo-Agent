"""Resumable ingest of a document folder into token shards on disk.

Built for a corpus far larger than memory (the plan is 200 to 300 GB on an external drive):

* documents stream one at a time; nothing holds the whole corpus;
* tokens go to fixed-size ``.bin`` shards of ``uint16`` (vocabularies up to 65,535) or
  ``uint32``; each document ends with the end-of-text token;
* a small share of documents, chosen by a hash of their path, goes to a validation stream,
  so the split is stable across re-runs;
* ``manifest.json`` lists every shard with its token count and SHA-256, and ``ingested.jsonl``
  records every finished source file. Re-running skips files already ingested, so a run
  that stops (or a drive that fills) loses at most the shard being written.

All paths inside the manifest are relative, so the shard folder can move between disks.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from holoagent.lm.tokenizer import BPETokenizer

TEXT_SUFFIXES = {".txt", ".md", ".rst", ".tex", ".py", ".json", ".csv", ".html", ".xml", ".c", ".cpp", ".h", ".m"}
JSONL_SUFFIXES = {".jsonl", ".ndjson"}


def iter_documents(root: str | Path, text_field: str = "text") -> Iterator[tuple[str, str]]:
    """Yield ``(document id, text)`` for every readable file under ``root``, in a stable order.

    A folder written by :func:`holoagent.lm.build_corpus.build_corpus` is read through its
    manifest, so only its shards are read (not the manifest or the dedupe index).
    """
    root = Path(root)
    man = root / "manifest.json"
    if man.is_file():
        try:
            meta = json.loads(man.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
        if meta.get("format") == "holoagent-corpus/1":
            for sh in meta.get("shards", []):
                yield from iter_documents_file(root / sh["file"], root, text_field)
            return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() in TEXT_SUFFIXES | JSONL_SUFFIXES:
                yield from iter_documents_file(p, root, text_field)


def sample_text(root: str | Path, max_bytes: int = 20_000_000, every: int = 1) -> Iterator[str]:
    """Up to ``max_bytes`` of text for tokenizer training, taking every ``every``-th document."""
    seen = 0
    for i, (_, t) in enumerate(iter_documents(root)):
        if i % every:
            continue
        yield t
        seen += len(t)
        if seen >= max_bytes:
            return


def _is_val(doc_id: str, val_fraction: float) -> bool:
    h = int.from_bytes(hashlib.sha1(doc_id.encode()).digest()[:8], "little")
    return (h / 2**64) < val_fraction


def _file_key(path: Path) -> str:
    st = path.stat()
    return f"{path}|{st.st_size}|{int(st.st_mtime)}"


class _ShardWriter:
    def __init__(self, out: Path, split: str, dtype: np.dtype, shard_tokens: int, start_index: int):
        self.out, self.split, self.dtype, self.shard_tokens = out, split, dtype, shard_tokens
        self.index = start_index
        self.buf: list[np.ndarray] = []
        self.n = 0
        self.finished: list[dict] = []

    def add(self, ids: list[int]) -> None:
        self.buf.append(np.asarray(ids, dtype=self.dtype))
        self.n += len(ids)
        if self.n >= self.shard_tokens:
            self.flush()

    def flush(self) -> None:
        if not self.n:
            return
        arr = np.concatenate(self.buf)
        name = f"{self.split}_{self.index:06d}.bin"
        tmp = self.out / (name + ".tmp")
        arr.tofile(tmp)
        os.replace(tmp, self.out / name)
        sha = hashlib.sha256(arr.tobytes()).hexdigest()
        self.finished.append({"file": name, "split": self.split, "tokens": int(arr.size), "sha256": sha})
        self.index += 1
        self.buf, self.n = [], 0


@dataclass(frozen=True)
class IngestReport:
    documents: int
    tokens_train: int
    tokens_val: int
    bytes_in: int
    files_skipped: int
    shards_written: int

    @property
    def bytes_per_token(self) -> float:
        total = self.tokens_train + self.tokens_val
        return self.bytes_in / total if total else float("nan")


def ingest(
    source: str | Path,
    out: str | Path,
    tokenizer: BPETokenizer,
    *,
    shard_tokens: int = 100_000_000,
    val_fraction: float = 0.005,
    text_field: str = "text",
    max_bytes: int | None = None,
) -> IngestReport:
    """Tokenize every document under ``source`` into shards under ``out`` (resumable)."""
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"format": "holoagent-token-shards/1", "dtype": None, "vocab_size": tokenizer.vocab_size, "shards": []}
    )
    if manifest["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("this shard folder was built with a different tokenizer; use a new folder")
    dtype = np.dtype(np.uint16 if tokenizer.vocab_size <= 65535 else np.uint32)
    manifest["dtype"] = dtype.name
    log_path = out / "ingested.jsonl"
    done: set[str] = set()
    if log_path.exists():
        done = {json.loads(line)["key"] for line in log_path.read_text().splitlines() if line}
    nxt = {"train": 0, "val": 0}
    for s in manifest["shards"]:
        nxt[s["split"]] = max(nxt[s["split"]], int(s["file"].split("_")[1].split(".")[0]) + 1)
    writers = {k: _ShardWriter(out, k, dtype, shard_tokens, nxt[k]) for k in ("train", "val")}
    docs = skipped = bytes_in = 0
    tokens = {"train": 0, "val": 0}
    pending: list[str] = []  # files finished but not yet safe (their tokens may sit in a buffer)

    def commit() -> None:
        for w in writers.values():
            w.flush()
            manifest["shards"].extend(w.finished)
            w.finished = []
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=1))
        os.replace(tmp, manifest_path)
        with open(log_path, "a", encoding="utf-8") as f:
            for k in pending:
                f.write(json.dumps({"key": k}) + "\n")
        pending.clear()

    for dirpath, dirnames, filenames in os.walk(source):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() not in TEXT_SUFFIXES | JSONL_SUFFIXES:
                continue
            key = _file_key(p)
            if key in done:
                skipped += 1
                continue
            for doc_id, text in iter_documents_file(p, source, text_field):
                split = "val" if _is_val(doc_id, val_fraction) else "train"
                ids = tokenizer.encode(text, add_eos=True)
                writers[split].add(ids)
                tokens[split] += len(ids)
                bytes_in += len(text.encode("utf-8", errors="replace"))
                docs += 1
            pending.append(key)
            if any(w.finished for w in writers.values()) or len(pending) >= 1000:
                commit()
            if max_bytes is not None and bytes_in >= max_bytes:
                commit()
                return IngestReport(docs, tokens["train"], tokens["val"], bytes_in, skipped, _count(manifest))
    commit()
    return IngestReport(docs, tokens["train"], tokens["val"], bytes_in, skipped, _count(manifest))


def _count(manifest: dict) -> int:
    return len(manifest["shards"])


def iter_documents_file(path: Path, root: Path, text_field: str) -> Iterator[tuple[str, str]]:
    rel = str(path.relative_to(root))
    if path.suffix.lower() in JSONL_SUFFIXES:
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = obj.get(text_field) if isinstance(obj, dict) else None
                if isinstance(t, str) and t:
                    yield f"{rel}#{i}", t
    else:
        try:
            yield rel, path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return


class TokenStream:
    """Random training windows drawn from memory-mapped shards (no shard is loaded whole)."""

    def __init__(self, folder: str | Path, split: str = "train", verify: bool = False):
        self.folder = Path(folder)
        m = json.loads((self.folder / "manifest.json").read_text())
        self.dtype = np.dtype(m["dtype"])
        self.vocab_size = int(m["vocab_size"])
        self.shards = [s for s in m["shards"] if s["split"] == split]
        if not self.shards:
            raise ValueError(f"no {split} shards in {self.folder}")
        if verify:
            for s in self.shards:
                data = (self.folder / s["file"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != s["sha256"]:
                    raise ValueError(f"shard {s['file']} is corrupt (hash mismatch)")
        self.maps = [np.memmap(self.folder / s["file"], dtype=self.dtype, mode="r") for s in self.shards]
        sizes = np.array([len(x) for x in self.maps], dtype=np.float64)
        self.weights = sizes / sizes.sum()
        self.total_tokens = int(sizes.sum())

    def batch(self, batch_size: int, seq_len: int, rng: np.random.Generator) -> np.ndarray:
        """``(batch_size, seq_len + 1)`` int64 windows; inputs are ``[:, :-1]``, targets ``[:, 1:]``."""
        out = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        picks = rng.choice(len(self.maps), size=batch_size, p=self.weights)
        for i, k in enumerate(picks):
            arr = self.maps[k]
            if len(arr) <= seq_len + 1:
                reps = np.resize(arr, seq_len + 1)
                out[i] = reps
                continue
            start = int(rng.integers(0, len(arr) - seq_len - 1))
            out[i] = arr[start : start + seq_len + 1]
        return out
