"""Assemble a clean, deduplicated training corpus on an external drive.

The training corpus comes from several kinds of source (papers, textbooks, code, docs,
simulation outputs, tool-call transcripts). This step turns them into one folder of
``.jsonl`` shards that :func:`holoagent.lm.corpus.ingest` reads, and records what went in:

* **Extraction.** Text files are read as UTF-8; ``.jsonl`` takes one field; PDFs go through
  ``pdftotext`` (poppler) when it is on the PATH, and are counted as skipped otherwise.
* **Cleaning.** Control characters go, runs of blank lines collapse, and each document
  passes simple quality filters: a minimum length, a minimum share of letters and digits,
  and a cap on repeated lines (catches tables of numbers, logs and extraction garbage).
* **Exact deduplication.** A SHA-1 of the whitespace-normalised text is kept in a SQLite
  file next to the output, so the check works for hundreds of millions of documents
  without holding them in memory, and survives a restart.
* **Weights.** Each source has an integer weight: a weight of 3 writes its documents three
  times, which is how a small, valuable source (holography papers) is up-weighted against a
  large generic one.
* **Resume.** Finished source files are recorded in the same SQLite file; a re-run skips
  them and appends new shards.

``manifest.json`` lists the shards, their sizes and SHA-256, and per-source counts of
documents kept, dropped (by reason) and duplicated. Paths in it are relative to the output
folder, so the folder can move between disks.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {
    ".txt", ".md", ".rst", ".tex", ".py", ".html", ".xml", ".c", ".cpp", ".h", ".m",
    ".json", ".csv", ".yaml", ".yml", ".toml", ".ipynb",
}
JSONL_SUFFIXES = {".jsonl", ".ndjson"}
PDF_SUFFIX = ".pdf"

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BLANKS = re.compile(r"\n{3,}")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Source:
    name: str
    path: Path
    weight: int = 1

    @classmethod
    def parse(cls, spec: str) -> Source:
        """``name=path`` or ``name=path:weight``; a Windows drive letter is kept intact."""
        if "=" not in spec:
            raise ValueError(f"source must be name=path[:weight], got {spec!r}")
        name, rest = spec.split("=", 1)
        weight = 1
        m = re.match(r"^(.*):(\d+)$", rest)
        if m and not re.match(r"^[A-Za-z]$", m.group(1)):
            rest, weight = m.group(1), int(m.group(2))
        if weight < 1:
            raise ValueError("weight must be at least 1")
        return cls(name.strip(), Path(rest), weight)


@dataclass(frozen=True)
class Filters:
    min_chars: int = 200
    min_alnum_share: float = 0.5
    max_dup_line_share: float = 0.3
    max_doc_chars: int = 5_000_000  # very large files are split into pieces of this size


@dataclass
class SourceStats:
    files: int = 0
    kept: int = 0
    duplicates: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    chars_kept: int = 0
    pdf_skipped: int = 0


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


def quality_reason(text: str, f: Filters) -> str | None:
    """Why a document fails the filters, or ``None`` if it passes."""
    if len(text) < f.min_chars:
        return "too_short"
    nonspace = [c for c in text if not c.isspace()]
    if not nonspace:
        return "empty"
    alnum = sum(c.isalnum() for c in nonspace) / len(nonspace)
    if alnum < f.min_alnum_share:
        return "low_alnum"
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 10:
        top = Counter(lines).most_common(1)[0][1]
        if (top - 1) / len(lines) > f.max_dup_line_share:
            return "repeated_lines"
    return None


def text_hash(text: str) -> str:
    return hashlib.sha1(_WS.sub(" ", text).strip().lower().encode("utf-8")).hexdigest()


def have_pdftotext() -> bool:
    return shutil.which("pdftotext") is not None


def pdf_text(path: Path, timeout: float = 120.0) -> str | None:
    """Text of a PDF via ``pdftotext``; ``None`` when the tool is missing or fails."""
    if not have_pdftotext():
        return None
    try:
        out = subprocess.run(
            ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.decode("utf-8", errors="replace")


def _notebook_text(raw: str) -> str:
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    parts = []
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        parts.append("".join(src) if isinstance(src, list) else str(src))
    return "\n\n".join(parts)


def iter_file_texts(path: Path, text_field: str = "text") -> Iterator[str | None]:
    """Texts in one file. Yields ``None`` once for a PDF that could not be read."""
    suf = path.suffix.lower()
    if suf == PDF_SUFFIX:
        yield pdf_text(path)
        return
    if suf in JSONL_SUFFIXES:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = obj.get(text_field) if isinstance(obj, dict) else None
                if isinstance(t, str):
                    yield t
        return
    raw = path.read_text(encoding="utf-8", errors="replace")
    yield _notebook_text(raw) if suf == ".ipynb" else raw


def _walk(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in {"__pycache__", "node_modules"})
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() in TEXT_SUFFIXES | JSONL_SUFFIXES | {PDF_SUFFIX}:
                yield p


class _ShardWriter:
    def __init__(self, out: Path, shard_bytes: int, start: int):
        self.out, self.shard_bytes, self.index = out, shard_bytes, start
        self.fh = None
        self.size = 0

    def write(self, rec: dict[str, str]) -> None:
        line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        if self.fh is None or self.size + len(line) > self.shard_bytes:
            self.close()
            self.fh = (self.out / f"corpus-{self.index:05d}.jsonl").open("wb")
            self.index += 1
            self.size = 0
        self.fh.write(line)
        self.size += len(line)

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class BuildReport:
    out: Path
    shards: int
    bytes: int
    per_source: dict[str, dict[str, object]]
    pdftotext: bool


def build_corpus(
    sources: list[Source],
    out: str | Path,
    filters: Filters | None = None,
    shard_mb: float = 256.0,
    text_field: str = "text",
    max_gb: float | None = None,
) -> BuildReport:
    """Build or resume the corpus folder ``out`` from ``sources``."""
    f = filters or Filters()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out / "dedupe.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS seen (h TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE IF NOT EXISTS done (source TEXT, file TEXT, PRIMARY KEY (source, file))")
    db.commit()
    manifest_path = out / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    stats: dict[str, SourceStats] = {}
    for name, d in old.get("per_source", {}).items():
        stats[name] = SourceStats(
            int(d["files"]), int(d["kept"]), int(d["duplicates"]), Counter(d["dropped"]),
            int(d["chars_kept"]), int(d.get("pdf_skipped", 0)),
        )
    start = len(old.get("shards", []))
    writer = _ShardWriter(out, int(shard_mb * 1e6), start)
    budget = None if max_gb is None else int(max_gb * 1e9)
    read_bytes = 0
    stop = False
    for src in sources:
        st = stats.setdefault(src.name, SourceStats())
        for path in _walk(src.path):
            rel = str(path.relative_to(src.path)) if path != src.path else path.name
            if db.execute("SELECT 1 FROM done WHERE source=? AND file=?", (src.name, rel)).fetchone():
                continue
            st.files += 1
            for raw in iter_file_texts(path, text_field):
                if raw is None:
                    st.pdf_skipped += 1
                    continue
                read_bytes += len(raw)
                text = clean_text(raw)
                pieces = [text[i : i + f.max_doc_chars] for i in range(0, max(len(text), 1), f.max_doc_chars)]
                for k, piece in enumerate(pieces):
                    why = quality_reason(piece, f)
                    if why:
                        st.dropped[why] += 1
                        continue
                    h = text_hash(piece)
                    cur = db.execute("INSERT OR IGNORE INTO seen (h) VALUES (?)", (h,))
                    if cur.rowcount == 0:
                        st.duplicates += 1
                        continue
                    doc_id = f"{src.name}/{rel}" + (f"#{k}" if len(pieces) > 1 else "")
                    for w in range(src.weight):
                        writer.write({"id": doc_id if w == 0 else f"{doc_id}@{w}", "source": src.name, "text": piece})
                    st.kept += 1
                    st.chars_kept += len(piece)
            db.execute("INSERT OR IGNORE INTO done (source, file) VALUES (?, ?)", (src.name, rel))
            db.commit()
            if budget is not None and read_bytes >= budget:
                stop = True
                break
        if stop:
            break
    writer.close()
    db.close()
    shards = []
    total = 0
    for p in sorted(out.glob("corpus-*.jsonl")):
        size = p.stat().st_size
        total += size
        shards.append({"file": p.name, "bytes": size, "sha256": _sha256(p)})
    per_source = {
        n: {
            "files": s.files,
            "kept": s.kept,
            "duplicates": s.duplicates,
            "dropped": dict(s.dropped),
            "chars_kept": s.chars_kept,
            "pdf_skipped": s.pdf_skipped,
            "weight": next((x.weight for x in sources if x.name == n), None),
        }
        for n, s in stats.items()
    }
    manifest = {
        "format": "holoagent-corpus/1",
        "shards": shards,
        "bytes": total,
        "per_source": per_source,
        "filters": f.__dict__,
        "pdftotext": have_pdftotext(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return BuildReport(out, len(shards), total, per_source, have_pdftotext())
