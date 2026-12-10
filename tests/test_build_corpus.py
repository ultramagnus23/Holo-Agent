"""Corpus builder: cleaning, filters, dedupe, weights, resume, and ingest compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from holoagent.lm.build_corpus import Filters, Source, build_corpus, clean_text, quality_reason
from holoagent.lm.corpus import iter_documents

PARA = (
    "A phase hologram diffracts light into the first order; its efficiency depends on the "
    "modulation depth and on how well the recorded fringes match the reconstruction beam. "
)


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_source_parse_handles_weights_and_drive_letters() -> None:
    assert Source.parse("papers=/data/papers:3") == Source("papers", Path("/data/papers"), 3)
    assert Source.parse("code=/data/code").weight == 1
    win = Source.parse("w=D:/corpus")
    assert win.path == Path("D:/corpus") and win.weight == 1
    with pytest.raises(ValueError, match="name=path"):
        Source.parse("/no/name")


def test_clean_and_filters() -> None:
    assert clean_text("a\r\nb\x00\n\n\n\nc  ") == "a\nb\n\nc"
    f = Filters()
    assert quality_reason("short", f) == "too_short"
    assert quality_reason("1.0 2.0 3.0 | --- | " * 40, Filters(min_alnum_share=0.6)) == "low_alnum"
    assert quality_reason("\n".join(["same line"] * 30 + [PARA]), f) == "repeated_lines"
    assert quality_reason(PARA * 3, f) is None


def test_build_dedupes_weights_and_resumes(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write(raw / "papers" / "a.txt", PARA * 4)
    _write(raw / "papers" / "a_copy.md", (PARA * 4).upper())  # same text up to case: duplicate
    _write(raw / "papers" / "tiny.txt", "too short")
    _write(raw / "web" / "dump.jsonl", "\n".join(json.dumps({"text": PARA * 3 + str(i)}) for i in range(3)))
    out = tmp_path / "corpus"
    srcs = [Source("papers", raw / "papers", 2), Source("web", raw / "web")]
    rep = build_corpus(srcs, out, shard_mb=0.001)  # tiny shards to exercise rollover
    ps = rep.per_source
    assert ps["papers"]["kept"] == 1 and ps["papers"]["duplicates"] == 1
    assert ps["papers"]["dropped"] == {"too_short": 1}
    assert ps["web"]["kept"] == 3
    docs = list(iter_documents(out))
    assert len(docs) == 2 + 3  # papers weight 2
    assert rep.shards > 1
    man = json.loads((out / "manifest.json").read_text())
    assert all(len(s["sha256"]) == 64 for s in man["shards"])

    # resume: nothing new, nothing written again
    rep2 = build_corpus(srcs, out, shard_mb=0.001)
    assert len(list(iter_documents(out))) == 5
    assert rep2.per_source["web"]["kept"] == 3

    # a new file in a finished source is picked up on the next run
    _write(raw / "web" / "more.txt", PARA * 5)
    build_corpus(srcs, out, shard_mb=0.001)
    assert len(list(iter_documents(out))) == 6


def test_pdf_without_pdftotext_is_counted_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import holoagent.lm.build_corpus as bc

    monkeypatch.setattr(bc, "have_pdftotext", lambda: False)
    _write(tmp_path / "raw" / "x.pdf", "%PDF-1.4 not really")
    rep = build_corpus([Source("p", tmp_path / "raw")], tmp_path / "out")
    assert rep.per_source["p"]["pdf_skipped"] == 1
    assert rep.per_source["p"]["kept"] == 0
