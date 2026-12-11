"""The one-command laptop trial runs every stage and reports failures instead of crashing."""

import json

from holoagent.lm.build_corpus import Source, build_corpus
from holoagent.lm.corpus import corpus_files, ingest, iter_documents
from holoagent.lm.tokenizer import BPETokenizer
from holoagent.lm.trial import run_trial, write_self_test_source

FAST = {"steps": 8, "vocab_size": 600, "seq_len": 64, "micro_batch": 2, "sample_mb": 1.0, "device": "cpu"}


def test_self_test_trial_passes_every_required_stage(tmp_path):
    logs = []
    rep = run_trial([], tmp_path / "t", self_test=True, gpu="rtx3050-laptop-4gb", log=logs.append, **FAST)
    names = [s.name for s in rep.stages]
    assert names == ["build-corpus", "tokenizer", "ingest", "train", "resume", "generate", "verify", "transformers", "gguf", "projection"]
    assert rep.ok, [s.detail for s in rep.stages if s.status == "failed"]
    assert rep.stage("gguf").status == "skipped"
    assert rep.stage("resume").detail["step"] == FAST["steps"] + 5
    proj = rep.stage("projection").detail
    assert proj["per_model"]["nano"]["days_one_pass"] > 0
    assert 0 < proj["measured_mfu"]
    saved = json.loads((tmp_path / "t" / "trial_report.json").read_text())
    assert saved["format"] == "holoagent-trial/1" and saved["ok"] is True
    assert logs[-1].startswith("TRIAL PASSED")


def test_trial_stops_at_the_first_failed_stage(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    rep = run_trial([f"none={empty}"], tmp_path / "t", log=lambda _m: None, **FAST)
    assert not rep.ok
    assert [s.name for s in rep.stages] == ["build-corpus"]
    assert "no document passed" in rep.stages[0].detail["error"]


def test_bad_llama_cpp_path_fails_only_that_stage(tmp_path):
    rep = run_trial([], tmp_path / "t", self_test=True, llama_cpp=tmp_path / "nope", log=lambda _m: None, **FAST)
    assert rep.stage("gguf").status == "failed"
    assert rep.stage("projection").status == "ok"


def test_ingest_reads_a_built_corpus_through_its_manifest(tmp_path):
    src = write_self_test_source(tmp_path / "src", n_docs=30)
    out = tmp_path / "corpus"
    build_corpus([Source.parse(f"s={src}")], out)
    files = corpus_files(out)
    assert files and all(p.suffix == ".jsonl" for p in files)  # not manifest.json or dedupe.sqlite
    tok = BPETokenizer.train((t for _, t in iter_documents(out)), vocab_size=400)
    rep = ingest(out, tmp_path / "shards", tok)
    assert rep.documents == 30
