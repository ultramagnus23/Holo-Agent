"""Own-model pipeline: tokenizer, shards, model, training with resume, portable bundle."""

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
import torch

from holoagent.lm.bundle import load_bundle, verify_bundle, write_bundle
from holoagent.lm.corpus import TokenStream, ingest
from holoagent.lm.model import PRESETS, CausalLM, ModelConfig
from holoagent.lm.plan import plan
from holoagent.lm.safetensors_io import load_file, save_file
from holoagent.lm.tokenizer import BPETokenizer
from holoagent.lm.train import TrainConfig, train

TINY = ModelConfig(vocab_size=512, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, max_position_embeddings=128)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    (root / "notes").mkdir()
    for i in range(30):
        (root / "notes" / f"n{i}.md").write_text(f"Note {i}: the grating period sets the diffraction angle. " * 20)
    with open(root / "docs.jsonl", "w") as f:
        for i in range(50):
            f.write(json.dumps({"text": f"Photopolymer exposure {i} raises the index modulation. " * 10}) + "\n")
        f.write("not json\n")
    (root / "image.bin").write_bytes(b"\x00\x01")  # ignored: not a text type
    return root


@pytest.fixture(scope="module")
def tok(corpus):
    from holoagent.lm.corpus import sample_text

    return BPETokenizer.train(sample_text(corpus), vocab_size=512)


def test_tokenizer_round_trip_and_files(tok, tmp_path):
    for s in ["Diffraction efficiency 0.93 at 532 nm.", "naïve ünïcode — dash", "  spaces\n\ttabs  "]:
        assert tok.decode(tok.encode(s, add_bos=True, add_eos=True)) == s
    files = tok.save(tmp_path)
    hf = json.loads((tmp_path / "tokenizer.json").read_text())
    assert hf["model"]["type"] == "BPE" and len(hf["model"]["vocab"]) == tok.vocab_size
    again = BPETokenizer.load(tmp_path)
    assert again.encode("grating period") == tok.encode("grating period")
    assert set(files) >= {"vocab.json", "merges.txt", "tokenizer.json"}


def test_tokenizer_compresses(tok):
    s = "the grating period sets the diffraction angle"
    assert len(tok.encode(s)) < len(s.encode()) / 2


def test_ingest_is_resumable_and_splits_stably(corpus, tok, tmp_path):
    out = tmp_path / "shards"
    r1 = ingest(corpus, out, tok, shard_tokens=2000, val_fraction=0.1)
    assert r1.documents == 80 and r1.tokens_val > 0 and r1.shards_written >= 3
    m1 = json.loads((out / "manifest.json").read_text())
    r2 = ingest(corpus, out, tok, shard_tokens=2000, val_fraction=0.1)
    assert r2.documents == 0 and r2.files_skipped == 31
    assert json.loads((out / "manifest.json").read_text()) == m1
    s = TokenStream(out, "train", verify=True)
    b = s.batch(3, 32, np.random.default_rng(0))
    assert b.shape == (3, 33) and b.max() < tok.vocab_size
    assert s.total_tokens == r1.tokens_train


def test_ingest_refuses_a_different_tokenizer(corpus, tok, tmp_path):
    out = tmp_path / "shards"
    ingest(corpus, out, tok, shard_tokens=5000)
    other = BPETokenizer.train(["abc abd abe"], vocab_size=300)
    with pytest.raises(ValueError, match="different tokenizer"):
        ingest(corpus, out, other)


def test_corrupt_shard_is_detected(corpus, tok, tmp_path):
    out = tmp_path / "shards"
    ingest(corpus, out, tok, shard_tokens=5000)
    f = sorted(out.glob("train_*.bin"))[0]
    data = bytearray(f.read_bytes())
    data[0] ^= 0xFF
    f.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="corrupt"):
        TokenStream(out, "train", verify=True)


def test_presets_fit_a_4gb_card_up_to_base():
    from holoagent.lm.plan import train_memory_gb

    assert train_memory_gb(PRESETS["base"], 4, 1024) < 4.0
    assert PRESETS["small"].n_params() == sum(p.numel() for p in CausalLM(PRESETS["small"]).parameters())


def test_plan_scales_with_size_and_data():
    rows = {r.preset: r for r in plan(250)}
    assert rows["base"].days > rows["small"].days > rows["nano"].days
    assert plan(500)[0].days == pytest.approx(2 * plan(250)[0].days)


def test_safetensors_round_trip(tmp_path):
    t = {"a": torch.randn(3, 4, dtype=torch.float32), "d": torch.randn(2, dtype=torch.float64), "b": torch.arange(5, dtype=torch.int64), "c": torch.randn(2, 2).to(torch.bfloat16)}
    save_file(t, tmp_path / "x.safetensors", {"k": "v"})
    back = load_file(tmp_path / "x.safetensors")
    for k in t:
        assert torch.equal(back[k], t[k])


def test_hf_weight_names():
    names = set(CausalLM(TINY).hf_state_dict())
    assert "model.embed_tokens.weight" in names and "lm_head.weight" not in names
    assert "model.layers.1.self_attn.q_proj.weight" in names
    assert "model.layers.0.mlp.gate_proj.weight" in names and "model.norm.weight" in names


def test_train_resume_and_portable_bundle(corpus, tok, tmp_path):
    shards = tmp_path / "shards"
    ingest(corpus, shards, tok, shard_tokens=3000, val_fraction=0.1)
    cfg = TrainConfig(max_steps=30, micro_batch=4, grad_accum=1, seq_len=64, lr=3e-3, warmup_steps=5, save_every=15, eval_every=15, eval_batches=2, device="cpu")
    bundle = tmp_path / "model"
    logs = []
    mcfg = replace(TINY, vocab_size=tok.vocab_size)
    res = train(shards, bundle, tok, mcfg, cfg, log=logs.append)
    hist = [json.loads(line) for line in (bundle / "training" / "log.jsonl").read_text().splitlines()]
    assert hist[-1]["loss"] < hist[0]["loss"] - 1.0  # it learns
    assert res["step"] == 30
    cfg2 = TrainConfig(**{**cfg.__dict__, "max_steps": 35})
    res2 = train(shards, bundle, tok, mcfg, cfg2, log=logs.append)
    assert any("resumed at step 30" in str(x) for x in logs) and res2["step"] == 35
    moved = tmp_path / "external_disk" / "model"
    shutil.copytree(bundle, moved)
    assert verify_bundle(moved) == []
    b = load_bundle(moved)
    ids = torch.tensor([tok.encode("Photopolymer exposure", add_bos=True)])
    out = b.model.generate(ids, 5)
    assert out.shape[1] == ids.shape[1] + 5
    cfgj = json.loads((moved / "config.json").read_text())
    assert cfgj["model_type"] == "llama" and cfgj["architectures"] == ["LlamaForCausalLM"]
    (moved / "model.safetensors").write_bytes(b"broken")
    assert verify_bundle(moved)
    with pytest.raises(ValueError, match="bundle check failed"):
        load_bundle(moved)


def test_bundle_round_trip_preserves_outputs(tok, tmp_path):
    torch.manual_seed(0)
    m = CausalLM(replace(TINY, vocab_size=tok.vocab_size)).eval()
    write_bundle(tmp_path, m, tok)
    b = load_bundle(tmp_path)
    x = torch.randint(0, tok.vocab_size, (1, 16))
    assert torch.allclose(m(x)[0], b.model(x)[0], atol=1e-6)
