"""One-command trial of the whole own-model pipeline on a small slice of real data.

``python -m holoagent.lm trial --source papers=/mnt/holo/raw/papers --work /mnt/holo/trial``

runs every stage the full 200-300 GB run will use, on about 1 GB, and writes
``trial_report.json`` with a pass or fail and timing for each stage:

1. ``build-corpus``: clean, filter and deduplicate the sources (stops at ``--max-gb``)
2. ``tokenizer``: train the byte-level BPE tokenizer on a sample
3. ``ingest``: tokenize into shards; measures bytes per token on this data
4. ``train``: a short run; measures tokens per second on this machine
5. ``resume``: stops and resumes training, checking the step count carries on
6. ``generate``: samples text from the bundle
7. ``verify``: checks every bundle file against its recorded hash
8. ``transformers`` (optional): loads the bundle with Hugging Face ``transformers`` and checks
   its logits match the in-house model
9. ``gguf`` (optional): converts the bundle with llama.cpp's ``convert_hf_to_gguf.py``
10. ``projection``: full-run time per model size, from the measured speed and bytes per token

``--self-test`` writes a small synthetic source first, so the trial can run with no data.
Nothing is downloaded or installed: the optional stages are skipped when their tools are absent.
"""

from __future__ import annotations

import json
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

FORMAT = "holoagent-trial/1"


@dataclass
class Stage:
    name: str
    status: str  # "ok", "failed", "skipped"
    seconds: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialReport:
    work: str
    stages: list[Stage]

    @property
    def ok(self) -> bool:
        return all(s.status != "failed" for s in self.stages)

    def stage(self, name: str) -> Stage | None:
        return next((s for s in self.stages if s.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {"format": FORMAT, "ok": self.ok, "work": self.work, "stages": [asdict(s) for s in self.stages]}


_TOPICS = [
    ("grating", "period", "diffraction angle", "first order"),
    ("photopolymer", "exposure", "index modulation", "dark reaction"),
    ("hologram", "reference beam", "fringe visibility", "coherence length"),
    ("spatial light modulator", "phase level", "pixel pitch", "zero order"),
    ("speckle", "diffuser", "contrast", "averaging"),
    ("lens", "focal length", "aberration", "Zernike term"),
]
_VERBS = ["raises", "lowers", "sets", "limits", "shifts", "broadens", "sharpens", "controls"]


def write_self_test_source(directory: str | Path, n_docs: int = 400, seed: int = 0) -> Path:
    """Varied synthetic notes on holography that pass the corpus quality filters."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for i in range(n_docs):
        lines = [f"# Lab note {i}"]
        for _ in range(rng.randint(8, 20)):
            a, b, c, e = rng.choice(_TOPICS)
            v = rng.choice(_VERBS)
            x = rng.uniform(0.1, 900)
            lines.append(
                f"In run {rng.randint(1, 9999)}, the {a} at {x:.2f} um {v} the {b}; "
                f"the {c} moved by {rng.uniform(-5, 5):+.3f} and the {e} was {rng.choice(['kept', 'checked', 'logged'])}."
            )
        (d / f"note_{i:04d}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def _run(stages: list[Stage], name: str, fn: Callable[[], dict[str, Any]], log: Callable[[str], None]) -> bool:
    t0 = time.time()
    try:
        detail = fn()
        status = "skipped" if detail.pop("_skipped", False) else "ok"
    except Exception as e:  # a stage failing is a result, not a crash
        detail = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}
        status = "failed"
    st = Stage(name, status, round(time.time() - t0, 2), detail)
    stages.append(st)
    log(f"[{status:7}] {name:12} {st.seconds:8.1f} s  {json.dumps({k: v for k, v in detail.items() if k != 'trace'})[:160]}")
    return status != "failed"


def run_trial(
    sources: list[str],
    work: str | Path,
    *,
    max_gb: float = 1.0,
    preset: str = "nano",
    steps: int = 60,
    micro_batch: int = 4,
    seq_len: int = 256,
    vocab_size: int = 8192,
    sample_mb: float = 20.0,
    device: str = "auto",
    gpu: str | None = None,
    corpus_gb: float = 250.0,
    llama_cpp: str | Path | None = None,
    check_transformers: bool = True,
    self_test: bool = False,
    fresh: bool = True,
    log: Callable[[str], None] = print,
) -> TrialReport:
    from holoagent.lm import plan as planmod
    from holoagent.lm.build_corpus import Source, build_corpus
    from holoagent.lm.corpus import ingest, sample_text
    from holoagent.lm.model import PRESETS
    from holoagent.lm.tokenizer import BPETokenizer
    from holoagent.lm.train import TrainConfig, train

    work = Path(work)
    if fresh and work.exists():
        for sub in ("corpus", "tokenizer", "shards", "bundle", "trial.gguf"):
            p = work / sub
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    work.mkdir(parents=True, exist_ok=True)
    if self_test:
        write_self_test_source(work / "self_test_source")
        sources = [*sources, f"selftest={work / 'self_test_source'}"]
    if not sources:
        raise ValueError("give at least one --source, or --self-test")
    corpus, tokdir, shards, bundle = work / "corpus", work / "tokenizer", work / "shards", work / "bundle"
    stages: list[Stage] = []
    ctx: dict[str, Any] = {}

    def s_corpus() -> dict[str, Any]:
        rep = build_corpus([Source.parse(x) for x in sources], corpus, max_gb=max_gb)
        if rep.bytes == 0:
            raise ValueError("no document passed the filters; check the source paths")
        return {"gb": round(rep.bytes / 1e9, 4), "shards": rep.shards, "pdftotext": rep.pdftotext}

    def s_tok() -> dict[str, Any]:
        tok = BPETokenizer.train(sample_text(corpus, int(sample_mb * 1e6)), vocab_size)
        tok.save(tokdir)
        ctx["tok"] = tok
        return {"vocab_size": tok.vocab_size}

    def s_ingest() -> dict[str, Any]:
        rep = ingest(corpus, shards, ctx["tok"], val_fraction=0.02)
        if rep.tokens_val == 0:
            raise ValueError("no validation tokens; the corpus is too small for a trial")
        ctx["bytes_per_token"] = rep.bytes_per_token
        return {
            "documents": rep.documents,
            "tokens_train": rep.tokens_train,
            "tokens_val": rep.tokens_val,
            "bytes_per_token": round(rep.bytes_per_token, 3),
        }

    def _cfgs(max_steps: int) -> tuple[Any, Any]:
        tok = ctx["tok"]
        mcfg = replace(PRESETS[preset], vocab_size=tok.vocab_size)
        tcfg = TrainConfig(
            max_steps=max_steps,
            micro_batch=micro_batch,
            grad_accum=1,
            seq_len=min(seq_len, mcfg.max_position_embeddings),
            warmup_steps=max(1, min(10, max_steps // 5)),
            eval_every=max_steps,
            eval_batches=4,
            save_every=max_steps,
            device=device,
        )
        return mcfg, tcfg

    def s_train() -> dict[str, Any]:
        mcfg, tcfg = _cfgs(steps)
        t0 = time.time()
        res = train(shards, bundle, ctx["tok"], mcfg, tcfg, resume=False, log=lambda _m: None)
        overall = res["tokens_seen"] / max(time.time() - t0, 1e-9)  # includes eval and saving
        recs = [json.loads(x) for x in (bundle / "training" / "log.jsonl").read_text().splitlines() if x]
        rates = [r["tokens_per_s"] for r in recs if "tokens_per_s" in r and r["step"] > 1]
        first, last = recs[0]["loss"], recs[-1]["loss"]
        ctx["tokens_per_s"] = statistics.median(rates) if rates else overall
        ctx["n_params"] = mcfg.n_params()
        if not last < first:
            raise ValueError(f"loss did not fall ({first} to {last})")
        return {
            "preset": preset,
            "n_params": mcfg.n_params(),
            "steps": res["step"],
            "loss_first": first,
            "loss_last": last,
            "val_loss": round(res["best_val"], 4),
            "tokens_per_s": round(ctx["tokens_per_s"]),
            "device": _device_name(device),
        }

    def s_resume() -> dict[str, Any]:
        mcfg, tcfg = _cfgs(steps + 5)
        res = train(shards, bundle, ctx["tok"], mcfg, tcfg, resume=True, log=lambda _m: None)
        if res["step"] != steps + 5:
            raise ValueError(f"expected step {steps + 5} after resume, got {res['step']}")
        return {"step": res["step"]}

    def s_generate() -> dict[str, Any]:
        import torch

        from holoagent.lm.bundle import load_bundle

        b = load_bundle(bundle, "cpu")
        ids = torch.tensor([b.tokenizer.encode("The grating", add_bos=True)])
        out = b.model.generate(ids, 30, 0.8, eos_id=b.tokenizer.eos_id)
        return {"sample": b.tokenizer.decode(out[0].tolist())[:200]}

    def s_verify() -> dict[str, Any]:
        from holoagent.lm.bundle import verify_bundle

        problems = verify_bundle(bundle)
        if problems:
            raise ValueError("; ".join(problems))
        size = sum(p.stat().st_size for p in bundle.iterdir() if p.is_file())
        return {"files_checked": len(json.loads((bundle / "bundle.json").read_text())["files"]), "mb": round(size / 1e6, 2)}

    def s_transformers() -> dict[str, Any]:
        if not check_transformers:
            return {"_skipped": True, "why": "turned off"}
        try:
            import transformers  # noqa: F401
        except ImportError:
            return {"_skipped": True, "why": "transformers is not installed"}
        return transformers_logits_check(bundle)

    def s_gguf() -> dict[str, Any]:
        if not llama_cpp:
            return {"_skipped": True, "why": "no --llama-cpp folder given"}
        script = Path(llama_cpp) / "convert_hf_to_gguf.py"
        if not script.is_file():
            raise FileNotFoundError(f"{script} not found")
        out = work / "trial.gguf"
        r = subprocess.run(
            [sys.executable, str(script), str(bundle), "--outfile", str(out), "--outtype", "f16"],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        if r.returncode != 0 or not out.exists():
            raise RuntimeError((r.stderr or r.stdout)[-800:])
        return {"gguf_mb": round(out.stat().st_size / 1e6, 2)}

    def s_projection() -> dict[str, Any]:
        rate = 6 * ctx["n_params"] * ctx["tokens_per_s"]  # achieved FLOP/s on this machine
        bpt = ctx["bytes_per_token"]
        tokens = corpus_gb * 1e9 / bpt
        rows = {}
        for name, cfg in PRESETS.items():
            n = cfg.n_params()
            rows[name] = {
                "params_m": round(n / 1e6),
                "days_one_pass": round(6 * n * tokens / rate / 86400, 1),
                "fits_memory": planmod.train_memory_gb(cfg, 4, 1024) <= planmod.VRAM_GB[gpu]
                if gpu in planmod.VRAM_GB
                else None,
            }
        out: dict[str, Any] = {
            "corpus_gb": corpus_gb,
            "measured_bytes_per_token": round(bpt, 3),
            "tokens_b": round(tokens / 1e9, 1),
            "achieved_tflops": round(rate / 1e12, 3),
            "per_model": rows,
            "note": "larger models usually run at higher utilisation, so their times here are pessimistic",
        }
        if gpu and gpu in planmod.GPUS:
            out["measured_mfu"] = round(rate / planmod.GPUS[gpu], 3)
        return out

    required = [
        ("build-corpus", s_corpus),
        ("tokenizer", s_tok),
        ("ingest", s_ingest),
        ("train", s_train),
        ("resume", s_resume),
        ("generate", s_generate),
        ("verify", s_verify),
    ]
    for name, fn in required:
        if not _run(stages, name, fn, log):
            break
    else:
        _run(stages, "transformers", s_transformers, log)
        _run(stages, "gguf", s_gguf, log)
        _run(stages, "projection", s_projection, log)
    rep = TrialReport(str(work), stages)
    (work / "trial_report.json").write_text(json.dumps(rep.to_dict(), indent=1, default=str))
    log(("TRIAL PASSED" if rep.ok else "TRIAL FAILED") + f": report in {work / 'trial_report.json'}")
    return rep


def _device_name(device: str) -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def transformers_logits_check(bundle: str | Path, tol: float = 1e-3) -> dict[str, Any]:
    """Load the bundle with ``transformers`` and compare logits with the in-house model."""
    import torch
    from transformers import AutoModelForCausalLM

    from holoagent.lm.bundle import load_bundle

    b = load_bundle(bundle, "cpu")
    hf = AutoModelForCausalLM.from_pretrained(str(bundle), torch_dtype=torch.float32).eval()
    ids = torch.tensor([b.tokenizer.encode("The grating period sets the angle.", add_bos=True)])
    with torch.no_grad():
        ours, _ = b.model(ids)
        theirs = hf(ids).logits
    diff = float((ours - theirs).abs().max())
    if diff > tol:
        raise ValueError(f"logits differ by {diff:.2e} (tolerance {tol:.0e})")
    return {"max_abs_logit_diff": diff, "class": type(hf).__name__}
