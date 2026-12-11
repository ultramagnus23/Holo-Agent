# Own models and computer vision: plan and timeline

Written 2026-12-09. The direction changed: Holo-Agent should show that it can build and train
its own language models on far more data (the target is 200 to 300 GB), keep the trained model
as a portable folder on an external drive, and grow toward computer vision. This page says what
is built, what the hardware allows, and the order of the remaining work.

## What is built (2026-12-09)

| Piece | Where | State |
|---|---|---|
| Byte-level BPE tokenizer, no extra dependency; writes `vocab.json`, `merges.txt` and a Hugging Face `tokenizer.json` | `holoagent/lm/tokenizer.py` | Built, tested |
| Resumable corpus ingest into token shards (stream, stable train/validation split, SHA-256 per shard, restart-safe) | `holoagent/lm/corpus.py` | Built, tested |
| Llama-architecture model, Hugging Face weight names, presets `nano` 9M, `small` 34M, `base` 98M, `medium` 222M | `holoagent/lm/model.py` | Built, tested |
| Streaming trainer with checkpoint and resume, bf16 on the RTX 3050 | `holoagent/lm/train.py` | Built; trained end to end on CPU here |
| Portable model bundle (relative paths, file hashes, checked on load) | `holoagent/lm/bundle.py` | Built; tested by moving a bundle to another folder and loading it |
| Compute planner | `holoagent/lm/plan.py` | Built |
| Command line for all of the above | `python -m holoagent.lm` | Built |
| Corpus builder (Dec 10): cleans text, reads PDFs through `pdftotext`, drops short or junk documents, removes exact duplicates with an on-disk index, up-weights chosen sources, resumes, writes `.jsonl` shards that `ingest` reads | `holoagent/lm/build_corpus.py`, `python -m holoagent.lm build-corpus` | Built, tested (including a real PDF) |
| One-command laptop trial (Dec 11): runs every stage on about 1 GB, measures real tokens per second and bytes per token, checks resume, generation, bundle hashes, the `transformers` load (logits match) and GGUF conversion when those tools are present, then projects the full-run time per model size; writes `trial_report.json` | `holoagent/lm/trial.py`, `python -m holoagent.lm trial` | Built, tested (`--self-test` runs with no data) |
| Fine-tuning data from the agent's own work (Dec 11): the orchestrator can log each session (off unless asked); `export-sessions` keeps only answers the evidence validator passed, removes duplicates, splits by question and writes chat-format and plain-text examples | `holoagent/lm/finetune_data.py`, `Orchestrator(session_log=...)`, `python -m holoagent.lm export-sessions` | Built, tested |
| Simulated replay images with exact labels (Dec 10): fringe period, orientation, recorded visibility, defocus blur, speckle, exposure | `holoagent/domains/vision/replay.py` | Built; each parameter checked against a known answer |
| Replay image model (Dec 10): small network trained on 20,000 simulated images, stored as a portable bundle with its validation errors; tool `estimate_replay_parameters` | `holoagent/domains/vision/learn.py`, `models/replay-v1` | Trained here on CPU in 7 minutes; see the results below |
| Vision domain: `measure_image_quality` (PSNR, SSIM, NMSE, Pearson, speckle contrast) and `analyze_intensity_image` (contrast, speckle, entropy, fringe period and angle, energy in a region) | `holoagent/domains/vision/` | Built; each metric checked against a known answer |

## What the RTX 3050 can do with 250 GB

`python -m holoagent.lm plan --corpus-gb 250` prints this (assumes about 4 bytes of text per
token and 30% of the card's peak throughput; replace both with what the first real run reports):

| Model | Parameters | One pass over 250 GB | Compute-optimal data | Time for that | Training memory |
|---|---|---|---|---|---|
| nano | 9M | 8 days | 0.2 B tokens (about 1 GB of text) | under 1 hour | 0.9 GB |
| small | 34M | 31 days | 0.7 B tokens (about 3 GB) | 7 hours | 1.6 GB |
| base | 98M | 88 days | 2.0 B tokens (about 8 GB) | 3 days | 2.7 GB |
| medium | 222M | 201 days | 4.4 B tokens (about 18 GB) | 14 days | 4.9 GB, does not fit |

What this means:

- **The 4 GB card can train up to the `base` model.** `medium` needs a bigger card.
- **One full pass over 250 GB takes months on this card** for any model worth using. The
  pipeline is built for that (it streams and resumes), so it can run in the background for as
  long as you like, but the practical routes are:
  1. train `base` on a well-chosen 10 to 20 GB slice first (days, not months), then keep
     training on more of the corpus as time allows; or
  2. rent a cloud GPU for the big run. On one A100, a pass over 250 GB with `base` takes
     about 4 days by the same estimate. The bundle format is the same, so the trained folder
     comes back to your drive unchanged.
- **Data quality matters more than size** at this scale. Holography papers, textbooks,
  HoloForge code and docs, and tool-call transcripts from Holo-Agent's own runs are worth more
  than generic web text.

## How the model joins the agent

The saved folder is a standard Hugging Face Llama model (`config.json`, `model.safetensors`,
`tokenizer.json`), so llama.cpp's `convert_hf_to_gguf.py` can turn it into a GGUF file that
Ollama serves next to `qwen2.5:7b-instruct`. A 98M model will not orchestrate tools as well as a
7B model, so the plan uses it in two steps: first as a domain model (holography language,
answer drafting, retrieval re-ranking), then fine-tuned on Holo-Agent's own tool-call
transcripts to see how far a small, specialised model can go as the orchestrator.

Not verified here: loading the folder in `transformers` and the GGUF conversion, because
neither library is installed in this environment. The weight names, rotary convention and
config follow the Hugging Face Llama format; the first step of the timeline checks it.

## Timeline

| When | Step |
|---|---|
| Week of 2026-12-14 | Install on the laptop and run one command: `python -m holoagent.lm trial --source papers=<folder> --work <drive>/trial --gpu rtx3050-laptop-4gb --llama-cpp <llama.cpp folder>`. It tests every stage on about 1 GB and prints the real full-run time per model size. Then train `small` for a few hours on the same slice. |
| Late Dec 2026 | Assemble the corpus on the external drive with `build-corpus` (papers and textbooks, HoloForge and Holo-Agent code and docs, simulation outputs written as text; holography sources weighted up). Ingest it (resumable). |
| Jan 2027 | Train `base` on a 10 to 20 GB curated slice (about 3 to 6 days). Evaluate validation loss and holography-specific prompts. Decide on cloud time for the full corpus. |
| From Dec 2026 | Run the agent with `HOLOAGENT_SESSION_LOG` set so every graded or real session is kept; export them with `export-sessions`. |
| Feb 2027 | Fine-tune on Holo-Agent tool-call transcripts (the export above); serve through Ollama; run the Set A and Set B grading against it and against qwen2.5. |
| Done early, Dec 10 2026 | First vision model: trained on simulated replays, served as the `estimate_replay_parameters` tool. |
| Feb to Mar 2027 | Replace the simple replay simulator with HoloForge-rendered replays (real hologram physics), retrain, then measure the gap on real camera captures and fine-tune on a few labelled captures. |
| Mar 2027 onward | Keep training on more of the corpus; write up the result (own model versus 7B general model on the agent's grading sets). |

## Computer vision: the plan beyond the two tools

1. **Measure** (built): image quality and image statistics as agent tools, so any value a
   camera image holds can be asked for and traced to a tool call.
2. **Simulate to label** (built Dec 10, simple version): `replay.py` renders camera images of
   fringes with known period, orientation, visibility, defocus blur, speckle and exposure,
   including photon and read noise. The next version renders replays through HoloForge.
3. **Learn** (built Dec 10): `learn.py` trains a small network on those images, stores it as a
   portable bundle, and `estimate_replay_parameters` serves it with its validation error.

Results on 2,000 held-out simulated images (64 x 64 px), against the classical spectral-peak
estimate that `analyze_intensity_image` uses:

| Quantity | Model | Classical |
|---|---|---|
| Fringe period, median error | 5.6% | 6.1% |
| Fringe period, 90th percentile error | 25% | 977% (it locks onto speckle or noise on hard images) |
| Orientation, median error | 2.0° | 3.7° |
| Recorded visibility, median error | 0.046 | not measured |
| Defocus blur, median error | 0.09 px | not measured |
| Speckle strength, median error | 0.066 | not measured |
| Exposure (photons per pixel), median error | 17% | not measured |

The model's main gain is robustness: it rarely fails badly where the classical estimate does.
These are errors on simulated images; real captures will be worse until the model is
fine-tuned on some.
