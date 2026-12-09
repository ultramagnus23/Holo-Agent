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
| Week of 2026-12-14 | Install on the laptop; run `plan`, then a 1 GB trial: tokenizer, ingest, `small` for a few hours. Read the real tokens per second off the log and re-run `plan` with it. Check that `transformers` loads the bundle and that llama.cpp converts it. |
| Late Dec 2026 | Assemble the corpus on the external drive: papers and textbooks (text extracted), HoloForge and Holo-Agent code and docs, simulation outputs written as text. Ingest it (resumable). |
| Jan 2027 | Train `base` on a 10 to 20 GB curated slice (about 3 to 6 days). Evaluate validation loss and holography-specific prompts. Decide on cloud time for the full corpus. |
| Feb 2027 | Fine-tune on Holo-Agent tool-call transcripts; serve through Ollama; run the Set A and Set B grading against it and against qwen2.5. |
| Feb to Mar 2027 | Vision model: an image encoder trained on HoloForge-simulated replays (labels come from the twin, so no hand labelling), predicting the same quality values the vision tools measure; then camera captures. |
| Mar 2027 onward | Keep training on more of the corpus; write up the result (own model versus 7B general model on the agent's grading sets). |

## Computer vision: the plan beyond the two tools

1. **Measure** (built): image quality and image statistics as agent tools, so any value a
   camera image holds can be asked for and traced to a tool call.
2. **Simulate to label** (next): use HoloForge and the waveoptics domain to render replays with
   known parameters (exposure, modulation depth, defocus, noise), giving labelled image data
   at no cost.
3. **Learn** (after): train a small image model on those renders to predict the parameters
   from an image, store it in the same bundle format, and register it as a tool whose answers
   carry the model's validation error.
