"""Holo-Agent's own language models: tokenizer, corpus shards, model, trainer, portable bundle.

The pipeline runs end to end on one consumer GPU (the target is an RTX 3050 with 4 GB) and
streams its training data from disk, so the corpus can be far larger than memory: the
plan is 200 to 300 GB of text on an external drive.

Layout of the pieces:

* :mod:`holoagent.lm.tokenizer`: byte-level BPE (GPT-2 style vocab and merges, plus an
  HF ``tokenizer.json``), trained on a sample of the corpus.
* :mod:`holoagent.lm.corpus`: resumable ingest of a folder of documents into token shards.
* :mod:`holoagent.lm.model`: a Llama-architecture decoder whose weights use Hugging Face
  Llama names, so the saved model loads in ``transformers`` and converts to GGUF for Ollama.
* :mod:`holoagent.lm.train`: streaming trainer with checkpoint and resume.
* :mod:`holoagent.lm.bundle`: the portable model folder (copy it to any disk and load it).
* :mod:`holoagent.lm.plan`: compute planner (how long a run takes on a given GPU).
"""
