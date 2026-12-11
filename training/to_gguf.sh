#!/usr/bin/env bash
# Convert the merged fp16 model (training/merge_and_export.py's output) into
# something Ollama can serve. NOT RUN -- there is nothing to convert yet.
#
# Commands, not automation: llama.cpp is a separate repo this project does
# not vendor, and its convert-script interface changes between versions, so
# pinning exact behavior here would go stale silently. Run these by hand on
# the GPU box, right after merge_and_export.py, and read each command's own
# --help if something has moved.
set -euo pipefail

MERGED_DIR="${1:-training/merged}"
OUT_GGUF="${2:-training/holoagent-qwen2.5-7b.gguf}"
QUANT="${3:-Q4_K_M}"   # matches the precision of the stock qwen2.5:7b-instruct pull (also Q4_K_M)

if [ ! -d llama.cpp ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp
fi
python -m pip install -r llama.cpp/requirements.txt

# fp16 GGUF first, then quantize -- two steps, not one, because the quantizer
# reads a GGUF, not an HF checkpoint.
python llama.cpp/convert_hf_to_gguf.py "$MERGED_DIR" --outfile "${OUT_GGUF%.gguf}.f16.gguf" --outtype f16

# Build the quantizer binary once (skipped if already built).
if [ ! -x llama.cpp/build/bin/llama-quantize ]; then
  cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build llama.cpp/build --target llama-quantize -j
fi
llama.cpp/build/bin/llama-quantize "${OUT_GGUF%.gguf}.f16.gguf" "$OUT_GGUF" "$QUANT"

cat > training/Modelfile <<EOF
FROM $OUT_GGUF
EOF
echo "Now:  ollama create holoagent-qwen2.5-7b -f training/Modelfile"
echo "Then: OLLAMA_MODEL=holoagent-qwen2.5-7b python -m training.eval_next_step --out training/results/finetuned.jsonl"
