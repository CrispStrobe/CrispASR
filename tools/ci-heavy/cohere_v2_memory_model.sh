#!/usr/bin/env bash
# cohere_v2_memory_model.sh <name>: one model of .github/workflows/cohere-v2-memory.yml, given as MODEL, REPO and REV.
set -euo pipefail
trap 'rm -f model.gguf' EXIT
# Verify the model against the existing parity manifest
curl -fsSL --retry 4 --retry-all-errors --max-time 300 \
  "https://huggingface.co/cstr/$REPO/resolve/$REV/$MODEL" -o model.gguf
jq -er --arg name "$MODEL" '.targets[] | select(.file == $name) | .gguf_sha256 + "  model.gguf"' \
  tools/cohere_v2_parity_manifest.json | sha256sum --check
python3 tools/cohere_v2_memory_bench.py --model model.gguf --out "memory-results/$1"
