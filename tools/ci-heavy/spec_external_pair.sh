#!/usr/bin/env bash
# spec_external_pair.sh <parakeet|granite> <cohere|qwen>: one draft and target of .github/workflows/spec-external.yml.
# Fetches and verifies the permissive model and German audio revisions, then qualifies the resident native target.
set -euo pipefail
draft=$1 target=$2
inputs=spec-inputs/$target-$draft results=spec-results/$target-$draft
mkdir -p spec-inputs spec-results
trap 'rm -rf "$inputs"' EXIT # several GB a pair
python tools/fetch_spec_external_inputs.py --target "$target" --draft "$draft" --output "$inputs"
cp "$inputs/pins.json" "$results.pins.json"
python tools/benchmark_spec_external.py \
  --lib build/lib/libspec-external-probe.so \
  --target "$target" --target-model "$(jq -er .target.path "$inputs/pins.json")" \
  --draft "$draft" --draft-model "$(jq -er .draft.path "$inputs/pins.json")" \
  --pins "$inputs/pins.json" --audio en samples/jfk.wav \
  --audio de "$inputs/fleurs-de.wav" --widths 8 16 --runs 3 --warmups 1 --output "$results"
