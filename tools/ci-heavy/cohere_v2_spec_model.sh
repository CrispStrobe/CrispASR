#!/usr/bin/env bash
# cohere_v2_spec_model.sh <name>: one model of .github/workflows/cohere-v2-spec.yml, given as MODEL, REPO and REV.
set -euo pipefail
out=spec-results/$1
mkdir -p "$out"
trap 'rm -f "$MODEL" correction.gguf synthetic-head.gguf' EXIT

# Fetch and hash-check the existing registered GGUF
curl -fsSL --retry 4 --retry-all-errors --max-time 300 \
  "https://huggingface.co/cstr/$REPO/resolve/$REV/$MODEL" -o "$MODEL"
jq -er --arg name "$MODEL" '.targets[] | select(.file == $name) | .gguf_sha256 + "  " + $name' \
  tools/cohere_v2_parity_manifest.json | sha256sum --check

# Run paired resident oracle and CTC shadow benchmarks
build_label="$(c++ -dumpfullversion); ggml $(git -C ggml rev-parse HEAD); native on; ggml BLAS off"
device_label="$(lscpu | grep -m1 '^Model name:' | cut -d: -f2-)"
common=(--lib build/lib/libcohere-v2-spec-probe.so --model "$MODEL" --model-revision "$REV"
  --build-revision "$(git rev-parse HEAD)" --build-label "$build_label" --device cpu
  --device-label "$device_label" --quant q8_0 --language en --threads 4 --audio samples/jfk.wav
  --runs 3 --warmups 1)
rc=0
python3 tools/benchmark_cohere_spec.py "${common[@]}" --draft oracle \
  --output "$out/oracle" || rc=1
python3 tools/benchmark_cohere_spec.py "${common[@]}" --draft ctc --widths 8 \
  --output "$out/ctc" || rc=1
[ "$rc" = 0 ] # both ran; stop here if one failed

# Qualify independent synthetic head (not trained)
teacher_sha="$(sha256sum "$MODEL" | cut -d' ' -f1)"
python3 tools/cohere_spec_extract.py identity --lib build/lib/libcohere-v2-spec-probe.so \
  --teacher "$MODEL" --teacher-sha256 "$teacher_sha" --device cpu --threads 4 \
  > "$out/teacher-identity.json"
audio_sha="$(sha256sum samples/jfk.wav | cut -d' ' -f1)"
python3 tools/cohere_spec_extract.py probe --lib build/lib/libcohere-v2-spec-probe.so \
  --teacher "$MODEL" --teacher-sha256 "$teacher_sha" --device cpu --threads 4 \
  --audio samples/jfk.wav --audio-sha256 "$audio_sha" --correction-fixture correction.gguf > "$out/extraction-probe.json"
python3 tools/cohere_spec_draft.py synthetic-head --manifest "$out/teacher-identity.json" \
  --output synthetic-head.gguf
python3 tests/test_cohere_spec_decode.py --lib build/lib/libcohere-v2-spec-probe.so \
  --model "$MODEL" --correction correction.gguf --blank synthetic-head.gguf --identity "$out/teacher-identity.json"
benchmark_head() {
  python3 tools/benchmark_cohere_spec.py --lib build/lib/libcohere-v2-spec-probe.so \
    --model "$MODEL" --model-revision "$REV" --build-revision "$(git rev-parse HEAD)" \
    --build-label "$build_label" --device cpu --device-label "$device_label" --quant q8_0 \
    --language en --threads 4 --audio samples/jfk.wav --runs 3 --warmups 1 \
    --draft head --head "$1.gguf" --widths 8 --output "$out/$1"
}
benchmark_head synthetic-head
# An all-blank head only validates compatibility and fallback, not acceleration.
jq -e '.complete and .pass and all(.pairs[]; .assessment.draft_tokens == 0 and .assessment.accepted == 0)' \
  "$out/synthetic-head/report.json"
benchmark_head correction
# Seed comes from prefill. Accept one proposal, reject the next, then resume greedy.
jq -e '.complete and .pass and (.pairs | length == 4) and all(.pairs[];
  .assessment | .draft_tokens == 3 and .proposed == 2 and .accepted == 1 and .corrections == 1)' \
  "$out/correction/report.json"
