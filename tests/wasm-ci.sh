#!/usr/bin/env bash
# Build and check the WASM variants of one group for .github/workflows/build-wasm.yml:
#   tests/wasm-ci.sh single|multi     (needs an active emsdk)
#
# The variants of a group compile to the same objects and differ only in link
# options, so the first one compiles and the others are linked again in place.
# CMake keeps the options of the variants before, which each list relies on.
# Results: wasm-out/<variant>/libwhisper.{js,wasm}
set -euo pipefail
cd "$(dirname "$0")/.."

fail() {
    echo "$variant: $*" >&2
    exit 1
}

check() {
    local js=build-wasm/bin/libwhisper.js wasm=build-wasm/bin/libwhisper.wasm symbol
    echo "$variant: JS $(wc -c < $js) bytes, WASM $(wc -c < $wasm) bytes"
    # All-backend budget includes Index-Echo's hybrid decoder (#485).
    # Pinned emsdk 6.0.2: 10,045,300–10,127,779 bytes before Index-Echo,
    # 11,211,244–11,296,245 after it (runs 36879830550/36959052416).
    # Keep the 12.75 MiB budget validated in run 39223238293 (9bf5994ea),
    # independently of the held feature branch that carried that CI fix.
    # New binding/context-guard exports grew the last 12 MiB pass from
    # 12,541,018 bytes (39146619505) to 12,636,435–12,638,521 threaded.
    # Release preflight 39566986243: 12,639,767–12,641,853 threaded;
    # JS remains 148,460–149,240 bytes, below its unchanged 200 KiB cap.
    # 2026-11-08: 13,369,230-13,371,772 bytes passed under 12.75 MiB on
    # 271423329; the #585 codec split (595a3f7d4) reached 13,372,431 and
    # tipped it. Organic growth, not a regression: budget raised to 13 MiB.
    # 2026-11-19: ZONOS3-Mini (#603, 364719fd6) added a whole TTS backend:
    # 13,756,867-13,759,409 bytes (run 44528896609). Budget 14 MiB.
    # 2026-12-23: 14,713,664-14,890,411 bytes on 8541f48dd (run 51379128034),
    # up from 14,223,795-14,395,375 on 105ef9283. Budget 15 MiB.
    [ "$(wc -c < $wasm)" -lt 15728640 ] || fail "WASM exceeds 15 MiB budget"
    [ "$(wc -c < $js)" -lt 204800 ] || fail "JS exceeds 200 KiB budget"
    # asrOpen: the backend-agnostic ASR session surface (§166) must compile and
    # export; it was added by inspection only and had no build gate before.
    local symbols="asrOpen sessionPianoNotes sessionPianoSampleRate"
    # The proxy build must export the async, deadlock-free entries.
    if [[ $variant == proxy-to-pthread* ]]; then
        symbols+=" ttsSynthesizeAsync browserComputeReady asrOpenAsync asrTranscribeAsync ttsOpenExplicitAsync"
    fi
    for symbol in $symbols; do
        grep -q "$symbol" $wasm || fail "missing export $symbol"
    done
    if [ "$variant" = single-thread ]; then # note binding without a session
        node tests/test-wasm-piano.cjs ./$js
        node tests/test-wasm-transcribe.cjs build-wasm/bin models/for-tests-ggml-tiny.bin
        em++ -std=c++17 -O2 -fexceptions -DGGML_MAX_NAME=128 -Isrc -Iggml/include tests/test-wasm-rounding.cpp \
            build-wasm/ggml/src/libggml{,-cpu,-base}.a -sALLOW_MEMORY_GROWTH=1 -sEXIT_RUNTIME=1 \
            -o build-wasm/test-wasm-rounding.cjs
        node build-wasm/test-wasm-rounding.cjs
    fi
    # The two variants to host, in a real browser.
    if [ "$variant" = single-thread ] || [ "$variant" = proxy-to-pthread ]; then
        node tests/test-wasm-transcribe.cjs --browser build-wasm/bin models/for-tests-ggml-tiny.bin
    fi
    # ggml's WebAssembly kernels against plain loops, on one thread and on three.
    local threads=
    case $variant in
        single-thread) threads="-sEXIT_RUNTIME=1" ;;
        default) threads="-sEXIT_RUNTIME=1 -pthread -sPTHREAD_POOL_SIZE=4 -sPROXY_TO_PTHREAD=1" ;;
    esac
    if [ -n "$threads" ]; then
        local name
        for name in test-mul-mat-f32 test-softmax-silu test-sin-cos; do
            # shellcheck disable=SC2086 # several options
            em++ -std=c++17 -O2 -fexceptions -DGGML_MAX_NAME=128 -Iggml/include ggml/tests/$name.cpp \
                build-wasm/ggml/src/libggml{,-cpu,-base}.a -sALLOW_MEMORY_GROWTH=1 $threads \
                -o build-wasm/$name.cjs
            node build-wasm/$name.cjs
        done
    fi
    if [ "$variant" = single-thread ]; then
        em++ -std=c++17 -O2 -fexceptions -msimd128 -Isrc tests/fixtures/wasm-conv1d.cpp -sEXIT_RUNTIME=1 \
            -o build-wasm/wasm-conv1d.cjs
        node build-wasm/wasm-conv1d.cjs
    fi
    mkdir -p "wasm-out/$variant"
    cp $js $wasm "wasm-out/$variant/"
}

build() {
    variant=$1
    shift
    rm -f build-wasm/bin/libwhisper.js build-wasm/bin/libwhisper.wasm # never check the one before
    ./build-wasm.sh "$@"
    check
}

rm -rf build-wasm wasm-out
case "${1:-}" in
    single)
        build single-thread --single-thread
        build single-thread-lowheap --single-thread -- -DCRISPASR_WASM_INITIAL_MEMORY=128MB
        ;;
    multi)
        build default
        build proxy-to-pthread --proxy-to-pthread
        build proxy-to-pthread-lowheap --proxy-to-pthread -- -DCRISPASR_WASM_INITIAL_MEMORY=128MB \
            -DCRISPASR_WASM_THREAD_POOL=4
        ;;
    *)
        echo "usage: tests/wasm-ci.sh single|multi" >&2
        exit 2
        ;;
esac
