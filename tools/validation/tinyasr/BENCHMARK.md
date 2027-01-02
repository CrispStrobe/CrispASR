# TinyASR CPU benchmark

The encoder experiment compares the original depthwise convolution with
`ggml_ssm_conv`. Both start with frozen Rust encoder inputs. Report
milliseconds per encoder execution. The file experiment measures complete
offline transcription of in-memory PCM through the pinned upstream TinyASR
C API and the CrispASR adapter to that same library. Only the file
experiment reports real-time speed. Neither file arm runs the ggml probes.

## Reproduce

Use the [pinned source, TZF packs, audio names and conversion
commands](../../tinyasr-ggml/README.md#reproduce) to prepare
`build/tinyasr` and configure `build/tinyasr-graph`. Run on Linux with
Python 3.11 or later, two available CPUs, and Rust 1.98.1. The archived
packed references include the optional first-layer captures. For new
captures, use the exact stages below. The benchmark checks the whole
reference digest against the recorded [English](../../tinyasr-ggml/cpu-encoder-20270101.json)
and [Korean](../../tinyasr-ggml/cpu-zapformer-encoder-20270101.json)
receipts. Reuse an existing matching archive when available.

```sh
set -eu
d="$PWD/build/tinyasr"
cmake --build build/tinyasr-graph --target tinyasr-zipformer-encoder-diff tinyasr-zapformer-encoder-diff
hf download TelegramMessenger/TinyASR \
    --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239 \
    models/silero_vad.onnx.gz --local-dir "$d"
gzip -dc "$d/models/silero_vad.onnx.gz" > "$d/silero_vad.onnx"
export RUSTFLAGS='-Clinker=cc -Clink-self-contained=no -Clink-arg=-fuse-ld=bfd -Ccodegen-units=2 -Cpanic=abort'
rustc --edition=2024 --crate-name=tinyasr --crate-type=cdylib \
    '--cfg=feature="std"' '--cfg=feature="c-api"' -Copt-level=2 $RUSTFLAGS \
    "$TINYASR_SOURCE/src/lib.rs" -o "$d/libtinyasr.so"
g++ -std=c++17 -O3 -DNDEBUG -DCRISPASR_TINYASR_TZF_ONLY -I"$TINYASR_SOURCE/include" \
    -Iinclude -Isrc -Iexamples -Iggml/include src/tinyasr_runtime.cpp \
    tools/validation/tinyasr/bench.cpp "$d/libtinyasr.so" -ldl -o "$d/file-bench"
python3 tests/test_tinyasr_bench.py -v

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
stages=raw_audio,mel_spectrogram,conv0,conv1,conv2,convnext,projection,embed,language_id,encoder_input,encoder_layers,encoder_output,generated_text,layer0
for pack in en-ru-uk ko; do
    case "$pack" in
        en-ru-uk) lang=en; wav=samples/jfk.wav; encoder=zipformer ;;
        ko) lang=ko; wav="$d/ko.wav"; encoder=zapformer ;;
    esac
    prefix="$d/$pack"
    TINYASR_LANGUAGE="$lang" TINYASR_REFERENCE_FRONTEND=packed \
        TINYASR_REFERENCE_LAYER0=packed TINYASR_REFERENCE_ENCODER=packed \
        python3 tools/dump_reference.py --backend tinyasr --model-dir "$prefix.tzf" \
        --audio "$wav" --stages "$stages" --output "$prefix-packed-ref.gguf"
    python3 tools/validation/tinyasr/bench.py graph "$pack" \
        --probe "build/tinyasr-graph/tinyasr-$encoder-encoder-diff" \
        --model "$prefix.gguf" --reference "$prefix-packed-ref.gguf" \
        --output "$prefix-graph.json"
    python3 tools/validation/tinyasr/bench.py file "$pack" --probe "$d/file-bench" \
        --model "$prefix.tzf" --library "$d/libtinyasr.so" --vad "$d/silero_vad.onnx" \
        --audio "$wav" --output "$prefix-file.json"
done
```

## Interpretation

The encoder runner pins `--allocator=arena --attention=materialized` on
both arms and selects `--depthwise=taps` or `--depthwise=ssm` explicitly.
This preserves the original CPU comparison when the defaults change.

Both experiments use two threads on a fixed pair of logical CPUs and
alternate the order in adjacent pairs. Pair −1 warms each arm and is
excluded from timing summaries.

- Each of four measured encoder pairs starts two fresh processes. Model
  loading and graph construction have separate timers. The native probe
  executes the plan four times, then compares every layer and final
  output with the packed Rust trace. The warm time for one process is the
  median of executions 1–3. The paired speedup is the median of the four
  baseline/candidate ratios. A minimum row cosine below 0.999 anywhere
  suppresses the ratio.
- Each file arm loads its own model once. Eight measured pairs use the
  same PCM, VAD, language, beam width 4 and one-second chunks. The C API
  interval includes copying returned JSON. The adapter interval includes
  its conversion to structured segments. The harness checks segment and
  word text and centisecond times outside both intervals. Real-time speed
  equals audio duration divided by median elapsed time. The two clips test
  agreement with the pinned provider. They cannot establish corpus WER.

[Results and comparison with other implementations](../../../docs/validation/tinyasr-performance.md) · [Kaggle CPU version 9 receipt](cpu-pairs-20270101.json)

## File-window replay

The pinned Rust file probe captures the VAD decisions, compression map,
encoder checkpoints, search rows and timed output from the actual file
decoder. The probe preserves the EOU-selected lookahead window when the
provider reuses its encoder output. Native token IDs and encoder frames
can then be fed through the same Rust mapper and formatter. Replay checks
the exact PCM bytes and map at every window, plus the VAD and EOU decisions.

```sh
python -m tools.reference_backends.tinyasr_file \
  --source "$TINYASR_SOURCE" --output build/tinyasr-file-trace
cmake -S tools/tinyasr-ggml -B build/tinyasr-graph -DGGML_NATIVE=OFF -DGGML_BLAS=OFF
cmake --build build/tinyasr-graph --target tinyasr-zipformer-encoder-diff \
  tinyasr-zapformer-encoder-diff tinyasr-tdt-diff
python -m tools.validation.tinyasr.file_replay --language en \
  --audio samples/jfk.wav --pack "$TINYASR_ASSETS/en-ru-uk.tzf" \
  --vad "$TINYASR_ASSETS/silero_vad.onnx" \
  --gguf-model "$TINYASR_ASSETS/tinyasr-en-ru-uk-diagnostic-f32.gguf" \
  --rust-probe build/tinyasr-file-trace \
  --encoder-probe build/tinyasr-graph/tinyasr-zipformer-encoder-diff \
  --tdt-probe build/tinyasr-graph/tinyasr-tdt-diff \
  --output build/tinyasr-jfk-file
```

For Korean use `samples/ko-369.wav`, `ko.tzf`, the Korean diagnostic F32
GGUF and the Zapformer encoder probe. `--copies 2` inserts 3.2 seconds of
silence between two verified copies of the input. The reference label is
the retained provider transcript repeated twice.

On an off-machine CPU worker, `--benchmark-pairs 2` runs one warmup pair
and two pairs in alternating order after the encoder cosine and exact
timed-unit checks pass. The native arm runs each encoder and decoder
window in a subprocess, then replays VAD, EOU and text formatting in
Rust. The prototype timing includes each process startup and adapter
file I/O. Peak memory is the largest child RSS for the serial pipeline.
[File replay evidence](../../../docs/validation/tinyasr-file-boundary-20270102.json).
