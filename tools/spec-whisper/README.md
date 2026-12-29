# SPEC-09 native Whisper fixed-window replay

Offline, qualification-only Linux x86-64 executable. It compiles the existing
CrispASR Whisper implementation and pinned ggml submodule; static linking
removes unrelated production entry points. No runtime routing, new ABI,
upstream implementation port, downloaded weights, or hosted workflow is added.
Requires a GNU/Clang C++17 toolchain, CMake, Python 3.11+, binutils, initialized
ggml, and AVX2 (optionally AVX512-VNNI). Build on a real capable host:

```sh
cmake -S tools/spec-whisper -B build/spec-whisper -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_AVX512=OFF \
  -DGGML_AVX512_VNNI=OFF -DGGML_CPU_REPACK=ON
cmake --build build/spec-whisper --target spec-whisper-probe -j2
python tools/spec-whisper/test_qualify.py
python tools/spec-whisper/qualify.py --probe build/spec-whisper/spec-whisper-probe \
  --tiny-en /path/ggml-tiny.en.bin --tiny /path/ggml-tiny.bin \
  --german /path/de-1738.wav --output build/spec-whisper/receipt.json
```

All files are SHA-256 pinned in the runner. Models: [Whisper.cpp Tiny and
Tiny.en GGML conversions, MIT](https://huggingface.co/ggerganov/whisper.cpp/tree/5359861c739e955e79d9a303bcbc70fb988958b1)
from OpenAI Whisper (permissive original models). Input English is the
repository JFK speech sample. German is [Google FLEURS, CC BY
4.0](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
de_de/test row 1 ID 1738, converted to mono 16 kHz PCM16 as in the
[SPEC-08 receipt](../../docs/validation/spec-granite-cpu-20261224.md).
An AVX2-only host can run with `--levels 0`, which is **not** a VNNI receipt.
The runner creates a new receipt (refuses overwrite), preserves logs for
each unit, and marks completion only after all requested cases pass.

This is oracle-assisted replay, not an independent drafter. Baseline and
replay use the same fixed-window greedy input, real causal decoder, and real
prefix-dependent logit filters. The replay bounds its known oracle length;
full window retry/seek logic, token/word timings, language autodetection,
grammar, callbacks, beam/sampling and end-to-end speed are unqualified.
Auxiliary timestamp differences are explicitly retained as diagnostics, not
hidden by the selected-token gate. The updated probe also reconstructs the
ordinary single-window segments and invokes the real legacy timestamp/energy
postprocessor at default thresholds and at zero thresholds (stress only).
The runner requires a complete timestamp matrix and exits nonzero on any
default postprocessed token-time difference, retaining the receipt; stress
differences are recorded separately. This does not claim full API, DTW,
word grouping, multi-window or alternate-threshold parity. See the [actual CPU receipt](../../docs/validation/spec-whisper-replay-20261229.md).
