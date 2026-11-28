# Compact Parakeet Redux on Windows CPU (experimental)

This source-build option opens the original **159,121,504-byte** [Moondream Parakeet Redux TQ1/Q8 GGUF](https://huggingface.co/Nairod785/parakeet-redux-gguf/resolve/87cbc354ce32bc9fe144b5b7bcdd9c68538907a9/parakeet-redux-0.6b-TQ1_Q8_0.gguf) without conversion. SHA-256: `74f43ba852479e86e29df92cdbc89aa8215c7e8070f711be424ff466415b6184`. The model's GGUF metadata declares CC BY 4.0. This is **not** the model selected by `-m parakeet-redux`, which remains the existing CrispASR Q4_K catalog entry.

From an x64 Visual Studio developer prompt, with CMake ≥3.19 and Ninja:

```text
git submodule update --init --recursive
cmake -S . -B build-redux-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCRISPASR_COMPACT_REDUX=ON -DBUILD_SHARED_LIBS=ON -DCRISPASR_BUILD_EXAMPLES=ON -DCRISPASR_BUILD_TESTS=OFF -DCRISPASR_BUILD_SERVER=OFF -DCRISPASR_NO_C2PA_NATIVE=ON -DCRISPASR_OPUS=OFF -DCRISPASR_AMR=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF
cmake --build build-redux-cpu --target crispasr-lib crispasr-cli test-tq1-g128-cpu --parallel 6
build-redux-cpu\bin\crispasr.exe -t 4 -m .bench-models\parakeet-redux-0.6b-TQ1_Q8_0.gguf -f samples\jfk.wav -l en
```

The build option is off by default and requires bundled ggml at the pinned revision. It patches an exported copy inside the build directory, leaving the submodule and the model file unchanged. The compact profile forces its own CPU path even when GPU use is enabled in the application. With `GGML_BACKEND_DL=ON`, build and distribute the matching CPU module with the application: the compact build uses a separate internal backend compatibility ID and rejects stock modules. This does not change the public CrispASR ABI. Do not mix the resulting executables or library with ggml DLLs from another build.

To check the CPU kernel and full application path:

```text
build-redux-cpu\bin\test-tq1-g128-cpu.exe
python tests/live-parakeet-redux.py --library build-redux-cpu/bin/crispasr.dll --cli build-redux-cpu/bin/crispasr.exe --model .bench-models/parakeet-redux-0.6b-TQ1_Q8_0.gguf
python tests/test_haas_dispatch.py --cli build-redux-cpu/bin/crispasr.exe --library build-redux-cpu/bin/crispasr.dll
```

The live check verifies the artifact digest, the JFK transcript and segment timing, CPU-only packed loading, and preservation of standard and unsupported external dispatch behavior. The bound encoder holds **264 packed tensors / 132,120,576 bytes of ternary weights** after initialization. That is not a measurement of total or peak process RAM. Decoder weights and runtime graph allocations also contribute to memory use. The ABI smoke check also passed with `CRISPASR_GGUF_MMAP=0`.

## Qualification boundary

The Windows x64 CPU path was checked against a same-file, same-audio, four-thread run of `transcribe.cpp` at `ba949120d60f29daaaa13eec65b9c28c2c2112a6` with `TRANSCRIBE_TERNARY_RUNTIME=native`. The 11-second JFK clip produced identical text, 38 tokens and 22 words. CrispASR's segment was `0.24–10.88 s`; the reference returned `0.24–10.80 s`. This is a single English smoke fixture, not a multilingual, performance, or word-timestamp parity claim.

The [standard CrispASR Redux Q4_K model](https://huggingface.co/cstr/parakeet-redux-GGUF/resolve/main/parakeet-redux-q4_k.gguf) (SHA-256 `c07c7a0c76aa573334df88afc3a0c3bed45f90a35f09c22979e811078be30e6d`) passed the same JFK CLI smoke test. The existing Haas dispatch test passed 14 entry-point and 7 capability checks. Targeted binding and publication-safety tests passed 172 tests with one skip (`KAGGLE_ACCOUNT` unset) under `python -X utf8 -m pytest`; the Windows legacy code page caused three unrelated binding-test source-decoding failures without UTF-8 mode. The full test suite was not run.

CUDA, Vulkan, Metal, other GPUs and Qualcomm Hexagon are not enabled for this profile. Qualify portable CPU builds on Linux, macOS, Android and iOS first; then qualify packed offload per backend. For Hexagon, measure real encoder placement, transfer overhead, packed memory behavior and accuracy on a supported physical device before describing it as NPU accelerated.
