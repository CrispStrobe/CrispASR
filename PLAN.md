### TinyASR file boundary replay (2027-01-02)

- The pinned Rust file trace captures VAD and EOU events, decoded PCM windows,
  frame maps and final timed units. English F32 and Q8_0 and Korean F32
  reproduced every timed unit through Rust's file formatter on the two
  retained clips. [File replay evidence](docs/validation/tinyasr-file-boundary-20270102.json).
- The multi-piece fixture oracle ran on both languages. Kaggle returned 429
  before creating the paired CPU job. The benchmark remains pending.

### TinyASR native decoder search (2027-01-02)

- The native English predictor and joiner matched all 71 greedy and 4,540
  beam-4 transitions against the Rust F32 decoder on 273 frozen frames.
  The Rust packed beam reference chose a different blank duration at
  transition six. F32 and Q8_0 matched its final token IDs and frames.
- Against Rust F32, Q8_0 first diverged at transition 24. The same
  difference occurred with the duration matrix retained in F32.
- [Decoder evidence](docs/validation/tinyasr-native-search-20270102.json).
  Full-file English and Korean parity, timing and memory remain pending.
- Kaggle CPU compiled the combined native WAV graph and decoder probes.
  English F32 and Q8_0 and Korean F32 matched the final token IDs and
  encoder frames on one clip per language. The Korean beam difference
  followed the encoder inputs when Rust and ggml were scored on the same
  native frames. [WAV evidence](docs/validation/tinyasr-native-wav-20270102.json).

### Windows development artifact portability (#767, merged #814, 2027-01-01)

- Verified that artifact 17970780710 at `bf925994` shipped an AVX-512 CPU DLL.
  The development workflow had no explicit CPU floor.
- #814 merged as `193b30b1f` with fixed AVX2 packaging and cache/PE checks.
  The [exact-head CUDA 12.4 Windows smoke](https://github.com/CrispStrobe/CrispASR/actions/runs/53179710089/job/164680393203)
  compiled the CPU DLL and two CUDA kernels and passed the CPU baseline check.
- The [CUDA 12.4 package verification](https://github.com/CrispStrobe/CrispASR/actions/runs/53189530258)
  for `73abb1986` was cancelled during compilation. It produced no package
  or runtime result.
- [Evidence and qualification scope](docs/validation/windows-cuda-cpu-portability-20261229.md).

### Verified model registry gaps (2027-01-02)

- The pinned Hugging Face Cohere Transcribe 2 and Nano artifacts match the
  SHA-256 values in the parity manifest for all 13 registry profiles. The
  Q8_0 headers identify `cohere-transcribe-v2` with 48 and 24 encoder layers.
  Both registry defaults use Q8_0.
- Zonos3 resolves the qualified upstream backbone with its adjacent codec.
  CSM aliases select the existing canonical entry. Registry unit tests,
  C ABI bundle tests and model-free CLI resolution passed.
- Kaggle CPU built the Release runtime and exercised Nano Q8_0 and Zonos3
  Mini through fresh CLI and Python Session caches. All six loopback
  downloads matched the pinned hashes. The JFK transcription and both
  synthesized speech roundtrips had zero normalized word errors.
  [Stock runtime smoke](docs/validation/stock-registry-smoke-20270102.json).
- The three public asset URLs returned matching linked hashes and sizes.
  Colab CPU allocation returned 503, so the direct cold-cache runtime
  check remains pending.

### TinyASR GGUF publication and registry (2027-01-02)

- Published two provider bundles and two diagnostic F32 exports at
  `cstr/TinyASR-GGUF` revision `65b690cb`. Both bundles matched the source TZFs
  on 22 English and 15 Korean timed words through the focused Linux CPU CLI
  and Session smoke. [Publication and validation](docs/validation/tinyasr-gguf-20270102.json).

### TinyASR English live provider trace (#837, 2027-01-02)

- Kaggle CPU captured both English paths with identical PCM and settings.
  Their provider events arrived at different pushes. Both final texts kept
  the word missing in version 14, and the CLI matched all 22 timed words.
  [Trace receipt](docs/validation/tinyasr-live-trace-20270102.json).
- The version 14 final-text failure and release gate remain open. Retain
  the reusable binaries and capture the first divergent provider or surface
  output on a failing pair before changing runtime behavior.
- A second hosted trace found identical VAD, EOU, encoder outputs and raw
  TDT logits on matched inputs. Decoder invocation times differed and both
  final paths retained “Ask.” [Decoder receipt](docs/validation/tinyasr-live-decode-20270102.json).

### TinyASR live trace retention (#837, 2027-01-02)

- The validator now protects trace directories against reuse. Offline comparison
  locates the first final-text difference separately from commit timing. Both
  archived pairs still agree. Synthetic omissions distinguish a changed Session
  output from a changed provider event. The original missing “Ask” remains
  unresolved because that failure has no provider trace.

### TinyASR empty stream revisions (#837, 2027-01-02)

- [Replaying four recorded event streams](docs/validation/tinyasr-live-replay-20270102.json)
  through the archived Session and HTTP server gave the same nonempty final
  text on both paths. A synthetic correction also reached both paths. The
  separate version 14 mismatch remains open without a failing provider trace.
- A synthetic withdrawal exposed stale Session text when TinyASR cleared its
  last partial. Session now publishes that revision as HTTP already does.
  The model-free callback test failed before the change and passed afterward.
  A separate check of the patched callback matched all 666 snapshots from
  four recordings and two synthetic cases. Other backends retain their
  empty-output behavior.

### TinyASR subtitle export checks (#837, 2027-01-01)

- The TinyASR validator checks unsplit SRT and WebVTT cues against the same
  CLI run's JSON text and millisecond offsets. Five model-free tests passed,
  including malformed exports, a missing file on replay and timing drift.
  The production writers emitted two unsplit UTF-8 cues that passed the
  validator in a UBSan output probe.
- The same beam width now applies to CLI, HTTP and Session in the validator.
  CLI word text, centiseconds and millisecond offsets are checked against
  Session across segment boundaries.
- Exact-head Kaggle CPU version 14 passed Hindi provider, subtitle and live
  checks. The recorded English checks passed, then independent live Session
  and HTTP output disagreed on one word. Preserve the failed English gate.
  [Recorded scope](docs/validation/tinyasr-cpu.md#matched-beam-english-and-hindi-subtitle-check).
- A release and Subtitle Edit validation remain pending.

### TinyASR encoder depthwise optimization (2027-01-01)

- Compare the existing per-tap graphs with the fused depthwise operation used
  by xASR. Use the same frozen English and Korean activations, preserve every
  encoder comparison, and record graph size and repeated execution time.
- Measure the shipped provider adapter separately against the direct Rust C
  API on identical audio and decoding settings.
- Kaggle CPU v9 passed all encoder comparisons and the two provider timing
  pairs of arms. Fused convolution reduced peak RSS by 34% English and 16%
  Korean. Versions 10–12 continued with allocation reuse, larger inputs and
  Zapformer attention checks.
  [Measurements](docs/validation/tinyasr-performance.md)

### TinyASR CPU encoder lifetime allocation (2027-01-01)

- Compare the fused depthwise encoder with and without a single CPU backend
  scheduler. Share weight storage, preserve every diagnostic checkpoint and
  refill all input tensors before each execution.
- Repeat the frozen English and Korean graph comparisons and capture an exact
  15-second English speech prefix for a longer same-input comparison. Measure
  process peak RSS, graph storage, build time and cold and warm execution.
- Kaggle CPU version 10 passed all 2,240 stage checks on the two frozen clips
  and the 15-second prefix. Peak RSS fell by 71%, 41% and 77%, respectively.
  [Measurements](tools/validation/tinyasr/SCHEDULER.md)

### TinyASR Zapformer flash attention diagnostic (2027-01-01)

- Compare a CPU flash-attention arm against the scheduled SSM encoder with
  materialized attention. Carry query-dependent relative scores as a per-head
  additive mask and check packed Rust layer outputs before reporting timings.
- Kaggle CPU version 11 passed all 960 Korean stage comparisons. Paired warm
  speedup was 1.044× with unchanged peak RSS at the measured scale. Keep the
  flash path opt-in for the scheduled CPU encoder.
  [Measurements](tools/validation/tinyasr/ATTENTION.md)

### TinyASR CPU probe defaults and fused attention softmax (2027-01-01)

- Select the validated SSM and CPU scheduler arms in the diagnostic by default.
  Keep explicit tap and arena controls for reproducible paired comparisons.
- Check the default entry point on the two frozen clips and the 15-second
  English trace. Compare F32 additive-bias softmax with the materialized
  add and softmax on the same fixtures.
- Kaggle CPU version 12 passed all 2,416 checks, including the unflagged
  command and explicit controls. SSM and the CPU scheduler are the default.
  Fused softmax matched quality and showed no consistent resource benefit,
  so materialized attention remains selected.
  [Measurements](tools/validation/tinyasr/DEFAULTS.md)

### TinyASR channel-major CPU depthwise convolution (2027-01-01)

- Compare the default SSM kernel against the existing Conformer CPU kernel on
  the same scheduled graphs. The candidate uses channel-major activations
  and performs zero-padding inside the kernel. Check the same three frozen
  encoder traces and report the selected CPU implementation.
- Kaggle CPU version 13 passed all 2,240 checks on the AVX2/FMA worker.
  The candidate won 11 of 12 warm pairs and changed peak RSS by less than
  0.1%. Keep SSM as the default and expose the measured CPU alternative.
  [Measurements](tools/validation/tinyasr/CPU_DEPTHWISE.md)

### TinyASR decoder quantization sensitivity (2027-01-02)

- F32, F16 and Q8_0 passed all 55 stage comparisons and matched all 18 token
  and duration winners. Q4_K changed two duration winners. Changing the
  duration head alone reproduced both changes. The Q4_K encoder projection
  and token head also missed the cosine floor when isolated.
  [Precision receipt](tools/tinyasr-ggml/cpu-decoder-quants-20270102.json).
- Connect the decoder matrices to native search before comparing word error,
  throughput and peak memory on complete recordings.

### TinyASR English teacher-forced decoder traces (2027-01-01)

- Capture the grouped convolution and gated LSTM predictor separately from
  the ordered token and TDT duration logits. Use three already-frozen English
  encoder frames and six forced contexts, with packed and F32-decoder arms.
- Kaggle CPU version 7 captured both arms. Version 8 ran the native graph
  for 55 stages in each arm and matched all 18 top tokens and durations.
  [Native receipt](tools/tinyasr-ggml/cpu-tdt-20270101.json)
- Port and qualify duration-aware search, optional EOU and streaming against
  the pinned runtime. The teacher-forced graph uses three frozen encoder rows.
  [Boundary and fixture](docs/validation/tinyasr-en-decoder-boundary.md)

### TinyASR full-context duration search (2027-01-01)

- Colab CPU replay matched Rust over all 273 frozen English encoder frames.
  Greedy matched 71 transitions and beam-4 matched 4,536. Final token IDs,
  frame timestamps and recorded probabilities matched in both searches.
  [Duration-search evidence](tools/tinyasr-ggml/README.md#english-duration-search-replay).
- Connect the native predictor/joiner and compare decoded agreement, speed
  and peak memory before evaluating a default change. Streaming carry,
  context bias and EOU are separate follow-up gates for native recognition.

### TinyASR Korean predictor (#837, 2027-01-02)

- The six-token ggml predictor matched the model-free scalar control at
  ten stages across three histories. Substituting the oldest convolution
  row for the newest caused the expected failure at `decoder_y`.
- [Per-stage packed and F32 comparisons](docs/validation/tinyasr-ko-predictor.md)
  remain pending. The separate search check below compares joiner logits
  and decisions on a frozen encoder output.

### TinyASR Korean frozen decoder search (#837, 2027-01-02)

- [Native F32 versus Rust F32](docs/validation/tinyasr-ko-native-search-20270102.json)
  matched 21 greedy and 1,188 beam-four transitions on the same 80 frozen
  frames. All 12 final token IDs and frames matched in each search.
- [Reproduction commands](tools/tinyasr-ggml/README.md#korean-search-on-frozen-encoder-frames).
  File segmentation, packed decoder behavior and word times remain separate.

### TinyASR full Zapformer encoder (2027-01-01)

- Kaggle CPU version 6 passed all 24 packed Rust comparisons from the
  frozen language-conditioned input. Final minimum cosine was 0.99927878.
- The same run passed the combined F16 arm with the first convolution kept
  in F32. Minimum frontend cosine was 0.99968189.
  [Per-stage evidence](tools/tinyasr-ggml/cpu-zapformer-encoder-20270101.json)

### TinyASR full Zipformer encoder (2027-01-01)

- Extend the proven layer graph to the six recorded English stacks. The
  encoder probe checks all 15 layer outputs and final encoder output against
  the frozen Rust trace, starting from the same encoder input.
- Kaggle CPU version 4 passed all 16 comparisons above 0.999 minimum cosine.
  Final encoder output was 0.99979562. The next native dependency is the
  pack's predictor and decoder. [Evidence](tools/tinyasr-ggml/cpu-encoder-20270101.json)

### TinyASR first encoder layer (diagnostic source, 2027-01-01)

- Added optional `--stages layer0` hooks to the upstream Zipformer and
  Zapformer traces. A separate layer-zero precision switch holds frontend
  precision fixed. Source type checks and five model-free tests pass.
  Kaggle CPU version 2 captured both precision arms. Version 3 passed all
  30 native first-layer comparisons with minimum cosine above 0.999.
  [Per-stage evidence](tools/tinyasr-ggml/cpu-zipformer-20270101.json)
- Continue with the remaining encoder stacks, the Zapformer layer graph
  and decoding. The first layer consumes the frozen reference activation.
  The [Korean reference audit](docs/validation/tinyasr-zapformer-layer0.md)
  verifies the relative lag direction and content scaling before graph porting.

### VAD failure propagation — #815 (implementation verified, 2026-12-29)

- Propagate load/execution failures across all shared VAD backends, Session calls
  and required streaming stages. Preserve permissive CLI/HTTP fallback and valid silence.
- Required realtime failures end the affected connection without a successful
  commit; pending batches are checked before commits and mode changes.
- Keep both incremental C++ signatures and restore absolute timestamps for one-slice Session VAD.
- 47 new native regression methods pass under UBSan; 19 adjacent session/binding
  tests and all six changed C++ translation-unit syntax checks pass.
- [Baseline reproductions, commands and scope](docs/validation/issue815-vad-failures.md).
  Tests use the existing suite; no new workflow or issue reply.
- The January 1 merge review preserves main's MarbleNet probability dispatcher
  and streaming startup fallback. The reconciled source passed 49 UBSan methods,
  19 adjacent Session methods, and both dispatcher translation-unit syntax checks.

### Haas boundary recovery — #818 (feature branch, 2026-12-30)

- [x] Preserve #605: opt-in recovery, confidence/seam guards, quiet-point chunks and no implicit VAD.
- [x] Share changed-boundary recovery in the Haas orchestrator; at most six source windows / twelve extra decodes per call.
- [x] Use lexical token coverage consistently for gap discovery and candidate admission, including delayed punctuation and byte fallback.
- [x] Native CPU evaluation: A and cut_940 recover with F16/Q8_0; B and cut_960 retain their text. Final Q8_0 longform gains 35 time-constrained reference characters with zero lost matches or original lexical tokens.
- [x] #605, three preselected FLEURS recordings, silence and noise gain no extra text. Model-free checks: 48 sanitizer checks, 22 gap-fill cases / 141 assertions, 11 metadata/binding checks.
- [ ] C remains incomplete; the second reported longform interval is unrecovered. Human review of additions and Windows/CUDA qualification remain open.
- [x] Completed 60 Linux CPU requests across CLI, HTTP and unified Session on F16 and Q8_0. All 20 comparisons agree after removing whitespace. CLI and HTTP lexical token times agree throughout.
- [x] New code uses MIT; private fixtures are not redistributed; hosted CI unchanged.
- [Evidence and qualification limits](docs/validation/issue818-haas-recovery.md). Feature branch push approved. Issue reply and merge remain pending.

### TinyASR CPU backend (2027-01-01)

- PR #824 integrates TinyASR Zipformer and Zapformer using the upstream CPU provider.
  Three packs matched the direct API. The Linux CPU build passed CLI, Session and
  HTTP tests, including SSE reconstruction, and checked capability declarations
  against the native roster. [Evidence](docs/validation/tinyasr-cpu.md)
- Qualify the paragraph companion and other platforms separately. Continue the
  independent native ggml port with the staged reference traces below.

### TinyASR native ggml frontend (2027-01-01)

- The [converter and full-context references](tools/tinyasr-ggml/README.md)
  cover English Zipformer and Korean Zapformer. An independent Rust reader
  verified all 1,375 dequantized weights by shape and digest. Kaggle CPU
  version 1 compared seven native frontend stages in both precision arms.
- English packed `conv2` and `convnext` minimum cosine was 0.992098 and
  0.998367. The F32 reference isolates the packed kernel's activation
  quantization. Port the encoder layers and decoder against the archived
  references before qualifying a native recognition path.

### Separation WAV serialization — #836 (completed locally 2027-01-01, Codex)

- Base: PR head `6da695fbe56937fd9eb7427e60cd59e25c8eb445`.
- Fixed RIFF padding for odd PCM24 payloads, dimension validation, rejected
  encodings before destination truncation, and write/close error accounting.
  Valid PCM16 output stays byte-identical to the legacy serializer.
- Validation: 24/24 focused CTest entries passed: 22 Catch2 cases, 11 filesystem
  methods, and 30 real FFmpeg decoder roundtrips. The filesystem/decoder tests
  also passed under UBSan. Padding, truncation and failed-write controls fail
  on the original PR head. No model inference, full backend build or GPU run.

### Cohere v2 early-abort review — #823 (reviewed 2027-01-01, Codex)

- Preserve the contributor's incremental detector, beam guard and full replay
  behavior. Review found no production blocker. CTest now discovers the early
  abort suite and a production-extracted recovery/replay suite.
- Local CTest ran 40 Python-driven cases, including 378 paired beam searches and
  eight failed-split/replay cases. The recovery suite also passed address and
  undefined-behavior sanitizers (leak detection unavailable in the sandbox).
- The real-model memory workflow now compares explicit ON/OFF arms of the same
  executable byte for byte, including tokens, scores, words and timestamps.
  This ordinary-speech check does not establish abort-path activation or the
  reported long-form speedup. The eight-hour report establishes 52 matching
  recovery events; full transcript equality and its assumed timing labels are
  separate claims. Merge only the combined candidate with green CI.

### Tiny-Voca Arabic code-switching TTS — `tiny-voca` (2026-12-31)

- PR: https://github.com/CrispStrobe/CrispASR/pull/832 (branch `feat/tiny-voca-tts-20261231`).

- Source `oddadmix/tiny-voca-arabic-code-switching` (Apache-2.0, 4.54M params,
  24 kHz, voices `arcs_male`/`arcs_female`, 86-symbol Arabic+English IPA
  inventory), built on Muhammed Nazeem's Tiny-Voca v2 architecture. Verified
  from the Hugging Face reference code: **not VITS** — a feed-forward
  transformer (4 encoder / 2 prosody / 5 acoustic rotary+conv+FFN blocks) with
  a pitch-driven source-filter head (harmonic pulse train + gaussian noise
  shaped by complex-cepstrum STFT filters). `config.json` from the
  safetensors metadata: 192 ch, 4 heads, FF 640, hop 256, synth FFT 512/128,
  noise FFT 256/64, cepstra 80+16/32, `voicing_gate=true`, `pulsed_noise=false`,
  duration calibration phone +0.008 / pause 0.0. ONNX inputs `tokens, stress,
  voice, speed, pitch_shift, pitch_range`; outputs `audio, durations`.
- Landed on branch `feat/tiny-voca-tts-20261231`:
  - `models/convert-tiny-voca-to-gguf.py` — safetensors/.pt → GGUF (arch
    `tiny-voca`), bakes the 86 symbols, voices and dizione's 124,926-word
    English lexicon (`phonemizer/lexicon.tsv`, every phone already in the
    inventory) and an optional CATT-derived Arabic vowel glossary
    (`tools/tiny_voca_ar_glossary.tsv`, 19,829 words, from top-20k
    FrequencyWords AR + curated; `tools/gen_tiny_voca_ar_glossary.py`). Verifies
    all 184 tensors bit-exact on read-back.
  - `src/tiny_voca_tts.{h,cpp}` + `src/core/tiny_voca_text.{h,cpp}` — CPU
    runtime and text front end; CLI adapter, factory/filename/arch-map/caps
    wiring, session C ABI (open/synthesize/speaker id+name/n_speakers/seed/
    sample rate/available-backends/free), python binding docstrings.
  - `tools/reference_backends/tiny_voca_tts.py` — PyTorch reference dumper +
    per-stage comparator.
  - `tests/test-tiny-voca-tts.cpp` — params/null guards, front-end tokens
    against reference `tiny_voca.text.phonemize` (vowelled Arabic MSA rules,
    article+English assimilation, tanween, punctuation, 5G digits, glossary
    prefix split), and a model test gated on `CRISPASR_TINY_VOCA_GGUF`.
  - `tools/tts_asr_roundtrip.py` sanity run and docs (README table, docs/tts.md,
    docs/architecture.md#tiny-voca, docs/environment-variables.md, feature
    matrix regenerated).
- Measured local parity (M1 CPU, tokens from the reference front end, noise
  pinned to seed 0, 177 frames / 45,312 samples): hidden 1.43e-06, prosody
  4.77e-06, acoustic 9.06e-06, voicing 4.77e-07, audio max abs 4.77e-05,
  cos 0.99999999; durations exact.
- Approximations (documented in docs/tts.md): no neural CATT diacritizer in
  C++ (CATT-derived word glossary + prefix split + default vowel rule;
  pre-vowelled input runs the exact reference MSA rules); dizione's
  sentence-level function-word de-stressing, homograph/morphology and
  date/money/unit normalizers are not ported (digits become English cardinals
  inside English names, Arabic cardinals elsewhere).
- Quantize/diff phase (2026-12-31, same PR): `crispasr-quantize` built and run
  for q8_0/q6_k/q5_k/q4_k/q4_0 (q6_k falls back to q8_0; q5_k to q5_0; q4_k to
  q4_0 because every row is 192/640 wide). Measured on the pinned probe +
  both voices + Moonshine English roundtrip + Jais-ASR: Q8_0 9.40 MB, acoustic
  cos 0.99998, EN ASR 0/110, Jais equal, waveform cos 0.707 (phase drift);
  unguarded Q4_0 7.22 MB acoustic cos 0.70, 5 drifted durations, EN ASR 1/110;
  minimal high-precision set = 44 block matmuls F16 + 8 small matrices F32
  (13.59 MB, exact durations, waveform cos 0.9993 male/0.9998 female, EN ASR
  0/110, Jais equal to F32), now a guard in `examples/crispasr-quantize/main.cpp`
  for arch tiny-voca; runtime dequantises quantized tensors to F32 at load.
  Evidence + JSON: docs/validation/tiny-voca-20261231.md#quantization,
  docs/validation/tiny-voca-quant-20261231.json.
- Published (2026-12-31, follow-up lane `feat/tiny-voca-hf-publish-20261231`,
  PR https://github.com/CrispStrobe/CrispASR/pull/833):
  `cstr/tiny-voca-GGUF` revision `07a864d19b3adbe2b486c9d8602e40e2803f6510`
  (public; uploaded private, read back + SHA-256 checked, then public) with
  `tiny-voca-f16.gguf` (13,222,624 B, sha256 `1925f109…5b416e`, default),
  `tiny-voca-q4_0.gguf` (13,589,088 B, sha256 `74e38dc7…bbcd7b`, guard recipe)
  and `tiny-voca-f32.gguf` (22,239,776 B, sha256 `8cec8315…2bf089`, reference);
  card `hf_readmes/tiny-voca-GGUF.md` + upstream LICENSE/NOTICE/UPSTREAM.md/
  manifest.json. All three reproduce byte-for-byte from upstream
  `model.safetensors` (revision `3b44d63e…09e807`) on merged main `d5bdac3cd`.
  Registry: `tiny-voca` (F16 default) + aliases `tiny-voca-f16`,
  `tiny-voca-q4_0`, `tiny-voca-f32` pinned to that revision, published quants
  allowlisted (`--model-quant f16|q4_0|f32`; q8_0 refused), `CAP_AUTO_DOWNLOAD`
  added (`src/core/backend_caps_table.h` regenerated). Online smoke: `-m auto`,
  each alias and `--model-quant q4_0` downloaded with matching SHA-256 and
  synthesized; `tts_asr_roundtrip.py` on the downloaded F16 read 0/110 English
  words with both moonshine-tiny and parakeet-tdt-0.6b-v3 q4_k. Evidence:
  docs/validation/tiny-voca-20261231.md#publication-hugging-face--registry-20261231;
  regression manifest entry `tiny-voca-f16-en`. Q8_0/Q6_K, Q5_K and unguarded
  Q4_0/Q4_K stay unpublished (lossy).
- Open: reuse CrispEmbed Ichkil/crisp-tashkeel instead of the glossary; ggml
  graph path for GPU (runtime is CPU-only today; quantized files dequantise to
  F32 at load, so they are a disk-size win only); hosted CI consumer test of
  the tiny-voca auto-download path (local online smoke only); multi-split
  sentence parity against the reference tokenizer for arbitrary texts; larger
  ASR-roundtrip sweep on Kaggle/Colab if desired.

### Whisper full JSON token boundaries — #829 (2026-12-31, Codex)

- The legacy Whisper `-ojf` writer now shares the #475 UTF-8 carry logic.
  The reported split of 串 passes the model-free JSON tests. Token IDs and
  timings remain on their original entries. No inference run.
- The model-free legacy fixture invokes the production writer with token IDs
  940 and 110 and checks strict UTF-8/JSON decoding, the reconstructed Japanese
  text, and original token timing and scores. The pre-fix writer at `a2deee449`
  fails both fixture methods with `UnicodeDecodeError`. Both methods pass on
  the repaired writer. All four entries pass in the focused CTest project,
  including the three existing Catch2 cases (20 assertions).

### Nemotron Ultra V2 forced alignment — #813 (claimed 2026-12-30, Codex)

- Source `04304624a79ff0e457d6d8c9dbec6b73e13fcb2a`; [request and reported comparison](https://github.com/CrispStrobe/CrispASR/issues/813).
  Scope: plain-text forced alignment of supplied audio/transcript, including
  explicitly segmented Japanese. Speaker-tagged alignment and the 30B LLM
  are out of scope. Existing `nemotron` streaming FastConformer/RNN-T is a
  different model. Use a distinct GGUF architecture and shared alignment
  dispatch; do not identify a Nemotron aligner as Qwen by filename.
- Upstream [V2 checkpoint](https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2)
  pinned to `9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1`, OpenMDW-1.1.
  Main weights 1,669,272,382 bytes; five weight files together 1,684,548,064
  bytes (not measured runtime memory). Config: 128 mel features, 10 ms hop,
  32-layer width-1280 RoPE Transformer at 80 ms, two-layer CTC timestamp
- [Combined Arabic ending trial](docs/validation/arabic-prose-trial.md#combining-the-two-training-changes) reduced duplicate endings from 26 to 1 and recovered 18 classical words versus the balanced control. The pilot still led on classical exact words.
  adapter at 40 ms, Start/End Local Heads, Dense Boundary and Adaptive
  Fusion. Reference wheel 0.7.0; full plain-text hybrid is CUDA BF16 with
  both local heads and interval repair. Other device/precision paths may
  fall back; record actual active path.
- Evidence: seven Japanese drama scenes, 24 min, 305 subtitle lines.
  Within 250 ms of subtitle starts for measurable lines (2.5/8 s groups):
  XLSR-ja Q4_K 65/59%, Qwen3 0.6B Q4_K 68/66%, Qwen Ultra base Q8_0
  72/70%, full Nemotron BF16 Python 75/74%. Reporter discloses missing
  Qwen head and uncertain 3/4-point lead. Exact common denominators,
  paired endpoints, exclusions, segmentation and runtimes unavailable.
  The 80/501 collapse warnings are heuristic flags, not proven failures.
  Linked WhisperJAV discussion #537 was not independently retrieved.
- Qwen Ultra local head already exists in v0.8.58
  ([guide](docs/qwen3-ultra-local-head-port.md), [#579 update](https://github.com/CrispStrobe/CrispASR/issues/579#issuecomment-7908657622)).
  F16 CPU + F32 head matches upstream on 22 English JFK words to
  0.00460 ms (implementation difference, not acoustic accuracy). Japanese,
  Q8_0 + head and GPU remain unqualified. No evidence that it removes
  Nemotron's lead. Existing CJK character splitting differs from upstream
  presegmented word lists; compare common subtitle units explicitly.
- Implementation started on `cae8167d481a716913a4a0d4f1ab04f1c63b0dbc`.
  [Groundwork and local test receipt](docs/validation/issue813-nemotron-aligner.md):
  pinned artifact inventory, reference/CLI capture and common-denominator
  paired scoring; shared native CTC word-span function for explicit label
  sequences. Seven Python controls and standalone production-linked native
  UBSan/optimized checks pass. No model or upstream wheel execution, full
  build, GPU validation, native encoder, or refinement parity yet.
- [Hosted inventory 52834783534](https://github.com/CrispStrobe/CrispASR/actions/runs/52834783534)
  verified all pinned files, 893 main tensors, 35 start-head and 15 end-head
  tensors, and the companion source symbol inventory. Added bounded activation
  capture and an experimental lossless acoustic/local-head GGUF reference bundle
  (not runnable). Original CPU inference/converter roundtrip hosted check is
  completed ([run 52835490949](https://github.com/CrispStrobe/CrispASR/actions/runs/52835490949)):
  582 tensors roundtrip checked, 22 English words, 11 finite activation arrays.
  Pinned companion source audited from the subsequent artifact. Native log-mel,
  normalization, feature stacking and coarse CTC word cuts implemented and
  locally checked optimized/UBSan. [Real-stage probe 52837245974](https://github.com/CrispStrobe/CrispASR/actions/runs/52837245974)
  passed: 54 finite activation arrays, frontend maximum absolute error < 0.00024,
  exact coarse 35/35 token and 22/22 word paths with upstream scores. Durable
  [JFK receipt](docs/validation/issue813-reference-jfk.json). A pinned FLEURS
  Japanese development speech parity fixture is added; no reporter timing data.
  Full V2 CUDA BF16,
  native transformer and learned boundary refinement, dispatch and paired Japanese
  remain open.
- [ ] **NFA01 — Reference and matched benchmark.** Pin the wheel and
  weights using upstream manifest; inventory/check component licensing and
  source. Retain frontend, encoder, adapter, CTC scores/paths, boundaries
  and heads/fusion fixtures against actual upstream; capture original and
  full V2 separately. Implement paired scoring on fixed audio, transcript,
  group boundaries, reference start/end, and line identity. Report common
  and per-system coverage, failures, start/end MAE and tail, 250 ms hits,
  per-scene paired differences, runtime and peak memory. Include Qwen
  Ultra F16 +/- local head then Q8_0, original Qwen FA and XLSR-ja,
  comparing full upstream Nemotron V2 separately. Reporter script/raw
  examples are still needed to reproduce the seven-scene experiment.
- **NFA02 follow-up claim (2026-12-30, Codex):** after the merged PR #820
  frontend/coarse path, implement and qualify the unquantized native acoustic
  transformer and CTC adapter against the pinned Original CPU English and
  Japanese staged receipts. Do not register a usable full V2 backend before
  refinement and CUDA evidence; no paid compute is authorized in this step.
  Implementation in PR #821: native F32 encoder (32 blocks), GGUF CPU loader
  and two-block timestamp adapter with split-half RoPE, transposed convolution,
  residual CTC projection and window/core cropping. Model-free strict build,
  optimized, UBSan and ASan/UBSan controls pass (LeakSanitizer unavailable in
  the sandbox); the fixed-width synthetic path emits all 41 expected stages.
  Hosted run 52846394116 passed all 41/41 native acoustic stages on each
  of English and Japanese speech and exact native-logit coarse token/word
  spans (35/35, 22/22 and 46/46, 14/14 respectively). All 516 CTC frame argmaxes
  matched. Only formatting failed; applied the runner's exact diff.
  Tokenizer IDs remain supplied by the reference capture, and NFA02 stays
  open until exact native text processing and broader audio parity.
- **NFA02 tokenizer follow-up claim (2026-12-30, Codex):** while PR #821
  completes its formatting-only rerun, port exact SentencePiece protobuf loading
  and source-reviewed Unicode cleaning / explicit-unit cuts in an opt-in native
  C++ target. Use pinned-model English/Japanese IDs and multilingual normalization
  controls; no approximation, no runtime dispatch, no paid compute.
  Implemented opt-in native SentencePiece/ICU from the GGUF protobuf, exact
  source-reviewed unit filtering/cuts and joined-transcript agreement. Local
  generic and ICU tests pass, including ASan/UBSan and 149251 assigned scalars
  plus 10000 combined units against the pinned Python source. Real model
  token IDs and joined native CTC gate passed [run 52850983592](https://github.com/CrispStrobe/CrispASR/actions/runs/52850983592):
  26/26 tokenizer controls (17 accepted, 9 rejected), zero differences among
  144762 assigned Unicode scalars and 10000 combined units (Python Unicode
  14.0, ICU Unicode 17.0; does not qualify subsequently added characters);
  exact native IDs/cuts and CTC paths on JFK (35 tokens, 22 words) and FLEURS
  Japanese (46 tokens, 14 words), 82/82 acoustic stage gates. English/Japanese
  log-probability MAE 5.24e-6 / 6.07e-6 and 276/276 / 240/240 frame argmax.
  Hosted build/controls and parity passed; only exact clang-format diff
  required repair. Downloaded and SHA256-verified artifact 18281719978
  before retaining [tokenizer](docs/validation/issue813-tokenizer-probe.json),
  [Unicode sweep](docs/validation/issue813-unicode-sweep.json),
  [English](docs/validation/issue813-tokenizer-acoustic-jfk.json) and
  [Japanese](docs/validation/issue813-tokenizer-acoustic-japanese.json) receipts.
  No START/END inference, full V2 CUDA or production dispatch.
- [ ] **NFA02 — Native base.** Strict pinned Safetensors-to-GGUF converter,
  acoustic preprocessing + full-attention encoder, CTC timestamp adapter
  and tokenizer/blank handling, monotonic CTC alignment of explicit units;
  compare stages and endpoints with original upstream on short
  English/Japanese clips, including repeats, silence, infeasible paths and
  clipping. Fail explicitly on incomplete input; preserve original text
  and offsets. No quantization until unquantized reference parity.
- **NFA03 feature follow-up claim (2026-12-30, Codex):** independently
  port the 10 ms / 91-channel acoustic timeline shared by the Original START
  and END heads. Reuse existing Qwen acoustic filter bank/FFT primitives;
  qualify unnormalized timeline against the pinned source on English and
  Japanese PCM and synthetic edge cases before head inference.
  Implemented the shared PCM timeline and raw START batch (first-content
  center/peak, context means and masks, blank/token curves). Strict standalone
  controls and ASan/UBSan pass. On exact JFK PCM/captured original CTC states,
  all eight arrays pass pinned acoustic.py plus independent NumPy equations:
  feature max abs 2.87e-6, curves 1.20e-7, context and integer/mask outputs
  exact; full timeline includes high-dynamic-range spectral flux (combined
  per-element tolerance). Direct upstream local_features PyTorch comparison
  on matching JFK and pinned FLEURS Japanese passed (see joint gate below).
  No production dispatch.
  [Local receipt](docs/validation/issue813-local-start-features-numpy.json).
- **NFA03 END and preparation follow-up claim (2026-12-30, Codex):** while
  the raw START hosted gate runs, port single-window repair, numerically
  explicit BF16/FP16 preparation and bounded END feature assembly including
  its unrounded flux side channel, candidate mask and neighbor context.
  Test using captured Original acoustic states plus frozen reference START
  offsets; no head inference or full V2 claim.
  Implemented native source-style single-window interval repair, START
  BF16/FP16 preparation and END 77x98 windows, 4x1280 context, float32 flux,
  and 61-candidate physical bound masks. Strict and ASan/UBSan controls pass,
  including ties, overflow avoidance and overlap/boundary rejection. Exact
  JFK capture plus independent NumPy END equations passed all 12 arrays;
  END audio max absolute 9.77e-4 (one half bin), flux 2.87e-6,
  repair, context, bounds, masks and separately isolated START rounding exact.
  The local normalizer was synthetic; direct pinned PyTorch feature and
  real checkpoint normalizer gate passed on both fixtures (see below).
  [Local receipt](docs/validation/issue813-local-end-features-numpy.json).
- **NFA03 head inference follow-up claim (2026-12-30, Codex):** port the
  pinned Original START attention/conv scorer and END dilated-convolution
  scorer using a native F32 matrix kernel and strict checkpoint shapes;
  isolate logits using captured high-level inputs, then separately compare
  original repaired intervals. Qualify CPU only; no V2 hybrid or dispatch.
  Implemented single-scale START masked Conv1d/GELU, projected context and
  three audio attention blocks, peak and query scoring; END normalization,
  three Conv1d blocks including dilation, context and candidate scoring;
  stable physically masked expectation and fallback. Separate 50-tensor
  GGUF provider validates exact shapes and uses shared CPU matmul with
  convolution views. Strict compilation, synthetic convolution/attention
  padding and mask tests, complete zero-weight head and decode controls,
  ASan/UBSan, and GGML header compile pass locally. Actual pinned weights
  and logits now pass [run 52855099785](https://github.com/CrispStrobe/CrispASR/actions/runs/52855099785):
  40/40 complete START/END feature/preparation comparisons and 12/12 head
  logits/timestamp comparisons across both fixtures; all 36 intervals
  nonoverlapping, positive and duration-bounded. Maximum final endpoint
  error 8.86e-7 s JFK, 8.14e-7 s Japanese. START normalization is exact
  using native raw arrays; END acoustic features differ by at most one half
  bin (9.77e-4); candidates, repair and bounds exact. Head windows receive
  captured upstream CTC path/states, not native acoustic inputs. Downloaded
  and SHA256-verified artifact 18286746017; retained [English features](docs/validation/issue813-features-jfk.json),
  [Japanese features](docs/validation/issue813-features-japanese.json),
  [English heads](docs/validation/issue813-heads-jfk.json),
  [Japanese heads](docs/validation/issue813-heads-japanese.json).
  Hosted numerical and build/controls passed; only exact clang-format
  patch required. Original native pipeline integration and V2 hybrid remain
  separate. Tokenizer PR #822 merged 2026-12-31.
- **NFA03 V2 search/fusion math claim (2026-12-31, Codex):** independently
  port the pinned plain-text word-conditioned Dense interpolation,
  boundary potential/START probability bonus, byte-trace CTC search with
  exact tie order, and fb=False adaptive Fusion feature, mask, mean/median
  and exact physical endpoint semantics. Use pinned hybrid.py numerical
  equations on synthetic logits and captured Original CTC emissions; Dense
  and Fusion weights/actual CUDA BF16 inference are separate gates.
  Implemented the source-reviewed byte-trace dynamic program (entry bonus,
  interior blank penalty, stay/step/skip ties), Dense interpolation and
  START bonus, no-FB normalized logits/moments/15-channel features, adaptive
  mean/median masked expectations/fallback and exact END bound clamp.
  Unit controls and ASan/UBSan pass. Pinned wheel verified; extracted
  source functions against both captured Original CTC/head logits with
  seeded synthetic Dense and adaptive coefficients: 44/44 arrays pass,
  boundary score max abs 5.96e-8, exact both token paths and normalized
  masks, maximum fusion time error 0.001954 ms. NumPy-only independent
  Fusion formula, not counterpart CUDA or real model weights.
  [English](docs/validation/issue813-hybrid-math-jfk-numpy.json),
  [Japanese](docs/validation/issue813-hybrid-math-japanese-numpy.json).
  Hosted pinned Fusion.forward CPU synthetic-coefficient gate passed all
  44/44 arrays in run 52944741671, with max timing difference 0.002930 ms.
- **NFA03 V2 Dense/Fusion weight follow-up claim (2026-12-31, Codex):**
  convert only the verified pinned Dense/Fusion .pt checkpoints with
  weights_only=True, strictly validate shapes/config/hash and roundtrip
  to a separate lossless F32 GGUF. Port word-conditioned Dense input
  preparation, subpixel/dilated masked network and adaptive Fusion MLP
  using shared CPU GGML matrices. Qualify against pinned real-weight
  PyTorch F32 CPU diagnostic (round input storage per source; no CUDA
  autocast), not full V2 CUDA BF16 or end-to-end accuracy.
  Implemented 32-tensor strict conversion/roundtrip and GGML provider,
  native Dense input rounding/padding/word pools, subpixel and four masked
  dilated convolution blocks, global/conditional scores and real adaptive
  15-to-32-to-4 Fusion. Local strict C++ controls and ASan/UBSan pass;
  Python scripts syntax-checked. Hosted gates compare real pinned weights
  on both speech fixtures, independently check source and shared-timeline
  preparation, F32 Dense outputs, Fusion features/coefficients/distributions
  and timings. Hosted strict conversion and real GGML neural parity passed
  42/42 arrays across both fixtures; Dense global max abs 6.676e-6,
  conditioned max 5.723e-6, adaptive coefficients max 9.537e-7, probabilities
  max 1.789e-7. Source and shared-timeline mel/hidden/context/mask all exact.
  Diagnostics use captured Original hidden/path/local logits, not V2 BF16.
- **NFA03 V2 orchestration follow-up claim (2026-12-31, Codex):**
  join the native coarse path, Original-path Dense, START bonus/search,
  re-pool after a changed path, adaptive START, physical repair, END
  features/Fusion and exact endpoint clamp. Keep the CPU F32 path explicitly
  diagnostic, with BF16 hidden storage, no public dispatch or full V2 CUDA
  claim. Add model-free transactional/chunking/changed-path controls.
  Implemented generic and two-GGUF native F32 diagnostic pipelines, with
  full-vocabulary initial CTC, lossless subset extraction for search,
  one Dense pass on initial word pools and START re-pooling on changed
  paths. Strict native controls and ASan/UBSan pass, including forced
  changed path, single/multi-batch agreement, bounded intervals and
  transactional rejection. Hosted both-fixture probe starts from PCM and
  explicit units; compares pinned Python F32 diagnostic (Original CPU
  acoustic capture, actual weights and source V2 functions, no autocast),
  exact initial/selected paths and physical/timing checks. Actual run
  52944741671 passed 8/8 exact checks per fixture, all 36 physical word
  intervals; maximum final endpoint error 4.39454 microseconds English,
  4.88282 microseconds Japanese, MAE 1.05482/1.02858 microseconds. All
  functional steps passed; only clang-format failed. Recovered exact
  15-file formatter patch from the job log and verified output blob IDs.
  [Log-derived receipt](docs/validation/issue813-hybrid-hosted-f32.json)
  records measured arrays, exact checks and artifact metadata; artifact
  ZIP download not available this turn. Confirmation run 53027731365 passed;
  combined-tree reference 53029509880 and broad CI passed; merged #834.
- [ ] **NFA03 — Native refinement.** Port Start and End head features and
  repair, then dense boundary, boundary-aware search and adaptive fusion;
  retain independent component fixtures and compare full V2 on CUDA BF16
  reference. Qualify CPU/device variants separately; do not inherit full
  V2 scores for the partial port.
- **NFA04 Original pipeline claim (2026-12-31, Codex):** independently
  join native SentencePiece, acoustic/CTC inference, START/END feature and
  head execution, repair and explicit-unit output in a transactional
  internal CPU provider. Preserve neighbor pools across head batches,
  original text/CTC/refined timestamps and original head/repair options;
  test invalid inputs and chunking. Hosted gate must begin with PCM and
  text plus the verified GGUF only (no upstream logits, hidden, IDs or
  paths fed into native execution); compare both existing fixtures to the
  captured Original. No production dispatch, quantization or V2 claim.
  Implemented original_align_encoded and original_align (generic) plus
  opt-in gguf_original provider composing the actual weights/tokenizer and
  ICU cleaner. Full model-independent controls pass: preserved original
  strings, exact CTC paths, one/multi-batch identical results, real neighbor
  pools across chunk boundaries, separate START/END/raw controls, invalid
  paths and transactional failures; invalid text stops before the encoder.
  Hosted probe accepts only PCM, UTF-8 units and pinned GGUF, uses batch
  size seven, checks IDs/cuts/CTC paths and repair flags exactly, compares
  refined/final seconds with existing Original capture and checks physical
  interval invariants. Hosted run 52941669843 passed all functional steps,
  including the complete native Original pipeline on both speech fixtures.
  Exact IDs/cuts/CTC paths/text/repair flags on 35 English and 46 Japanese
  tokens; 36 positive, bounded, nonoverlapping words. Final interval max
  error 2.80762 microseconds JFK and 1.11759 microseconds Japanese, from
  PCM plus text only (implementation parity, not accuracy ground truth).
  [English](docs/validation/issue813-original-pipeline-jfk.json) and
  [Japanese](docs/validation/issue813-original-pipeline-japanese.json)
  receipts from SHA-256 verified artifact 18320418366. The only job failure
  was five-file clang-format; applied its exact patch and blob-verified.
  Original confirmation run 52944545259 passed; PR #827 broad CI passed all
  13 jobs after the iOS rerun and merged as ab0edee9b1abc2c6cef51340b55249efb2f39600.
  START/END PR #825 merged as de1803fb797187e653b51743f26acaa6fd54921d.
  Hybrid exact-head reference confirmation 53027731365 passed. Reconciled
  current main without discarding its unrelated changes; final combined-tree
  qualification passed; #834 merged. No CUDA BF16, V2, or public dispatch claim.
- **NFA04 Original shared dispatch claim (2026-12-31, Codex):**
  integrate only the qualified Original CPU reference GGUF into existing
  shared alignment, C ABI and CLI via authoritative GGUF architecture.
  Keep native SentencePiece/ICU opt-in, fail closed if unavailable/malformed
  or given the non-runnable Hybrid companion, preserve explicit whitespace
  units (including presegmented Japanese), original display text and
  legacy grouping counts, reject clips outside the current 120 s contract.
  Preserve existing centisecond ABI with bounded nearest rounding and
  fail transactional for unrepresentable intervals. Test architecture
  routing, wrong bundle, cache/thread/offset and existing Qwen/CTC paths;
  actual C ABI and CLI parity on both pinned PCM/text fixtures. No Hybrid
  production dispatch, quantization, registry publication or CUDA claim.
- **NFA04 Original CPU shared dispatch implementation (2026-12-31):**
  architecture-first opt-in shared runtime, unchanged public ABI, explicit
  text units and physical centisecond conversion. Standalone model-free
  controls passed with g++ strict warnings and UBSan; all 15 existing Qwen
  alignment regression tests passed locally. Synthetic receipt/JSON contract
  check passed (not actual inference). Added hosted actual checkpoint
  CLI/ABI, cache/thread/offset, segment grouping and wrong-bundle probes.
  See [integration notes](docs/validation/issue813-nemotron-original-dispatch.md).
  Hosted run 53029642451 built the opt-in CLI and shared ABI; all functional
  gates passed on pinned English (22) and Japanese (14) words. Exact CLI/ABI
  equality, original text, companion rejection, offset/cache/thread/grouping
  and physical intervals. Max endpoint error 4.915 / 4.954 ms (centisecond
  grid; 7.1 ms gate). Only clang-format failed; applied exact four-file
  patch and verified Git blob prefixes. [Log-derived receipt](docs/validation/issue813-original-dispatch-hosted.json).
  Fresh exact-head reference and broad CI pending; no deployment claim.
  Original pipeline PR #827 merged as ab0edee9b1abc2c6cef51340b55249efb2f39600
  after all 13 broad CI jobs passed. Hybrid #834 exact-head reference
  confirmation 53027731365 and combined-tree run 53029509880 passed;
  all 13 broad CI jobs passed. Hybrid #834 merged as
  6aa4472d5561d8dcd24f9c7c5d1be98698bb2018 (2027-01-01).
- **NFA04 explicit Hybrid F32 CPU diagnostic dispatch claim (2027-01-01, Codex):**
  expose the already qualified two-GGUF native diagnostic only behind an
  explicit align-only CLI option and an additive C ABI entry, with exact
  Original/companion architectures, matching pinned bundle provenance,
  shared explicit text and centisecond physical timing controls, and a
  cache keyed by both paths/thread count. Reject missing/swapped/incompatible
  bundles, conflicting modes, unsupported builds and invalid input
  transactionally. Compare actual CLI/ABI to the pinned Python F32
  diagnostic on both fixtures. Retain the single-bundle Original behavior;
  no upstream CUDA BF16, quantization, registry or general ASR claim.
- **NFA04 explicit Hybrid F32 diagnostic dispatch implementation (2027-01-01):**
  additive `crispasr_align_words_nemotron_hybrid_f32_abi` and explicit
  `--align-only --nemotron-hybrid-f32` option, existing result getters/free,
  exact two-bundle GGUF architecture checks plus pinned provider validation,
  shared Original explicit units/physical centiseconds and typed cache
  keyed by both paths/thread count. No automatic Hybrid or legacy fallback.
  Locally passed strict/UBSan extracted shared-dispatch controls using
  mock providers with optional build ON/OFF, including cache mode/companion
  changes, offset, nonfinite audio and unsupported builds. Updated actual
  probe compiles with strict warnings; Python scripts/YAML and synthetic
  receipt/negative CLI contract passed. Merged as `177926d67` through #839
  with the Python wrapper, exact-head Original/Hybrid reference checks and
  all 13 platform checks across the original and replacement Apple jobs.
  [Integration notes](docs/validation/issue813-nemotron-hybrid-dispatch.md).
- **NFA04 encoder-only quantization candidate claim (2027-01-01, Codex):**
  implement auditable Q8_0 and Q4_K candidates for exactly the 128 encoder
  attention/FFN matrices; retain frontend, pre-encode projection, adapter/CTC,
  local heads, tokenizer and Hybrid companion at original types. Require a
  pinned revision, explicit recipe metadata and strict runtime type/shape checks.
  Compare English/Japanese PCM/text to the native F32 baseline, recording
  boundary differences, path changes, elapsed time and size. No production,
  ground-truth quality, CUDA, paid GPU or registry claim. Hosted qualification
  remains mandatory before enabling a quantized candidate beyond opt-in tests.
  Implementation includes a native quantizer recipe, strict internal acoustic
  candidate opt-in, exact protected-byte audit and predeclared two-fixture
  gates (Q8_0 MAE/max 10/40 ms; Q4_K 20/80 ms versus F32). Public F32 dispatch
  remains unchanged. Merged as `73abb1986` through #841 after both candidates
  passed the exact-head English/Japanese CPU reference and all 13 platform
  checks across the original and replacement Apple jobs.
  [Candidate design and gates](docs/validation/issue813-nemotron-encoder-quantization.md).
- [ ] **NFA04 — Deployment qualification.** The opt-in CPU CLI, C ABI and
  Python dispatch have passed the pinned English/Japanese fixtures. Keep
  the encoder quantizations diagnostic until target-device and reporter
  corpus validation, plus release packaging and license review.

### Qwen3 isolated timestamp ties — #816 (on main, 2027-01-01)

- Fixed isolated single zero spans in `66a7e093a`; preserved touching-tie
  coalescing, long-collapse rejection and transactional fallback.
- Reproduced v0.8.61 exit 31 at 1611 cs. Patched native alignment covers all
  74 input units in 72 spans and preserves all 71 measured positive spans.
- The 15 UBSan alignment/output checks pass at `73abb1986`. The published
  v0.8.61 predates the fix. [Evidence and qualification limits](docs/validation/issue816-qwen-ties.md).

### Arabic reading integration and Crisp Tashkeel training (2026-12-28)

- [Duplicate fatḥatan trial](docs/validation/arabic-prose-trial.md#duplicate-fatḥatan-training-trial) cut duplicate endings from 26 to 2 and recovered 13 exact classical words relative to the balanced control. The pilot still led on classical exact words.
- [Classical word review](docs/validation/arabic-prose-trial.md#review-of-added-internal-marks) found 14 equivalent vocalizations of وَلَا and five duplicate tanwīn errors in 24 sampled losses. Track duplicate tanwīn separately from edition agreement in the next fit.
- [Kaggle CPU follow-up](docs/validation/bayan-arabic-frontend-20261228.md#additional-nahw-prompts)
  found two exact word corrections and nine regressions across 123
  additional prompts. Keep the selector experimental. Require separate
  reviewed evidence for any future selection rule.
- Collect independent Arabic readings using the [blind review form](docs/validation/bayan-arabic-frontend-20261228.md#blind-review-of-the-nine-offers).
  Keep decisions separate from speech agreement and training.
- [Kaggle v2](docs/validation/bayan-arabic-frontend-20261228.md#kaggle-v2-and-whole-word-agreement)
  passed the standalone C++ contract and reproduced all shared Ubuntu
  reader scores. Of nine offers, one improved a vowel without correcting
  the word and one spoiled a unanimous reading. Keep Ichkil preferred.
  Hold the panel until independent review shows a benefit.
- Exercise the full Folio CLI with `--folio-cli` on a networked CPU worker.
  Colab refused allocation before execution. The [Ubuntu job](https://github.com/CrispStrobe/CrispASR/actions/runs/52262604042)
  passed the full native CLI and five Dart tests but stopped before the
  integration step. The new smoke builds the shared target, checks native
  symbols and verifies each displayed alternative against the real helper.
- [Qaṭr review](docs/validation/bayan-arabic-frontend-20261228.md#reader-validation)
  found all 92 original signs still present and 128 additions in 46 words.
  Keep the reader's whole-word lock. For training, review vowel provenance
  and hold shared translators and reviewers together under the
  [new audit](https://github.com/CrispStrobe/CrispEmbed/blob/ba12e3c33620a25e5b467a0385c1d2147903002a/docs/validation/nlp/vowels/arabic-candidate.md).
- Keep Nahw and the new partial editions out of the training gold set.
  The [handoff](docs/validation/bayan-arabic-frontend-20261228.md#integration-checkpoint)
  records the three original source candidates and later training audit.
  Model training requires reviewed modern MSA and classical references.

### Arabic Tiny‑Voca and vowel front end (2026-12-28)

- Compared existing Ichkil and Crisp Tashkeel Q8_0 through the published
  Crisp Diacritics WASM engine on Bayan practice. Ichkil led 90/97 versus
  58/97 on narration and 10/33 versus 0/33 on meaning pairs. Both preserve
  base text and existing marks in the checked cases.
- Actual HarfBuzz and Unicode export checks give Prose and Kitab 71/97
  narration words and 5/33 meaning pairs each. Prose supplies five Market
  readings Ichkil misses. Evaluate opt-in candidate selection in CrispEmbed
  before a CrispFolio second-opinion integration or a default model change.
- The Ichkil output produced a real 24 kHz WAV through Bayan and Tiny‑Voca
  ONNX on CPU. [Evidence, model pins and port boundary](docs/validation/bayan-arabic-frontend-20261228.md).
  A capture retained actual PM2 inputs and duration/audio outputs. Durations
  repeat exactly, while graph excitation is stochastic. Use fixed excitation
  for native waveform comparison.
  Listening, ASR readback and physical-M1 measurements remain open.

### Speech read back with ASR, third round (claimed 2026-12-26, branch `claude/focused-goldberg-z9fsk0`)

Rounds one and two are in HISTORY (25 and 26 December). In this order:

- [x] **TRB01 — Ordinary written text (P1).** Done for SpeechT5, FastPitch, BananaMind,
  MeloTTS, Parler, CSM (all fixed), Kokoro, KittenTTS, Pokka, Piper, Qwen3-TTS,
  Chatterbox, Bark, OuteTTS, Zonos, CosyVoice3, VoxCPM2 and Orpheus (HISTORY, 26 December).
  MioTTS says "twenty dollars" right in 7 of 8 seeds, so losing it was chance. Piper says
  "$20" as "dollar twenty", as the original does.
- [ ] **TRB02 — Backends nobody has read back yet (P1).** Done for VoxCPM2, CosyVoice3 and
  CSM, Chatterbox Turbo, Qwen3-TTS CustomVoice and VoiceDesign (HISTORY). IndexTTS and
  Confucius4 only clone, so somebody who may declare the rights to a voice has to run them; OmniVoice needs
  its licence accepted.
- [x] **TRB05 — LFM2-Audio (P1).** Speech and recognition, English and Japanese (HISTORY,
  27 December).
- [x] **TRB06 — Text split without merges (P1).** VibeVoice and KugelAudio (HISTORY, 27 December).
- [x] **TRB07 — Parakeet v3 returns nothing for a clear recording (P1).** The original does
  the same; an empty clip is now heard twice (HISTORY, 27 December). Left: the first
  word can be lost when the rest is there (none in 50 English FLEURS clips, 1 to 3 in 50 German).
- [ ] **TRB08 — KugelAudio Q4_K on a GPU (P2).** Good on a CPU. If it is on a GPU as well, it
  should replace the F16 default of 17.3 GB. Needs a GPU.
- [ ] **TRB04 — `q4_k` files that are mostly Q4_0 (P2).** Measured for VibeVoice, CosyVoice3,
  Moonshine and Mini-Omni2 (HISTORY, 26 and 27 December). Ark-TTS reads back as well
  with Q4_K as with Q8_0. Breeze-TTS 2 was compared in September: Q4_K and Q8_0 one wrong word each in four sentences, F16 none (docs/breeze-tts-2-port-notes.md). Left: CREPE and TabCNN (not a default).
  Q8_0 files are missing on Hugging Face for the twelve Moonshine models in ar, ja, ko, uk, vi and zh.
- [x] **TRB03 — FireRedTTS3 in German (P2).** The built-in voice speaks English, and the
  model takes its pronunciation from the reference (HISTORY, 26 December). Left: read back
  with a German reference, which needs someone's consent to clone it.
- [x] **CPU02 — dots.tts on a CPU (P2).** 76 s to 26 for 3 s of speech on 4 cores, less
  memory, 0 errors in 110 words. A voice on the new path is only checked by numbers.
- [x] **CPU03 — The vocoder of IndexTTS and Confucius4 (P3).** 9.8 s to 2.5 for 5.1 s of audio,
  11.9 to 4.3 for 5.0 s. Checked with a mel spectrogram of synthetic speech, not from text.
- [x] **CI04 — One Linux job for the Dart, Rust and C# bindings (P1).** One job instead of
  three, every test step kept, green on `af13e38c9`.

- [x] **CI05 — Compiling the same thing twice (P1, 27 December).** The extended sweep,
  `build.yml`, the Ruby bindings, the cache keys of all Linux jobs and WebAssembly
  (HISTORY). Read the first times and hit rates once `main` has saved its caches; the
  first extended sweep after the merge has to report all 142 backends.

### Cohere overlap integration with #783 (2026-12-26, Codex)

- [x] Integrate main `ab9e7f41` into the recovery feature branch while preserving
  the omitted-speech timing and subtitle fixes already on main.
- [x] Preserve deferred corrections when rejecting recovered schedules, and
  check retained/discarded corrections, absolute times and token provenance
  on a safe recovery. All 18 overlap cases and the full native memory/error,
  timestamp and retry/restore/cleanup program pass against exact ggml `71b58cee`.
  Current main still fails both duplicated-word recovery controls.
- [x] Pass 53 Python checks (18 overlap, 9 benchmark, 18 text integrity,
  8 retry failures), 14 boundary-casing cases / 531 assertions and 4 CTC
  alignment cases / 25 assertions. clang-format 18.1.8 and diff checks pass.
- [x] Register the model-free benchmark scoring controls in the existing
  unit tier, with portable imports and no additional workflow jobs.

[Portable integration receipt](docs/validation/cohere-overlap-integration-20261226.json)
pins the tested source files and native commands. This is a model-free CPU
integration check; the earlier live speech and performance limits still apply.
Overlap remains opt-in.

### Cohere overlap PR #759 validation (2026-12-26, Codex)

Local validation completed on main `b442657109a56b8700bbaa73e3660e80e441081f`.
Keep overlap opt-in. The independent EN/DE Nano Q8 CPU pilot repaired a German
relative-clause break but lost one real sentence break in the shifted English
control. Plain word-error counts were mixed and sensitive to hyphenation.
The 24 source recordings and two reused-input controls do not qualify a default
change, 2B, beam search, accelerators, or naturally continuous interviews.

The feature-branch repair rejects reversed recovered-piece ranges before stitching,
using the existing disjoint retry. The original implementation duplicated a
word in two independent recovery cases. All 17 candidate stitching regressions,
the existing native decoder memory tests, the actual retry/restore/cleanup
control, and 9 benchmark-scoring controls pass. The native controls are retained
in the existing test target, with no additional GitHub CI jobs. Overlap remains
opt-in; source patches and complete raw receipts are retained with the test
report.

### #783 omitted-speech word timing review (2026-12-26, Codex)

- [x] Review the gap-recovery scoring and deferred overlap corrections on
  current main. A candidate must beat blank over the whole word; negative
  scores and ties now preserve its original anchors. Four directional score
  controls, deferred-state reuse and a correction outside splice-shortened
  bounds cover the additional cases without changing transcript selection.
- [x] The original helper fails the new negative-score control; the amended
  helper passes the exact timestamp, overlap and batch-order test functions
  in a source-extracted native probe, also under ASan/UBSan. The probe links
  the real CTC aligner with scaffolded model storage, not neural inference.
  LSan is unavailable under ptrace. Full runtime compilation was killed by
  the local memory limit; no full-runtime pass is claimed for the amendment.
- [x] Existing checks pass: CTC alignment 4 cases / 25 assertions, boundary
  casing 14 cases / 531 assertions, text integrity 18 cases, retry failures
  8 cases; clang-format 18.1.8 and diff whitespace checks pass. The Python
  probes use an unoptimized compiler wrapper to stay within local memory.
- [x] Verified the contributor's exact original head `bc174b02`: all 14 jobs
  in [CI 51929999044](https://github.com/aimansour/CrispASR/actions/runs/51929999044)
  pass, as do Nano/2B Q8_0
  [CPU output and memory replays](https://github.com/aimansour/CrispASR/actions/runs/51930002450).
  These upstream runs do not qualify the amendment or independently reproduce
  the reported Arabic/Portuguese corrections. Preserve that distinction.
- [x] Deliver the combined review in one merge without extra workflow
  dispatches. The base repository's original PR checks remain queued at
  review completion; no hosted pass is claimed for the amended commit.

### #771 subtitle preservation and test discovery (2026-12-26, Codex)

- [x] Follow-up on `b4426571`: retain decoder text and local timing anchors when
  `--no-split-cjk` disables the CJK splitting defaults. Five additional cases
  cover incomplete alignment, digits, both opt-outs, explicit length limits,
  and mixed-language timing with pauses and without alignment words.
- [x] Register every unit/output case in the subtitle executable with CTest;
  the old issue-specific selector excluded the existing four #771 regressions.
  Actual discovery now includes all 21 subtitle cases, including all nine #771
  cases. Seven pure output targets pass 53/53 CTests; the old formatter fails
  four new cases (10 assertions). clang-format 18.1.8 passes. Delivery uses one
  combined patch and existing CI, with no extra workflow dispatches.

### MOSS diarization #767 (2026-12-25, Codex)

Implemented the opt-in session repetition penalty. Converted and CPU-tested
[Japanese v1.1](docs/moss-diarize-ja.md) f16 and Q8_0 through Python Session.
Both have 685 tensors. Registered under `moss-diarize-ja-nsfw` with Q8_0 as
the default. Public file hashes verified. The follow-up fixes Qwen prompt
splitting and adds teacher-forced decoder parity checks. Keep the published
quantization stable while evaluating selective F16 on Japanese recordings.
Long-form repetition on representative dialogue remains to be evaluated.

### Runner queue, then MOSS-TTS-Local on a GPU (claimed 2026-12-25, branch `claude/zealous-davinci-fciib8`)

In this order. Other lanes stay with the sessions that hold them.

- [ ] **CI01 — Shorten the runner queue (P1, in progress).** Measured on 24 and
  25 December: a job waits 68 minutes for a Linux runner and 96 for a Mac
  (median). Fewer than half of the jobs the account starts belong to CrispASR
  and CrispEmbed. The rest is other repositories in the same pool, which
  changes here cannot help. The changes are in HISTORY. Nine small jobs run on
  `ubuntu-slim` now, among them those that others wait for: compare their waits with
  those of normal runners.
  **DoD:** runner minutes per PR and median wait measured again after a week,
  with no test removed.
- [x] **CI03 — Stop the checks of merged PRs (2026-12-26, branch
  `claude/wizardly-goldberg-0vwdzn`).** In 11 hours, 257 of 1,731 runner minutes
  went into PRs that had already merged, and `main` ran the same jobs again. A
  merge now cancels them, in the 29 workflows that also run on `main`.
- [ ] **CI02 — The remaining long jobs (in progress).** clang-tidy (13 to 21
  minutes) now keeps the reports and objects of unchanged files (774 to 28
  seconds locally); read its time after the first runs on `main`. `build.yml`
  starts 4 jobs for a new ggml instead of 37 (#766); the whole matrix runs weekly
  and on demand. Piper and live translation on Windows share
  one build and the compiler cache; read the first run and the second one on
  `main`. The Windows jobs in `ci.yml` and `bindings-csharp.yml` (13 minutes of
  compiling in the second) build with Ninja and the compiler cache instead of Visual
  Studio projects. Regression backends share a build, six to a job.
  `win-cuda13-verify` needs two hours, 106 minutes of them for eight GPU generations.
  Seven runs in a row were cancelled by the next push, three of them while running,
  after 200 minutes. Pull requests now build one generation, the weekly run all.
  `heavy-cpu.yml` keeps a compiler cache for the Arabic and Moonshine tests, and so
  does `linux-isa-fallback-verify`. The SPEC-08 and Cohere v2 workflows started eight
  jobs of 1 to 13 minutes that waited up to two hours each; now one runner per workflow
  does its models in turn, three in all. Read their first times.
  Not worth it: skipping on `main` what the PR ran on the same files. Only 7 of the last
  40 merges had the tree their PR tested, and the test for it would wait for a runner too.
  **DoD:** each shortened or the reason recorded here.
- [x] **INT02 — Bring in the branches of 26 December (done, branch
  `claude/lucid-gates-0j00hn`).** #776, `claude/wizardly-goldberg-0vwdzn` and
  `feat/pokka-gpu-kaggle`. Nothing left to take from `claude/view-kv-x86-cpu`,
  `feat/pokka-tts` and the VoiceStudio roadmap (already on main), nor from
  `publish/moss-ja-767` (its files are published).
- [x] **WEB01 — Rounding in the browser (done 2026-12-26, branch
  `claude/lucid-gates-0j00hn`).** Every CPU backend of the browser build rounds;
  numbers in HISTORY.
- [x] **WEB02 — The same for Q4_1 and Q5_1 (done 2026-12-26).** ggml pin
  `71b58cee`: the fork's `crispstrobe-ops` with its pull request 13, and the AMX
  products of `90ebce8f`, which are not merged there yet. The next pin has to
  contain both.
- [x] **WEB03 — Memory in the browser: Kokoro (done 2026-12-26).** 863 MiB instead of
  2.9 GiB; HISTORY has the numbers.
- [x] **TTS10 — Stages that run more than once (done 2026-12-26).** By reading the
  code of every model with named stages: only Kokoro's synthesis called stages that
  call each other. The others use theirs in the diff harness and tests only.
- [x] **TTS11 — Kokoro: texts of more than 510 phonemes (done 2026-12-26).** Divided
  and joined in the runtime, for every caller; HISTORY has the read-back.
- [x] **WEB04 — Memory: the schedulers of all models (done 2026-12-26).** Solved in
  ggml: a scheduler grows with its graphs, 7 MiB instead of 5.3 GiB for 262,144
  nodes (ggml #14, pin `1cca5ab9`).
- [x] **WEB05 — Kokoro: a paragraph in the browser (done 2026-12-26).** 919 MiB
  instead of 2.3 GiB; HISTORY has the read-back.
- [x] **WEB06 — Speed in the browser: F32 and F16 products (done 2026-12-26).** Kokoro
  1.5 times and KittenTTS 1.8 times as fast; numbers in HISTORY.
- [x] **WEB07 — Speed in the browser: 4, 5 and 8-bit weights, softmax, SiLU (done
  2026-12-27).** Whisper base Q8_0 and tiny Q5_1 1.5 times as fast; numbers in HISTORY.
- [x] **WEB08 — Speed in the browser: convolutions without `im2col` (done 2026-12-27, branch
  `claude/lucid-gates-0j00hn`).** Kokoro's sentence 1.25 times as fast; numbers in HISTORY.
  With the sine of ggml in WebAssembly SIMD (same bits, 15 to 9.5 ns a value; ggml PR 19).
- [x] **WEB09 — Memory in the browser: gaps in the heap (done 2026-12-27, branch
  `claude/lucid-gates-0j00hn`).** Kokoro after two long texts: 474 instead of 692 MiB;
  see HISTORY. BananaMind and Kokoro use `core/cpu_lstm_bidir.h`.
- [x] **WEB10 — Kokoro's generator in the browser (done 2026-12-27, branch
  `claude/lucid-gates-0j00hn`).** Winograd's scheme for its long convolutions: 8.7 -> 5.0 s
  for a sentence of 4.4 s on one thread; see HISTORY.
- [ ] **WEB12 — Relaxed SIMD (P3).** Its fused multiply-add brings another fifth on this
  machine (25.8 to 21.4 GMAC/s in a bare kernel), but a module that contains it does not
  load in a browser without it, so it needs a second build.
- [x] **CPU20 — Keep the transformed weights of `core/cpu_fast_conv1d.h` outside the browser (done
  2026-12-28, branch `claude/lucid-gates-0j00hn`).** Kokoro, FastPitch and MeloTTS 1.1 to 1.3 times as fast with
  46 to 78 MB more; numbers in HISTORY.
- [x] **CPU21 — The same convolutions in the DAC decoders (done 2026-12-28, same branch).** Dia, Parler, Zonos, OmniVoice,
  Irodori and Sidon: the decoder up to 1.5 times as fast, read back; numbers in HISTORY.
- [x] **TTS12 — Parler's Q4_K file spoke no words (done 2026-12-28, same branch).** Its decoder needs 8 bits;
  `crispasr-quantize` keeps them now, and the published file and its model card are replaced. Numbers in HISTORY.
- [x] **TTS13 — Read back the published speech models that nobody gets by default (done 2026-12-28, same branch).** That gap hid the
  broken Parler file. Found and fixed: Kartoffelbox, Turbo and Nano got lower case, Pocket TTS made noise without a voice. Results in
  HISTORY. Not read back: TADA 3B Q4_K, which is larger than its Q8_0, and the files that need a cloned voice.
- [x] **ASR01 — Run the published recognition files that nobody gets by default (P2, done 2026-12-28).** 193 files up to 2.7 GB, see HISTORY
  for what was broken. Left: the files over 2.7 GB.
- [x] **VAD01 — VADs other than Silero with Whisper models, MarbleNet, unusable files (done 2026-12-28, branch
  `claude/lucid-gates-0j00hn`).** Open: publish `marblenet-vad-r2.gguf`; until then `-vm marblenet` warns and cuts fixed chunks.
- [ ] **HF01 — Granite Speech 8B on Hugging Face (P2).** 3.2 `q5_0`, 3.3 `q5_0` and `q8_0`: the size on record is wrong and Hugging Face's library
  cuts them off (HISTORY, 2026-12-28). The same bytes again end in 403: they need other bytes, for example one more metadata key. Try one file first
  and download it before the next. **DoD:** `tools/verify-remote-gguf.py --repo` passes for both.
- [ ] **CPU22 — The same convolutions in the rest (P3).** Zonos has them since 2026-12-28. Tried, stay off: TADA (no gain) and
  dots.tts (vocoder 3.2 -> 2.9 s for 140 MB). Not on, because they could not be read back: F5-TTS and IndexTTS speak
  only with a cloned voice, whose speaker has to have agreed; OpenVoice 2 and RVC convert voices and have no command.
  `CRISPASR_FAST_CONV=1` turns them on.
- [x] **WEB11 — A real browser in CI (done 2026-12-27, same branch).** The finished module
  failed in Chromium for every transcription, and only Node tested it. Now
  `tests/test-wasm-transcribe.cjs --browser` runs it in headless Chrome; see HISTORY.
- [x] **INT01 — Bring in the open PRs of 25 December (done 2026-12-25).** #762, #763,
  #765, #766, #768, #769 and #770 are on main (ab680fd2d, CI green: 55 passed, 23
  skipped). #765's failed checks were all fixed on main before it landed: ggml pin
  `fe16ad88` builds with MinGW and GCC 11.4 on ARM, the include check passes, and the
  speculation tests expect the counts of the new draft head.
- [ ] **CPU01 — Packed CPU weights for more models (in progress).** Done: Canary, the Canary CTC aligner, Cohere
  Transcribe 2, Voxtral TTS, MOSS-TTS-Local, Qwen3-TTS, VoxCPM2, CosyVoice 3, Granite
  Speech, Chatterbox, M2M-100, Opus-MT, Gemma 4, CSM, Parler, Bark, MioTTS, OuteTTS, Zonos
  (HISTORY, 2026-12-26), GigaAM, SenseVoice, Paraformer, OmniASR, ArkTTS. Fun-ASR-Nano, Ark-ASR, Canary-Qwen, Hojo ASR,
  MOSS-Audio, both MOSS-Transcribe, Cohere (convolutions), Mini-Omni2 and Granite NAR: encoder converted to Q8_0
  (HISTORY, 2026-12-28; LFM2-Audio, 0.2 GB of F16 in its encoder, is open). The headers of all 234 published quantized files
  were read for other matrices in F16 or F32: what is left is VibeVoice's and TADA's heads, MOSS-TTS's output matrices, Hy-MT3 30B
  (1 GB in BF16, needs 24 GB of memory to measure) and OmniASR-LLM's output matrix (80 MB, at most a few percent). Nemotron: no difference. wav2vec2 and with it HuBERT and data2vec: done, too, since loading got faster. Tried, stays off: MiMo-ASR (no gain), MADLAD (a second more
  per start) and Qwen3-ASR 0.6B Q4_K (11 s of audio 1.6 to 1.9 s, 44 s of audio 5.2–6.0 to
  5.9–6.3 s, 0.2 GB more; measured again on 27 December with the faster AMX: still no gain). ggml
  now reads weights ahead (HISTORY, 2026-12-27), which helps plain weights more than packed ones, so the choices
  made before may have changed. MOSS-TTS-Local: measured again, stays with `CPU_REPACK`, and packing takes a third
  of the time. OuteTTS: plain and
  packed are equally fast now. For each model: only weights that are the first operand of
  a matrix product, `CPU_REPACK` against AMX on a short and a long input in turns, peak
  memory, the time to load, and the read-back of `tools/tts_asr_roundtrip.py` or a word error
  rate. **DoD:** a table of model, time before and after, and the choice; no model slower on a
  short input.
- [ ] **CPU02 — What the profiles showed, by gain.** (1) Done in the fork: RoPE
  prepares only the channels it rotates (HISTORY, 2026-12-26). (2) Half of what is left of Chatterbox's flow is attention over 520 frames, at the speed of
  ggml's matrix product already; fewer steps or the guidance interval are what remains. (3) The packed convolutions on
  ARM64 are measured: 63.6 s against 64.6 for Chatterbox on a Neoverse-N2, so little to gain there (HISTORY, 2026-12-28).
- [x] **CPU04 — Models that take a CPU for a GPU: the rest.** All comparisons of `backend` with `backend_cpu` were read. Those that decide
  something are safe; F5-TTS, T5 and Pocket TTS only claimed in their messages to use a GPU, and no longer do. About 60 others only count or free backends with it, so they stay as they are, and there is no lint check.
- [ ] **CPU06 — Attention with relative positions on CPUs (in progress, claimed on `claude/zealous-davinci-fciib8`).**
  `core/cpu_relpos_attention.h` is in all models that build their blocks with `core/fastconformer.h` (HISTORY, 2026-12-26)
  and in Cohere Transcribe, Nemotron and FireRedASR; with clipped positions in Sidon; without positions in wav2vec2; with learned values in RVC; in blocks, with one table for all heads, in Granite Speech and Granite NAR (HISTORY, 2026-12-28). LFM3-Audio
  is measured: no gain. Not for models on `ggml_flash_attn_ext` (Moonshine, Hojo ASR,
  Whisper, Qwen3-ASR): on a CPU it takes as long as `plain_attention` (6 heads, 1,500 frames: 14.4 and 14.2 ms). Parakeet's
  memory estimate, which decides when long audio is split, counts it (HISTORY, 2026-12-27). Sidon
  keeps its limit of 80 s per pass (`sidon_resolve_max_frames`), although it needs less memory now: its quality drops on
  longer input. **DoD:** time and peak memory at 11, 60 and 300 s before and after, texts compared.
- [ ] **CPU05 — Hand-written CPU code that is fast on Macs only: the rest.** `core/cpu_gemm.h` and
  `core/cpu_conv1d_op.h` are in HTDemucs, Piper, MeloTTS, OpenVoice 2, F5-TTS, Silero LID, Kokoro and
  `core/hifigan.h`, MeanVC 2, Mel-Band RoFormer, the DAC decoders, TADA's codec, RVC, IndexTTS, dots.tts, Pocket TTS,
  Kyutai STT, AudioSeal, SNAC, Qwen3-TTS's codec and ACE-Step's decoder (HISTORY, 2026-12-26 and 27). CSM and Bark: measured,
  nothing to gain. F5-TTS: done. OpenVoice 2: measured, 6 s
  of speech in 1.3 s, nothing to do. Qwen3-TTS's codec encoder: done. dots.tts: its LSTMs save 60 ms of 18 s and
  packed weights 0.25 s (left out); 80 % is the flow, which must stay F16. KugelAudio: done in PR 794 (HISTORY).
  TitaNet and WeSpeaker (speaker separation): done. MioCodec: 0.2 of 7.6 s, nothing to do. Irodori-TTS (10.7 s of speech in 21 s): matrix products are 72 % of a step and
  run at the CPU's peak, the fast convolutions change nothing; only fewer steps would help. Next, claimed on
  `claude/zealous-davinci-fciib8`: the other users of `ggml_conv_2d`, measured first. The voice isolator,
  HTDemucs, Dolphin, X-ASR and the encoders of a reference voice (CAM++ in five models, Chatterbox) are done, GigaAM v3 is measured (11 s in 0.2 s), ScNet has no published file; Mel-Band RoFormer (11 s in 33 s) and Mini-BS RoFormer (13 s) already run near the CPU's peak, only fewer bits help. The music models are measured: piano transcription, CREPE, hFT and TabCNN done, the others fast (HISTORY).
  Nemotron and Parakeet: decoder without graphs, front end of Nemotron (HISTORY). **Busy machines:** ggml gives each thread a
  fixed share, so with one core taken by another program a graph takes about twice as long as with one thread less. ggml
  itself now uses fewer threads then (CPU23), so measure again before other loops move to `core/thread_team.h`.
  **DoD:** time before and after, samples compared, for each.
- [ ] **CPU09 — Q5 files on Macs without a GPU.** On other CPUs the matrices of Whisper, Cohere Transcribe, Parakeet, Canary, wav2vec2 and Granite Speech become Q8_0 while loading, two to three times as fast
  (HISTORY, 2026-12-28). **DoD:** on an M1, `-ng` with `CRISPASR_Q5_AS_Q8=1` against the default, for Whisper tiny, small and
  large-v3-turbo and for Parakeet; make it the default there if none is slower. On ARM Linux the Whisper conversion was 1.3 to 1.6 times as fast.
- [x] **CPU08 — Activations that ggml computes on one thread (closed 2026-12-28, nothing changed).** They do not: when a graph is
  computed, every operation gets all threads, and the kernels split the rows. `ggml_get_n_tasks()` only sizes memory. Only `repeat` and
  `leaky_relu` run on one thread, at 0.2 to 0.3 ns per value. Slow are `tanh`, `elu` and `softplus`, 9 to 21 ns per value through the C
  library. Vector versions took 2 to 7 ns, but Chatterbox, Pokka, Piper, Qwen3-TTS and AudioSeal took the same time as before: where it
  mattered, models use `core/cpu_mish.h`, `core/cpu_elu.h` and `core/cpu_swoosh.h`. Do the same for a model whose profile shows them.
- [x] **TTS12 — Speech models that read a whole text vocabulary for each speech token.** Done for Orpheus, MioTTS,
  MOSS-TTS and LFM2-Audio (HISTORY, 2026-12-27); all others were looked through. OuteTTS writes words between the codes and
  so needs the text rows in part of the steps (a tenth of the model there, little to gain). VibeVoice 1.5B
  may choose any token unless `CRISPASR_VIBEVOICE_TTS_TOKEN_CONSTRAINT=1`.
- [ ] **CPU23 — Busy machines: the rest.** On Linux ggml has threads of its own, with and without OpenMP, and uses fewer while a
  core is missing (HISTORY, 2026-12-28). Next, claimed on `claude/wizardly-goldberg-0vwdzn`: (1) Measure with 8 or
  more cores: waking many threads one after the other. On ARM (4 cores) it is measured, and
  threads wait long enough there now. (2) macOS and Windows: measure first, they cannot tell how long a
  thread waited for a core in the same way. **DoD:** time quiet and with one core busy, before and after, same output.
- [x] **CPU07 — ggml's threads treat denormal numbers as zero on x86.** Done in the fork, ggml PR 20 (HISTORY, 2026-12-28).
- [ ] **CPU03 — Beam search: what is left.** Cohere Transcribe 2, M2M-100, Opus-MT and
  MADLAD decode all beams in one graph on CPUs. The backends with one cache for all beams
  (Ark-ASR, FunASR, Gemma 4, GLM-ASR, Granite, Higgs, Jais, MOSS-Audio, MOSS-Transcribe,
  Qwen3-ASR, Voxtral) decode one word per beam and step (HISTORY, 2026-12-26): they copy the
  cache of the other words (`core_kv_slots::keep_words`), for caches in main memory. Open:
  a cache on a GPU still replays the words two beams differ in; one graph for all beams,
  as far as it is faster still, for a model somebody uses with `--beam-size`.
  **DoD:** same text on ten clips, time before and after.
- [ ] **VT04 / VT06 — Smaller files for MOSS-TTS-Local and Twelve: the default.**
  The CPU comparison is done (HISTORY, 2026-12-25): all endings right, close to
  the same word errors in F16, Q8_0 and Q4_K. Open: somebody listens to the
  three, then decide whether Q8_0 (5.7 instead of 9.1 GB) becomes the default;
  Metal and CUDA (also the codec's block size, `CRISPASR_MOSS_CODEC_CHUNK`, and
  a MOSS-TTS v1.5 clip over 20 seconds, which now runs in blocks there); Twelve's
  own files.

### Native speculative ASR decoding (2026-12-23)

**2026-12-29 integration and CI reconciliation (claimed here).** #748 and #754
are merged; the four SPEC-08 external draft jobs and three Cohere shadow jobs
were individually green on #748's final head. #754's final focused native
reference run [51739327384](https://github.com/CrispStrobe/CrispASR/actions/runs/51739327384)
passed; its repository-wide WASM/CI runs were not all green. Do not blanket
qualify a merged commit from PR status alone. #810 fixed the hosted Granite
Speech 5.0 regression's CPU baseline at AVX2 without changing its numerical
limits. This is a different model from the Granite TurboCTC SPEC-08 draft.

- [ ] **CI-GRANITE5-VNNI — independent native ISA qualification.** Reproduce the
  Q4_K unperturbed logits norm ratio 1.0127 (allowed 0.99–1.01) on AVX-512
  VNNI; AVX2 was 1.0058. See [failed main run](https://github.com/CrispStrobe/CrispASR/actions/runs/52405255885)
  and [contributor reproducer](https://github.com/CrispStrobe/CrispASR/pull/810#issuecomment-8158879595).
  Identify the precision-sensitive stage/tensors, compare F16, Q8 and Q4
  on both ISA paths with fixed prompts, and preserve the original exact
  numerical/token/text gates. Noise-averaged norm is diagnostic only; avoid
  replacing the unperturbed gate. No VNNI acceptance or production speed
  claim until a matched native replay passes. Use one targeted free CPU
  job when a matching worker is available.

**2026-12-29 integration repair (claimed).** Fold the already published SPEC-06/07/08
follow-up into the red #809 integration (contains #812), rather than launch
another full hosted CI wave. Preserve the three intervening Arabic data/tooling
commits on main. Reproduce the Go static/no-eSpeak compiler failure, move the
unchanged punctuation helper out of the optional in-process guard, and keep
a small syntax compile for both OFF and dlopen modes in the existing Linux
unit job. Require all fresh exact-head checks, especially Go, macOS, Metal
cache and the focused SPEC-08 reference/target/A-B gate; do not waive the
cancelled Metal job or the pending macOS job from the old head. No production
TTS audio behavior or SPEC default changed by this repair. Both object compiles passed; the
[post-timing same-shape control](docs/validation/spec-granite-attention-20261229.md#integration-red-repair-and-retained-output-regression-later-2026-12-29)
matched all 84 retained stage files on AVX2 and VNNI. Fresh hosted gates pending.

**2026-12-29 follow-up (claimed).** Separate the fixed-input Granite Speech 5.0
ISA discrepancy from TurboCTC draft performance. First isolate quantized
matmul/activation rounding on the actual AVX2 and VNNI dispatch paths, then
require original full-model gates before declaring VNNI qualified. For SPEC-06,
remove work on masked padding in the native draft's local Shaw attention;
compare against the padded baseline, retaining exact transcript and stage gates.
Proceed with SPEC-05/07/09/10/11 only on evidence; no default enablement.
The [local A/B receipt](docs/validation/spec-granite-attention-20261229.md)
records all 147 stage checks per ISA and exact CTC output on seven inputs
(two recordings, five deterministic crops), median paired draft ratios
1.126x AVX2 and 1.173x VNNI; noisy shared-host measurements only. The
separate fixed-matmul comparison matched 198,400 values (F16/Q8/Q4, three
ISAs) exactly; no model-level VNNI fix is implied. Same-worker full-model
paired replay is now a manual option, with both strict gates unchanged.
SPEC-07 model-free batched cursor/control implementation passes 1,200
randomized mixed batches against scalar plus malformed-routing, failure,
and cancellation controls. Native backend batching remains open.

**SPEC-03/04/05/10 CPU pilot (2026-12-24, Codex).** Retire the existing
alignment head as an accelerator for the two tested languages. All 32
[alignment comparisons](docs/validation/cohere-spec-alignment-20261224.md)
matched greedy, with zero proposed tokens. Trained separate original EN/DE
verbatim heads for both teachers and exercised the opt-in CPU verifier.
See [training, numerical parity and actual calls](docs/validation/cohere-spec-pilot-20261224.md).
Keep greedy as the default. Improve training coverage and acceptance before
further device work. Reserve fresh speakers for any revised model or policy.

**SPEC-08 native Granite follow-up (2026-12-24).** The four external
draft pairs and SPEC-04/05 synthetic correction control passed short CPU
tests. Native Granite preserved both targets' output but lost time on CPU.
Broader SPEC-01 measurements and production qualification remain open.
Start with single-sequence
greedy Cohere Transcribe 2 in ggml. Keep normal decoding as the default and
fallback. A draft can propose tokens only. The target decides every committed
token, including EOS. KSTEP chains dependent steps and remains a baseline.

- [ ] **SPEC-01 — Measure the ceiling.** Replay greedy tokens at K=2/4/8/16/32.
  Separate prefill, greedy and replay costs. Record mismatches including EOS,
  forwards, tokens/s and warm median/p95 vs the fastest existing settings.
  Retain model revision, quant, device, build, audio and raw results for CPU,
  Metal and CUDA. Measure batch-one and long audio separately. Replay excludes
  draft cost and cannot establish end-to-end speedup.
- [x] **SPEC-02 — Shared verifier.** Define the uncached input token and KV
  cursor contract, bounded suffix realignment and fallback. Require model-free
  tests of rejection at every offset, insertions/deletions, ambiguous repeats,
  EOS, capacity, failure and full acceptance against sequential greedy output.
- [x] **SPEC-03 — Existing alignment head.** Collapse block-8 CTC paths,
  remove blanks, reconstruct text and retokenize for the target. Compare EN/DE
  and Nano/2B acceptance, cost with/without timestamps and punctuation errors.
  Reject this route if the extra work outweighs avoided decoder passes.
- [ ] **SPEC-04 — Dedicated 2B head.** Verify checkpoint rights and pin hashes
  before distribution. Convert conv_2x_l4 to optional GGUF, match block-47
  features, masks, logits and collapsed IDs to the reference on short/padded
  clips. Gate on matching model, tokenizer and English verbatim mode.
- [ ] **SPEC-05 — Opt-in Cohere decode.** Connect 02 and viable 03/04 paths.
  Compare token IDs, EOS, logprobs, WER, timestamps and loop recovery with
  greedy on speech, silence and repeats. Explain every divergence. Fall back
  for beam, bias, penalties and unsupported output modes. Report wall time
  including drafting, memory and accepted prefix lengths.
- [ ] **SPEC-06 — Device optimisation.** Cache graphs by K/context, minimise
  readback, adapt K or disable on misses. Require A/B vs KSTEP and scalar on
  Metal/CUDA and parity on CPU/Vulkan before enabling per-device defaults.
- [ ] **SPEC-07 — Batching.** Independent draft and KV cursors, masks and
  cancellation. Test mixed lengths, early EOS and divergent rejections vs
  isolated runs. Measure throughput, tail latency and peak memory.
- [x] **SPEC-08 — External drafts.** Independently implement text retokenization
  for Parakeet v3 and Granite TurboCTC → Qwen3-ASR 1.7B and Cohere 2B.
  Check model attribution, EN/DE parity and total cost including both encoders.
  Granite TurboCTC may use the official Apache-2.0 reference in qualification
  until a native port is available. No AGPL code or runtime dependency.
- [x] **SPEC-09 — native fixed-window qualification (2026-12-29).**
  [Receipt](docs/validation/spec-whisper-replay-20261229.md): actual Tiny.en
  EN and Tiny EN/DE, AVX2 and AVX512-VNNI dispatch ceilings, 480/480 exact
  selected tokens/EOS/window boundaries for five K values, prompts,
  timestamp constraints and oracle/three corrupted drafts. K=32 oracle
  replay reduces 23–33 passes to 1–2. Auxiliary German timestamp ID differs
  in 40 cases (very low timestamp mass); token/word timestamps are not
  qualified. No production change, new hosted job or model redistribution.
  Also correct the two SPEC header clang-format 18.1.8 violations from the
  failed integration lint job, without changing code tokens.

- [ ] **SPEC-09 — Whisper.** Preserve timestamp constraints, prompts, language
  and suppression rules. Test segment boundaries and fallback to normal
  decoding for sampling/beam before evaluating other autoregressive backends.
- [ ] **SPEC-10 — Multilingual heads.** Distil frozen teacher IDs on cleared
  EN/DE data first. Publish provenance and held-out acceptance, WER and timing
  per language/mode. Qualify Nano independently before broader language work.
- [ ] **SPEC-11 — Selection and release.** Expose off/auto/explicit draft,
  K and statistics in CLI/API. Require measured wins over tuned defaults,
  documented compatibility, negative tests for missing/incompatible weights
  and an immediate opt-out. Keep unmeasured combinations off.

**SPEC-08 implementation (2026-12-24).** Added a qualification-only native
external transcript adapter, bounded target retokenization with lossless
round-trip and control-token exclusion, existing Cohere shadow verification,
and a separate Qwen multi-row causal verifier using the existing KV graph.
The production last-row Qwen path is unchanged. The [four-way CPU run](https://github.com/CrispStrobe/CrispASR/actions/runs/51539085094)
at `440a7d4e` passed 64/64 target token and EOS comparisons, including 16
warmups, on one EN and one DE clip at K=8/16. Native Parakeet v3 (CC BY 4.0)
and the official Granite TurboCTC Transformers reference (Apache-2.0)
each drafted for Qwen3-ASR 1.7B Q4_K and Cohere 2B Q8_0. Only Granite → Qwen
beat the scalar baseline in estimated stage time, with K=16 ratios of
1.224× EN and 1.234× DE including both encoders. The hosted jobs ran
separately. See the same-host native results below. Those Qwen ratios relied on
a verifier that rounded differently from greedy and changed one later clip's
output. The [exact verifier](docs/validation/spec-qwen-exact-rows-20261224.md)
matches bit for bit and loses time: 0.903× EN and 0.857× DE at K=16.
No SpecSpeech source or AGPL dependency used. See the
[protocol](docs/spec-external.md) and [CPU receipt](docs/validation/spec-external-cpu-20261224.md).

**SPEC-08 native Granite / SPEC-06 CPU measurement (2026-12-24, Codex).**
The [independent graph](tools/spec-granite-ggml/README.md) passed 21 stages
per clip and all 271 frame argmax comparisons against #754 on two FLEURS
clips. Both plain and packed Q8_0 runs matched greedy target IDs and EOS in
32/32 comparisons each. Repacking cut the median draft from 1,686 to 907 ms,
still above the Qwen K=16 break-even budgets of 663/691 ms. Cohere saved
even less decoder time. Keep production off. On 16 additional recordings
the packed draft agreed with IBM on 15 and the separate Q8 runtime on 14.
One standalone space collided with Cohere's decoder start ID. A verified
byte-space encoding retained the exact text check and start-token ban.
All 32 additional K=16 runs then used proposals and matched greedy IDs and EOS.
See the [local evidence](docs/validation/spec-granite-cpu-20261224.md).
Next, benchmark a cheaper draft or shared-encoder head on a wider corpus
and require a measured win over tuned greedy before enabling any path.

**SPEC-01 protocol.** Run the same plain greedy Cohere v2 command with
`CRISPASR_COHERE_V2_BATCH=1 CRISPASR_COHERE_V2_BENCH=1 CRISPASR_COHERE_V2_SPEC_ORACLE=sweep`.
Use a numeric K for isolated repeats. K counts verification input rows
(one committed seed plus up to K−1 proposals). Each pass can supply a bonus
token. The first token comes from prefill. The oracle reuses prompt KV and
compares target outputs including EOS, without replacing the returned text.
Empty greedy outputs now emit an EOS verification record with zero replay
passes. Inspect every `exact=0` or `failed=1` before using ratios.
Exclude warm-up and report paired `greedy_ms / replay_ms` per clip, separately
from prefill and encoder work. The replay reads argmax only and omits real
drafting and confidence extraction. Time normal end-to-end runs with the
oracle unset. Do not compare total process time with the sweep enabled.

**SPEC-01/03 progress (2026-12-23 continuation).** Added the resident native
[shadow benchmark](docs/cohere-spec-benchmark.md) (`tools/benchmark_cohere_spec.py`)
with paired warm measurements, model/build/audio digests, actual backend check,
raw logs, exact/EOS/coverage gates, and separate draft/encoder costs. A test-only
shared probe links just the Cohere backend. `CRISPASR_COHERE_V2_SPEC_CTC=sweep`
(or numeric K) opts into the existing intermediate CTC head for batch-one EN/DE
verbatim greedy, including when timestamps are off. It collapses labels, decodes
pieces and re-encodes with native BPE; the target greedy result stays authoritative.
Failed shadows are logged, their partial results discarded and their KV invalidated.
Standalone CTC and verifier tests pass, as do the benchmark plumbing tests with a
fake native library. Combined runtime/probe object compilation against the pinned
ggml headers passed. No linked full build, model or device benchmark is claimed.
The initial probes left SPEC-01 and SPEC-03 open. See the later CPU runs above.

**Hosted short CPU smoke — PASS (2026-12-23).** [Run 51388109499](https://github.com/CrispStrobe/CrispASR/actions/runs/51388109499),
tested source `ed508fac` (merge checkout `592b8306`), both pinned Q8_0 models
passed exact token/EOS and output parity on 11 s JFK speech. K=32 paired oracle
decoder-loop medians: Nano 3.92x, 2B 4.76x; not end-to-end speedup. Existing CTC
K=8 gave 2/80 draft tokens respectively vs 26 target tokens and zero proposed or
accepted verification tokens on both; estimated loop ratios including positive
paired encoder delta were 0.686x/0.760x. Do not enable this head for acceleration.
Retain broader SPEC-01 measurements. The dedicated head pilot follows below.
[Receipt and raw parsed reports](docs/validation/cohere-v2-spec-cpu-20261223.md).

**SPEC-04 qualification hold.** The third-party code is Apache-2.0, but its
draft weights lack verified permissive terms and the report identifies an
NC-licensed augmentation dataset. No external weights downloaded or adopted.
Exact published checkpoint/config metadata and data rights questions are in
[the qualification note](docs/validation/cohere-v2-dedicated-ctc-qualification.md).
If clearance cannot be obtained, implement the optional head contract using
synthetic fixtures and train original EN/DE heads on cleared data (SPEC-10);
no NC augmentation. Do not wait on the external checkpoint to start that path.

**SPEC-04/10 independent-head implementation (2026-12-23).** The new
`cohere-spec-draft` GGUF v1 format binds one CPU head to an exact local teacher
GGUF and its ordered tokenizer bytes. It uses final normalized encoder frames
(no additional teacher pass), two-phase upsampling and residual temporal
blocks, with output classes corresponding directly to AR IDs plus blank.
The original English shadow probe now also supports a German head.
SPEC-05 adds a separate explicit CPU decode opt-in for one plain verbatim
chunk with a matching language and teacher. Unsupported modes keep greedy.
No external draft weights are included or fetched.

- [x] Define versioned, shape-checked F32 export and native loader, strict
  teacher/tokenizer identity, independent NumPy reference and synthetic parity
  fixtures. Provide corpus extraction and offline PyTorch CTC training tools,
  provenance/split/rights gates, and explicit local-head benchmark mode.
- [x] Local linked generic CPU tests against pinned GGML 78f79429: independent
  scalar reference and exported Python fixture logit/CTC-ID parity; malformed
  schema/identity/nonfinite/excessive-magnitude rejection. A real linked test
  exposed the need for the v1 absolute value bound of 1024, now consistent
  across native loader, runtime, extractor and exporter.
- [ ] Qualify full repository builds and synthetic head integration with both
  frozen teachers on the latest source; retain CI receipts. On source
  2711ad0 ([run 51396318134](https://github.com/CrispStrobe/CrispASR/actions/runs/51396318134)),
  all three jobs passed: both Q8_0 teachers on the short CPU clip (4/4
  exact shadow pairs each at K=8, all-blank head, zero proposals), linked
  independent fixture parity, oracle/alignment regression and actual
  one-epoch PyTorch synthetic training/export. See
  [receipt](docs/validation/cohere-spec-head-20261223.md). The [follow-up on 12486cc8](https://github.com/CrispStrobe/CrispASR/actions/runs/51478060579)
  passed all three jobs after the overflow bound, corpus preparation and
  stage-API probe changes. This covers the focused build and all-blank path.
- [x] SPEC-04/05 synthetic nonblank control. On `440a7d4e`, each teacher
  passed 4/4 K=8 JFK runs with two proposals, one acceptance and one
  correction per run and exact greedy tokens and EOS. See the
  [CPU receipt](docs/validation/spec-external-cpu-20261224.md).
  See the held-out CPU pilot above for real speech. Production remains off.
- [x] Add real-audio, non-training stage-API probe and strict Mini LibriSpeech
  local manifest preparation with speaker-disjoint split gate; six synthetic
  FFmpeg tests pass. See [pilot plan and documented rights sources](docs/validation/cohere-spec-data-pilot.md)
  and [the preparation guide](docs/cohere-spec-minilibrispeech.md).
- [x] Build a source-audited, permissively licensed EN verbatim training corpus,
  group by recording/speaker, deduplicate, pin audio and teacher hashes, reject
  truncated or CTC-infeasible targets. Keep held-out data independent.
- [x] Add optional third speaker-disjoint test partition from the local
  LibriSpeech test-clean archive, extraction/manifest integrity checks,
  checkpoint-bound independent reference evaluation and selective native
  shadow benchmark. Validate original audio, PCM and feature digests,
  teacher/weight identity, native baseline IDs, EOS and test exclusions.
  Test clips are not used in optimization or epoch selection. Local
  synthetic and mock-native tests originally qualified the workflow.
  The linked CPU pilot adds real training, validation and test recordings.
- [x] Train and evaluate separate Nano and 2B EN and DE heads on the
  bounded CPU pilot. Record checkpoint hashes, exclusions, validation logits,
  held-out token error, acceptance, WER and end-to-end greedy comparisons.
- [x] Larger corpora with fresh test speakers at K=3, all pairs exact. Total
  time against plain greedy over three runs: 1.02x to 1.09x on English Nano and
  1.02x to 1.05x on German Nano. English 2B: 1.03x in one run. Tuned greedy
  reaches about 1.02x to 1.03x on Nano, so greedy stays the default. See the
  [corpus results](docs/validation/cohere-spec-corpus-20261224.md).
- [x] Better realignment, exact blocks and x86 K/V views: 1.07x to 1.11x over
  a greedy that became about 1.8x to 2x faster, same heads, all pairs exact.
  Includes why two GPU projects report 2.3x to 4.1x:
  [results](docs/validation/cohere-spec-blocks-20261225.md).
- [x] Move the ggml pin to the packed Q8_0 kernels.
- [x] Merge the ggml branch with the AMX tile fix into the fork's main branch.
- [x] ggml PR 12 (faster AMX products, attention, exp and sigmoid) is in `crispstrobe-ops`.
- [x] ggml PR 15 (RoPE and MinGW fixes, the commit the pin names) is in `crispstrobe-ops`.
- [x] Faster CPU decoding without drafts: AMX weights, packed LM head and
  channels-first encoder convolutions.
- [x] CPU attention: vector maximum and key packing, 1.4 to 2 times as fast.
- [ ] **Next, in this order (claimed 2026-12-26, branch `claude/wizardly-goldberg-0vwdzn`):**
  1. [x] The small operations of the encoder graph: GLU takes a quarter of the time.
     The rest is mostly memory traffic of adding biases (about 6% of the encoder).
     Fusing them into the matrix products is possible, but was not tried.
  2. [x] Measure speculation again: 1.14x (English Nano), 1.13x (2B) and 1.06x
     (German Nano), all pairs exact,
     [results](docs/validation/cohere-spec-blocks-20261225.md#update-26-december-faster-encoder).
  3. [x] Greedy decoding, now 30 to 45% of the total: no gain found. A step of Nano reads
     about 87 MB of weights and cached keys and waits for memory. With weights in the L2
     cache the largest product takes 10 instead of 48 us. 2 MB pages and prefetching
     gain at most 3%, within the noise, and were dropped. What can still help is
     reading less per token: accepted drafts, or cross-attention keys and values in F16
     (about 6 of the 87 MB, changes the last bits).
  4. [x] A better German head: 1.12x instead of 1.07x, from three times the data, a wider
     head and K=6 (same document).
  5. [x] ggml's CPU RoPE prepared sine and cosine for all channels although only `n_dims` are
     turned, and read `freq_factors` past its end. Same bits, `tests/test-cpu-rope.cpp`.
     Its six `thread_local` vectors no longer corrupt the heap with MinGW.
  6. [x] The same for English: 1.12x against 1.10x for the old head in the same session, within
     the noise ([numbers](docs/validation/cohere-spec-blocks-20261225.md)).
  7. [x] A pass over seven positions costs about 2.5 greedy steps, much of it in separate graph
     nodes for each position. The cross-attention is one node now: same bits, 4 to 11% less time
     per pass. Over whole clips no gain could be shown (decoder 1.037x, 0.988 to 1.095), so the
     goal "the ratio at K=6 rises" is **not** reached. The decoder is only 39% of the total time
     there, which limits speculation to 1.64x for Nano on this CPU ([numbers](docs/validation/cohere-spec-blocks-20261225.md)).
  8. [x] The encoder is the larger part, and 80% of an encoder layer is its twelve Q8_0 matrix
     products (measured on the real graph, by running a layer up to each of its nodes; 135
     frames, 4 threads, AMX). The bias additions of item 1 cost next to nothing there: the 6%
     came from the profiler, which overstates small nodes. No gain found in the product:
     every 32 weights have their own scale, so for the same bits each 16x16 tile must be
     stored, converted and added on its own. One thread needs about 8 ns to load and
     multiply, 5 to store and 9 to add, and these hardly overlap; today's kernel needs 23.
     Packing the activations into whole tiles saved 11 to 17% in a test of the kernel alone,
     but nothing in the encoder (12 clips, 8 pairs: 1.025x by medians, 0.987x by minima),
     so it was dropped. Faster would need another weight format, with other bits.
     Tried that as a prototype of the largest product (768x2304, 4 threads): weights as BF16
     on AMX take about 0.8 of the time for 50 to 289 frames, but 1.4 times as long for 7 rows,
     which is what decoding uses, and twice the memory. Error 0.2% of the result. Not built in.
- [x] ggml on x86 reads weights ahead in products with one column: Qwen3-ASR 1.4x per token,
  same bits (HISTORY, 2026-12-27).
- [x] Qwen3-ASR's encoder on a CPU keeps far less memory for its convolutions (HISTORY, 2026-12-27). Index Echo
  uses it too. Open: nothing was measured on ARM.
- [ ] The same for AMD and desktop CPUs: measure first. On ARM (Neoverse-N2) it makes no difference. Mixtures of experts do not have it yet.
- [ ] Measure channels-first convolutions and K/V views on Arm.
- [ ] Train heads on more varied speech. Build a batched GPU verifier before
  expecting 2x.
- [ ] Repeat on an isolated host and against batched greedy on long audio.
  Review derivative and redistribution terms and require quality and speed evidence before
  publishing any head weights.
- [ ] Measure draft cost and end-to-end proposal/acceptance versus greedy across
  devices, widths, lengths, and out-of-domain speech; only then qualify
  production SPEC-05. Expand language and mode coverage separately under SPEC-10.
  See [independent draft guide](docs/cohere-spec-draft.md).

**SPEC-02 evidence.** CTest target `spec-decode` (standalone C++17).
Optimised and ASan/UBSan runs passed fixed fixtures, 10,000 seeded comparisons
and 11,200 systematic comparisons using simulated KV. Now checks capacity,
EOS proposals/corrections and transactional failure (output/stats discarded,
caller must reset dirty cache). Real backend parity remains SPEC-05.

References: [Cohere draft](https://github.com/hitmannoob/cohere-transcribe-ctc-spec)
(Apache-2.0 code), [weights](https://huggingface.co/d-s-b/cohere-transcribe-ctc-spec),
[SpecSpeech](https://github.com/yaya-sy/specspeech) (published results only).
Server throughput figures are not local latency targets.

### Translation LLM throughput: longest message first in a batch (2026-12-24)

- [x] **XLB01 (P2; done on `claude/zealous-davinci-fciib8`, PR #751).**
  `crispasr_chat_generate_many` (`--translate-batch N`) starts the longest
  prompts first, so the batch stays full to the end; replies keep the caller's
  order. Hy-MT3-1.8B Q4_K_M, 48 WMT19 en→de sentences, 4 vCPUs, alternating
  runs: at 16, 130 → 108 decodes and 7 % less time (mean of five pairs, faster
  in each); at 8, 5 % (two pairs). chrF 63.5 → 63.5 at 16, 63.6 → 63.7 at 8. The
  first estimate here, about 15 %, came from two pairs with pre-sorted input and
  did not hold. A GPU run is open.
- **Measured on the same path and not taken up (CPU only; nothing was run on a GPU):**
  - A persistent CPU threadpool, as Whisper has: no gain above noise, with or
    without OpenMP.
  - Plain argmax in place of the sampler chain: sampling is 0.12 ms of a
    60–100 ms step.
  - Hy-MT3-1.8B drafting for the 7B: same output on all 7 sentences tried,
    only 1.15–1.21× faster, for about 1.3 GB more memory. Their vocabularies
    differ, so drafts have to pass as text. The 30B-A3B shares the 1.8B's vocabulary; that pair is unmeasured.

### SPEC-08 companion — native Granite qualification (2026-12-24)

**Claimed by Codex for #754 build, audio and parity checks.** Keep PR #748's four-way exact-head test gate independent.
Add an isolated native Granite TurboCTC CPU reference using the reviewed MIT
transcribe.cpp runtime and the Apache-2.0 multilingual Q8_0 conversion.
Production CrispASR is unchanged; no third-party source or weights are vendored.

- [x] Add standalone resident ABI probe, model/source/licence integrity gates,
  EN/DE input attribution, exact transcript comparison and CI workflow.
  Local linked CPU build and 7/7 controls passed, including FLEURS float32 conversion.
- [x] Hosted EN/DE real-model parity on the isolated native reference; see
  [final focused run](https://github.com/CrispStrobe/CrispASR/actions/runs/51739327384).
  Scope is two CPU clips, not production quality or throughput.
- [x] Use reference stage fixtures for the independent CrispASR-owned ggml
  probe and repeat both Granite-target combinations; measured total cost
  was above break-even (see SPEC-08 native Granite CPU receipt above).
- [ ] Product backend integration/resource and wider corpus qualification only
  if a faster draft demonstrates an end-to-end win.
  See [native reference protocol](tools/spec-granite-native/README.md).

### PLaMo 3 Translate 2B CLI routing (#745, 2027-01-01)

- Qualify the official 2B Q4_K_M file. The explicit LLM path generated all
  11 initial translations. Fix the implicit model-path route that instead
  loaded the Whisper fallback, then compare the promised standalone command
  and independent reference tokens on the pinned fixtures.

### Translation LLMs: batches for PLaMo 3, GPU measurements (2026-12-24)

- [x] **XLB02 (P2; done on `claude/zealous-davinci-fciib8`).** `--translate-batch`
  for PLaMo 3 Translate, through `crispasr_chat_complete_many` (all eight
  bindings). The sliding window was no obstacle: the cache is full-size and only
  whole sequences are dropped. Figures: [HISTORY](HISTORY.md). Not run: the 2B, 8B
  and 31B, and any GPU.
- [ ] **XLB03 (P2; needs a run on the maintainer's M1, 16 GB).** Measure
  `CRISPASR_CHAT_REUSE_OUTPUT=1` and `--translate-batch` with Hy-MT3 on a GPU:
  `python tools/bench_hy_mt3.py` (setup in its header).
  **DoD:** time and text against the defaults, live drafts and files; decides
  whether reuse becomes the default.

### Permissive generative audio policy and future CrispASR model ports (2026-12-20)

**Decision and scope (user, 2026-12-20).** CrispASR/CrispAudio must not depend
on non-commercial, research-only or OpenRAIL-style model weights. The product is
currently free, but the licence position must remain valid if a later release
adds optional revenue such as "buy me a coffee" or paid distribution. This is a
hard licence gate, not a temporary evaluation preference.

- **Ownership.** CrispAudio owns the procedural sound-bed/DSP/music-theory
  engine and curated video-soundtrack presets implemented on 2026-12-20
  (`CrispAudio docs/SOUND_BEDS.md`). Those are deterministic sound-design
  recipes, not model inference. CrispASR is the home for future optional
  model-based permissive audio generation and its ggml/C++ graphs. CometBeat
  remains the broader song-composition environment.
- **No vendored third-party runtime.** Do not import or vendor `audio.cpp` as
  a dependency or source drop. Implement selected model families in CrispASR's
  own C++/ggml graph layer where they are portable to ggml. MIT/Apache-2.0
  code may be studied as a reference only with attribution/notices preserved
  where required; no Python/PyTorch runtime becomes a product dependency.
- **No non-commercial weights.** Do not ship, download from our model registry,
  or promote weights under CC-BY-NC, OpenRAIL-M, "research only", or
  conditionally restricted community licences. Even the output-facing terms of
  those releases are not sufficient. Deferred examples: AudioCraft/MusicGen
  weights (CC-BY-NC-4.0 despite MIT code), YuE2 (CC-BY-NC-4.0 despite
  Apache-2.0 code), Riffusion-hobby weights (CreativeML OpenRAIL-M/research
  intent), and every `audio.cpp` model marked non-commercial or unclear.
- **Candidates awaiting explicit qualification.** ACE-Step 1.5 is MIT for code
  and model card/weights and is commercially usable; its ggml architecture is
  a future CrispASR candidate, but model sizes are desktop-class (multi-GB),
  and any implementation must be our own, not `audio.cpp`. Magenta RealTime
  2/3 weights are reported CC-BY-4.0 (code Apache-2.0) with attribution and
  upstream terms; verify the official model-card terms before publishing a
  port. Magenta.js and the archived `magenta/magenta` code are Apache-2.0;
  each candidate checkpoint/dataset must be checked before use — do not assume
  the code licence covers weights. Amphion and Muzic are MIT research codebases
  with mixed/individual checkpoint and dataset terms; only a separately
  qualified permissive checkpoint is eligible.
- **Deferred / do-not-integrate.** AudioCraft, YuE, Riffusion-hobby, and any
  NC/OpenRAIL model stay out of defaults and the model registry. `ace-step-ui`
  has no reliable repository licence file (ignore its badge); use only the
  upstream ACE-Step code terms if studying that stack. `audio.cpp` is not the
  implementation path.

**Implementation order (future, not this session):**

1. [x] Add a licence metadata gate to the model registry/CLI/server that refuses
   non-commercial/unknown weights before download or execution, records
   attribution/notices, and distinguishes bundled versus user-selected models.
   *(Step 1 core landed: `src/core/crispasr_license_policy.h` `crispasr.license_policy.v1`,
   `crispasr_license_is_commercial_safe` + `CRISPASR_COMMERCIAL_ONLY=1` gate in
   `src/crispasr_model_registry.cpp`, Catch2 suite `tests/test-permissive-license-policy.cpp`,
   and Step 2 pre-port review in `docs/permissive-generative-audio-review.md`.)*
2. [x] Port one commercially clean ggml graph in our own CrispASR code after a
   measured model-size/quality/licence review; evaluate a small Magenta
   RealTime 2 variant and ACE-Step 1.5 Turbo as separate desktop-only optional
   models. Do not bundle weights; require explicit model download/acceptance.
   *(ACE-Step 1.5 Turbo MIT/Apache-2.0 stack landed: streaming converter `models/convert-acestep-to-gguf.py`,
   `src/acestep_vae.{h,cpp}`, `src/acestep_dit.{h,cpp}` + condition encoder, `src/acestep_text.{h,cpp}`,
   `examples/acestep-music`, and published F16 GGUFs at `cstr/ace-step-1.5-turbo-GGUF`.)*
3. Expose the optional backend through CLI/C ABI/server with declared lengths,
   deterministic seeds, cancellation, bounded memory and generated-audio
   provenance/marking policy. Keep TTS/ASR and music generation licences
   independently gated. *(Standalone `acestep-music` CLI landed behind `--accept-license`; C ABI/server exposure remains optional follow-up.)*
4. Qualify against reference implementations (when their licences allow
   test-only use), real CPU/Metal runs, and failure/resource limits; no claim
   from synthetic-only fixtures. Only models with commercial-use permission
   and complete notices enter the registry.

This section records policy and future work only; no model code is added to
CrispASR in the procedural-engine session.

### Cleanroom multi-paradigm ASR ensemble roadmap (#712 follow-up, 2026-12-19)

- **Cleanroom boundary**: Independently engineered in C++/ggml from public ASR literature
  (Fiscus ROVER / Medoid-Pivot Word Confusion Networks, Minimum Bayes Risk fusion,
  agreement-gated cascades, observation-adding speech enhancement, teacher-forced NLL
  cross-scoring, constrained span-level GER, and reference-free reverse TTS acoustic
  grounding). No code, prompts, schemas, or weights transplanted from any third-party
  ensemble repo (`AISpeech/aispeech-ASR-pro-1212-hf`, `ishiki-labs/ishiki-asr-1.0`, etc.).
- **Foundation**: PR #720 (`src/core/asr_ensemble.h`: ROVER DP alignment, confidence-weighted
  voting, comparison JSON, MOSS-Transcribe-Diarize speaker-turn transfer).

- [x] **ENS01 (P1; DONE in PR #722 / #720) — Medoid-Pivot WCN, CJK/Unicode ROVER, and 2-Model Agreement-Gated Cascade.**
  Upgrade `src/core/asr_ensemble.h` and CLI (`--ensemble-models`, `--ensemble-cascade`,
  `--ensemble-agree-threshold`, `--ensemble-tokenizer`) so:
  1. Pivot selection chooses the **medoid hypothesis** (minimum sum of normalized edit
     distances to all other hypotheses) instead of blindly anchoring on hypothesis 0,
     making ROVER order-invariant and resilient when model #1 hallucinates.
  2. Tokenization supports Unicode-aware CJK/script splitting (character-level for CJK
     ideographs/kana/hangul, word-level for space-delimited scripts) so ROVER consensus
     works cleanly on ZH/JA/KO and mixed-script transcripts.
  3. `--ensemble-cascade` runs the first two (ideally heterogeneous-paradigm) models and
     **early-exits** without loading/running models 3..N whenever Stage-1 normalized
     agreement meets `--ensemble-agree-threshold` (default `1.0`, exact normalized match),
     recording `cascade_early_exit`, `stage1_agreement`, and `models_executed` in the
     comparison JSON.
  **DoD:** deterministic unit tests covering medoid pivot stability under hypothesis
  permutation, CJK + mixed-script ROVER alignment/voting, cascade early-exit vs escalation
  telemetry, and CLI flag parsing (`-Wall -Wextra -Werror`, `clang-format` clean).

- [x] **ENS02 (P1; DONE in PR #722 / #720) — SNR-Gated Speech Enhancement with Observation Adding (`--denoise-mix`, `--denoise-snr-gate`).**
  Add a zero-overhead frame-energy SNR estimator (`src/core/audio_snr.h` or `crispasr_audio`)
  and dry/wet observation-adding mixer so `--denoise` / neural enhancement can be gated by
  estimated SNR (`--denoise-snr-gate <dB>`, skipping enhancement with `0.00s` overhead on
  clean audio) and blended with the original signal (`--denoise-mix <0..1>`, e.g. `0.5`
  observation adding to suppress denoiser distortion on ASR).
  **DoD:** deterministic unit tests on synthetic clean vs noisy waveforms verifying SNR
  estimation monotonicity, clean-speech bypass, exact dry/wet blending math, and CLI flag
  wiring.

- [x] **ENS03 (P2; DONE in PR #723 / #720) — Cross-Model Teacher-Forced NLL Rescoring (Bayes-MBR).**
  Expose an optional `score_hypothesis(audio, text) -> mean_nll` hook on autoregressive ASR
  backends (Whisper, Qwen3-ASR, Granite-Speech, Cohere-Transcribe) so disagreeing ensemble
  candidates can be cross-scored in a single parallel prefill pass and fused via
  length-calibrated posterior weights inside the Medoid-Pivot WCN.

- [x] **ENS04 (P2; DONE in PR #724 / #720) — Constrained Span-Level Generative Error Correction (GER).**
  Reuse CrispASR's `llama` / Audio-LLM path to arbitrate *only* the disagreeing confusion-network
  slots (with local context and optional user glossary/hotwords) rather than unconstrained
  full-transcript rewriting, preventing semantic over-correction and hallucination.

- [x] **ENS05 (P3; core/hook DONE on `feat/ens05-reverse-acoustic`, neural TTS reverse-pass follow-up)** — Reference-Free Reverse Acoustic Grounding (TTS Verification).
  Leverage CrispASR's native TTS/audio-LM backends (e.g. CosyVoice / Qwen3-TTS) to compute
  reverse acoustic likelihood $-\log P_{\text{TTS}}(x_{\text{tok}} \mid y)$ on disagreeing
  ASR hypotheses as a local, reference-free acoustic verifier in C++/ggml.

### TTS roadmap — candidate backends & EU AI Act low-risk guardrail (2026-12-19)

- **EU AI Act low-risk guardrail (mandatory for all TTS/audio work)**:
  - CrispASR must remain strictly low-risk general-purpose speech synthesis/recognition.
  - **Do NOT implement, expose, or enable emotion recognition, affect classification, or biometric emotional-state inference** from input or reference audio (EU AI Act Art. 5(1)(f) / Annex III prohibited & high-risk scope).
  - Any expressive/prosody/style conditioning must remain **strictly explicit, user-supplied text/style prompts or acoustic controls for speech generation**, never inferred from a speaker's voice and never exposed as an emotion-detection API or output label.
  - If an upstream model bundles an emotion-classification or reference-audio emotion-extractor sub-module (e.g., IndexTTS-2), omit/disable that sub-module and expose only neutral/explicit acoustic or duration controls — or defer the model if its architecture cannot cleanly separate synthesis from emotion inference.

- **Tier 1 — High-impact missing TTS backends** (20 of top 28 HF TTS labs are already supported):
  - `fishaudio/s2-pro`: Dual-AR transformer + FireflyGAN/DAC vocoder, multilingual zero-shot cloning & explicit user-prompted style tags (top-priority gap).
  - `gradium/phonon-31m-en`: Ultra-compact 31M real-time English TTS (`apache-2.0`, distinct from `phonon2` ASR); **audit confirmed Pocket-TTS (`flow_lm` 6L d=512 + 6L Flow MLP) + Mimi 24 kHz 12.5 Hz architecture** and ships pre-quantized `model.q8.gguf` / `model.q4k.gguf` — high reuse of existing `pocket_tts` backend!
  - `neuphonic/neutts-air`: 0.5B Qwen2-based on-device voice-cloning TTS + NeuCodec; designed for fast CPU/GGUF inference.
  - `bosonai/higgs-tts-3-4b`: Boson AI multi-speaker/expressive TTS (companion to existing `higgs-stt`).

- **Tier 2 — Low-effort additions reusing existing backends**:
  - `ai4bharat/indic-parler-tts`: 21 Indian languages on the existing `parler-tts` architecture (converter/tokenizer/registry verification).
  - `maya-research/maya1`: 3B Llama AR + SNAC 24 kHz codec (reuses `orpheus` / `orpheus_snac.h` patterns).

- **Tier 3 — Conditional / lower priority**:
  - `IndexTeam/IndexTTS-2`: Upgrade over existing `IndexTTS-1.5` (duration/prosody control) — **only** under the EU AI Act guardrail above (no audio-based emotion recognition/extraction).
  - Explicitly deprioritized: `coqui/XTTS-v2` (older 2023 architecture, CPML non-commercial license), `facebook/seamless-streaming` (S2ST/MT, CC-BY-NC-4.0).

### VoiceStudio feature survey — independent native speech-service roadmap (2026-12-19)

- Status: **OPEN**, unclaimed; documentation-only follow-up, not a release blocker or a
  claim of implemented/qualified functionality. Claim one task at a time; preserve the
  existing active validation lanes and admission limits. Coordinate the client-facing
  contracts with [CrisperWeaver](https://github.com/CrispStrobe/CrisperWeaver/blob/main/PLAN.md).
- Research boundary: product/behavior review of VoiceStudio at commit
  `24370011211af4dd5b58e3844cb4da656849c999`: [README (AGPL-3.0)](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/README.md),
  [speech service](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/speech-platform.md), [engine guide](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/engines/README.md),
  [performance guide](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/performance.md), [model inventory](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/licensing/model-inventory.md),
  [audio quality](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/audio-quality.md), [dubbing](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/electron-dubbing.md),
  [transcription](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/electron-transcriptions.md), [dictation](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/features/dictation.md),
  [activity](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/api-activity.md), [agent integration](https://github.com/debpalash/VoiceStudio/blob/24370011211af4dd5b58e3844cb4da656849c999/docs/mcp.md). These are
  **documented capabilities**, not independently executed or compared benchmarks.
  No VoiceStudio source, pseudocode, API schema, prompts, tables, fixtures, installers,
  screenshots, UI assets, models, reference voices, tests or code may be transplanted.
  The implementation team should work from these independently written functional
  requirements, our own runtime/contracts and separately verified original upstream
  permissive sources; record that provenance in each change. Review licenses of code,
  transitives, weights, codec/tokenizer, training/demo assets and voice rights separately
  at exact revisions; no AGPL/GPL/NC or unverified artifact in the production path.
  Keep restricted/optional research strictly segregated under existing policy. Default
  OmniVoice weights, for example, are NC in the current inventory; do not make those
  a newly automatic or commercial-safe default. No new emotion recognition, biometric
  identification, or inferred speaker affect. Preserve all existing consent, disclosure,
  watermarking and content-credential safeguards under the EU AI Act guardrail above.
- Strategic delta: VoiceStudio presents a product around multiple engines and isolated
  runtimes. CrispASR already provides a much broader native C++/ggml speech engine,
  auto-resolution, ASR/TTS/translation/diarization/alignment/separation, a C ABI, bindings,
  streaming, and OpenAI-style HTTP. Do **not** rebuild its Python/Electron engine stack.
  The opportunity is to make the existing primitives genuinely discoverable, predictable,
  and composable for a local studio. Keep editor/project/queue/shortcut/clipboard/media
  UX in CrisperWeaver; use CrispASR for measured, portable native contracts.

- [x] **CRVS01 (P0) — Versioned engine and model-bundle suitability contract.** (Shipped in PR #719.)
  Build on `--list-backends-json`, the generated feature matrix, registry lookup/default
  bundle APIs, `--dry-run-resolve`, and existing HTTP model enumeration (not a parallel
  registry). Separate static declarations from local readiness: actual installed/missing
  assets, quantization, expected bundle bytes, verified license/revision state, supported
  languages, real timestamp/streaming kinds, supported speech modes and request-level
  controls/ranges, native sample rate/format, companion files and reference clip constraints.
  Discover without loading a model, downloading, creating GPU contexts, or leaking local
  paths. Distinguish unsupported, unverified, temporarily unavailable and ready; unknown
  values must not be interpreted as zero/no limits. One versioned representation across
  CLI, C ABI/Dart and HTTP, with a compatibility mapping for older clients.
  **DoD:** deterministic schema snapshots; parity with registry/capability flags for
  Whisper/Parakeet, Kokoro, Qwen3-TTS and a restricted multi-file model; malformed bundle,
  missing companion, unsupported step/voice/output control and unknown metadata cases;
  explicit prior license acceptance required for restricted models, no silent network
  call or restricted default. Generated docs and a CrisperWeaver discovery contract signed
  off before changing any automatic recommendation.

- [x] **CRVS02 (P1; DONE on `feat/crvs02-runtime-telemetry`) — Runtime/device truth and resource telemetry.**
  Keep capture at the client edge and reuse existing native sessions and server worker pool.
  Audit `/health`, backend enumeration, `/progress` (currently one shared slot with multiple
  workers), current cancellation/residency and selected GPU/offload diagnostics. Expose bounded
  request/session-specific progress and phase durations (load, input/preprocess, inference,
  postprocess, finalize); report selected vs actually executed device/CPU fallback, measured
  memory where available, model residency, and cancellation/failure reasons. Distinguish
  estimates from measurements; optional local-only performance history keyed by model hash,
  quant, settings, hardware and build, no audio/text/references, secret or file paths retained.
  Explicitly support release of idle resident resources only when safe; no auto-switch to
  larger model, remote inference or CPU fallback after failure without a documented policy.
  **DoD:** fake worker tests cover overlapping requests, isolation, warm/cold timing,
  unavailable device, intentional fallback, cancellation/late result, unload during work,
  bounded retention and privacy; two-worker HTTP test distinguishes per-request progress
  and keeps worker reuse correct. One pinned native CPU and one actual Metal run
  measure cold/warm startup, RTF, peak RSS and first/final event latency; record actual
  GPU compute witness before labeling accelerated. CUDA/Vulkan/ROCm stay unqualified until
  measured. Reuse existing [benchmark discipline](docs/benchmarking.md), not an unbounded
  matrix or extra provider queue.

- [x] **CRVS03 (P0; DONE on `feat/crvs03-timing-contract`) — Honest timing and dictation result contracts.**
  Audit existing word/segment/character alignment, reusable VAD boundaries, native timestamp
  modes, `--stream-json`/C ABI streams and postprocessing against consumer needs. Expose the
  actual timing origin (native alignment, qualified external aligner, approximate/unknown
  or absent) and word/segment support with clear validation state. Preserve source-coordinate
  monotonic sample/time offsets across clips, VAD and resumed chunks; never promote an
  inferred whole-clip interval into validated word/segment timing. A timed export can
  reject unsupported/invalid intervals while plain text remains available. Keep raw ASR
  text and timestamps separately from normalized/corrected text and any translated cue;
  distinguish engine hotword/context biasing from optional deterministic postprocessing,
  and distinguish draft updates from committed final utterances/whole-stream summaries.
  Provide stable stream/session IDs, ordinal/final status and bounded checkpoints or
  continuation metadata where native decoding supports it; no implicit cloud fallback or
  model download for a silent decode. App owns vocabulary storage, edits and target insertion.
  **DoD:** golden controls for missing/out-of-range/overlapping/duplicate timings,
  resampling and VAD offsets, clipped/restarted segment boundaries, repeated words,
  repeated final events and late messages; no timed export from fictitious timestamps;
  test alignment and no-timestamps native modes separately. Pin real short EN/DE controls
  with speech/no-speech and repeated utterances and report timestamp accuracy separately
  from text/latency; C ABI, Dart, CLI, HTTP and WebSocket retain backward compatibility.
  Locale punctuation/correction must not mutate raw reference-transcript results or apply
  private vocabulary to remote requests automatically.

- [x] **CRVS04 (P1; after CRVS01, CRVS03) — Reusable cue-duration and reference-quality primitives.** (Core `crispasr.cue_ref.v1` header `src/core/crispasr_cue_ref_quality.h` + Catch2 suite `tests/test-crvs04-crvs05.cpp` landed.)
  Studio workflows need a bounded input reference window and transcript from the *same*
  span, and need to know whether a synthesized cue can fit its allotted duration. Reuse
  existing VAD, native audio DSP, alignment, reference-conditioning cache and TTS
  controls. Build an engine-independent analysis contract for clear speech intervals,
  silence/clipping/invalid samples and speech coverage (advisory, no emotion, identity,
  inferred speaker traits or voice similarity scoring in this lane), and reference limits
  per model. Never trim a reference without an explicit returned span and invalidate
  text that matched a different span; require existing rights before reference conditioning.
  Report measured cue duration, requested window, signed duration error, actual rate and
  overflow/fit status. Only offer bounded, explicitly chosen speed/duration control where
  the backend supports it; no silent truncation/stretching or fake successful cue.
  Delegate timeline assembly, per-cue versions and retries to the client or VT03's already
  planned bounded verifier; share VT02/VT05 signal checks and cache isolation instead of
  duplicating scoring/join logic.
  **DoD:** synthetic audio cases for silence, clipped/non-finite signal, short/overlong
  refs, window/transcript mismatch, zero/overflow durations and canceled attempts; no
  reference/consent leakage, no modification of existing source media; pinned rights-cleared
  short EN/DE synthesis on two capable native backends with measured duration, timing error,
  intelligibility and signal receipts. Unsupported duration control returns an honest
  capability/status result; no generic guarantee of naturalness or perfect lip sync.

- [x] **CRVS05 (P1; after CRVS01, coordinate VT05) — Edit-ready sample-format path.** (Core `src/core/crispasr_wav_format.h` + CLI `--wav-format <pcm16|pcm24|f32>` preserving `pcm16` default + Catch2 suite `tests/test-crvs04-crvs05.cpp` landed.)
  Existing native float samples and HTTP raw `f32` output are the starting point; current
  documented RIFF WAV response is PCM16. Audit CLI, server, streaming and C ABI/Dart
  transport/output bottlenecks and add opt-in 24-bit PCM RIFF and 32-bit IEEE float WAV
  when genuinely supported. Keep precision, sample rate/channel layout, model quantization,
  model sampling effort and DSP mastering independent. Quantization/processing must not
  pretend to restore information lost earlier. Provide exact actual format and bounded
  byte-count estimate, optional deterministic peak/clipping/silence/finite-sample diagnostics,
  no content logging, and leave existing output defaults unchanged. Preserve provenance
  marking when exporting: apply current marking/verification policy to final delivered
  audio, never bypass clone authorization, disclaimer or watermark by switching precision.
  **DoD:** byte/RIFF parser controls for 16/24-bit and float, signed extremes, sample-rate
  and channel preservation, partial write/cancel/final length/overflow, matching saved
  bytes and reported metadata, valid legacy output and independent decoder round-trip;
  actual native synthesis verifies optional precisions and final provenance. Report
  precision ceiling if a backend only produces lower precision. Streaming preview format
  stays distinct and cannot promise a high-precision final without proof.

- [x] **CRVS06 (P2; after CRVS01–03) — Native local-service and agent integration contract.** (Core `crispasr.mcp.v1` contract header `src/core/crispasr_mcp_contract.h` + Catch2 suite `tests/test-crvs06-mcp-contract.cpp` landed.)
  Add a small optional, independent MCP adapter only after auditing existing first-party
  integration surfaces; prefer composition over new dependencies. Reuse current HTTP file
  transcription, C/session/WS streaming, TTS, translation, health and discovery. An external
  editor/agent owns capture and output delivery; a remote engine must never activate the
  client's microphone, clipboard or keyboard. Offer explicit file transcription, text
  synthesis and optionally translation tools with model/license/capability preflight,
  cancellation, bounded payloads and truthful results; preserve existing OpenAI-compatible
  routes. Use public MCP protocol documentation (implement or choose permissive dependency),
  not VoiceStudio's tooling/interface definitions. Keep service loopback-first, no
  credential/path/content logging, require explicit opt-in for remote service with
  authentication and protected transport, no automatic cloud delegation. Any cloned-voice
  operation continues to require the existing consent/provenance checks; no privileged
  file access inferred from agent calls.
  **DoD:** standalone client contract tests for discovery, file/stream final reconciliation,
  missing model/unsupported flags, rejected untrusted remote request and cancellation;
  exercise one local native real ASR/TTS pair and record cold/warm timings. Demonstrate
  existing CLI/C ABI/HTTP/WS clients still work and the default binary remains native with
  no new Python/LGPL/GPL/AGPL/NC runtime dependency. CrisperWeaver keeps project/history,
  editor integration, file picking and microphone authorization.

- [x] **CRVS07 (P2; standalone desk audit) — Gap-only upstream model shortlist.** (Desk audit landed in `docs/crvs07-upstream-model-shortlist.md`; single gated candidate **KittenTTS Nano 0.8** Apache-2.0 audited in `docs/crvs07-kittentts-nano-audit.md`, converted & natively verified in `src/kokoro.cpp`, published at `cstr/kitten-tts-nano-0.8-GGUF`, and registered in `src/crispasr_model_registry.cpp`.)
  The comparator catalog already overlaps our OmniVoice, CosyVoice3, Supertonic,
  MOSS v1.5, dots, Confucius4, VoxCPM2 and broad ASR families. Check actual registry
  and in-flight work before filing any port. Triage tiny fixed-voice KittenTTS,
  unrepresented Ming-TTS and GPT-SoVITS candidates, and optionally MOSS-SoundEffect
  as a separate non-speech lane; treat IndexTTS updates as part of the existing TTS
  roadmap and its explicit no-emotion-inference guardrail, not a duplicate task.
  Names here are leads only, **not** license, availability or compatibility approvals.
  **DoD:** use original upstream papers/config/model cards and independently reviewed
  license texts (no comparator wrappers or conversion recipes); tabulate exact
  checkpoint/code/tokenizer/codec/voice rights, existing native implementation, expected
  footprint, platform, use-case and parity fixture feasibility. Reject restricted or
  unverified production candidates; propose at most one scoped native GGUF port with
  pinned F16 oracle, then separately approved quantization/real runtime qualification.
  No automatic downloads, model registration, broad backend sweep or new dependency
  before that gate.

### Experiment — isolated `burn-gguf` single-lane benchmark (2026-12-19)

- **Scope**: Strictly isolated, non-shipping R&D spike evaluating `boondocklabs/burn-gguf` (Burn + CubeCL packed-GGUF inference & LoRA training) against our `ggml` runtime on **one easy, pure-transformer AR lane** that matches `burn-gguf`'s existing Llama/Qwen3 GGUF loaders (e.g., `Orpheus` Llama AR token generation or `Qwen3-TTS` / `Qwen3-ASR` AR backbone). No changes to `libcrispasr`, C ABI, or shipping `ggml` backends.
- **What to measure** (Linux CUDA + macOS Metal/Vulkan, plus optional macOS `ane` probe):
  - Numerical parity vs `ggml` (first-token logits cosine/max-abs + greedy token IDs on the same `Q4_K`/`Q8_0` GGUF).
  - Prefill/decode throughput, VRAM/RSS, binary size, and Rust/CubeCL compile time.
  - Feasibility of GGUF-native LoRA adapter training (`gguf-train`, CUDA) for a small domain/voice adapter.
- **Decision gate**: Only revisit broader Burn/Rust graph porting if the spike shows a clear win not already covered by `ggml` (including upstream `ggml-webgpu` for browser GPU).

### Cohere backend selection in CLI help

- [x] `fix/cli-cohere-backend-help` (2026-12-27) — both `-h` and `--help`
  distinguish `cohere` from `cohere_v2` on the `--backend` line and point to
  `--list-backends`. The text and JSON backend lists stayed byte-identical.

### Cohere v2 word timestamps across omitted speech

- `fix/cohere-v2-intra-word-gaps` (2026-12-26) realigns a word whose CTC
  labels straddle a single long gap, using the existing encoder output.
  Nano and 2B Q8_0 on CPU kept identical word times on 28 unmodified
  FLEURS clips in both timestamp modes.

### Cohere v2 word timestamps on short chunks

- `fix/cohere-v2-ctc-timestamps` (2026-12-18) splits CTC frames only when
  labels and repeats need more steps. Nano Q8_0 on CPU recovered word times
  on four sped-up versions of `samples/paraformer_zh.wav` in both timestamp
  modes. All 38 single-clip controls kept identical times.

### NOW — explicitly requested single Kaggle CUDA v3 retry

- Existing ASR owner. User requested one more GPU attempt after version2
  remained QUEUED for almost8h. Fresh account snapshot:0running,1queued,
  0unknown among30 recent sessions; about15GPUh remaining,0reserved.
  Save version2 logs/files before push. Same provider slug, VERSION/output
  namespace v3 only; same pinned e361 runtime/model/two clips/gates. No
  selector/device fishing, model matrix, publication or CPU-job retry.
  Public metadata lacks session ID required by cancellation endpoint, web
  metadata access403; no cancellation was sent to an unverified ID. Existing
  version2 cancellation is UNCONFIRMED; requested one retry fits2-session cap.

- Version3 acceptedONCE at source2e1009d4f, finalpure12/12/privacy5/5PASS.
  Version-specific14:08:55UTC readback: v2QUEUED andv3QUEUED/failure-null;
  pulledv3SHA8da3f856...exactmatch. No CUDA execution proof. Prior2 is not
  confirmed cancelled; no further submit/selector/account change.
  [Actual protocol/state](docs/validation/whisper-cuda-qualification-20261203.md).

### NOW — #615 actual CTest-summary repair / Linux artifact audit

- Existing ASR owner, branch `validate/server-cpu-release-20261204-r2`.
  Run47284854658 at c0f125b7b built CPU CLI and passed actual #617 CTest1/1,
  then wrapper rejected new CTest summary `100% tests passed out of 1`.
  HTTP/model cases UNRUN. Preserve failure/artifact15819367591; repair only
  demonstrated summary-parser defect, add rejecting controls, one corrected
  exact-source acceptance dispatch. No package rebuild:47284943826 PASSED,
  artifact15816454815 ready for actual static/loader/notice audit. No models
  or heavy build locally; GPU remains separate pending scope.

- Parser repair sourcef0b18d9f1 pushed normally; corrected acceptance
  [47345251383](https://github.com/CrispStrobe/CrispASR/actions/runs/47345251383)
  dispatchedONCE/QUEUED. Final pure11/11/privacy5/5PASS, no runtime proof yet.
  Linux candidate artifact15816454815 auditedPASS:7ELF closure/$ORIGIN,
  GLIBC<=2.35, notices exactsource, CLIversion/help and quantizer usage start.
  No model inference, package rebuild or publication.
  [Terminal results, hashes and limits](docs/validation/cpu-release-preparation-20261204.md).

### NOW — CPU server cancellation / release preparation (2026-12-04)

- Owner: existing ASR lane, branch `validate/server-cpu-release-20261204`.
  User authorized targeted #615 CPU acceptance and release preparation.
  Reuse existing cancellation implementation; qualify actual HTTP disconnect,
  long-form boundary, skipped diarization and subsequent worker reuse with
  pinned Parakeet/Sortformer inputs on one GitHub CPU job. Internal Parakeet
  decode is one server slice: no instantaneous/backend-internal stop claim.
  Heavy CPU queue empty at admission. No local native/model build; preserve
  user.slice5GiB/1GiB reserve. No new models or performance matrix.
  Refresh draft v0.8.56 packaging/readiness from code and existing evidence;
  no version bump/tag/publication. Existing Kaggle version2 stays queued;
  no duplicate GPU attempt. Claim precedes acceptance-script changes.

- Exact source `c0f125b7b7fa05d2af2cc65b81c02a1d5da7ac38` pushed normally.
  CPU acceptance47284854658 and Linux-only empty-tag packaging47284943826
  dispatchedONCE, queued/no allocated runner or steps at readback. Pure8/8,
  privacy5/5, syntax/diffPASS; native/HTTP/#617/package proof remainsUNRUN.
  Follow-up: Linux job144879249004 now running Build after checkout/depsPASS;
  no package artifact yet. CPU HTTP job stillQUEUED/steps[]. Fresh Kagglev2
  read07:04UTC stillQUEUED/failure-null; no new run or unchanged controls.
  [Actual scope, source hashes and remaining gates](docs/validation/cpu-release-preparation-20261204.md).

### NOW — bounded Whisper CUDA qualification (2026-12-03)

- The pinned Colab T4 run passed both clips' CUDA logits, CLI, and Python
  Session checks. [Acceptance receipt](docs/validation/whisper-cuda-qualification-20261203.md#december-5-colab-t4-acceptance).

- Owner: existing ASR lane. User requested testing per sibling Kaggle guide.
  Prepare one legitimate native CUDA test of merged e361fa2b7 using the existing
  pinned F16 model and JFK/Korean original-reference fixtures. No conversion,
  quantization, benchmark matrix or publication. Keep the existing CPU gates.
  Require actual GPU compute evidence separately for logits, CLI and Session.
  Existing old GPU array audit is a separate queued control, not runtime proof.
  Final source/guard/witness controls12/12 PASS retained, not rerun. Native
  CUDA kernelv1 was submittedONCE; December4 statusCANCEL_ACKNOWLEDGED with
  null failure message. Preserved version1 log0bytes/output0files; execution
  and cancellation reason unknown. CUDA runtime remainsUNPROVEN. Need actual
  provider cancellation cause/execution evidence before repair; no unchanged
  retry, duplicate run, watcher or publication.
  December4 renewed user request: fresh30-session snapshot terminal, no
  running/queued/unknown and~15h quota remaining admitsONE version2 attempt.
  Only VERSION/output namespace changes, same pinned runtime/model/gates.
  Version2 ACCEPTED at sourceaae4d3c82; readbackQUEUED/failure-null, uploaded
  SHAb2453b99...exactmatch. New version pure12/12/privacy5/5PASS; CUDA pending.
  [Protocol/actual state](docs/validation/whisper-cuda-qualification-20261203.md).

### Whisper audio-padding repair — CPU pass, PR625 draft validation pending

- Owner: existing ASR lane; [draft PR625](https://github.com/CrispStrobe/CrispASR/pull/625).
  Four logical K/V lengths now exclude unmasked
  physical padding while retaining padded storage/offsets and FA defaults.
  Producer47101165606 and consumer47102800791 at d74094353 pass both clips'
  logits/CLI/Session; CPU operator run47118018328 passes2/2 tests. See
  [source, evidence and remaining scope](docs/validation/whisper-audio-padding-20261203.md).
  Minimal review branch is based on current main892936099; qualified runtime
  files/ggml pin and operator source hashes match. Normal exact-head PR CI,
  GPU/Metal/performance and publication remain unproven/held.

- Historical first converter-repair attempt (superseded by the padding result):
  frozen source6486d6f8 on
  `qualify/623-precision-20261203` and use the exact two-clip
  [requalification plan](docs/validation/thewhisper-623-requalification-plan.md).
  User approved the explicit two-phase queue exception. Producer47048610521,
  job144054539821, source6486d6f8, PASSED with complete artifact15693267104.
  Independent reference/manifest/EOS audit passed; new model8f2db078...13383d3,
  declared1624575106bytes. Actualnewbias samplematches1280sourceF32valuesexactly.
  Same-head consumer47057549713/job144084624777 completedFAILURE: English
  logits/CLI/SessionPASS; KoreanlogitsFAIL, KoreanCLI/SessionUNRUN. Preserve
  that failed source648 control alongside the later passing padding repair.
  Existing extended47023942208 snapshot has137 jobs:61 success,
  2 active,74 queued (full job inventory; run-level status alone was incomplete).
  Preserve that matrix. The explicit exception covers this producer and its
  conditional same-head consumer; old GPU audit stays separate.

- 2026-12-03 root claim: with provider queues still occupied, perform a bounded
  byte audit of the old converted artifact and one source tensor. Read only
  a capped compressed prefix and the pinned safetensors header/conv1 bias;
  do not download/load a full model or run inference. Establish whether the
  actual candidate bytes exhibit the repaired F32-rounding defect before any
  numerical-cause claim.
  Completed: all1,280 actual conv1-bias values in the old F32-designated payload
  exactly match source rounded through F16, with maximum error0.0001047849655.
  The repaired real NumPy loop preserves original source bytes. Read4.2MB
  archive/74KB source, no full model or runtime. Three parser/comparison controls
  pass; [scoped result](docs/validation/thewhisper-tensor-prefix-20261203.json).
  This proves candidate conversion damage, not the Korean gate's runtime fix.

- 2026-12-03 root claim: source inspection confirms the converter unconditionally
  rounds tensor data to F16 before choosing F32 output. Repaired the cast
  branch; actual-loop IEEE mock baseline2FAIL/2PASS becomes4/4PASS. Existing
  F16 input/output controls pass. CTest/exact-head CI/framework/model conversion
  remain UNRUN. This deterministic serialization defect does not establish a
  fix for the Korean mismatch. Existing GPU audit still QUEUED at04:42:41UTC
  with no failure message; no new model/provider run or re-push. See
  [precision repair](docs/validation/whisper-converter-precision-20261203.md).
- Follow-up actual NumPy1.26.4 component check: official cp312 wheel size/SHA
  verified and extracted into task isolation; no shared environment change or
  compile. The actual converter loop with NumPy reproduces2FAIL/2PASS before
  the repair and4/4PASS after; updated default pure controls also4/4PASS.
  Same four cases, no Torch/model execution. Added an opt-in real NumPy mode;
  full model conversion/qualification and exact-head CI remain UNRUN. Existing
  provider queues prevent another heavy submission; do not duplicate jobs.

- Continue #623's first candidate from docs-only checkpoint `db57a6061`.
  Pin `TheStageAI/thewhisper-large-v3-turbo` revision
  `27cace36991425c1836e6c5bc7ed1010a313c74e`; standard root checkpoint only,
  not TheStageAI's Elastic SDK/engine variants.
- Root owns hosted orchestration; two bounded existing agents own the public
  Whisper logit-probe fixture and pure scale-aware/transcript controls. No
  runtime graph changes or duplicated provider/model runs.
- Local user.slice is above build admission; no local model/build is allowed.
  Existing Actions queued/in-progress lists were empty. Use one bounded hosted
  CPU producer, checkpoint converted bytes/reference before native acceptance,
  then validate exact artifact/source in a separate consumer phase.
- First producer [46963069098](https://github.com/CrispStrobe/CrispASR/actions/runs/46963069098)
  at `086ae5b7550691363cfe7aef9a8a9034955eceaf` failed before model work:
  OpenAI Whisper's isolated setup imports unavailable `pkg_resources`.
  The actual producer script was skipped; no reference/native result exists.
- Repair: a producer-specific build constraint pins setuptools80.9.0 (official
  wheel inspected/verified to contain pkg_resources). Runtime/model/SDK pins,
  build isolation and all numerical/transcript gates remain unchanged.
  Preserve the failed run; move the qualification branch only by normal
  fast-forward after terminal failure and submit one repaired producer.
- Repaired producer [46966980070](https://github.com/CrispStrobe/CrispASR/actions/runs/46966980070),
  job `143770586751`, source `ddce2cabdab81ea4da2df95cdb5c680a4268d7ba`;
  terminal failed before reference inference; no native consumer was submitted.
- Producer46966980070 passed installation and conversion, then failed before
  reference inference because ffmpeg was absent. Its partial converted artifact
  15652912896 is retained, with no COMPLETE marker. Add pinned imageio-ffmpeg0.6.0
  and an early decoder/version preflight; preserve model/converter/gates.
- Decoder-repaired producer [46972536328](https://github.com/CrispStrobe/CrispASR/actions/runs/46972536328),
  job143790929708, frozen source203ef7fead92786672ca11c4941c1b09dbd8bfe9,
  submitted after Pages succeeded and active/queued lists were empty. Await
  its exact result; no duplicate model/provider run. Producer passed; independent
  COMPLETE/manifest/case-logit hash/finite/EOS audit passed (selected evidence
  only, no local model payload). Same-source native consumer46974908702 is
  failed at the Korean logit gate: cosine0.992777336, relativeL2 0.135223685.
  Preserve failed artifact15656803701; no threshold/pin/feature waiver.
- Retained16 pure controls, probe syntax and three decoder mock controls pass.
  Recovered headroom admitted native-artifact acquisition and independent raw
  audit: English logits/CLI/Session PASS; Korean logits FAIL. Korean CLI/Session
  alone remain UNRUN. No model/native execution occurred on the shared host.
- User explicitly requested one GPU kernel with network access after reading
  the sibling Kaggle guide. Prepared self-contained CUDA/stdlib retained-array
  audit in `tools/kaggle/thewhisper-623-logit-audit/`, with direct pinned evidence
  retrieval and the existing credential dataset. No new evidence dataset,
  model, native build or threshold waiver. AST/CPU controls pass; publication
  succeeded: version1 accepted, uploaded script hash93dba311...e3e8c1d verified
  by pull. Initial state QUEUED; actual CUDA report pending. Five privacy checks
  and actual bounded acquisition pass. Preserve the failed Korean result.
- Planned gates: immutable source/model/audio/tokenizer hashes, converted-binary/header
  integrity, same-mel/prefill first-step logits (cosine and scale), decoded-output
  match through CLI and session C ABI. Two public fixtures only; no model/quant
  sweep, GPU/performance claim or registry entry before actual acceptance.

### GPU input preparation — metadata complete, execution unrun (2026-12-02)

- [#610/#613 immutable inputs](docs/validation/gpu-610-613-input-pins.md):
  current VibeVoice Q8_0 and corrected Nemotron Q4_K are pinned by revision,
  byte size and published SHA; both FLEURS text manifests are hashed. No model
  weights/audio were downloaded and exact reporter input identity is incomplete.
- Fresh headroom later admitted one read-only provider-account listing, which
  succeeded. GPU quota/slots/device remain unverified; no GPU run was started.
  Preserve the existing TheWhisper compute submission and actual runtime gates.

### Release/backlog preparation — completed; GPU acceptance blocked (2026-12-02)

- Audited code `fc2547e8609ba66b533eb7bf4aaa2a4f90dd795f`; branch
  `review/status-20261202`. Three bounded subagents completed the release,
  Compact Redux and #623 lanes; root reconciled this plan and assessed GPU
  admission. No duplicate runtime experiments or builds.
- [Current maintenance handoff](docs/maintenance-handoff.md) and
  [release readiness](docs/validation/release-readiness-20261202.md) reconcile
  all 14 open issues and the sole open PR against actual source/comments.
  [v0.8.56 notes](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.56) are ready; VERSION remains
  0.8.55. No bump/tag/publication or issue closure.
- [PR #616 direction](docs/validation/compact-redux-integration-direction.md):
  prefer the existing ggml fork, format/CPU first and separate accelerators;
  serialized type-ID, module compatibility and contributor agreement still
  need resolution. No public reply, workflow approval or merge was sent.
- [#623 triage](docs/validation/issue623-model-triage.md): TheWhisper standard
  checkpoint first; Fourier needs full generation-recipe plumbing and NC
  treatment; Ishiki needs multi-stream/router/fusion orchestration. Exact
  checkpoint support and actual VRAM by quant remain unqualified.
- [GPU acceptance](docs/validation/gpu-acceptance-610-613.md) for #610/#613 is
  prepared but unrun. No local CUDA device; 128 MiB provider-client allowance
  would violate 1 GiB projected headroom at the observed user.slice usage.
  Remote authentication/slots are unverified. No provider job was launched.
- Existing audited source has 11 successful reported workflows. The dated
  queues below are historical: #599 merged/#598 closed; #609 per-request
  setters/reply and #579 Ultra auto-download/local head already exist.
- Keep user.slice <=3.8 GiB before builds, at least1 GiB projected headroom
  under5 GiB and at least12 GiB free fast disk for heavy builds. Preserve all
  runtime, model, sanitizer, feature and performance gates. No new backend,
  model, performance or CI execution is implied by these documentation results.

### Silero VAD v6.3 — now the `--vad` default (2026-11-27)

`-vm silero-v6.3` downloads `ggml-silero-v6.3.0.bin` from cstr/silero-vad-GGUF
(pinned commit). Our conversion is byte-identical to the open ggml-org/whisper-vad#2
upload. Before switching the default (PR #612):
- Re-check the default `--vad-threshold`: upstream says v6.3 is slightly stricter at
  the same threshold.
- Upstream segmentation fixes: #813 ported (test-vad-max-split, legacy gate
  CRISPASR_VAD_LEGACY_MAX_SPLIT); #805 was already in place; #818 (VADIterator) and #806
  (collect_chunks) are in Python helpers we do not port.
- hikari and index-echo pin their own ggml-silero-v6.2.0.bin (sibling file / GGUF key),
  matched to upstream references run with v6.2, so the --vad default does not reach them.
- Threshold and quality: tools/ci-heavy/vad_v63_eval.py (parity vs silero-vad Python,
  recall / false speech / pause splits / parakeet WER for v6.2@0.5 vs v6.3@0.5..0.35).
- Result (heavy-cpu 46049678414, 12 long LibriSpeech files, 72 utterances):
  v6.3@0.5 WER 0.036 vs v6.2@0.5 0.044; post-merge recall 0.980/0.981, false speech
  0.368/0.377. Raw segments: v6.3 cuts less non-speech (0.123 vs 0.154) and splits
  short pauses more often (0.25 s: 8/10 vs 6/10). Lower thresholds buy no WER (0.043).
  Keep threshold 0.5 for v6.3. Source context (CRISPASR_SILERO_SOURCE_CONTEXT=1) brings
  probs to ~1e-3 of Python but changes no product metric; leave it opt-in.
  Switched: default downloads our pinned cstr copy; `-vm silero-v6.2` keeps the old one.
  Could move the URL to ggml-org once
  whisper-vad#2 lands. Small sample, so treat the WER gain as "no regression".

### ASR final checkpoint / handoff (2026-11-18)

- Final user instruction authorizes the normal checkpoint push. See
  [PR #599 ASR handoff](docs/validation/pr599-asr-handoff.md) for the complete
  source/commit list, all19 failed jobs, actual retained checks, SDK byte gap,
  runtime limits and remaining steps. Earlier local-only notes below are dated
  historical constraints superseded for this checkpoint publication.
- Code snapshot `1a3d7f63dc187496774c44cdff4069d74b33b418`; keep PR #599
  draft and #598 open. Required current-head CI remains unrun; checkpoint uses
  `[skip ci]` to preserve the instruction to stop new execution. No merge or
  runtime-success claim. Stop after publishing and reporting the checkpoint.

### PR #599 Python ASan launch ordering — local only, cycle 181 (2026-11-18)

- Retained ASan logs fail before ctypes C ABI assertions because the runtime
  is not first in the loader list. For the three affected tests on Linux/GCC
  ASan only, preload the runtime located by the actual C++ compiler. Missing
  runtime is a configuration failure; native test launch settings and other
  sanitizer configurations are unchanged. Preserve the runtime before adding
  the quantizer's fault injector instead of overwriting `LD_PRELOAD`.
- Pure controls pass five mock CMake configurations and three mocked
  quantizer environment cases; the old quantizer environment loses the
  runtime in both nonempty-preload controls. No sanitizer/native backend,
  model or performance execution is claimed. Runtime validation is unrun.
- TSan fails at ctypes dlopen with static TLS allocation failure. That fact
  narrows the startup stage but does not prove a safe remedy. The VAD log
  ends after model loading with a segfault and no fault-site/backtrace.
  Leave both gaps, Conformer parity and the external exact-SDK-byte gap open.

### PR #599 remaining failures — local only, cycle 180 (2026-11-18)

- Exact terminal GCC Debug and Clang Debug amd64 logs each show 20 unit
  failures from absent NumPy; the local prerequisite repair remains untested
  on hosted runners. All 19 published failures remain failures.
- ASan reports 832 bytes in eight backend allocations leaked by ArkTTS's
  null/empty-path initialization test. Initialization's default context deleter
  bypassed backend cleanup on early return. Use `arktts_free` as the pending
  context's deleter; successful initialization still releases ownership.
- Single-translation-unit syntax checking passes after this ownership fix;
  no rebuilt ASan test or runtime leak-resolution proof is claimed. Preserve
  the VAD, Conformer and sanitizer-loader gaps, SDK pin/checksum, and draft PR.

### PR #599 CI failure propagation — local only, cycle 179 (2026-11-18)

- Preserve published `82d9daa14823`: terminal checks are 63 pass, 19 fail,
  7 skip. Keep the PR draft and issue #598 open; do not publish these repairs
  while automatic model/performance CI runs remain outside authorization.
- Capture producer and logging statuses before shell assignments overwrite
  them; stop after failed downloads, configure/build/tests or benchmarks.
  Debug failure now prevents both Release and benchmark execution. Successful
  performance commands and baselines remain intact; crashes remain failures.
- Register 14 pure mock shell controls. The frozen script and test passed all
  14 controls after directory guards, with Bash syntax and whitespace checks
  passing. Preserve the failed baseline (10 failures, 2 errors); no controls
  were rerun in cycle 179 and no real build/model/performance run is claimed.
- Compiler jobs also need the NumPy prerequisite demonstrated by their failed
  logs; supply the pinned NumPy and bind CMake to that Python interpreter.
  Hosted validation remains unrun. VAD, Conformer exact-bit parity, sanitizer
  leak/loader failures and the external SDK exact-byte gap remain unresolved.

### PR #599 independent CI repairs — prepared locally, cycle 177 (2026-11-18)

- Preserve published `82d9daa14823` and its passing checks. Existing failed jobs
  have distinct causes: SDK HTTP 404; CLI `getenv`/`atoi` declarations; x86
  AVX-512 build/host mismatch; missing NumPy; ARM Rust signed/unsigned C-char
  buffers. The missing benchmark binary follows failed Debug tests preventing
  the Release build; no benchmark or test gate is waived.
- Local repairs add `<cstdlib>`/qualified CLI calls, use `c_char` for five Rust
  output buffers, supply NumPy to the five legacy CI jobs and bind CMake to that
  Python, and apply the existing AVX2/FMA baseline to x86 low-perf CI too.
- Installed unsigned-char ARM target metadata check reproduces all 11 Rust
  type errors before the buffer fix and passes after. CLI adapter syntax passes.
  Neither is Windows/ARM Linux runtime or CUDA proof. Remaining x86 faulting
  controls require hosted verification before claiming resolution.
- The x86 ISA candidate is confined to the low-perf CI invocation: its actual
  job reports compiled AVX512F and host missing AVX512F, alongside SIGILL.
  Product ISA defaults, benchmark code/baselines, test gates and crash failures
  remain unchanged. This candidate is unqualified until actual supported-host
  verification; a flag edit is not a test/performance pass.
- Keep this repair local: publishing would automatically rerun model/perf CI,
  which is outside this cycle's authorization. SDK pin/checksum stay unchanged;
  PR #599 remains draft and #598 stays open.

### Issue #598 CUDA SSM convolution fallback — ASR owner (2026-11-18)

- Claimed in `fix/598-ssm-cuda-fallback`, based on PR #590 merge
  `3b3dae4817b4ef0dded9dde8f4713178833de8d1`. PR #590 head `534e4703c3a5`
  completed 56 passing / 4 skipped exact-head checks; #589 is closed.
- Reject unsupported convolution widths in CUDA capability detection so the
  scheduler sends K=8/16/31 to CPU. Add model-free scheduling and numerical
  fallback coverage, plus optional real-CUDA coverage where hardware exists.
- Shared-host memory limit is 5 GiB; preserve 1 GiB headroom and use hosted CI
  for heavy builds. No CUDA runtime result is claimed before an actual run.
- Local standalone test linked to retained CPU ggml libraries: all 132 real
  scheduler/scalar-oracle cases pass; the legacy capability control fails.
  Two source-contract checks bind the tested predicate to the actual CUDA
  supports-op branch and kernel dispatch widths. Optional CUDA operator and
  xASR Q8_0 session/JFK tests are registered only in CUDA builds and skip without
  hardware/model. CUDA execution and the Windows reporter setup remain unrun.
- PR #599 initial head `ac960b57faf8` exposed a pre-existing CI concurrency
  collision: both CI workflows used the same display name/key, canceling the
  required application CI. Use the distinct literal prefixes documented in
  those workflows so the ordinary ggml-bump and application checks both run.
- Wider CI also exposed missing standard declarations for `getenv`/`atoi` in
  the legacy llama graph header on MinGW/Clang. Include `<cstdlib>` and qualify
  those calls. The unit job separately failed before compilation on HTTP 404
  fetching the unchanged pinned ONNX SDK; preserve checksum and coverage gates.
- Final-head MinGW/Clang progressed past that header and found a separate
  missing `strtol` declaration in `llama-vocab.cpp`; include `<cstdlib>` and
  qualify `std::strtol`. No tokenizer behavior changes.
- SDK route diagnosis: the exact v1.30.0 Linux x64 asset, release API, tag ref
  and raw tag source return HTTP 404, including HTTP/1.1 and direct resolved API
  routing. No redirect or local proxy explains it; a public ggml API control
  succeeds. No verified alternate SDK bytes were obtained. Keep the existing
  downloader/version/checksum and unit coverage unchanged; PR #599 stays draft.

### Issue #589 disclosure quality — exact CUDA pack gate accepted (2026-11-15)

- Acceptance follow-up measured on `85f026d31`: general row-max centering before
  the F16 relative-position mask cast fixes the matched CPU Canary encoder gate
  (0.99860537 to 0.99997950 against unchanged 0.999); all 41 stage gates pass.
  Both ordinary/staged encoders match exactly. The existing front-end reference
  comparisons use prefixes where lengths differ; this does not claim full
  shape equivalence or reproduce the original GitHub GCC15 runner.
- Shared FastConformer changes Parakeet too. A newly built runtime genuinely
  revalidates the exact Q4_K CUDA roundtrip: six fresh arms, all eleven raw WERs
  0.0 against unchanged 0.25, both speaker deltas 0.3631222248 against 0.02.
  All 103 retained files, 17 runtime members, source/scorer/pack bindings,
  commands and 27 resource admissions pass independent saved-output checks.
  [Changed-runtime receipt](docs/vibevoice/centered-mask-quality-roundtrip-2026-11-16.json).
  PR #590 stays draft pending ordinary CI/review on the publication head.
  The earlier measured-source result below is preserved separately.

- Clean base `9ddae4590`; isolated `quality/issue589-disclosure-20261115`.
  Supersedes the diagnostic park. Exact Q4_K pack SHA-256
  `ff68a234c5a1069e379e4d3fdbf29bb07ec4981d0ad8841bb19bc442991413f3`.
- The original 3/7 WER failure was reproduced byte-for-byte. Product source
  `4fdea66e3` fixes base-TTS diffusion noise cadence from speech frame 1 by
  consuming both upstream CFG rows; frame zero remains unchanged.
- The exact Q4_K CUDA roundtrip now genuinely passes: all six freshly synthesized
  arms and all eleven raw ASR transcripts have WER 0.0 against unchanged 0.25.
  Both speaker deltas are 0.3631222248 against unchanged 0.02. One hundred
  retained files, the exact pack/source, all 17 runtime members, and six linked
  binary manifests passed the independent audit. No baseline was substituted.
  [Measured quality receipt](docs/vibevoice/base-cfg-quality-roundtrip-2026-11-15.json).
- This accepts one synthetic-reference 7B Q4_K CUDA pack. Original Mac/config
  provenance, Metal, physical Vulkan, and broad 1.5B/7B two-speaker acceptance
  remain unproved. PR #590 remains draft for remaining acceptance review; no
  merge, full CI dispatch, or work on independent #592/#593 lanes is included.

Historical diagnostic chronology follows. Its pending-quality statements record
the earlier stage; the measured roundtrip above supersedes those pending states.

- Accepted diagnostic run `crispasr-589-quality-stage-v1`, version 1, first
  reproduces source `0f6c4853` and the original CUDA settings, then builds
  diagnostic source `dd362a822` for raw prefill blocks and first-frame replay.
  The exact model dataset is ready; the worker must hash the mounted pack before
  inference. The old unconfirmed CPU submission was not repeated.
- Original upstream model config is unavailable (model repository returns 404;
  the pinned GGUF repository contains no config JSON). Exposed decoder metadata
  matches the pinned blueprint dimensions and RoPE; original conversion-config
  provenance remains unproved. No candidate speech-quality gain is established.
- The exact head is 2.493 GiB in F32, beyond the retained full-head prototype's
  unchanged 2 GiB cap. Explicit layerwise replay now bounds each actual upstream
  module group to 768 MiB. Tiny full/layerwise payloads and seven boundaries are
  exact, with repeated-call, size/shape and partial-load cleanup controls. This
  prepares reuse of the one hosted capture; real 7B replay remains unmeasured.
- Fresh Tesla T4 reproduction matches the original failing WAV byte-for-byte:
  raw transcript `ET-2 is generated by artificial intelligence.`, WER 3/7
  against unchanged 0.25. Actual 7B capture now retains 123 finite payloads,
  including all 28 raw prefill blocks and frame-zero diffusion stages.
  The wrapper failed only during a shallow-clone metadata diff after capture;
  repaired provenance leaves the unrecorded shared-library hash explicitly null.
  [Receipt](docs/vibevoice/native-capture-2026-11-15.json).
- CPU replay completed all three stages on the exact pack and all 123 retained
  operands: F32 prefill 181.3 s, matched-F16-KV prefill 168.9 s, layerwise head
  119.0 s. All 183 raw reference output hashes independently verify. The CPU
  launch/input refusals and exact fixes remain in the private recovery history.
- Effective prompt embeddings are bit-exact (39 Q4_K rows, 559,104 bytes).
  First measured divergence is block 0: F16-KV relative L2 0.0145115 / max
  absolute 0.0361243; final hidden relative L2 0.0478428. F32-KV controls show
  similar differences. Injected-native-condition head final latent cosine is
  0.99999997565 / max absolute 0.00096416. No audible cause or quality fix yet.
  [Actual replay receipt](docs/vibevoice/retained-7b-replay-2026-11-15.json),
  [input receipt](docs/vibevoice/retained-embedding-control-2026-11-15.json),
  [CPU facility receipt](docs/vibevoice/retained-cpu-facility-2026-11-15.json).
- Prepared one bounded block-zero CPU control separating Q4_K MMQ DS4 activation
  conversion from Q/probability F16 rounding. Pinned CUDA source uses MMQ on T4
  and ignores the flash precision setter; no setter-only runtime patch applied.
  CPU version 4 passed the strict retained F16-KV baseline SHA and independent
  scalar/batched integer-dot controls. MMQ-only reduces native block0 relative
  L2 from 0.0145115 to 0.00596052; MMQ + F16 Q/probability gives 0.00521310.
  F16 Q/probability alone remains 0.0145135. Residual is not an audible cause.
  [First control receipt](docs/vibevoice/block0-ds4-control-2026-11-15.json).
- Source refinement: Turing MMQ rounds learned d/dmin times six-bit scales
  inside half2 before dot-product scaling; the first control retained F32
  products. Added separate Turing controls with adversarial subscale rounding
  and scalar integer-dot/FMA checks, preserving the earlier algebra modes.
  CPU version5 passes the strict baseline and adversarial scalar controls.
  Turing subscale controls give relativeL2 0.00480130, adding F16Q/probability
  0.00480109. Algebra expansion ends at this approximately0.48% residual
  CPU/CUDA reference gap, with no audible-cause attribution.
  [Turing receipt](docs/vibevoice/block0-turing-control-2026-11-15.json).
  The >22 GiB cgroup guard and 1800-second bound remain unchanged. No GPU rerun.
- Product candidate: base-TTS consumes both CFG noise rows before retaining
  the positive row, matching upstream and advancing the persistent generator
  correctly from speech frame1. ASR and streaming paths remain unchanged.
  Production-C++ regression fails before the fix (frame1 maxAbs3.65448), then
  all3 controls pass; frame0 is byte-identical. Fresh actual retained upstream
  method/Torch2.11 CPU noise-boundary differential agrees through3frames within
  2.3842e-7. This establishes sampling fidelity, not disclosure quality.
  [Noise receipt](docs/vibevoice/base-cfg-noise-control-2026-11-15.json).
  Next is one candidate full original ASR/TTS/speaker roundtrip on exactff68
  weights/settings with unchanged0.25 WER/0.02 speaker-delta gates. PR590 stays
  draft. Candidate source4fdea66e3 is accepted as quality run version2; the
  first bounded startup check at11:09UTC finds it queued with no GPU assignment
  or inference. No duplicate, cancellation, old-source baseline or alternate pack.
- The three-frame production-C++ regression is registered in CTest on Unix
  GNU/Clang configurations. Fresh isolated configure and the exact CTest entry
  pass all3 controls in1.50s, with unchanged runtime/test bytes from candidate
  source4fdea66e3. This test-registration follow-up requires no quality rerun.
  [CTest receipt](docs/vibevoice/base-cfg-ctest-control-2026-11-15.json).

### PR #590 release reconciliation — locally checked Codex (2026-11-14)

- Merge draft `dc49a24` with released main `1c7f6f79e` in isolated
  `fix/590-main-task-guard-reconcile`. Preserve both task guards, CLI early
  rejection, all gated TTS work, converter context lengths and semantic test
  registration. Released v0.8.54 version/package/release bytes remain exact.
- Merged production runtime passes 131 assertions in 17 focused model-free
  cases (task capability, params, semantic weight recovery and generation).
  Six converter tests, seven clone-oracle tests and 26 production CLI task /
  reference / disclosure controls pass. CLI controls exercise both ASR aliases
  rejecting TTS and ASR-to-TTS refusal before voice loading. clang-format 18 and
  whitespace checks pass. No model, GPU, Vulkan, full build or hosted run.

### Issue #589 clone live regression modes — active Codex (2026-11-14)

- Isolated `fix/589-clone-live-modes`: correct the clone live oracle to score
  default disclosure plus request and explicitly opted-in requested-only audio
  separately. Preserve raw transcripts, WER 0.25 and speaker delta >0.02;
  model-free controls cover omissions, extra speech and separate speaker gates.
  Seven model-free tests pass (both sizes, full raw transcript retention,
  missing/repeated disclosure, missing request, unexpected extra phrase, and
  independent speaker failures). Original oracle reproduced false rejection of
  correct disclosure+request at WER 0.63636; corrected fixture passes at WER 0.
  No threshold changes, speech stripping, new attestation gates, model/GPU run,
  or CI addition. Live speech quality still requires a configured model run.

### Issue #589 neutral disclaimer reference lifetime — active Codex (2026-11-14)

- Base `0946e6acd`; isolated `fix/589-disclaimer-voice`. The CLI caches a WAV
  reference and writes it to process environment; its neutral disclaimer call
  therefore reuses the clone voice. Replace that handoff with context-owned
  reference selection, preserve ordinary environment fallback, and explicitly
  neutralize disclaimer requests. Mirror session voice selection without
  changing existing ABI signatures. Acceptance: weight-free production adapter
  and context isolation controls, including clone/neutral/clone sequencing.
  The original adapter fails the explicit-WAV/canonical-env control and the
  neutral-disclosure control. Final 18 weight-free controls pass using the
  production adapter synthesis method, disclaimer composition, runtime setter
  and reference lookup, and session dispatch. They cover path ownership,
  context isolation, external canonical/legacy fallback, clone/neutral/clone,
  per-request reference switches, and preservation of disclosure plus 300ms gap.
  Runtime and adapter translation units pass syntax checks against pinned ggml;
  ASan/UBSan covers the controls. No model rerun, GPU dispatch, disclosure removal
  or threshold changes. Actual post-fix speech quality remains unvalidated.

### Issue #589 semantic encoder legacy-weight recovery — active (2026-11-14)

- Isolated `fix/589-semantic-ffn-recovery`: same quantized weight values and
  identical PCM isolate semantic drift to activation rounding inside quantized
  FFN matmul. F16 weight copies reduce prefix-three relative L2 from 0.20868 to
  0.0000604; F32 copies reduce it to 0.000000424.
- Opt-in base TTS recovery: `CRISPASR_VIBEVOICE_SEMANTIC_F16=1` decodes only
  quantized semantic FFN weights once, with <=1 MiB F32 scratch and model-owned
  F16 buffers. ASR, streaming checkpoints and defaults remain unchanged.
- Local CPU checks: 46 assertions across Q4_0/Q4_K/Q8_0, chunk boundaries,
  independent buffer lifetime and F16 no-op; recovered legacy Q4 codec output
  is byte-identical to the F16-repacked codec, and the old path reproduces the
  original Q4 bytes. The extra F16 weights occupy 603,963,392 bytes (~576 MiB).
- Pending: full-model decoded output and actual GPU quality/memory validation
  before considering a default change.
- This diagnostic uses the 1.5B Q4 codec; reporter 7B Q8 and decoded-output
  acceptance remain separate validation requirements.
### VibeVoice release task guard — locally checked Codex (2026-11-14)

- Base `6ac6a1848`; isolated `fix/v0854-vibevoice-task-guard`. Split checkpoint
  task detection, converter task metadata and model-free tests from draft PR
  #590 at `dc49a24`. Base/realtime TTS encoders no longer grant transcription;
  legacy/current/streaming ASR retains capability. ASR synthesis now reports an
  explicit task error before CLI/server voice lookup or native decoder checks.
- The exact pre-change production source fails both the legacy-TTS capability
  control and ASR synthesis diagnostic controls. The exact changed production
  source passes all 70 assertions in 13 focused cases, including existing
  parameter/null guards, streaming-ASR metadata and synthesis-checkpoint
  non-rejection. Five weight-free converter tests and adapter syntax compilation
  pass. The session C ABI calls the guarded native entry points directly; no
  full session-library build was run. clang-format 18 and whitespace checks pass.
- Broader TTS runtime, cloning, tokenizer, generation-budget and semantic changes
  remain on the draft. No model/full-library build, GPU, hosted job, push,
  version bump or model-quality acceptance is part of this split.

# CrispASR — Current work plan

Updated 2026-11-07. Start with [the maintainer handoff](docs/maintenance-handoff.md).
It contains the completed work, exact evidence, bounded next actions and blockers
needed by a fresh agent; no earlier chat is required. Follow `AGENTS.md` and its
mandatory maintainer-guide instructions before implementation.

**v0.8.51 is published and verified (2026-11-07); v0.8.50 too (lanes R1–R3 complete). Open work: the lanes under NOW (M1 #568 Metal, S1 SCNet follow-ups, V1 optional checks, #577/#579 model work) and the holds.** Claim work by adding owner,
source SHA, missing behavior, acceptance gates and next action under "NOW"
before starting. The full scope of each task (exact runs, inputs, commands and
acceptance) is in [the handoff, "Open tasks"](docs/maintenance-handoff.md#open-tasks--fully-scoped).

## NOW — open lanes, fully scoped (2026-11-03)

### Verified long-form TTS / Twelve-TTS-inspired improvements (2026-12-08)

- Status: OPEN, unclaimed; feature backlog, not a release blocker. Claim one
  task at a time with owner, source SHA and missing evidence before coding.
  Recheck current code and in-flight branches; do not duplicate shipped work.
- References: [Twelve-TTS](https://github.com/heynomads/twelve-tts),
  [MOSS Local v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5),
  [existing GGUFs](https://huggingface.co/cstr/moss-tts-local-v1.5-GGUF),
  [#249](https://github.com/CrispStrobe/CrispASR/issues/249),
  [TTS guide](docs/tts.md). Existing native MOSS Local inference, codec,
  authorized reference-WAV cloning and sentence/clause chunking are the
  starting point. Extend common TTS orchestration, not a redundant Twelve
  backend. No Python/PyTorch or network service in the production runtime.

- [x] **VT01 — Source/license audit and baseline.** (Audit, license separation, and fixed EN/DE corpus landed in `docs/vt01-verified-tts-audit.md`.) Pin Twelve source revision,
  MOSS/codec model revisions, checkpoint and asset hashes; inventory required
  versus optional dependencies, individual licenses and voice/data rights.
  Inspect existing segmenter, sampler, C ABI, server, ASR and speaker
  embedding APIs. Record a small fixed EN/DE corpus (numbers, negation,
  repeated words, punctuation, multi-paragraph text) with rights-cleared
  synthetic/authorized references, seeds and baseline failures.
  **DoD:** reproducible manifest, commands and CPU/Metal baseline receipt
  with text errors, duration, termination, RTF and peak memory; license
  decisions documented. No GPL/NC production dependencies; no claim that
  a weight license grants voice/personality rights.

- [x] **VT02 — Native text/audio quality scorer (after VT01).** (Core `crispasr.tts_verify.v1` scorer landed in `src/core/crispasr_tts_verifier.h` + Catch2 golden suite `tests/test-vt02-vt03-verified-tts.cpp`.) Reuse native
  ASR and the existing audio/resampling layer. Normalize locale-aware
  spoken text without masking numbers, negations or omissions; report
  WER/CER, substitutions, insertions/deletions, repetitions, silence,
  duration outliers and termination. Thresholds configurable per language;
  ASR uncertainty is a diagnostic, not proof of correct/incorrect speech.
  **DoD:** model-free golden tests for each error class, Unicode, empty
  output and uncertain ASR; pinned real ASR controls with accepted and
  rejected clips; stable per-segment machine-readable diagnostics.

- [x] **VT03 — Bounded verified synthesis and retries (after VT02).** (Core opt-in bounded retry policy & deterministic seed derivation landed in `src/core/crispasr_tts_verifier.h` + fake-backend suite `tests/test-vt02-vt03-verified-tts.cpp`.) Reuse
  existing sentence/clause splitting and TTS sessions. Add opt-in common
  policy for bounded per-segment attempts, deterministic seed derivation,
  token/time limits, cancellation, ranking and explicit fail/partial-output
  semantics. Do not silently accept the last failed candidate or alter
  unverified-mode defaults. Reuse models/reference tokens where possible;
  provide a sequential/low-memory execution mode.
  **DoD:** fake-backend tests cover success, retry, exhaustion, cancellation,
  missing ASR, concurrency and no leaked contexts; real MOSS Local plus
  one unrelated native TTS backend demonstrate failure detection and recovery.
  Expose CLI and common session/C ABI options, then HTTP with matching
  semantics; bind through existing wrapper patterns, test ABI autodetection
  separately from CLI, and document unsupported streaming modes.

- [ ] **VT04 — MOSS Local sampling and quantization stability (after VT01;
  independent of VT02–03).** *(Sub-8-bit mixed-precision carve-outs landed in `examples/crispasr-quantize/main.cpp`: boundary blocks `llm.blk.{0,34,35}.*` promoted to Q8_0 and `.attn.v`/`.ffn.down` to Q6_K, opt-out via `CRISPASR_MOSS_LOCAL_QUANT_ALL=1`. Native CPU smoke benchmark on `twelve-demo-voice-q4_k` vs `q8_0` recorded in `docs/vt06-vt07-twelve-moss-audit.md`: exact `T=37` natural EOS match + `2.58 GiB` vs `3.91 GiB` RSS; full multi-paragraph WER/CER & Metal/CUDA runs remain open.)* Compare upstream text/stop-channel sampling,
  EOS/token-budget behavior and reference conditioning against the native
  implementation. Reproduce the documented Q4_K long-form runaway and
  isolate the failing stage; evaluate selective F16/Q8 retention rather
  than treating retries as a numerical fix. Keep current reliable defaults
  until parity and quality are demonstrated.
  **DoD:** pinned upstream reference dumps and native stage comparisons;
  fixed-seed short/long EN/DE controls for F16, Q8_0 and Q4_K/mixed;
  report termination, WER/CER, RTF and peak memory on CPU/Metal; CUDA
  explicitly unqualified until run. Record failures as well as improvements.

- [x] **VT05 — Speaker consistency, reference cache and joins (after VT03).** (Core `crispasr.vt05.v1` speaker comparator, identity-keyed LRU reference cache, and native DSP silence trim / bounded loudness norm / equal-power crossfade joins landed in `src/core/crispasr_vt05_speaker_cache.h` + `tests/test-vt05-speaker-cache.cpp`.)
  Reuse qualified native speaker embeddings (audit TitaNet/ECAPA options);
  compare each generated segment to the authorized reference, calibrate
  similarity with same/different-speaker controls, and keep it optional.
  Cache reference conditioning by model/codec/reference/settings identity;
  isolate requests and invalidate on changes. Use native DSP for bounded
  loudness normalization, silence trimming and click-free joins; apply
  existing disclosure/watermark/provenance handling to final output.
  **DoD:** cache hit/miss and isolation tests; speaker-score false
  accept/reject controls; sample-rate/length/clipping/join tests; real
  multi-paragraph synthesis with drift and resource metrics. Never bypass
  existing cloning authorization or expose reference audio in diagnostics.

- [ ] **VT06 — Twelve demo checkpoint and voice assets (after VT01).** *(F16 parity and fixed-text smoke tests passed on CPU, 2026-12-24: [audit](docs/vt06-vt07-twelve-moss-audit.md). Open: registering the model, which needs the maintainer's approval; the voice presets as attributed references; Q8_0/Q4_K, here and for MOSS-TTS-Local v1.5, after the position-encoding fix.)*
  Audit [demo weights](https://huggingface.co/heynomads/twelve-demo-voice)
  and [voice presets](https://huggingface.co/datasets/heynomads/twelve-voices)
  separately from code (declared Apache-2.0 and CC BY 4.0 respectively;
  verify pinned revisions and provenance). Compare config/tensor schema to
  the existing MOSS Local converter; support sharded safetensors only if
  needed. Convert locally with exact tensor accounting and F16 oracle;
  check Q8/mixed quantization after F16 passes. Import presets as explicit,
  attributed, rights-cleared references, not hardcoded identities.
  **DoD:** reproducible conversion/hash manifest, tokenizer/codec compatibility,
  native F16 parity and fixed-text smoke tests; publish/register only cleared
  artifacts with notices, no automatic download/default switch before
  approval. Unreleased production fine-tune is out of scope.

- [ ] **VT07 — MOSS VoiceGenerator (after VT01; separate model lane).** *(F16 parity, sampling, registration and four voice descriptions passed on CPU, 2026-12-24: [audit](docs/vt06-vt07-twelve-moss-audit.md). Open: Metal samples, feeding a generated voice into cloning, quantized files.)*
  Audit [MOSS-VoiceGenerator](https://huggingface.co/OpenMOSS-Team/MOSS-VoiceGenerator)
  architecture/config and codec compatibility; reuse native MOSS delay
  transformer and codec primitives where actually equivalent. Implement
  converter, text-description conditioning and reference audio generation;
  feed the generated reference into existing authorized cloning workflow.
  **DoD:** pinned license/hash manifest, upstream-to-GGUF tensor accounting,
  stage parity and end-to-end F16 CPU/Metal samples for contrasting
  descriptions; mixed quant only after quality gates. Register model,
  document CLI/C ABI and test architecture-based autodetection; no claim
  of CUDA or description fidelity without measured evidence.

- [ ] **GM01 — Gemma 4 on a GPU (P2).** E2B and E4B are checked on the CPU
  only. **DoD:** `samples/ko-369.wav` and `samples/paraformer_zh.wav` transcribed
  correctly with E2B on Metal or CUDA.

- [ ] **VT08 — Long-form product qualification (after VT03–05).** Fixed
  short and multi-paragraph EN/DE/one additional supported language corpus;
  compare baseline versus verified synthesis, record accepted/rejected
  segments, retries, WER/CER, speaker similarity, duration, RTF and peak
  memory (including a 16 GiB Apple Silicon target). Add opt-in batching
  only after a sequential baseline; verify ordering, bounded memory and
  cancellation. Do not promise universal correctness from ASR agreement.
  **DoD:** model-free CTest/CI tests green, reproducible real-model receipts,
  CLI/HTTP/C ABI regression coverage and documented binding support,
  no changed default quality or disclosure behavior, user-facing examples
  in `docs/tts.md` and limitations/acceptance gaps in the validation receipt.
  Move completed tasks to HISTORY only with commit and evidence links.

### Issue #610 VibeVoice GPU parts — local Apple-silicon Metal check, open (2026-11-24)

- Source: main `3ec6affb3` and later. CPU-proven (truncation, frequency penalty; CI + heavy-cpu green). Not yet run on any GPU: (a) the encoder out-of-memory retry in `run_encoder_stage` (`src/vibevoice.cpp`, halves the 300 s window down to 30 s when the graph cannot be allocated, only on a non-CPU backend and only when `CRISPASR_VIBEVOICE_ENCODER_CHUNK_SECONDS` is unset); (b) session `n_gpu_layers` reaching the loader via `core_gpu_layers::resolve()` (`src/core/gpu_layers.h`).
- Why a Mac: the Kaggle weekly GPU quota is exhausted (2026-11-24). The prepared Kaggle kernel `tools/kaggle/vibevoice-610-gpu/` (local, uncommitted) is the CUDA version of the same check; push it once after the quota resets.
- Feasibility: (b) works on Metal as-is (Metal backend != CPU backend, so the layer split runs). (a) needs a real allocation failure; on unified memory that happens only when one buffer exceeds `maxBufferLength` (logged as `max_buffer_size` / `recommendedMaxWorkingSetSize` at load). A 300 s window needs ~8 GB of encoder activations, so an 8–16 GB Mac should fail cleanly; a 32 GB+ Mac will probably not, and then (a) stays CUDA-only. A Metal pass does not prove the CUDA failure path (`cudaMalloc` failure -> gallocr) — record it as Metal evidence only.
- Build: `cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_METAL=ON && cmake --build build --target crispasr-cli crispasr-lib`. Model `cstr/vibevoice-asr-GGUF` / `vibevoice-asr-q4_k.gguf`. Input: `samples/jfk.wav` tiled to 320 s (16 kHz mono).
- Steps and acceptance:
  1. Record `sysctl hw.memsize` and the Metal `max_buffer_size` line.
  2. Control: `CRISPASR_VIBEVOICE_ENCODER_CHUNK_SECONDS=300 crispasr --backend vibevoice -m <model> -f long320.wav -np -nt -n 300` must FAIL (non-zero or empty). If it succeeds, the Mac cannot reach (a): stop, note it, leave (a) to Kaggle.
  3. Same command without the env var must print `encoder failed (likely out of GPU memory); retrying with a N s window`, exit 0 and contain "ask not what your country".
  4. Unsqueezed `jfk.wav` (11 s) must print no retry line (no false trigger).
  5. Python `Session(model, backend="vibevoice", use_gpu=True, n_gpu_layers=8)` with `CRISPASR_LIB_PATH=build/src/libcrispasr.dylib`: stderr has `vibevoice: layer offload (lm.layers.): gpu=[0,8)`, transcript contains the JFK sentence. Same with `n_gpu_layers=None`: no offload line. `CRISPASR_N_GPU_LAYERS=8` without the argument: offload line (old path still works).
- Done when steps 1–5 are recorded here with the Mac model/RAM and commit; then post a short follow-up on #610 (ask the maintainer first).

### Issue #609 bt2-tts remaining defects — fix on main, reply drafted (2026-11-27)

- Done: 2de2f9ae splits a sentence over the 600-byte TTS chunk cap at a clause boundary (000522: old cut broken in 9/28 runs, clause split 0/28; CI 46000563841, lint 46000568395 green). The other 26 defect classes are the model's, measured in HISTORY 2026-11-27 with `tools/ci-heavy/bt2_609_ab.py`; input-side guidance (write `Monsieur`, spell out elided years, no `[brackets]` around spoken text) is in the bt2-tts row of `docs/tts.md`.
- Reconciled 2026-12-02: the owner reply is already posted on #609. Per-request temperature/top-k/top-p/repetition penalty are implemented in `93cc8f44c`; per-request token limits are implemented in `c12523fdf`. These are completed source fixes, not pending adapter work. The reporter plans a new corpus pass. Remaining name/year/pronunciation/sampling limitations are described in the issue; the retained CPU measurements do not certify GPU behavior. See [release readiness](docs/validation/release-readiness-20261202.md).

### Issue #589 generated semantic feedback — gated implementation Codex (2026-11-14)

- Base `6b98da68a`; isolated `issue589-feedback`. Added upstream's generated
  latent → acoustic decoder → raw PCM semantic encoder → semantic connector,
  summed with the acoustic connector. `CRISPASR_VIBEVOICE_TTS_SEMANTIC_FEEDBACK=1`
  enables this base-model path; default stays off pending decoded speech.
  `CRISPASR_VIBEVOICE_TTS_DUMP` records per-frame PCM, semantic features and both
  connector outputs plus their sum. Realtime feedback is unchanged.
- Causal convolution histories retain `K-stride` inputs; transposed convolution
  histories retain only inputs that can still affect the next output. Each
  synthesis owns fresh histories. Two codec graphs process one frame at a time;
  graph owners release their contexts after evaluation. Real-model state stays
  at 298822 floats, with 3200 PCM samples and 128 semantic features per frame.
- Synthetic production-builder checks pass 120 streaming/full-prefix comparisons
  plus bounded-state assertions, covering depthwise/downsample/transposed
  convolutions, initial short chunks, multi-frame overlap and biases. Disabling
  history capture makes the same regression fail. Syntax, clang-format 18 and
  whitespace checks pass; no full build, GPU, push or hosted dispatch.
- Three real frames: streamed semantic outputs on identical official PCM are
  byte-exact against native prefix evaluation. With the separately investigated
  F16 semantic FFNs, upstream agreement is cosine 0.999999998 and relative L2
  0.0000604 (norm 69.03023 vs 69.03043). Native decoder stream/prefix relative L2
  is 0.000934, reflecting shape-dependent numeric differences; its agreement to
  the upstream decoder is cosine 0.999295 and relative L2 0.03756. Neither these
  intermediates nor the gate alone qualify generated speech or voice cloning.

### Issue #589 base TTS negative CFG history — locally checked Codex (2026-11-14)

- Base `6b98da68a`; isolated `fix/589-negative-history`. Implement the upstream
  default refresh-negative recipe with independent decoder KV history, advancing
  only for diffusion frames from the previous LM input. Keep the old frozen path
  available while decoded speech validation is outstanding. Acceptance: cached
  negative steps against upstream teacher-forced intermediates, independent
  positive history, and decoded speech roundtrip before enabling by default.
- `CRISPASR_VIBEVOICE_TTS_REFRESH_NEGATIVE=1` enables the independent negative
  history; unset/0 preserves the frozen legacy condition. Negative hidden states
  are available as `tts_negative_hidden_<frame>.bin` under the existing dump gate.
  The shared production cached graph passes six teacher-forced states against a
  seeded two-layer Transformers Qwen2 GQA model, including interleaved distinct
  positive history and a later speech-start reset: minimum cosine 0.9999999958,
  maximum relative L2 0.0000915, matched norms. The frozen frame-one control has
  relative L2 1.2514 and fails decisively. The full production translation unit
  compiles/links against the existing CPU ggml build. The optional
  `vibevoice-negative-history-probe` target plus
  `tests/test_vibevoice_negative_history.py` reproduce this without model weights.
  Full-size upstream parity and decoded speech remain outstanding; no GPU run.

### Issue #589 base TTS generation budget — locally checked Codex (2026-11-14)

- Base `683971758`; isolated `fix/589-base-generation-limit`. Removed the
  `3 * text tokens` speech-frame cutoff. Generation now uses
  `min(2 * full prompt tokens, remaining decoder context, explicit positive token cap)`.
  The full processor prompt includes voice-reference frames. This follows
  [upstream generate](https://github.com/vibevoice-community/VibeVoice/blob/952326ddb264062466a888cf32a5b2f4e803e16e/vibevoice/modular/modeling_vibevoice_inference.py#L370)
  (lines 370, 373 and 421), rather than a duration multiplier. New GGUFs preserve
  decoder context metadata; legacy 1.5B/7B defaults remain 65536/32768, matching
  their source configs. Verbose output distinguishes token-budget exhaustion
  from model speech-end/EOS and connector/decoder failures.
- The extracted old 512-token fallback first failed six policy assertions.
  Final weight-free C++ checks pass 15 assertions across two cases under
  ASan/UBSan and via the exact production CMake test registration in an isolated
  harness. Converter tests pass all six cases, including both context lengths.
  The production `vibevoice.cpp` translation unit compiles against the pinned
  ggml headers; only existing ggml deprecation warnings remain. Formatting and
  whitespace checks pass. No full build, model run, push or hosted dispatch.
- This repairs a demonstrated forced cutoff (nine target text tokens stopped
  exactly at 27 frames). It does not establish a fix for near-silence beginning
  earlier in the long 7B synthetic reference; decoded speech remains unqualified.
### Windows UTF-8 GGUF model paths (#592) — locally checked Codex (2026-11-14)

- Base `1c7f6f79e`; isolated `fix/592-windows-utf8-path`. Read the full issue
  and its comments (none). Windows mmap now uses `CreateFileW`; all three fread
  fallback sites use `_wfopen`, with strict UTF-8 to UTF-16 conversion per open
  and both conversion results checked. Linux file access remains unchanged.
- Extracted existing mmap/COW ownership into an internal ggml-independent
  header for focused production-helper tests. Release and ASan/UBSan pass 61
  checks: ASCII, Chinese, accented and supplementary-character paths, binary
  contents, COW preserving disk bytes, missing and empty files. The exact
  production CMake test registration passes isolated CTest (1/1).
- The full loader translation unit compiles for Linux and MinGW x86-64; the
  helper test cross-compiles and links as a Windows executable with warnings
  treated as errors. Windows-only tests cover exact UTF-16 conversion and
  malformed UTF-8 rejection. Windows file I/O and production Session inference
  subsequently passed on ASCII and Unicode paths in [job 133751974059](https://github.com/CrispStrobe/CrispASR/actions/runs/43995971355/job/133751974059);
  #596 merged as `bae18989`. The inference establishes path equivalence, not
  Japanese-language quality.

### Ultra local-head Dart binding — complete Codex (2026-11-13)

- Base `8b7d95403`; isolated `feat/ultra-dart-20261113`. Added the missing
  experimental local-head API with owned UTF-8 text and double-second timings.
  Three native-recorder tests first failed on the absent API; all 44 Dart FFI
  tests now pass through the strict runner and the existing production CTest
  registration in an isolated configuration. Controls cover exact arguments,
  fractional timing, the 120-second limit, int32 thread bounds, empty/null/invalid
  results, malformed UTF-8 cleanup and partial older-library symbols before native
  dispatch. Arena/finally releases inputs and native results on all paths.
  Dart analysis, Dart format, clang-format 18 and whitespace checks pass. An initial
  analyzer run was slow on shared storage; a local analyzer cache completes the
  strict contract in 11 seconds. No model, full-library build, GPU, push or hosted
  dispatch; broader model quality remains unqualified.

### Python SpeakerDB float32 threshold parity — complete Codex (2026-11-13)

- Base `c695da8a0`; isolated `fix/speaker-threshold-float32`. Match now normalizes
  thresholds to the native float32 precision before validation and score
  comparison. Two native boundary matches first failed because Python compared
  against an unrounded double; finite `+/-1e100` also first failed pre-dispatch
  rejection. Native-recorder controls cover both boundaries, scores one float32
  step below threshold, overflow/nonfinite rejection without native dispatch,
  and the largest finite float32 threshold. Both speaker suites pass (18 tests),
  including existing close-during-coercion guards; the related wrapper suite
  passes 19 tests with one optional full-library test skipped. All three exact
  production CTest registrations pass in an isolated CMake configuration.
  clang-format 18, Python compilation and whitespace checks pass. No model,
  full-library build, GPU, push or hosted dispatch; speaker quality was not tested.

### Python speaker-vector transport bounds — complete Codex (2026-11-13)

- Base `c8388400e`; isolated `fix/product-guards-20261113`. TitaNet, SpeakerDB match/enroll and clustering now validate shape and native int32 counts before dtype conversion or contiguous copying. Twelve oversized float32/float64 virtual-view controls first failed against the prior wrappers without allocating large buffers. Both complete native-recorder suites pass (16 tests), including no native dispatch for oversized views, invalid shapes and valid strided/reversed transport. Clustering rejects nonzero rows with zero-dimensional embeddings while preserving zero-row results; both dtype controls first failed before the fix. TitaNet and SpeakerDB recheck lifetime after caller-controlled coercion; five close-during-conversion probes cover all three embedding operations plus threshold conversion and enrollment-name encoding without native dispatch. The related wrapper suite passes 19 tests with one optional full-library test skipped. Existing CI executes both speaker suites; the generic speaker suite is now also registered in CTest. All three production registrations pass in an isolated CMake configuration. clang-format 18, Python compilation and whitespace checks pass. No model, full-library build, GPU, push or hosted dispatch; speaker quality was not tested.

### PCM16 extensible reference WAV — complete Codex (2026-11-13)

- Base `1bf2db151`; isolated `fix/product-small-20261113`. Shared voice-reference
  WAV parsing now accepts Windows extensible PCM16 with bounded cbSize, exact
  PCM subtype GUID, valid-bit/container and block-alignment validation. Three
  valid controls first failed against the old header. The production-header
  Catch2 suite passes 158 assertions under ASan/UBSan and optimized builds,
  covering exact mono/stereo/three-channel samples, odd metadata and extended
  format padding, plus malformed/unsupported format rejection. All five tests
  pass through the existing production CTest registration in an isolated
  configuration. clang-format 18 and whitespace checks pass. No model,
  full-library build, GPU, push or hosted dispatch; model speech quality was
  not tested.

### Ruby microphone cancellation stall — complete Codex (2026-11-13)

- Base `08446098a`; isolated `diag/ruby-mic-close-20261113`. Full-contract repetition reproduced the stall; Ruby/native thread stacks located it at pump cancellation inside a callback, rather than concurrent close. `rb_protect` swallowed `Thread.kill` along with callback exceptions, leaving the pump waiting for more audio. Pausing the callback with `Thread.stop` made the old wrapper stall on the first run. Exception-specific rescue now lets cancellation reach the existing cleanup. The complete native-recorder contract passes 387 assertions, including forced callback cancellation, idle-wait cancellation, ordinary/non-StandardError callback exceptions, callback/external/concurrent close, exactly-once native cleanup and no live chunks; 100 complete program repetitions pass using one tiny fixture. Both kill joins and the subprocess have timeouts. clang-format 18 and whitespace checks pass. No model, full build, GPU, push or hosted dispatch.

### Ultra local-head Ruby binding — complete Codex (2026-11-13)

- Base `309830a48`; isolated `feat/ultra-ruby-20261113`. Added the missing experimental Ruby local-head API with owned UTF-8 text, double-second boundaries and deterministic native cleanup, including Ruby exceptions during result conversion. The native-recorder contract first failed on the missing method; the full strict Ruby contract now passes 379 assertions, covering argument transport, fractional timing, output lifetime, null/empty/invalid-count results, injected conversion exceptions and invalid input. Existing CTest and strict binding runner discover these tests; context guards are synchronized. clang-format 18 and whitespace checks pass. No model, full-library build, GPU, push or hosted job; broader model quality remains unqualified.

### RNNoise native input bounds — complete Codex (2026-11-13)

- Native RNNoise now rejects inputs before allocation when resampling or padding counts cannot fit native frame and buffer limits. A production-source test passes 59 checks under ASan/UBSan and optimized builds, covering exact bounds, simulated 32-bit capacities and small successful inputs; no large buffers are allocated. Actual 32-bit and real-DSP validation were not run.

### Python separation and denoising transport — complete Codex (2026-11-13)

- Base `bd0ded624`; isolated `fix/next-product-20261113`. Stereo separation now validates frame counts before reshape, dtype or contiguity copies; shared mono transport also checks counts before dtype conversion, and RNNoise rejects non-mono input. Corrected Python/Go/Java/C# and public-header RNNoise documentation to its actual 16 kHz input/output contract. The prior separation guard first failed on an oversized virtual view. Three new native-probe tests cover strided/reversed PCM, owned output, errors and oversized float32/float64 views without large allocation. All 19 executable wrapper tests, eight resampling, six audio utility and seven auxiliary PCM tests pass; one optional full-library test skips. Existing CTest/CI discovers the tests. Shared fixture audio symbols are Python-macro-only and absent in the default compiled fixture; The full Java and Ruby wrapper contracts also pass against the shared fixture. Formatting and whitespace checks pass. No model/full build/GPU/hosted job or push. Native RNNoise large-input bounds are handled in the related lane above.

### Standalone VAD binding timestamps — complete Codex (2026-11-13)

- Go and Java now convert legacy native centiseconds to the seconds promised by their interfaces; native-fixture tests cover fractional times, result ownership, empty results and errors. Ruby preserves and documents its existing native-centisecond convention, with fixture coverage. Python VAD ownership and units are handled in the related Python lane. The full model-free Go/Rust wrapper contract passed: 55 Go probes, the Go high-level package compilation, 39 Rust probes and five Rust documentation tests. An earlier run stalled while using the Rust compiler cache; rerunning with `RUSTC_WRAPPER=` completed in 49 seconds.

### Python standalone VAD result transport — complete Codex (2026-11-13)

- Base `0962e73df`; isolated `fix/product-audio-next-20261113`. Legacy standalone VAD boundaries now convert native centiseconds to the documented seconds; dispatcher boundaries retain their existing seconds. Both wrappers use the shared mono transport guard and free returned spans through the exported library allocator on success, empty/error returns and Python conversion exceptions. Three new native-recorder tests first reproduced the 100x timestamp error and allocator mismatch; all six audio utility tests, eight resampling tests and seven auxiliary diarization/PCM tests pass, including reversed PCM, non-mono rejection, positive-count/null rejection and zero/null controls. Existing CTest/CI registrations run the new cases. Python compilation and whitespace checks pass. No model/GPU/full-library build, push or hosted jobs.

### Python auxiliary PCM transport — complete Codex (2026-11-13)

- Base `586eb2b94`; isolated `fix/product-audio-20261113`. Native recording probes reproduced incorrect logical samples from strided language-ID/diarization buffers. Both now use the shared mono transport helper; stereo channels must match in length. Public watermark wrappers also referenced an undefined loader; all three now load the normal library, preserve native loaded-model state, and support strided PCM with in-place embedding copyback and writable/shape validation. All seven focused tests pass, including negative strides, untouched neighboring samples and pre-dispatch rejection; the existing regression workflow executes them. The related Python suite passes 32 tests and 55 subtests, with one pre-existing optional real-GGUF/native-library test skipped. Native recorder tests skip explicitly without a Linux C compiler. Whitespace and Python compilation checks pass. No full-library/model build, GPU or hosted dispatch.

### Quantizer bounded tensor streaming — complete Codex (2026-11-13)

- Base `586eb2b94`; isolated `fix/product-next-20261113`. Newly supported MoE banks previously buffered whole source, F32 and output tensors. Conversion and quantization now stream complete rows with at most 1,048,576 elements per chunk (or one wider row); raw copies use 1 MiB. A 64 MiB synthetic bank now succeeds within startup mappings plus 32 MiB address-space headroom for quantization, F16 casting and copying; the prior executable fails all three controls. All five streaming tests pass, including 22 complete-GGUF byte comparisons against the prior executable across F32/F16/Q8 sources, importance matrices and pointwise convolution reshaping, three independent chunk-concatenation controls, partial final chunks and invalid empty layout rejection. All 14 reporting/input-preservation tests and six I/O tests pass, including 16 injected/device failures and three failures after a successful chunk. All three production CTest registrations pass in an isolated configuration. Formatting and whitespace checks pass. No full-library/model build, GPU, push or CI dispatch; actual 30B execution and speech quality remain unqualified.

### Ultra local-head Java binding — complete Codex (2026-11-13)

- Base `c63d07ce9`; isolated `feat/ultra-binding-next-20261113`. Added the missing experimental Java local-head wrapper with owned UTF-8 text, double-second boundaries and deterministic native cleanup. The new contract first failed on the missing API; all three native-stub execution tests now pass 56 checks across UTF-8 and legacy JNA default encodings, covering argument transport, precision, null/empty/invalid-count cleanup and invalid input. The full strict Java contract passes all seven tests (385 checks), including older-library compatibility and the alignment worker UTF-8 preflight. Existing CTest and strict binding runner discover the new tests. Whitespace checks pass; no model, GPU, full-library build or CI dispatch and no broader model-quality claim.

### Polyphase resampler filter bounds — complete Codex (2026-11-13)

- Base `c63d07ce9`; isolated `fix/audio-audit-20261113`. Two input samples at an extreme header rate reproduced signed filter-length overflow under UBSan; finite extreme beta also produced invalid output. Filter construction now checks wide lengths against a 16,777,216-tap (64 MiB) ceiling and validates filter parameters and Bessel normalization. All 84 focused assertions pass under ASan/UBSan, including standard/coprime rates through 384 kHz, malformed rates, cache recovery and equal-rate identity. Nine accepted-rate waveform comparisons are byte-identical (38,316 bytes), including 44117↔48000 and 383999↔384000 Hz. The default filter permits reduced rate factors through 599186. clang-format 18 and whitespace checks pass. No full-library/model build, GPU, CI dispatch or broader model-quality claim.

### Quantizer output I/O failure propagation — complete Codex (2026-11-13)

- Base `c63d07ce9`; isolated `fix/quant-write-20261113`. Output placeholder, tensor, padding, metadata rewrite, seek, flush and final-close failures now return nonzero before success reporting; input seek errors also propagate. Contexts and streams are released on every writer return. Five actual-CLI tests cover 13 previously failing error cases plus a successful interposer control using disposable GGUFs and `/dev/full`; all preserve input. All 14 existing quantizer tests and eight old/new successful-output byte comparisons pass against the focused production-source build. Linux fault injection is optional in the new CTest entry; the entry passes in a standalone CMake configuration, while a full project configure was not completed. clang-format 18 and whitespace checks pass. No failed-output deletion, full-library build, GPU or hosted dispatch.

### Ultra local-head C# binding — complete Codex (2026-11-13)

- Base `fc6950aca`; isolated `feat/ultra-csharp-interface-20261113`. Added the missing experimental C# local-head wrapper using the existing C ABI, owned UTF-8 text, fractional-second boundaries and deterministic native-result cleanup. Three new managed/native-stub execution tests first failed on the missing method and now pass 29 checks covering transport, precision, null/empty/invalid-count cleanup and invalid input. The full strict C# contract passes all 11 tests (357 checks), including older-library compatibility. The new tests run through the existing CTest and strict binding runner. Whitespace checks pass; no model, GPU, full-library build or CI dispatch and no broader model-quality claim.

### Shared PCM16 WAV chunk traversal — complete Codex (2026-11-13)

- Base `7e11bad81`; isolated `fix/core-audit-20261113`. Shared voice-reference parsing now consumes RIFF odd-byte padding, bounds unsigned non-data chunk traversal to real file bytes and rejects short/truncated formats and invalid rates. All three valid odd JUNK/LIST/fmt controls first failed on the old header. The fixed production-header Catch2 suite passes 89 assertions under ASan/UBSan, preserving stereo averages, partial-frame discard and truncated-data clamps; parallel process controls pass. Portable 64-bit seeks also pass an exact-PCM sparse-file control beyond 2 GiB with only 8 KiB allocated. Registered as a header-only unit target; clang-format 18 and whitespace checks pass. No model, full-library build, GPU or hosted dispatch.

### Ultra local-head Rust binding — complete (2026-11-13)

- Base `7e11bad81`; isolated `feat/rust-ultra-local-head-20261113`. Added the experimental Rust local-head wrapper and sys declarations using the existing C ABI, with owned UTF-8 text, fractional-second boundaries and RAII result cleanup. Three new native-stub execution tests cover transport, precision, null/empty/invalid-count cleanup and invalid input. The complete shared contract passes 54 Go probes, high-level Go compilation, 39 Rust probes and five Rust doc tests. New Rust code is formatted and whitespace checks pass. No model, GPU, full-library build or CI dispatch; broader model acceptance remains open.

### Quantizer input preservation — Codex (2026-11-13)

- Base `e210e7179`; isolated `fix/quantizer-same-file-20261113`. Reject input/output file identity before opening output with truncation, including symlink/hardlink aliases, and reopen input successfully before output creation. Three preservation guards first reproduced source destruction on the prior executable. All 14 actual-quantizer execution tests now pass, including seven new identical/normalized-path, both symlink directions, hardlink, missing-input and distinct-existing-output controls. Exact production quantizer sources compile against the existing ggml-base library; clang-format 18 and whitespace checks pass. No full-library/model build, GPU or CI job.

### C ABI detector output capacity — complete (2026-11-13)

- Base `e210e7179`; isolated `fix/cabi-guards-20261113`. The singular detector now matches the plural detector: insufficient capacity for the full backend name plus NUL returns `-5` with empty output, instead of returning a truncated name or reporting an unknown architecture at capacity one. All 70 model-free metadata/capacity checks pass against the exact compiled production detector definitions; the prior definitions fail the known/alternate short-buffer controls. Guard bytes, exact fits, unknown architectures, null arguments and nonpositive capacities are covered. Existing session-open buffers hold 64 bytes and the longest mapped backend uses 19. The public header documents the changed short-buffer behavior; no full library build or model-quality claim.

### Ultra local-head Go binding — Codex (2026-11-13)

- Base `c50d4afb4`; isolated `fix/ultra-bindings-20261113`. Added the missing experimental Go local-head wrapper using the existing C ABI, with float64-second intervals, UTF-8 text copied before result cleanup, bounded audio and FFI argument validation. Three new native-stub execution tests first failed on the missing wrapper and now pass, covering transport, fractional timing, null/empty/invalid-count cleanup and invalid input. The complete shared wrapper contract passes 54 Go probes, high-level Go package compilation, 36 Rust probes and five Rust doc tests. clang-format 18, gofmt and whitespace checks pass. No model, GPU or CI job and no broader model-quality claim.

### C ABI architecture metadata validation — complete (2026-11-13)

- Both GGUF backend detectors reject non-string `general.architecture` values
  with `-4` and an empty output. The public header documents the error. The
  38-case subprocess regression covers all scalar types, arrays and string
  routing controls. The prior shared library aborts on 26 cases and wrongly
  accepts two string-array cases; the exact fixed production detector definitions
  pass all cases against the same ggml library. Registered in shared-build CTest;
  no full library rebuild, hosted jobs or model-quality claim.

### Quantizer fallback reporting — Codex (2026-11-13)

- Base `8011652f5`; isolated `fix/quantizer-report-20261113`. Recognize `nemotron_h_moe` 3D expert banks using the existing row-wise writer and preserve their declared dimensions. Report global and per-tensor row-width substitutions and unsupported expert copies separately from intentional precision rules; correct zero-quantization reporting for casts and idempotent inputs. All seven new model-free execution cases (including Q3/Q4 subtests), seven selected CTests and clang-format 18 checks pass. Bank payloads match identical 2D matrices byte-for-byte; Q8-source requantization, overrides, unsupported rows and idempotency are covered. No full-model inference, CI/GPU dispatch or speech-quality claim.

### RE-USE ten-second corpus reference chunking — Codex (2026-11-13)

- Base `8011652f5`; isolated `diag/reuse-corpus-ten-second-20261113`. CPU kernel `crispasr-reuse-corpus-ten-second-20261113` version 1 completed four genuine ten-second LibriSpeech cases with the existing corpus/model datasets. Fresh original whole10s and three original5s / 2.5s-overlap outputs both improve the globally generated 5 dB white-noise inputs. Chunking reduces SNR by 0.052–0.330 dB versus whole-input inference; waveform relRMS differs by 2.08–4.53%. Three functional controls pass, all reported waveform metrics independently reproduce, and stored-window replay is sample-exact. All WAVs and eight selected actual intermediate tensors per forward are retained. See the [result](docs/historical/reuse-corpus-ten-second-20261113.json). This is original-only context/chunking evaluation; the separate completed `crispasr-diff` diagnostic below supplies bounded native parity. No GPU, CI or workflow concurrency changes.

### RE-USE corpus native intermediate diagnostic — complete (2026-11-13)

- Offline CPU kernel `crispasr-reuse-corpus-native-20261113` version 3 completed against frozen source `8d3b6aa39`. Both exact retained five-second inputs (speaker 61 white 10 dB and speaker 121 white 0 dB) pass all 71 unconditioned and 71 conditioned native stage gates. Independent log/archive/waveform checks confirm 284 passing rows, both full 75-tensor archives and sample-exact fresh versus retained original outputs. Native/reference waveform relRMS is `4.67e-7` and `5.58e-7`; see the [result](docs/historical/reuse-corpus-native-20261113.json). These data-informed cases establish bounded CPU research parity; representative noise, listening, longer native corpus inputs and product qualification remain open. No GPU, CI, dataset upload or concurrency-policy change.

### RE-USE CPU corpus quality and deferred fused check — Codex (2026-11-12)

- Offline CPU kernel `crispasr-re-use-quality-cpu-20261112` version 1 completed a 16-case, four-speaker LibriSpeech test-clean matrix. Source `8145ad0cb8b13faebf082cf08799cb5311618414` and uploaded script SHA-256 `e5bb069a930745389e180d393dcbfd00d8903c8ec49ec3011505a1936c0e13e9` match; all cases, waveform hashes, fingerprints and independently recomputed metrics passed verification against official OpenSLR inputs. The [receipt](docs/historical/reuse-quality-cpu-20261112.json) reports improvements on all 12 synthetic-noise cases, but one clean output and the separate JFK proxy show limitations. Fingerprints are not native comparisons; representative noise, listening and broader native corpus parity remain open; the two-case native diagnostic above now passes.
- A separate [CPU ASR proxy](docs/historical/reuse-quality-cpu-asr-proxy-20261112.json) completed all 36 tiny.en invocations and compares each condition with the recognizer's clean-audio transcript. It is not human-reference WER or a product acceptance test.
- The exact final-window original fused GPU diagnostic remains unexecuted. A local scheduler is set to submit it on 2026-11-14 at 00:05 UTC; the host and scheduler must remain available. Submission failures may be retried normally. Inspect the result before making a model or parity claim.

### Kaggle output streamed recovery — Codex (2026-11-12)

- Base `529e073f8`; `tools/kaggle/recover_output.py` recovers an exact latest-session output with bounded-memory streaming, explicit byte/hash verification and atomic publication. Its 19 model-free controls cover paginated selection, failure preservation and redacted errors. A live manifest download passed byte and hash verification. The unsupported SDK version selector returned HTTP 404 and was removed; usage and trust requirements are in the Kaggle README.

### RE-USE rebuilt C ABI qualification — Codex (2026-11-12)

- Source `529e073f8`; qualify an isolated shared-library build with the pinned real research GGUF, positive/null controls and architecture-map suite. No production RE-USE backend is registered. After explicit CPU authorization, the isolated shared-library build completed all 533 steps with two jobs. Real-GGUF detection/open rejection, Whisper metadata and null controls pass against the newly built library; the architecture-map suite passes 630 assertions across seven cases, with 11 alternate-mapping assertions across two further cases. The [candidate receipt](docs/historical/reuse-c-abi-candidate-20261112.json) pins source, libraries, model and logs. No CI or Kaggle job was required for this interface qualification.

### RE-USE ten-second candidate — Codex (2026-11-12)

- Base `7b4f0935a`; Kaggle kernel `crispasr-reuse-ten-second-20261112` version 1 ran frozen source `a5a46b6c5b616b7556d3bfa27335d33a95c74794`. All three 5 s windows with 2.5 s overlap passed 71 unconditioned and 71 conditioned stage checks, and the three reference archives were recovered and hash verified. The [receipt](docs/historical/reuse-ten-second-20261112.json) records a quality concern: on one noisy speech proxy, SI-SDR falls from 5.00 to 3.48 dB even as STOI rises from 0.631 to 0.715. The last five seconds account for most of the error. Investigate the original fused upstream reference and broader quality before qualifying product behavior; no product-support claim follows.

### RE-USE long-audio qualification — Codex (2026-11-12)

- Source `799ab5769`; keep the research interface separate from the unimplemented product API and preserve all stage gates. Kaggle `crispasr-reuse-long-audio-20261112` version 1 passed all 142 checks on each of nine overlapping one-second windows; its [receipt](docs/historical/reuse-chunked-five-second-20261112.json) records stitching, quality and the missing per-window archives. The first full five-second comparison failed before model stages because the oneMKL frontend retained a one-second cap; [the v1 receipt](docs/historical/reuse-full-window-v1-20261112.json) records that failure. After the frontend fix, `crispasr-reuse-full-window-20261112` version 2 passed all 142 stages with source `7b4f0935a`; its separate receipt records the recovered archive and bounded quality results. The ordinary comparator retains its one-second bound. All 24 isolated model-free CTests pass; the released v0.8.51 C ABI rejects the real research GGUF with positive and null controls, and the architecture-map suite passes 630 assertions against that released library. The rebuilt CPU candidate library also passes its [rejection-boundary controls](docs/historical/reuse-c-abi-candidate-20261112.json); representative quality and product interfaces remain open.

### Main CI queue filters — complete (2026-11-12)

- Source `799ab5769`; shipped `ae0e99ce1`. General heavy CI on main excludes ordinary documentation receipts and `lanes/`-only pushes while retaining the explicit receipt fixtures used by tests, mixed code changes, PR coverage, the security scan and documentation checks. Ordered path controls, workflow syntax and privacy checks passed locally. The subsequent main concurrency update `2b7673cee` supersedes push/PR runs by workflow and ref.

### Selected extended regression on Kaggle — Codex (2026-11-12)

- Source `853f04f09ebf8b0b574c79c0b95126eabdf7a2d9`. Ran the selected TADA, Parler and KugelAudio manifest entries on Kaggle against the pinned source because the existing Actions run was queued. Kaggle `crispasr-selected-regression-20261112` version 1 passed all three non-advisory CPU TTS-to-ASR roundtrips: Parler WER 0.1111 (limit 0.2), TADA 0.1111 (limit 0.3), and KugelAudio 0.0000 (limit 0.3). See the [run receipt](docs/historical/selected-tts-regression-20261112.json). This is one text input per backend, not broader voice, language or GPU qualification.

### Server request context #588 HTTP/model validation — Codex (2026-11-13)

- Base `8d3b6aa39`; all nine actual multipart HTTP/model cases pass on CPU with Qwen3-ASR 0.6B Q4_K. The [receipt](docs/historical/issue588-context-http-20261113.json) verifies exact tokenizer ChatML context bytes, real JFK speech, default/per-request/missing/empty restoration, prompt independence and both endpoints. The [live probe](tools/diagnostics/server_context_http.py) uses an unmodified server and a debugger observer; all 12 existing source controls also pass. Qwen3 omits `CAP_STREAMING`, so the two `stream=true` cases prove buffered fallback routing; genuine SSE and reporter-corpus language quality remain unqualified. No runtime changes, GPU use or CI dispatch.

### Server request context #588 — Codex (2026-11-12)

- Source `30d03c393`; integrated fix `317703f95`. Unsupported streaming requests bypassed the ignored-context warning. A shared once-only warning now covers buffered and streaming dispatch; 12 source-compiled controls cover defaults, both endpoints, per-request and concurrent isolation, capability declarations and warnings. The two streaming warning cases failed before the fix. Nine real CPU HTTP/model routing cases now pass (see the 2026-11-13 follow-up above); reporter-corpus language behavior remains open. Qwen3 does not advertise HTTP SSE support.

### Extended regression coverage outcome — Codex (2026-11-12)

- Source `30d03c393`. Queue-deferred scheduled extended runs appeared successful while testing no backends. The reporting change adds a visible, machine-readable outcome distinguishing deferred, executed and failed coverage without turning intentional deferral into a failed regression. The selected subset run [43228397799](https://github.com/CrispStrobe/CrispASR/actions/runs/43228397799), at `30d03c393`. The run was canceled before model execution after the newer-source Kaggle subset was submitted; it did not provide model coverage. Preserve the weekly and queue-aware scheduling policy.

### RE-USE research reconciliation (2026-11-12)

- Base `30d03c393`; frozen research source `2abc00b29`; review branch `work/reuse-reconcile-20261112`. Reconcile reference tools and fixtures without registering a product backend or changing production runtime/CMake wiring. Preserve historical 71-stage receipts and numerical gates. Acceptance: isolated CPU build, model-free fixtures and rejection controls, provenance checks, and documented remaining model/GPU/quality gates.
- Candidate validation: 19 unique model-free CTests and three optional oneMKL controls pass. Existing 100 ms independent original-reference replay passes all 71 unconditioned and 71 conditioned rows with `mkl-avx2`. The [reconciliation record](docs/reuse-reconciliation-20261112.md) preserves exact source and receipt hashes. Broader quality, duration/device and product-surface gates stay open.

### Model documentation and issues #577/#579 — Codex (2026-11-07)

- **CPU follow-up complete 2026-11-13:** issue #577 description and both comments reread. Actual Q8_0 / IQ4_NL decoder and encoder headers inspected with bounded ranges; the 48 3D expert banks hold 93.16% of decoder quantized matrix elements and have 1856/2688-wide rows, compatible with block-32 IQ4_NL but incompatible with block-256 K formats. A tiny CPU quantizer probe confirms that pre-fix released `q3_k` and `q4_k` both skip the 3D expert bank and use Q4_0 for a 2688-wide 2D matrix. The [follow-up](docs/issue-577-nemotron-triage.md#actual-gguf-layout-and-cpu-quantizer-follow-up-2026-11-13) records concrete layouts and remaining speech-pipeline work. Existing parser controls and two model-free layout tests pass. No full 30B weights, GPU/CI jobs or backend changes.

- Source `0c39103756be95576202985e9972479648b4b5c9`. First document shipped Haas-ja usage and the actual Ultra/RE-USE support boundaries against the registry and runtime. Then review draft PR #580 and continue the pinned Ultra local-head and RE-USE work with unit and original-model parity tests; assess Nemotron 3.5 30B conversion, resource and Q3/Q4 quality feasibility. Preserve the #568 Metal CPU fallback and defer physical Metal work as requested.

### v0.8.51 publication — COMPLETE (2026-11-07)

- Tag `v0.8.51` → `008a771c57fe285e86727c80e155d5376a9ee44b`. Release **42318289402** (58 assets), wrappers 42318289418 and Docker 42318289400 succeeded. Native audit **42334728938** and wheel audit **42360358086** are accepted. Receipts: [native](docs/historical/release-v0851-native-audit-2026-11-07.json), [wheel](docs/historical/release-v0851-wheel-audit-2026-11-07.json).
- **What blocked PyPI, and the lesson:** the first wheel run, 42334706334, built 10 of 11 wheels and published the GPU index. Its `macos-arm64` job was cancelled at 0 s on both attempts, because GitHub now rejects the `macos-14` runner label. With that wheel missing, `publish-pypi` was skipped, so PyPI stayed at 0.8.50.
  - A rerun cannot help, because it reuses the workflow file from the original commit.
  - Fix `06a620d59` moved every `macos-14` runner use to `macos-15`. Then a fresh `workflow_dispatch` of `release-python-wheels.yml` with `tag=v0.8.51` (run **42359206396**) rebuilt and published PyPI and the GPU index from one run, and the audit used that run.
  - Rule: if a matrix job is cancelled at 0 s with no steps, suspect a rejected runner label, not starvation.
- Closed #574 with the release link.
### Issue #579 Ultra local-head port — Codex (2026-11-06)

- Source `fbde4c5f2c8c3a2d52dabf47ae9512aafb7fe61a`. Port the optional head only against the pinned upstream reference, beginning with the posterior-mean decoder and duration/overlap repair. The [CPU reference run](https://github.com/CrispStrobe/CrispASR/actions/runs/42313568853) stores 44 endpoint inputs and logits for a real 22-word clip. The CPU head graph, offset decoder, acoustic features and opt-in hidden-state capture match the captured CPU reference. The pinned sidecar converter round-trips all 28 arrays. [End-to-end CPU parity](https://github.com/CrispStrobe/CrispASR/actions/runs/42320992672) passed on one English clip. The experimental CLI, C ABI and Python interfaces are on main and passed a separate full-model CPU interface audit; broader audio/language coverage, other bindings and GPU acceptance remain open.

### Issue #579 RE-USE native parity — Codex (2026-11-07)

- Source `f169cc3a3`. The four independent ports and their licenses are audited in [the port audit](docs/reuse-port-audit.md). The one-second 71-boundary CPU comparison `issue579-reuse-cpu-diff-v4` passed the native waveform and all phase-conditioned checks but failed native raw phase and intermediate gates; see the [receipt](docs/historical/reuse-one-second-diff-20261107.json). The experimental diff supports one-second windows and enforces row cosine. Optional window and complex-STFT diagnostics and strict raw-phase regression controls passed targeted tests on experimental branch `72203acc2`. The opt-in oneMKL research frontend at `4830b8e22` passes all 71 unconditioned local 100 ms intermediate checks; the integrated one-second run also passed all 71 unconditioned checks and all 71 conditioned checks. Kaggle FFT provenance `issue579-reuse-fft-env-v1` identified an AVX2 oneMKL dispatch versus the local AVX-512 dispatch; locally forcing AVX2 reproduces the captured Kaggle FFT on one clip. The five-excerpt `issue579-reuse-fft-env-v2` probe confirmed exact AVX2 complex spectra; the explicit `mkl-avx2` profile at `3f43acce9` passed all 71 unconditioned checks against the independently captured `issue579-reuse-original-stages-v1` CPU reference. `issue579-reuse-cufft-v1` found direct cuFFT matches Torch GPU spectra on one clip; native CUDA frontend `1d889456a` passed six CTest targets, GPU frontend controls at three lengths, and all 71 unconditioned checks against original unfused CUDA stages in `issue579-reuse-cuda-profile-v2`. The one-second independent Kaggle CPU model reference `issue579-reuse-original-stages-v2` passed all 71 unconditioned and 71 conditioned checks against local `mkl-avx2`. The profile remains experimental. `issue579-reuse-fused-source-v1` passed a compiler-only preflight for pinned original Mamba sources and pinned CUB headers; `issue579-reuse-fused-source-v2` built the original fused extensions with source unchanged, but model capture stopped before inference because the installed Transformers lacks a required legacy import. `issue579-reuse-fused-capture-v2` captured 72 original fused CUDA tensors with 120 calls to each fused extension. `issue579-reuse-cuda-fused-v1` passed all 71 unconditioned and 71 conditioned comparisons against that original fused capture on one 100 ms T4 input. The one-second original fused capture `issue579-reuse-fused-capture-1s-v1` and native full-stage comparison `issue579-reuse-cuda-fused-1s-v1` passed all 71 unconditioned and 71 conditioned checks on a T4. Long recordings, additional devices, speech quality, and a full GPU model backend remain open. The [window/FFT audit](docs/historical/reuse-window-fft-diagnosis-20261107.json) isolates cross-environment FFT differences and rejects exact-Hann substitution as a parity fix; all existing gates remain. The experimental CPU port and `crispasr-diff` stage runner are on `work/issue579-reuse-decoder`; no product backend has shipped. Original unfused Mamba on CUDA and an independent ONNX network agree with the corresponding adapter when given the same spectra, and all 71 conditioned native stage checks pass against the unfused CUDA capture. The default native frontend and unconditioned 100 ms waveform still fail the investigative gate; the upstream raw first-frame phase itself varies between CPU environments. Broader fused CUDA and normal-duration samples, rates, long-file chunking and speech-quality regressions need separate qualification. Continue using [the audit](docs/reuse-reference-audit.md), independent C++/Rust/ONNX ports and explicit source hashes; do not treat short-clip cross-environment instability as proof that portable inference is impossible.

### Issue #579 model evaluation and release preparation — Codex (2026-11-06)

- Source `b11617ea7d4a6808c0642ff1d0e8c606057d878f`. Evaluate Qwen3-ForcedAligner-Ultra against the existing aligner and RE-USE against its upstream implementation, using pinned checkpoints and independent reference/parity, meaningful unit and end-to-end tests, and hosted resources. Assess #577 and #568 against their documented architectural and physical-hardware gates. Retry the failed Pages deployment; prepare the next patch from the audited main tip, qualify the exact release source, and verify all publishers and release receipts before calling publication complete.
### Issue #579 Ultra aligner parity — Codex (2026-11-06)

- Source `b11617ea7d4a6808c0642ff1d0e8c606057d878f`. Validate the base Ultra checkpoint through the existing Qwen3 forced-aligner conversion and runtime against the pinned upstream Python implementation, document the reproducible scope and retain comparator controls. The optional local head and broader language/quantization qualification remain separate gates.

### Capture variants, issue #577 triage, and Metal #568 — Codex (2026-11-06)

- Source `f6b91a04e2eca3420d30431275190e9adbbd4c93`. Exercise capture-enabled CustomVoice and VoiceDesign plus HTTP failure/disconnect; inspect #577 against actual code and upstream models; investigate #568 on real Apple Metal if available. Accept capture only with actual model output, manifest/hash checks and failure controls; preserve the Metal CPU fallback unless the existing accuracy gates are met. Issue #577 triage is documented; [hosted Metal comparison](https://github.com/CrispStrobe/CrispASR/actions/runs/42235998518) did not reproduce Q8 silence on a virtual Apple device, but physical M1 and full accuracy gates remain open. The [capture variant live audit](https://github.com/CrispStrobe/CrispASR/actions/runs/42236556427) passed CustomVoice, VoiceDesign, injected failure and actual disconnect on CPU; PR CI remains pending.

### PR #576 capture audit — Codex (2026-11-06)

- Source: `ad596e11aa81e82867b37ef372ddb5a27c189b54`. Audit opt-in Qwen3-TTS capture for accurate provenance, failure handling and cross-surface behavior. Model-free capture and voice-pack tests pass; hosted [capture A/B and buffered/streaming HTTP audit](https://github.com/CrispStrobe/CrispASR/actions/runs/42211681989) passes against `910c4f7ae`. CI remains the integration gate; the Metal workflow moves to `macos-latest` because GitHub rejected its `macos-14` runner configuration.

### Main CI repair — claimed by Codex (2026-11-06)

- Source: `de3ff9cbc6ac0429f057b6598020cf75dde338d8`. Fix clang-format violations and the Breeze session control test harness missing the token-budget helper. Accept when the focused test and formatting check pass; verify hosted CI on the fix.

**v0.8.50 is published and verified (2026-11-03).** Tag `v0.8.50` → `5c96e5521c6ab40ab53b91eeec54ced9c30562b5`. Lanes R1–R3 are COMPLETE (details below, kept as evidence). Open work: M1, S1, V1 and the holds. Main moved on after the tag (#573 CI job selection, docs); none of that needs a release.

Each lane gives the start state, the exact steps, the acceptance and what to do on failure. Claim a lane by adding your owner name under it before starting. Never re-tag `v0.8.50`. Never re-upload under an existing PyPI version.

### Lane R1 — COMPLETE: v0.8.50 native publication

- **Done:** release run 41675510092 succeeded on attempt 2 (52 assets); wrappers 41675510012 and Docker 41675510045 succeeded.

- **Start state:** release run **41675510092** (workflow `release.yml`, triggered by the tag push). Language wrappers **41675510012**; Docker publish **41675510045** (re-run after an accidental cancel). At hand-off all three were queued or in progress.
- **Do:**
  1. `gh run watch 41675510092 -R CrispStrobe/CrispASR`. Poll at most every 5 min; a bursty poll loop hit the API rate limit once.
  2. If a job fails, read its log. For a transient runner or network failure, run `gh run rerun 41675510092 --failed`. Never redispatch the whole release: it rebuilds CPU bytes that then collide with immutable PyPI files.
  3. When it succeeds, confirm the GitHub release `v0.8.50` has every v0.8.49 asset name with `0.8.50` substituted (52 names, same set as v0.8.47–v0.8.49).
- **Progress (2026-11-03 ~19:50 UTC):** wrappers 41675510012 and Docker 41675510045 **succeeded**. Release attempt 1 failed only because `build-macos` was cancelled after about 107 min with no log (likely macOS runner starvation; it took 6 min on v0.8.49). Every other job passed, and the failed job was rerun as attempt 2 of the same run. If `build-macos` is cancelled again, rerun `--failed` once more. If it really hangs (a log exists), inspect the macOS build step; SCNet added an OpenBLAS 0.3.34 source build, though only in its qualification workflow.
- **Accept:** all release jobs `success`; 52 assets; wrappers and Docker runs `success`.
- **Then:** dispatch the native audit (lane R2, step 1).

### Lane R2 — COMPLETE: v0.8.50 publication audits

- **Done:** native audit **41710437654** and wheel audit **41718388489**, both `complete: true, acceptance: true`. Receipts: [native](docs/historical/release-v0850-native-audit-2026-11-03.json), [wheel](docs/historical/release-v0850-wheel-audit-2026-11-03.json).
- **Lesson — two wheel runs for one tag:** Release attempt 1 failing and attempt 2 succeeding fired `Release Python wheels` twice (`workflow_run`): 41706418193 (A) and 41710320363 (B).
  - A published PyPI, then was cancelled by B's concurrency group during `publish-gpu-index`.
  - B rebuilt different bytes, and PyPI kept A's files. The first wheel audit, against B, failed at the PyPI readback (`downloaded == record`).
  - Fix: `gh run rerun 41706418193 --failed`, which completed A's GPU index publish, then audit with `wheel_run=<A>`.
  - Next time: the audit's `wheel_run` must be the run whose `publish-pypi` actually uploaded. Check `upload_time` on PyPI against the runs.

- **Depends on:** R1, and the automatic `Release Python wheels` run, which starts via `workflow_run` when Release completes. Find it with `gh run list -w release-python-wheels.yml -L3`. Pages must also deploy the wheel index commit.
- **Do:**
  1. Native audit: `gh workflow run verify-release-publication.yml --ref main -f tag=v0.8.50 -f source=5c96e5521c6ab40ab53b91eeec54ced9c30562b5 -f release_run=41675510092 -f runner=ubuntu-latest`.
  2. When the wheel run and Pages are green, run the wheel audit: the same command plus `-f wheel_run=<wheels run id> -f native_audit_run=<native audit run id>`.
- **Accept:** each run's `release-publication-<run>` artifact `receipt.json` has `complete: true, acceptance: true`. Commit the receipts under `docs/historical/release-v0850-{native,wheel}-audit-2026-11-0X.json`, following the v0.8.49 receipts.
- **If it fails:** read the traceback. A real defect in a published file needs a new patch release (v0.8.51), never a re-upload. `REVIEWED_TAGS` in `tools/ci-heavy/release_publication_audit.py` already includes `v0.8.50`.

### Lane R3 — COMPLETE: #562, #564, #569, #570 closed with the release link

<!-- original scope kept below -->

- **Depends on:** R1 (the release page exists).
- **Do:** comment with the release link and close **#562** (Mini-BS-RoFormer), **#564** (MOSS-Diarize beam/sampling), **#569** (moss-audio 30 s pad) and **#570** (LID download consent). Each already has a fix-explanation comment; just add "Released in v0.8.50 <link>". Keep **#568** open (lane M1).

### Lane M1 — COMPLETE: #568 Mini-BS-RoFormer Metal output

- **Done 2026-11-20:** physical Apple M1 acceptance passed for F16/Q8_0/Q4_K with both decoder paths (vocals RMS identical, vocals SDR within 0.02 dB of CPU; table in `docs/mini-bs-roformer-validation.md`). The CPU fallback is removed; Metal is the default again and `CRISPASR_MINI_BS_ROFORMER_METAL=0` is the kill switch. Remaining: the reporter confirms on their machine, then close #568.
- **State (before 2026-11-20, kept for history):** mitigated in v0.8.50. On Metal the backend falls back to CPU (`src/mini_bs_roformer.cpp`, search `#568`); `CRISPASR_MINI_BS_ROFORMER_METAL=1` opts back in. 2026-11-20: every Mini-BS `linear()` tags `GGML_PREC_F32`, which routes small-batch Q8_0/Q4_K GEMMs on Metal to bespoke kernels that the ggml kernel-file split had dropped. Q8_0 was restored in ggml `9b8305fb` (pinned by `d423eac27`, a day before the fallback); Q4_K (`kernel_quantize_q8_K_f32`, `kernel_mul_mv_q4_K_q8_K`) in ggml `97098170`. `tests/test_metal_kernel_names.py` now fails CI on any host-named Metal kernel without a definition. Hosted macOS runners cannot test this: their Apple Paravirtual GPU (Apple5, no SIMD-group reduction) never runs MUL_MAT on Metal, so the hosted CPU/Metal runs that matched (F16/Q8_0/Q4_K, per stage) did not exercise these kernels. Physical-Mac acceptance below is still required.
- **Do, on an Apple Silicon Mac:**
  1. Build with Metal. Run `crispasr --separate -m mini-bs-roformer -f <stereo 44.1 kHz speech>` with `CRISPASR_MINI_BS_ROFORMER_METAL=1`, and again with `--no-gpu`.
  2. Bisect with the stage dump or diff tooling (`crispasr-diff` / `tools/` Mini-BS validators) to find the first diverging stage.
  3. Fix it in ggml-metal or in the graph.
- **Accept:** Metal stems match CPU (vocals RMS within 1 %; SDR on the reporter's synthetic band within 0.5 dB of CPU) for F16/Q8_0/Q4_K. Then remove the CPU fallback, keep the env var as a kill switch, and close #568.

### Lane S1 — SCNet follow-ups (status 2026-11-13)

**Measurement complete 2026-11-13:** offline Kaggle CPU kernel `crispasr-scnet-cache-cpu` version 4 succeeds using the released v0.8.53 CPU CLI (SCNet source matches `8d3b6aa39`) and real small F16 model. A deterministic 60-second stereo chirp, default 20-second segments / one shift / seed 0, produces all four finite stereo stems of 2,646,000 frames at 44.1 kHz. Versions 1/2 stopped before inference on Kaggle's archive-expansion layout; version 3 completed all six forwards but could not write the missing output directory. Both runner issues are fixed and covered by model-free tests. No numerical change, CI dispatch, or GPU job. Runnable source: `tools/kaggle/scnet-cache-cpu/`.

SCNet is on main (v0.8.50+). Review findings from PR #566:
1. **Measured — graph metadata cache hit rate is 1/6 (16.67%).** Actual frames are `872,872,884,876,868,438`, with hits `0,1,0,0,0,0`. The single CPU scheduler persists; its allocation pool grows from 475,103,872 to 481,567,552 bytes at 884 frames, then retains the same buffer address and capacity through the remaining metadata misses. A metadata miss does not imply a fresh allocation pool. Shape bucketing remains a possible performance experiment, not an established fix: this profiling run establishes neither a throughput benefit nor waveform equivalence for changing padding. No numeric change was made. Any future numeric change requires fresh qualification.
2. **Fixed and verified** (qualification 42371575575 runs real-model 0.01 s and 100-sample-tail controls). `forward()` no longer aborts on inputs too short for the reflective STFT pad; it zero-extends to `FFT/2+1` samples and trims. Only inputs that previously threw take this path, so qualified results are unchanged. **To verify:** run the CLI `--separate` with an SCNet model on a 0.01 s stereo file, and on a file whose final segment is shorter than 2048 samples (with `--shifts 0`). Both must succeed with finite stems of the input length.
3. **Not applicable.** The server always interleaves to 2 channels before `scnet_separate`, so the ">2 channels → 500" path cannot occur.
4. **Won't fix here.** `crispasr_set_gpu_device_pref` is process-wide by design for every backend (Mini-BS-RoFormer does the same). Changing it is a codebase-wide refactor, not an SCNet bug.
5. **Fixed.** The server separation endpoint (all separators) now returns 400 for empty audio, and 413 above `CRISPASR_SERVER_SEPARATE_MAX_SECONDS` (default 1800; 0 disables).

### Lane V1 — optional hosted checks for #569 / #570

- #569: run moss-audio on a short (8 s) clip with a beep and a hit, as in the issue. Check that the log shows about 100 enc tokens and that event times fall inside the clip. Locally verified only on JFK (138 tokens, was 375).
- #570: check that `--backend moss-audio --prompt ...` prints `skipping language detection` and downloads nothing. This path is untested; the consent path itself was verified with an empty cache.

### Holds (unchanged; do not schedule speculative repairs)

#558 (waiting on reporter), #532 (needs a reproducible failing recording), #483 (GTX1660/MX150 hardware), #461 (Vulkan voxcpm2 hardware), #456 (feature request, unscheduled). Lane E (real-hardware `+vulkan`/`+hip`/aarch64 `+cuda` wheel qualification) still needs hardware.

## Earlier NOW entries (historical, 2026-10-30 to 2026-11-02)

### SCNet / SCNet-large — native port recovery, 2026-11-02 (INTEGRATED 2026-11-03 as `57fb8ff46`; see lane S1)

- Owner: SCNet recovery team (native graph, conversion/reference/validation,
  CLI/Session integration); starting source
  `04200fae791c8d5113fa47d5896ccd13f18f6bad`.
- Recovery: no SCNet branch, commit, pull request, or source files were found in
  the repository at resumption. Earlier chat progress is not validation evidence.
  Rebuild against the current source and checkpoint reviewable work in Git.
- Missing behavior: source-faithful native ggml inference for the author's SCNet
  and SCNet-large checkpoints, GGUF conversion, F16/Q8_0/Q4_K precision policy,
  four-stem stereo separation, CLI and Session/C ABI architecture detection.
- Acceptance: pin the official source and checkpoint hashes; compare every
  required original-Python stage and complete stems with shape, finite-value,
  amplitude and error checks (F16 cosine >0.999, Q8_0 >0.98, Q4_K >0.94).
  Preserve the published normalization, normalized rectangular STFT, recurrent
  FFTs, overlap weighting and per-chunk shift behavior. Measure matched-input,
  matched-device warm inference against the original implementation; each
  qualified precision must at least match its timing. Record failures and
  hardware/fixture limits without weakening these full-stage gates or promoting unqualified
  models. Exercise CLI and actual Session/C ABI, including neutral filenames,
  cold/warm reuse, changed inputs, result ownership and invalid arguments.
- Implemented: native ggml graph with explicit CPU recurrent/FFT operations,
  strict 372-tensor converter, original-method 35-stage capture, quantizer policy,
  CLI/server/Session wiring, bounded graph caching, and complete validation tools.
  Actual local F16/Q8_0/Q4_K synthetic-weight graphs pass finite-output, geometry,
  cold/warm/changed-input reuse checks; mathematical, converter, routing and
  comparator rejection controls pass. See [backend documentation](docs/scnet.md)
  and [bounded local receipt](docs/historical/scnet-local-validation-2026-11-02.json).
- Hosted progress: [preflight 41395094930](https://github.com/CrispStrobe/CrispASR/actions/runs/41395094930)
  built the production native library/probe and quantizer with OpenBLAS; math and
  routing controls passed. Its earlier quantizer-test filename collision is
  corrected in `1ef9331`. The [first qualification run](https://github.com/CrispStrobe/CrispASR/actions/runs/41396683922)
  exposed a NumPy/Accelerate dependency conflict before model execution; retain
  Accelerate 0.32.1 and pin compatible NumPy 1.26.4 for the next run.
- [Run 41397985492](https://github.com/CrispStrobe/CrispASR/actions/runs/41397985492)
  built both production variants and passed generated capabilities, C ABI,
  wiring, and original-observer controls. Its actual CLI generated the checked-in
  145-backend catalogue. Small-model raw F16 passes every full-stage and output
  metric but failed the added angle-only row rule. Independent original-F16
  storage and original-GELU-layout experiments reproduced these failures;
  [the documented row-policy correction](docs/scnet.md#numerical-and-performance-gates)
  retains the global gates and requires fresh acceptance. Large conversion
  identified the author's distinct band ratios `[0.225, 0.372, 0.403]`; the
  native/reference contracts are corrected and the small graph is bit-identical.
- Quantization diagnosis: default Q8_0 and Q4_K failed the quiet bass stem in
  the 0.25-second raw probe. Keeping the four final spectral reconstruction
  matrices in F16 repairs all 35 stage gates for both formats, with every other
  tensor byte-identical and only 45,600 extra bytes per small model. The default
  policy retains 99.4469% Q8_0 and 76.5695% Q4_K matrix-element coverage. Preserve
  the failed defaults and [candidate evidence](docs/historical/scnet-quantization-diagnosis-2026-11-02.json);
  require fresh raw probes for all precisions plus full overlapping-audio fidelity
  and performance before promotion.
  The [genuine large raw probe](docs/historical/scnet-large-raw-2026-11-02.json)
  also passes all 35 stages in all three formats under this default policy,
  with 99.56995% Q8_0 and 97.65234% Q4_K matrix-element coverage.
- [Run 41403856227](https://github.com/CrispStrobe/CrispASR/actions/runs/41403856227)
  at `94ea189` passes all 35 full-pipeline stages and timed-output fidelity for
  small SCNet in F16/Q8_0/Q4_K, but fails performance: native medians are
  46.31/46.53/46.64 seconds versus original 16.43/16.15/15.70 seconds.
  This predates the four-matrix quantization repair and is retained as a
  [failed runtime baseline](docs/historical/scnet-runtime-baseline-2026-11-02.json),
  not current-policy qualification. The [large job](docs/historical/scnet-large-runtime-baseline-2026-11-02.json)
  likewise passes numerical and production-surface gates, but takes about
  146.5–147.1 seconds versus 49.5–50.4 seconds original on its separate worker.
  Graph creation costs only 0.07–0.16 seconds per complete call.
- The [focused profile](docs/historical/scnet-runtime-profile-2026-11-02.json)
  at `b51801b` reproduces the exact full small-model baseline waveform and
  attributes 18.225 seconds to recurrent gates, 3.981 seconds to recurrent GEMMs,
  6.288 seconds to other BLAS operations, and substantial copy/layout/broadcast
  costs. SIMD gate and CPU layout changes pass all 35 native and independent
  original-reference stages for both sizes and all three formats on the short
  fixture. Forced-scalar F16 runs reproduce all 35 earlier native tensor payloads
  exactly, isolating the layout changes from the activation approximation.
  See [optimization controls](docs/historical/scnet-runtime-optimization-controls-2026-11-02.json).
- The [optimized focused run](docs/historical/scnet-runtime-optimized-profile-2026-11-02.json)
  at `4264d2e` passes all four final-waveform gates for small F16 in both warmups
  and all three alternating timing pairs, but native median 21.761 seconds still
  exceeds the same-host original median 16.406 seconds. The instrumented run
  attributes 1.592 seconds to gates, 4.378 seconds to recurrent GEMMs, 6.942 seconds
  to other BLAS operations, and 2.817 seconds to internal FFT nodes. This worker
  uses EPYC 9V74 hardware; earlier cross-host timings are descriptive only.
  This diagnostic checks no intermediate stages or quantized models, and its
  overall acceptance and qualification remain false.
- Exact SIMD FFT, convolution column layout and grouped recurrent bias fusion
  now pass all 35 original-reference stages for both sizes and all three formats
  in fresh genuine short probes. Actual OpenBLAS outer-product routing is
  verified in every case. [The controls](docs/historical/scnet-fft-convolution-controls-2026-11-02.json)
  retain component identities and numerical scope. Dependency [ggml PR #6](https://github.com/CrispStrobe/ggml/pull/6)
  fixes the first outer product's thread budget; its exact source is pinned.
- The [next focused profile](docs/historical/scnet-runtime-fft-convolution-profile-2026-11-02.json)
  at `6a4c805` passes every final-waveform check but still fails speed: native
  median **18.604 seconds** versus original **16.581 seconds** on the same
  two-thread EPYC 7763 worker. Its instrumented call attributes 5.402 seconds
  to recurrence (3.924 GEMM, 1.472 gates), 4.107 seconds to other matrix
  multiplications, 2.471 seconds to convolution outer products, and 1.956
  seconds to internal FFT nodes. The receipt retains all three timing pairs,
  source snapshots, provider/thread identities and the failed performance gate.
- Shared bidirectional input projections and paired real FFTs now pass all 35
  native and independent original-F32 stage checks for both sizes in all three
  formats on the genuine short fixture. The [new controls](docs/historical/scnet-real-fft-projection-controls-2026-11-02.json)
  bind the unchanged model bytes, new binaries, actual fused projection routing,
  exclusive FFT worker ownership and the unchanged numerical gates. The
  component FFT receipt retains its extreme unequal-amplitude conditioning
  limit; these short diagnostics make no full-pipeline or speed claim.
- Full qualification binds the five native entrypoints and their complete
  standalone loader resolutions before and after execution. Packaging
  requires this proof and a fresh dependency check. The [controls](docs/historical/scnet-linkage-controls-2026-11-02.json)
  include 13 rejection-control groups and genuine five-entrypoint/16-library
  snapshots, independently repeated. These are tooling controls, not a model
  qualification result.
- [Run 41469961180](https://github.com/CrispStrobe/CrispASR/actions/runs/41469961180)
  at `0b5639c` passes every final-waveform check but fails speed on its EPYC
  9V45 runner: default native median **18.806 seconds** versus original
  **6.395 seconds**; passive **19.229** versus **6.724 seconds**. All calls are
  retained in the [receipt](docs/historical/scnet-runtime-real-fft-projection-profile-2026-11-02.json).
  OpenBLAS 0.3.20 selects Barcelona kernels on this newer CPU while Torch uses
  AVX512. Prior workers used different CPUs, so their absolute times are not
  a controlled comparison with this run.
- Dependency repair: CI now builds official OpenBLAS 0.3.34 at
  `e0166008be8e466242aa76b2ff75ce3f0fbf574a`, with automatic CPU dispatch,
  LP64 integers, pthreads, and two runtime threads. The tested helper, 12
  independent matrix controls and six ggml thread controls pass. The local
  SCNet archive is byte-identical to the preceding provider build. The
  [provider controls and native-only baseline](docs/historical/scnet-openblas034-build-controls-2026-11-02.json)
  establish the dependency and repeated-output identities, not model or speed
  acceptance.
- Allocation repair: CPU uses one persistent scheduler and
  allocator with fresh metadata when geometry changes. The previous two-entry
  cache misses all three recurring default-fixture shapes. The pool retains its
  largest capacity until model destruction; GPU keeps its existing cache.
  [Local diagnostics](docs/historical/scnet-local-runtime-allocation-diagnostic-2026-11-02.json)
  preserve the failed timing checks and resource counters that prompted this
  investigation. Minor-fault counts do not directly attribute allocation cost.
  The [independently audited controls](docs/historical/scnet-cache-allocator-controls-2026-11-02.json)
  pass all 210 short-stage comparisons and 11 cache lifecycle cases. Two ggml
  allocation-failure bugs were reproduced and repaired; all 12 failure/retry
  groups pass with address and undefined-behavior sanitizers. On the retained
  native-only full fixture, output bytes match, minor faults fall 81.38% and
  peak RSS falls 29.21%, but the single measured call is 3.07% slower. This
  establishes no comparative speed qualification.
- Actual mapped libraries now have independent
  [runtime identity controls](docs/historical/scnet-loaded-runtime-controls-2026-11-02.json),
  separate from standalone loader resolution. Torch's mapped OpenMP runtime
  is retained, and all three precision proofs must pass again at packaging.
- CPU BLAS now materializes 24 immutable recurrent matrices once at model load.
  All 144 tensors across both sizes and three precisions exactly match actual
  ggml casts. All 72 observed ordinary recurrent splits plan and execute one
  ggml worker while OpenBLAS retains two threads. This adds 15 MiB for SCNet or
  60 MiB for SCNet-large and leaves original GGUF tensors and storage types
  intact. The [final candidate controls](docs/historical/scnet-recurrent-weight-controls-2026-11-02.json)
  also pass all 210 original-F32 stage checks with byte-identical stage payloads
  versus the preceding implementation. These controls establish scheduling,
  conversion and short-input fidelity, not performance acceptance.
- Main's newer Metal work is preserved with both SCNet dependency fixes in
  ggml `1b972bb754aa5f83e2d872ccf37a335717f6658d`; CPU SCNet and allocator
  source bytes are unchanged from the final local checks.
- The [fresh full hosted run](https://github.com/CrispStrobe/CrispASR/actions/runs/41489721058)
  stopped before provider or native compilation: `setup-python` supplied
  `LD_LIBRARY_PATH`, which the provider guard correctly rejected. The
  [failure receipt](docs/historical/scnet-hosted-provider-prebuild-failures-2026-11-02.json)
  contains no model result. Both qualification workflows now remove that
  variable before shell/Python startup and verify the selected interpreter
  before installation; [startup controls](docs/historical/scnet-python-clean-start-controls-2026-11-02.json)
  bind the official Python artifact and its embedded RUNPATH. Provider and
  loaded-runtime guards remain unchanged.
- The [normal-runtime local F16 diagnostic](docs/historical/scnet-runtime-normal-access-profile-2026-11-02.json)
  uses ordinary Torch AVX512 dispatch, with no ISA override. All warmup and
  measured waveform checks pass. Native median **17.124176 seconds** narrowly
  beats original **17.301418 seconds** across three alternating pairs on the
  same EPYC 9V74 worker with two threads. This is not complete qualification.
  The [native-only full-output replay](docs/historical/scnet-recurrent-weight-full-output-2026-11-02.json)
  and [exact historical control sources](docs/historical/scnet-recurrent-weight-control-sources-2026-11-02/README.md)
  preserve the earlier observations and their original compiled-source scope.
- The AVX512 gate extension preserves the existing AVX2 equations, constants,
  FMA grouping, tails and fallbacks. Its [component controls](docs/historical/scnet-avx512-gate-controls-2026-11-02.json)
  pass all 12 groups, including bit-identical activation, gate-state and
  recurrent-feedback comparisons. Production model and speed acceptance still
  require the complete campaign. The unrelated adaptive-convolution candidate
  is not part of this implementation.
- Generic CI exposed an inherited Mini-BS Windows `setenv` build error; the
  Metal-only setting is now guarded by `__APPLE__`, preserving dynamic Metal
  behavior. [Baseline CI triage](docs/historical/scnet-generic-ci-baseline-triage-2026-11-02.json)
  also retains unrelated ARM harness failures without treating them as SCNet
  numerical results.
- The [first complete local small campaign](docs/historical/scnet-first-full-small-2026-11-02.json)
  at `a80cbbba` passes all 210 short/full stage checks, all six warmups and 18
  timed waveform checks, every production CLI/Session surface, and all runtime
  identity checks. It fails all three speed gates: native/original medians are
  **15.860326/14.749629 s** F16, **16.363169/16.271565 s** Q8_0, and
  **18.890005/17.151493 s** Q4_K. All calls and the automatic diagnostic are
  retained; no model was packaged. Peak child RSS was 3,573,896 KiB for this
  capture-heavy campaign, not a standalone production-memory measurement.
- The [hosted large-model campaign at the same `a80cbbba` source](docs/historical/scnet-a80-large-qualification-2026-11-02.json)
  passes all numerical, surface, runtime and speed gates in all three formats
  on its EPYC 7763/AVX2 worker. Native/original medians are
  **64.442049/73.001402 s** F16, **64.607757/72.975983 s** Q8_0 and
  **64.819255/73.263762 s** Q4_K. It produced a success-only hosted bundle.
  The independent evidence audit passes; the separate bundle bytes have not
  yet been downloaded/audited. This qualifies that exact large-model CPU build
  and fixture, not subsequent runtime changes or the small model.
- CPU convolution packing now chooses frequency tiles from the actual time and
  kernel dimensions, with a strict **128 MiB per packing tensor** budget.
  Complete time rows, coefficient precision and frequency order are preserved.
  The maximum supported single-frequency column is 45.439 MiB, so valid inputs
  always have a fitting tile; invalid/overflowing geometry raises the existing
  recoverable error. Total graph and process memory are separate from this
  individual-buffer bound. [Component and short-reference controls](docs/historical/scnet-adaptive-tiling-controls-2026-11-02.json)
  bind this candidate. Its [complete local campaign](docs/historical/scnet-c2-full-small-2026-11-02.json)
  at `9724c205` again passes all 210 stage decisions, all 96 warmup/timed stem
  decisions, production surfaces and runtime identities, but fails all three
  speed gates: native/original medians are **16.782511/14.785485 s** F16,
  **16.493169/16.185961 s** Q8_0 and **16.303297/15.609759 s** Q4_K.
  The exact binaries, source, first-attempt timings and diagnostic attribution
  are retained; no model was packaged.
- Current implementation work targets the recurrent matrix loop and gate
  updates with immutable packed F32 weights and independent ggml worker batches.
  This candidate must preserve the original bias/state equations, runtime
  fallback paths, thread budget and all numerical/performance gates. Its new
  accumulation order passes [component and original-reference controls](docs/historical/scnet-packed-recurrence-controls-2026-11-02.json):
  all six component groups, twelve concurrent/clamped callback comparisons,
  and all 210 short model-stage decisions pass. Complete waveform and speed
  qualification remain pending on its exact committed source.
- Next action: qualify both model sizes directly
  through all original-checkpoint, raw, full-pipeline, CLI/Session and paired
  performance gates in `scnet-qualification.yml` and [draft PR #566](https://github.com/CrispStrobe/CrispASR/pull/566).
  The dedicated `ci/scnet-qualification-20261102` branch triggers the expensive
  campaign on relevant source changes. Concurrency is keyed by commit so that
  distinct candidates retain independent runs; ordinary feature-PR checks
  remain in place. The preserved [a80 hosted run](https://github.com/CrispStrobe/CrispASR/actions/runs/41506291896)
  has completed: the small-model campaign fails only performance, while the
  large-model campaign passes as recorded above. The separate hosted
  `9724c205` campaign remains attached to its exact source.
  Complete CPU qualification, GPU qualification and held-out quality remain unproven; do not promote the
  candidate or substitute diagnostic runs for these gates.
- License: upstream [MIT notice](https://github.com/starrytong/SCNet/blob/main/LICENSE)
  plus the [author's explicit checkpoint permission](https://github.com/starrytong/SCNet/issues/35)
  cover the author's released SCNet/SCNet-large weights, including format-converted
  redistribution with attribution. Retain the notice and exact weight provenance.

### Separation and speech frontend candidates — license inventory, 2026-11-02

These are research candidates; this inventory does not claim implemented or
qualified native support. Keep code and checkpoint permission distinct.

| Candidate | Source-code terms | Pretrained-weight evidence / next gate |
|---|---|---|
| SCNet / SCNet-large | [MIT](https://github.com/starrytong/SCNet/blob/main/LICENSE) | [Author confirms MIT and converted-checkpoint redistribution](https://github.com/starrytong/SCNet/issues/35); active port above. |
| Mini-BS-RoFormer-18M | MIT declared in author's model repository | [MIT model card](https://huggingface.co/HiDolen/Mini-BS-RoFormer-18M/blob/main/README.md); separate architecture/checkpoint qualification from shipped V2.5. |
| Mini-BS-RoFormer 8.83M | MIT declared in author's model repository | [MIT model card](https://huggingface.co/HiDolen/Mini-BS-RoFormer/blob/main/README.md); separate architecture/checkpoint qualification from shipped V2.5. |
| MossFormer2_SS_16K | [Apache-2.0](https://github.com/modelscope/ClearerVoice-Studio/blob/main/LICENSE) | [Official weights declare Apache-2.0](https://huggingface.co/alibabasglab/MossFormer2_SS_16K/blob/main/README.md). |
| GTCRN | [MIT](https://github.com/Xiaobin-Rong/gtcrn/blob/main/LICENSE) | Checkpoints are inside the official MIT repository; separate explicit weight-scope confirmation not located. |
| UL-UNAS | [MIT](https://github.com/Xiaobin-Rong/ul-unas/blob/main/LICENSE) | Checkpoints are inside the official MIT repository; separate explicit weight-scope confirmation not located. |
| DBS-TIGER-DnR | [Apache-2.0 with retained third-party MIT notices](https://github.com/JusperLee/Dynamic-Band-Splitting#license) | [Official model card declares Apache-2.0](https://huggingface.co/JusperLee/DBS-TIGER-DnR). |
| ZipEnhancer | [Apache-2.0 in ModelScope](https://github.com/modelscope/modelscope/blob/master/LICENSE) | [Exact official weight listing](https://www.modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base) declares Apache-2.0. |
| DeepFilterNet3 | [MIT or Apache-2.0 for code](https://github.com/Rikorose/DeepFilterNet#license) | Explicit checkpoint-redistribution scope remains unconfirmed; [issue #712](https://github.com/Rikorose/DeepFilterNet/issues/712) has no maintainer clarification. |
| SAM Audio family | [Custom SAM License](https://github.com/facebookresearch/sam-audio/blob/main/LICENSE) | Same custom terms cover trained weights; [official checkpoint access is gated](https://huggingface.co/facebook/sam-audio-base). Requires a separate license review; not a permissive MIT/Apache candidate. |

### Mini-BS-RoFormer V2.5 — CPU qualification complete, 2026-11-01

- Owner: model-port team (native graph, blueprint/converter/reference, integration, quantization/validation); starting source `1dd0bf6fb9e7a8bf5849cb7a14605b2234e6ee93`.
- Delivered behavior: native support for `HiDolen/Mini-BS-RoFormer-V2.5-46.2M` with four stereo stems, original chunking, F16/Q8_0/Q4_K weights, and optimized ggml inference.
- Acceptance: pinned original Python stages and complete stems; strict Q8 cosine >0.98 and Q4_K >0.94, shape/finite/amplitude checks; same-input warm performance at least matching the Python blueprint on each qualified device; CLI/C ABI and separation wiring tests. Preserve sensitive tensors at sufficient precision based on measured errors.
- Implemented: pinned converter/original-reference capture, native cached ggml graphs, precision policy, full 144-backend production build, generated catalogues, and CLI/server/Session integration. Final F16/Q8_0/Q4_K Session/CLI checks pass cold/warm and changed-input reuse, fresh-session agreement, owned results, neutral-filename detection, getter bounds, and selected-stem WAV agreement.
- CPU optimization: supported Linux x86 AVX512 BF16 hosts select packed BF16 matrix operands with F32 accumulation and other neural operations; the portable CPU path stays F32. Shared conversion nodes, 96-row matrix blocks, exact-size frequency attention, and common affine decoder projections reduce runtime. The selected production library is `f862d6bd1079bb787695f44d0c5fad281488bb4c6f391bfe09b3e80e4e60608d` (SHA256), with all acceleration overrides unset.
- Quality: all three variants pass all 25 required stages against the pinned original F32 blueprint with the genuine CrispEmbed comparator. Minimum whole-tensor cosine is F16 `0.999978781`, Q8_0 `0.999848187`, Q4_K `0.985801816`; the F16 gated-row minimum is `0.999764860`. Genuine CrispEmbed and CrispASR quantizers produce byte-identical Q8_0/Q4_K artifacts. All three no-BLAS waveform fallback checks also pass.
- Performance: on the recorded AMD EPYC 9V74 CPU at two threads, all three variants beat the original published BF16 loader's `separate(batch_size=4)` medians across three alternating pairs. Eight-second speedups are F16 `1.014222x`, Q8_0 `1.215138x`, Q4_K `1.142296x`; twelve-second speedups are `1.178146x`, `1.169934x`, `1.071020x`. The twelve-second run's memory-limit interruption, seven retained pairs, two resumed Q4_K pairs, and separate untimed metric checks are explicit in the evidence. No completed timing was replaced.
- Publication and scope: [PR #563](https://github.com/CrispStrobe/CrispASR/pull/563) carries the implementation and exact-head hosted checks. See [the qualification report](docs/mini-bs-roformer-validation.md) and [portable evidence](docs/historical/mini-bs-roformer-v25-cpu-validation-2026-11-01.json) for hashes, retained failed experiments, and recovery details. These measurements qualify the recorded CPU profile on one implementation-parity fixture; GPU speed/parity, other hosts, and held-out source-separation quality remain unmeasured.

### Main integration follow-up — 2026-10-31

- Owner: audit repair team; source `d71788aa769334940d12096b549f5edd2f7770e7`.
- Evidence: current main's complete tree equals the delivered repair tree `1695e0835a492e5e2018bfafffe4ff6ded3ea0ea`; all 79 changed files are present and identical. The 131-case local parity rerun passes.
- Missing behavior: repair the actual `linux-unit` build failure in CI run `41196253916` and explicit CPU-backend-header lint failure in run `41196253931`; retain all numerical gates.
- Completed locally: reproduced and repaired three Omnivoice test calls missing the new thread argument and two missing direct CPU-backend header includes. The complete configured CPU/CBLAS/OpenMP build passes; 133 performance-parity CTests pass; the strengthened discovery guard checks 49 required cases across 14 executables; all 129 header-lint files pass. See [integration follow-up](docs/post-release-audit-integration.md).
- Broader unit result: 2,164 pass, six skip, and three fail at demonstrated unavailable OS facilities; nine additional OS-dependent cases were excluded and remain unqualified. These results do not establish a complete unit-tier pass.
- Next action: apply the follow-up patch, then rerun CI/Lint on its exact source. The separate hosted Moonshine acceptance failure predates this integration but remains internally undiagnosed; obtain the `heavy-41196253946` artifact and failing inner log before proposing a repair. No upstream publication is included.

### Post-v0.8.49 audit repairs — 2026-10-31

- Owner: audit repair team; starting source `26945b343b855dda9b0bce5e653cd5832c60bf7a`.
- Missing behavior: preserve ArkTTS graph outputs, restore bounded and useful CPU parallelism, correct iSTFT scratch growth, RVQ reduction order, cosine self-similarity, MeanVC2 conditioning/interpolation and Haas dispatch; make numerical regression tests discoverable and wire portable CBLAS consistently.
- Acceptance: production-kernel model-free regression tests, CPU scalar/CBLAS checks, actual CTest discovery, explicit external model/platform qualification jobs, and a reproducible downloadable patch/source bundle. GPU, cross-platform and real-model quality results require their respective workers and fixtures.
- Completed locally: production repairs and test/validation infrastructure on `fix/post-v0849-audit`; implementation/test commit `1b5a16c40118a3b15d53c7dd6bbc66c7458bc203`. Full shared library/CLI build, 131 selected CTests, actual Haas entrypoints, 73 registry cases, 738 exact release comparisons, CBLAS/OpenMP variants, and Go dependency-list consistency passed. See [repair report](docs/post-release-audit-repairs.md).
- Remaining qualification: real-model fixtures/reference captures, autoregressive/full-pipeline quality and timing on the target GPU, macOS/Windows/ARM workers, and MeanVC2 speaker extraction/generic Session conditioning. Historical completion claims below do not establish these gates for this repair.
- Next action: review/apply the downloadable source and patch bundle, then run the prepared manual platform/model gates with qualified fixtures. No publication to the upstream repository is part of this task.

### Current handoff — 2026-10-30 18:05 UTC

Updated 2026-10-30 18:05 UTC: Haas-ja-v1.0 Japanese ASR and MeanVC2 streaming zero-shot voice conversion COMPLETE.
- Haas-ja-v1.0: 600M param Japanese ASR (third-intelligence/Haas-ja-v1.0, Apache-2.0). Reused Parakeet runtime with 2-layer KDA predictor (linear RNN + rank-1 state update + gated RMSNorm). 1.000000 cosine parity on `crispasr-diff` (encoder, KDA predictor, joint network), 0 CER verbatim match on Japanese test audio, 11.3x realtime on Apple M1. GGUFs (Q8_0, Q4_K, F16) published to `cstr/Haas-ja-v1.0-GGUF`. Wired in model registry, backend maps, and feature matrix. Issue #561 CLOSED.
- MeanVC2: 5/5 parity stages passed on `crispasr-diff` (>= 0.999998), 0.0% WER on Whisper ASR intelligibility verification, Q4_K/F16 quantizations verified, Catch2 unit tests + standalone convert harness integrated.

| Priority | Open work | Current evidence / next gate |
|---|---|---|
| 0 | COMPLETE: Audio pipeline & model decoders acceleration across FBank, Resampling, Core Mel, Parakeet KDA, SenseVoice, Paraformer, CTC Beam Search, Wav2Vec2, CTC Forced Alignment, IBM Macaron Conformer Shaw Block Attention, CPU LayerNorm, ConvT Permutation, FireRed ASR, F5-TTS, VoxCPM2, Mel-Band RoFormer, Speaker Diarization, Kokoro TTS, CQT, CQT2010v2, Diarization Smoothing, RVQ, and iSTFT | 1. `src/core/kaldi_fbank.cpp`: Precalculated single-pass power spectrum, sparse Mel filter triangular pruning, and multithreaded frame processing (fbank+lfr frontend dropped 9.1x from 20.4ms to 2.24ms on JFK audio). 2. `src/core/lfr.h`: Direct zero-copy output assembly eliminating intermediate padded buffer heap allocations. 3. `src/core/audio_resample.cpp`: FilterKey Kaiser-sinc caching, branch-free tap interval bounding, tap index striding, and parallel chunks (>2770x realtime, 10s audio resampled in 3.61ms). 4. `src/core/mel.cpp`: Direct pre-emphasis computation fused into center-padded buffer eliminating intermediate allocations; NEON/AVX SIMD vectorized frame windowing; multithreaded non-BLAS projection; chunk-parallel `apply_log`; multithreaded chunk-parallel `PerFeatureZ` normalization; and cache-friendly parallel transpose for `Layout::MelsTime` (92 unit test assertions passed across 3 test cases in `test-core-mel-features`, bit-identical output across 100% of floats). 5. `src/parakeet.cpp`: Reusable scratch buffer on `state.scratch` (zero heap allocations in KDA predictor) and `cblas_sgemv` BLAS acceleration. 6. `src/sensevoice.cpp`: Query embedding table pre-dequantization (query_embed time 0.00ms), chunked multithreaded CMVN & log-softmax, zero-alloc single-pass CTC greedy decode (SenseVoice Small: 19.0x-33.2x realtime on Apple M1 Metal GPU, verbatim JFK 0% WER). 7. `src/paraformer.cpp`: Load-time CMVN and CIF predictor weight caching, parallel chunked Conv1d and Linear alpha generation, precalculated PE inverse frequencies. 8. `src/core/ctc.h`: Replaced $O(N)$ linear scans in `prefix_beam_search` with an $O(1)$ custom-hashed prefix lookup map, speeding up large-vocabulary CTC beam search by >10,000x per frame. 9. `src/wav2vec2-ggml.cpp` & `src/core/cpu_attention.h`: Vectorized SIMD 4-way unrolled dot products (`cpu_attn::cpu_dot`) across Conv1d & GroupedConv1d; 4-way vector unrolled `cpu_online_softmax_accumulate` with zero memory allocation; multithreaded chunk-parallel channel and frame loops with `core_parallel::for_each_chunk` for Conv1d, GroupedConv1d, LayerNorm, InstanceNorm1D, LayerNormCF, and 24 layers of encoder self-attention ($n\_heads \times T$). Gated via `CRISPASR_WAV2VEC2_SERIAL=1` fallback. Live model JFK alignment verified bit-identical. 10. `src/align.cpp` & `src/canary_ctc.cpp`: Chunk-parallel log-softmax across CPU cores (`core_parallel::for_each_chunk`), precomputed skip-blank state invariant eliminating 750k DP branch conditions, inductive Viterbi state bounding ($j < \min(S, 2t + 2)$), and unique token log-softmax pruning in Canary CTC forced alignment. Gated via `CRISPASR_CTC_ALIGN_SERIAL=1` fallback. Paired A/B benchmark (`test-align-ab-bench`): 100% bit-identical timestamps across 22 words, Arm A (serial baseline) median 78.27ms vs Arm B (accelerated parallel) median 20.77ms -> 3.77x-4.13x speedup. 11. `src/core/conformer_ibm.h`: Conformer Shaw Block Attention CPU acceleration (used by Granite Speech and Granite NLE) with cache-friendly contiguous V-matrix streaming accumulation, zero per-block heap allocation with reusable scratch buffers, contiguous pointer dot product acceleration, and multithreaded `core_parallel::for_each_chunk` over $n\_blocks \times n\_heads$. Gated via `CRISPASR_CONFORMER_SERIAL=1` fallback. Paired A/B benchmark (`test-conformer-ab-bench`): 100% exact bit-identical output across 524,288 floats (max_diff = 0.0f), Arm A (serial baseline) median 44.00ms vs Arm B (accelerated parallel) median 5.90ms -> 7.46x speedup (38.10ms saved per block attention). 12. `src/core/cpu_ops.h` & `src/core/conv.h`: SIMD 4-way unrolled mean/var and affine projection with frame-parallel chunking in `core_cpu::layernorm` (5.50x faster, median 1.09ms -> 0.20ms, max_diff 2.62e-6), gated via `CRISPASR_CPU_OPS_SERIAL=1`; multithreaded tile chunking in `core_convt::permute_convt1d_host` (1.85x faster, median 6.00ms -> 3.24ms, 100% bit-identical across 4,194,304 floats, max_diff 0.0f), gated via `CRISPASR_CONV_SERIAL=1`. 13. `src/firered_asr.cpp` & `src/f5_tts.cpp`: Parallelized FireRed ASR CPU matmul over output dimension N (M=1 token decoding) and batch dimension M (beam search batch) using `core_parallel::for_each_chunk`, plus Conformer rel-shift self-attention across (nh x T) and decoder cross-attention (gated via `CRISPASR_FIRERED_SERIAL=1`, 1.85x speedup, max_diff = 0.0f). Replaced unsupported/silent Apple Clang `#pragma omp` with `core_parallel::for_each_chunk` over output channels C_out in F5-TTS `cpu_conv1d`, `cpu_conv1d_dil` (HiFi-GAN resblocks), and vocoder transpose conv upsamplers (gated via `CRISPASR_F5_SERIAL=1`, 2.98x speedup, max_diff = 0.0f). 14. `src/voxcpm2_tts.cpp` & `src/mel_band_roformer.cpp`: Accelerated VoxCPM2 VAE weight reconstruction across output channels via `core_parallel::for_each_chunk` (4.47x faster, median 1.41ms -> 0.32ms, max_diff = 7.45e-9), snake1d per-channel chunk parallelization (3.12x faster, median 1.90ms -> 0.61ms, max_diff = 0.0f), grouped & transposed causal conv1d chunking (gated via `CRISPASR_VOXCPM2_SERIAL=1`). Accelerated Mel-Band RoFormer with precalculated RoPE inv_freq caching (3.30x faster, median 1.61ms -> 0.49ms, max_diff = 0.0f) and `core_parallel::for_each_chunk` across time & frequency transformer bands (gated via `CRISPASR_MEL_BAND_SERIAL=1`). 15. `src/core/spectral_diarize.cpp` & `src/kokoro.cpp`: Speaker diarization pairwise cosine similarity and L2 normalization parallelized via `core_parallel::for_each_chunk` (1.71x faster, median 20.42ms -> 11.95ms, max_diff = 0.0f), gated via `CRISPASR_DIARIZE_SERIAL=1`; Kokoro TTS harmonic source generator Direct DFT loop parallelized via `core_parallel::for_each_chunk` across $T\_har$ frames (3.03x faster, median 3.55ms -> 1.17ms, max_diff = 0.0f) and nearest-neighbor f0 upsampling chunk parallelized (max_diff = 0.0f), gated via `CRISPASR_KOKORO_SERIAL=1`. 16. `src/core/cqt.h`, `src/core/cqt2010v2.h`, and `src/core/diarize_smooth.cpp`: Constant-Q Transform magnitude evaluation accelerated via branch-free tap interval bounding and `core_parallel::for_each_chunk` frame parallelization (4.35x faster, median 25.04ms -> 5.75ms, 100% exact bit-identical max_diff = 0.0f), gated via `CRISPASR_CQT_SERIAL=1`; Basic Pitch CQT2010v2 octave correlation parallelized across filter kernels (2.99x faster, median 1.38ms -> 0.46ms, max_diff = 0.0f), gated via `CRISPASR_CQT2010_SERIAL=1`; speaker diarization smoothing centroid estimation accelerated via single-pass inverse row-norm precomputation (2.03x faster, median 0.42ms -> 0.21ms, max_diff = 0.0f), gated via `CRISPASR_DIARIZE_SMOOTH_SERIAL=1`. 17. `src/core/rvq.cpp` & `src/core/istft.h`: Residual vector quantization Euclidean argmin search chunk-parallelized across time frames via `core_parallel::for_each_chunk` (2.46x-3.60x faster, median 10.58ms -> 2.94ms, 100% exact bit-identical code assignments with 0 mismatches), gated via `CRISPASR_RVQ_SERIAL=1`; Inverse Short-Time Fourier Transform (iSTFT) non-BLAS Hermitian IRFFT and BLAS spec_re/im loops chunk-parallelized across frames (3.48x faster, median 1314.67ms -> 378.20ms, max_diff = 1.16e-10), gated via `CRISPASR_ISTFT_SERIAL=1`. Tests: 13,624+ unit test assertions passed (`test-core-istft` [405 assertions], `test-core-rvq` [29 assertions], `test-rvq-istft-ab-bench` [3 assertions], `test-core-cqt` [11,826 assertions], `test-diarize-smooth` [30 assertions], `test-cqt-diarize-ab-bench` [11 assertions], `test-spectral-diarize` [268 assertions], `test-kokoro-diarize-ab-bench` [5 assertions], `test-align-ab-bench` [343 assertions], `test-conformer-ab-bench` [3 assertions], `test-cpu-ops-ab-bench` [5 assertions], `test-voxcpm2-ab-bench` [5 assertions], `test-firered-ab-bench` [4 assertions], `test-core-mel-features` [92 assertions]). Format 18 clean, wiring checks PASS, test_no_secrets PASS. |
| 1 | COMPLETE: Haas-ja-v1.0 Japanese ASR backend port & KDA predictor integration (#561) | Clean-room KDA predictor in `src/parakeet.cpp`. FastConformer encoder + KDA predictor + TDT joint. GGUF converter `models/convert-haas-to-gguf.py`, reference dumper `tools/dump_haas_reference.py`. Parity: `crispasr-diff` encoder 1.000000, decoder_sos 1.000000, joint_sos_t0 1.000000. Accuracy: 0 CER on `samples/ja_test.wav`. Speed: 11.3x realtime on M1 GPU. Quantized Q8_0 (~626 MB) and Q4_K (~368 MB). GGUFs published to `cstr/Haas-ja-v1.0-GGUF`. Registered in `crispasr_model_registry.cpp` (`haas`, `haas-ja`). Tests: `test-arch-backend-map` (609/609 passed), `test-registry` (8/8 passed). Wiring: `check-backend-wiring.py` PASS, format 18 OK, `test_no_secrets.py` OK. Issue #561 closed. |
| 1 | COMPLETE: MeanVC2 streaming zero-shot voice conversion backend port & performance acceleration (6.6x realtime, 4x faster than audio.cpp) | Clean-room C++ implementation in `src/meanvc2.{h,cpp}`. Unified GGUF converter in `models/convert-meanvc2-to-gguf.py`. Parity: `crispasr-diff` 5/5 PASS (`asr_bn` 1.000000, `gtm_k` 1.000000, `gtm_v` 1.000000, `dit_mel` 1.000000, `vocos_pcm` 0.999998). ASR intelligibility: 0.0% WER on Whisper transcription of converted audio. Speed: 242.9 ms for 1.6s audio (RTF 0.1518, 6.59x realtime vs audio.cpp RTF 0.633). Performance optimizations: dual-matrix GEMM ISTFT (114x faster, 4.19 ms), FP32 weight caching, AdaLN precomputation, RoPE inv_freq caching, zero-heap streaming buffers, and Accelerate BLAS ISTFT extended across `fireredtts3`, `lfm2_audio`, `miotts`, `miocodec`. Quantization: F16 (175 MB RAM) & Q4_K (77 MB RAM). Tests: Catch2 unit tests (`tests/test-meanvc2-params.cpp`) and convert harness (`tests/test-meanvc2-convert.cpp`). CLI: `crispasr_backend_meanvc2.cpp`. Wiring: `check-backend-wiring.py` PASS, format 18 OK, `test_no_secrets.py` 5/5 OK. |
| 2 | COMPLETE: Audio8-TTS (ArkTTS 0.6B) backend port, Metal/GPU acceleration & HF release | Full Dual-AR + Snake vocoder architecture, 1.000000 cosine parity on `crispasr-diff` (7/7 PASS), GPU Metal prefix execution for fast AR + dual-transformer in-place KV caching (~55–80 ms/frame on M1 Metal, RTF ~0.67x; CPU ~190–215 ms/frame), chunked causal vocoder (<2.5 GB peak RAM for 3+ min audio), Q4_K/Q8_0/F16 GGUFs published to `cstr/Audio8-TTS-Realistic-0.6b-GGUF`, 0.0% WER on ASR roundtrips. |
| 2 | COMPLETE: v0.8.49 release cut & tagged | `VERSION` bumped to 0.8.49 via `scripts/bump-version.sh`, synced across Python, Rust, Dart, JS. `RELEASE_NOTES_v0.8.49.md` and `HISTORY.md` committed; tag `v0.8.49` pushed. |
| 3 | COMPLETE: Integrate #559, then #560 | `#559` merged at `777e8ff23`; `#560` merged at `641e9bfab` (CI **40900035576**, Lint **40900041428**, Heavy CPU **40900046409**). Both shipped in v0.8.49. |
| 4 | COMPLETE: Kaggle Whisper loader A/B and same-toolchain v4 | Loader-cache A/B v1 passed (`576.68 -> 318.37 ms`, [receipt](docs/historical/whisper-loader-device-ab-t4-diagnostic-2026-10-29.json)). Same-toolchain v4 completed ([receipt](docs/historical/whisper-toolchain-paired-t4-diagnostic-2026-10-29.json)): `crisp` beats `upstream` (`1.142 s` vs `1.292 s`) but is `+12.3%` vs whisper-only `fork` (`1.017 s`, decode `3.23` vs `2.52 ms/call`); `d28102214` stays on `validate/whisper-integration-20261029`. |
| 5 | Follow-up: Whisper per-step decode gap vs whisper-only fork | Per-call threadpool overhead was ruled out (`21–30 us` total across 27 calls); remaining gap vs `fork` is ~`0.70 ms/call` in decode (`3.226` vs `2.524 ms/call`). Isolate per-op CUDA graph/scheduler difference before merging `d28102214`. |
| 6 | COMPLETE: Original and native step / paired measurements | Granite original steps ([receipt](docs/historical/granite5-original-steps-t4-2026-10-29.json)), CSM original steps ([receipt](docs/historical/csm-original-steps-t4-2026-10-29.json)), CSM native steps ([receipt](docs/historical/csm-native-steps-t4-2026-10-29.json)) and Melo paired v1–v3 ([receipt](docs/historical/melo-original-paired-t4-diagnostic-2026-10-29.json)) are archived. |
| 7 | Qualify remaining upstream safety candidates | Short DTW (`d28102214`) passed CI **40903036393**, Lint **40903042314** and full inference **40903516297** ([receipt](docs/historical/whisper-dtw-short-2026-10-29.json)). VAD offset and vocab-bounds remain on validation branches pending rights-cleared model checks. |
| Holds | #557, #558, #532, #483, #461, #456, MUSA | See the handoff for explicit approval, evidence, device and rights limits. Do not close #557 or publish private paths. |

- OpenVoice stage diagnosis owner: current agent, starting from the accepted paired adapter `8a5bb390b`. The warm converter comparison shows a large CPU-flow versus CUDA-original gap but has no native phase breakdown. Prepare a hosted-only run on the same qualified inputs and application, retaining unchanged waveform gates and reporting stage timers without private audio or embeddings. Do not infer a cause or change neural math until measured.

- Recent-model timing: [Nemotron T4 paired receipt](docs/historical/nemotron-original-t4-benchmark-2026-10-29.json) records one public clip, three measured calls per engine, GPU execution and zero WER. Native F16 and original F32 differ in precision; process medians include model load and do not establish a steady-state ranking. A separate native frame-count diagnostic is prepared. Granite's first paired run failed before inference on a truncated hash; the corrected run produced native warmup timings but failed before original inference because its snapshot omitted the chat template. The repaired third run completed with zero WER and GPU execution; see [the T4 receipt](docs/historical/granite5-original-t4-benchmark-2026-10-29.json) for precision and timing-boundary limits. The [CSM T4 receipt](docs/historical/csm-original-t4-benchmark-2026-10-29.json) records the private original-without-watermark comparison with different precision and load-inclusive timing. The [OpenVoice T4 receipt](docs/historical/openvoice-original-t4-benchmark-2026-10-29.json) records two accepted warm conversions: native CPU flows/CUDA vocoder are much slower than the original CUDA converter. Full original Melo synthesis and comparable step/fork measurements remain outstanding.

- #560 full-recording LID owner: delegated implementation agent, starting source `4023a6080`. Missing behavior: standalone `--detect-language` and automatic CLI LID only inspect the first 15 seconds even when the recording is longer. Add an explicit opt-in that scores windows throughout the recording and reports one duration-aware result; preserve the existing 15-second default. Acceptance: model-free window/aggregation controls, actual CLI caller coverage, and hosted model execution when available. Use only light local tests; no local model build/inference, commit, push, or public issue response. Next: implement and hand off the uncommitted change for review.

- Whisper timing diagnosis owner: root agent, starting source `4023a6080`. Missing evidence: paired process timing includes load and differs by build/CUDA libraries, so the stage responsible for the gap is unknown. Add opt-in stage instrumentation and hosted paired profiling with matched workload and explicit device/quality gates. Keep heavy builds and inference hosted; preserve current benchmark receipts.

- Whisper T4 timing diagnostic COMPLETE: [receipt](docs/historical/whisper-timing-t4-diagnostic-2026-10-29.json). Same-output GPU controls passed; median single-token decode is 2.52 ms for source-built CrispASR versus 2.41 ms for the packaged fork, while model loading is 531 ms versus 293 ms. Builds differ; the cause and target performance remain unproven. A same-toolchain comparison including upstream is running on Kaggle.

- Whisper safety repair owner: current agent, source `802cc6a04`. Port upstream MIT change `8631825d41a2712268813981a9550b04a3f225e5` for very short reflective padding; require before/after bounds control and unchanged normal-length reflection. Full build remains hosted.

- Recent-model benchmark owner: current agent, source `c2bd6701a`. User priority is Granite Speech5 Q4_K, Nemotron F16, CSM and recently repaired Melo/OpenVoice, against their pinned original implementations and relevant ggml forks where available. Use matched inputs, model/quant and decode settings where possible, qualify outputs, measure individual stages/steps and warm steady-state separately from loading, and retain source/device/precision differences. All model builds/inference go to suitable hosted workers; check GPU slot availability before Kaggle submission. Preserve earlier accepted parity campaigns; benchmark measurements need new timed adapters rather than repeating parity jobs. The Whisper pilot was outside this requested model scope.

- Whisper fork comparison COMPLETE, bounded process-level result: Kaggle `crispasr-whisper-fork-paired` version 2 passed all ten GPU-PID and JFK WER gates. Four alternating measured calls each: CrispASR v0.8.47 median 1.468 s, OpenWhispr fork v1.0.0 median 1.017 s. Both use identical pinned model/audio bytes; startup and GPU monitoring are included, builds and CUDA libraries differ. This is not per-step timing or broad model acceptance. Full terminal source/logs retained; [receipt](docs/historical/whisper-fork-t4-benchmark-2026-10-29.json). Version 1 failed before inference due to the wrong packaged executable name and is retained. Next: source-matched step timing and original-implementation comparisons need their own hosted adapters and quality controls.

- Paired benchmark collector owner: current agent, source `df4786900`. Add hosted-only alternating process timing with resource checks, input hashing, warmups and retained failure logs; validate with mocked commands. Step-level adapters and real matched GPU/original comparisons remain separate.

- Benchmark comparison owner: current agent, source `5bcb0bbb8`. Add a model-free comparison of retained paired timing records that rejects mismatched inputs, model identities and settings; report per-step timing only when counts exist. Actual GPU measurements remain hosted and require separately qualified workloads.

- H model publication COMPLETE: the qualified converter, original MIT notice, model card and provenance were published at immutable revision `61741391da62c278148a2c75b6c0c5611d447149`. All four files pass anonymous full-byte SHA-256 readback; no validation audio, target embedding or reference capture was published. [Receipt](docs/historical/openvoice2-tcc-publication-2026-10-29.json).

- I owner: current agent. Source/tag `cc114d2b4a5a9413738f390093e9131576743cb6` / v0.8.48 is on main and the remote tag; exact-target CI **40830218588** (13 jobs), Lint **40830221020** (10 jobs), Secret **40830201135**, Rust **40830201115** and Dart **40830201120** pass. Follow native Release **40833098926** and language wrappers **40833098923** without duplicate dispatches. After native completion, verify all 52 assets, run the native auditor, collect the automatic wheel publisher and Pages, then run the wheel auditor with the accepted native audit ID. Publication is not accepted yet. J waits until both audits and all producers pass.

- #560 bounded routing error COMPLETE, owner current agent after Sol implementation/review. Full current CLI run **40807940665** accepts default/auto Whisper and dedicated Silero language detection without ASR model/HF resolution, multiple inputs, failure exits and ordinary automatic-language transcription. Three actual-caller/resolver controls pass after baseline failures; [accepted receipt](docs/historical/issue-560-lid-cli-accepted-2026-10-29.json). Code `bd1e299e1` has CI **40807943181** (all 13 jobs) and Lint **40807945520** accepted. The issue stays open for the separate full-recording feature after I/J; no public reply or closure.

- H owner: current agent. Full declared F16 profile is accepted on CPU **40825101583** and real T4 CUDA kernel **version 5**. Both pass original inputs/activation/duration, 2 × 27 TCC stages, actual Session/C ABI and all six CLI automatic BERT load checks, repeats/rates and all four unchanged speech/speaker cases. Complete source/log/output/checkpoints are retained; both 120-file private envelopes and checkpoint hashes are verified. [CPU receipt](docs/historical/openvoice-full-f16-cpu-accepted-2026-10-29.json), [CUDA receipt](docs/historical/openvoice-full-f16-cuda-accepted-2026-10-29.json). Failed Q4 receipts stay failed.

- H integration owner: current agent, starting source `2d388274b`. Managed Melo V2 now requests the qualified F16 BERT under the canonical discoverable filename, with both model URLs pinned to revision `35522347b1bed9a913d6894803c5cab929ae42a5`. The actual production resolver → CLI init fixture fails before this change and passes after; explicit codec selection is preserved. BERT Apache-2.0 attribution/full license is retained independently of Melo MIT. Melo V3 is outside this qualification. Candidate `500aaaf03` passes CI **40827487259** (13 jobs; 2,105 unit tests), Lint **40827489979** (10 jobs) and Secret scan **40827480637**. H is accepted. Task I has integrated main and published the immutable v0.8.48 tag at `cc114d2b4` after exact-source CI/Lint/secret and Rust/Dart tests passed. Native producer **40833098926** and wrapper producer **40833098923** are in flight; wheel production and both publication audits remain. Do not bump or tag v0.8.48 again. [Qualification receipt](docs/historical/release-v0848-qualification-2026-10-29.json).

- Owner: current maintainer agent, starting source `42d787586`; collect A/B/D terminal receipts, repair actual failures, and preserve existing runs. Large work stays on suitable hosted workers; local load 0.26 and available memory about 4.4 GiB at resumption.
- A complete: corrected auditor 40736324867 passed; all eight distributions and anonymous readbacks accepted. [Receipt](docs/historical/release-v0846-wheel-audit-2026-10-28.json).
- B: native producer 40711745769 completed successfully (38/38 jobs including publish). Native audit 40751444564 PASSED with accepted full readbacks for all 52 assets. All 14 jobs in wheel producer 40751349609 passed, including PyPI and GPU-index publication. Pages 40776528499 deployed index commit `08ffbfaf1`; public HIP/Vulkan and ARM CUDA v0.8.47 links are verified. Final wheel audit **40789883589** is accepted: all 11 distributions and all anonymous readbacks pass ([receipt](docs/historical/release-v0847-wheel-audit-2026-10-29.json)). B is complete. Do not retag.
- D: 40735433388 completed on EPYC 9V74 with all three actual CPU profiles. Repeated raw arrays independently confirm native/AVX512 Q4 drops `A`, AVX2 Q4 retains it, and every F16 control matches the unchanged original reference. Added a one-word Q4 allowance with mandatory zero-WER F16 transcript and unchanged stage gates in both drivers. Targeted production run 40750908085 at `2c733b9c3` PASSED on EPYC 9V74: Q4 WER 1/23, F16 WER zero, CTC-logit cosine 0.999138. [Accepted receipt](docs/historical/data2vec-production-regression-2026-10-28.json). Do not duplicate. No further capability probes.
- Additional error repaired: normal nightly now fails missing explicitly required stages, matching Kaggle; negative caller controls cover partial/absent captures.
- Resources: light local inspection only; large builds/readbacks/inference on suitable Actions workers.
- Same-family repair owner: current agent; Java/Ruby integer speaker setters also swallow native out-of-range `-2`. Shared native range/public-method fixtures failed before the strict zero-success fixes and pass after: Java 95/9 current/older assertions, Ruby 343 assertions. No model changes.
- Error repair owner: current agent, source `140c02f53`; C# `SetPuncModel`, `SetVoice` and `SetSpeakerId` swallow native `-2` failures. Repaired with public-method negative controls: failed before, 101/35 assertions pass after, using a single compiler process with available memory about 4.9 GiB and load 2.54. Strict zero-success for these explicit operations preserves optional tuning-knob compatibility.
- OpenVoice numerical repair owner: current agent. The three original-recipe fixes pass **27/27 on CPU and T4 CUDA** on identical frozen model/reference bytes; raw waveform cosine 0.99999973, norm ratio 1.000042. The full three-case conditioning/shared-noise/cache and ASR/speaker gates also pass in version 4: [accepted receipt](docs/historical/openvoice-conditioning-accepted-2026-10-28.json). The Session composition also passes (G below). Next qualify a full rebuilt-current library, actual CLI and authorized model publication. No default promotion.
- Current-runtime validation owner: current agent, starting source `24178da9d`. Separate frozen replay is accepted against the v0.8.47 SDK and matching `e2ae679a` ggml headers: resolved dependencies, four overlay symbol owners, 27/27 CPU and 27/27 T4 CUDA stages, raw waveform norm ratio 1.000042. [Receipt](docs/historical/openvoice-current-runtime-replay-2026-10-28.json). Full conditioning version 3 passed native checks but hit a PyAV decoder error; repaired version 4 passes quality. No local model inference or SDK rebuild. Both Kaggle jobs are terminal; no replacement is required.
- C: user requests keeping #557 open and preparing a reply for review; do not post or close. E remains hardware-dependent.
- OpenVoice Session integration COMPLETE: kernel version 2 passes architecture detection on a renamed model, codec/voice setters, native output rates, raw/marked synthesis, exact reseeded repeats, actual CUDA and unchanged content/speaker gates. Preset identity remains unknown; raw validation audio stays private. [Accepted receipt](docs/historical/openvoice-session-accepted-2026-10-28.json). This is the shipped-SDK/model-overlay composition; actual CLI and full rebuilt-current-library qualification remain separate.
- Newly opened #558: reproduced and repaired standalone-marker grouping, with model-free regression controls. Reporter audio/NeMo/CUDA acceptance remains pending; see [repair scope](docs/historical/parakeet-word-boundary-558-2026-10-28.md).

- v0.8.46 is **published**. Native and wheel audits pass (task A complete).
- v0.8.47 (#557 Linux GPU wheels) has an **audited public release**, tagged at `5f87a5626`. Release run
  40711745769 completed successfully with exactly 52 public asset names. Native byte audit 40751444564 is accepted; Python wheel producer 40751349609 passed all 14 jobs. Pages 40776528499 and live index links pass; final wheel audit 40789883589 is accepted (task B complete).
- [Publication receipt](docs/historical/release-publication-2026-10-28.md).

## Completed baseline

- v0.8.45 and v0.8.46 are published. v0.8.46 carries the qualified Nemotron F16
  default; its tag/assets and v0.8.45's must not be rewritten.
- #557 code is merged: Linux x86_64 `+vulkan`/`+hip` and aarch64 SBSA `+cuda`
  wheels and producers, and a `whl/hip` index.
- Earlier completed work is unchanged: Qwen3-TTS #555 voice packs, Granite5
  Q4_K, CSM RoPE, OmniVoice processing, the MMQ archive and the binding fixes.
  See [HISTORY.md](HISTORY.md).

## Open tasks — in order (superseded 2026-11-03: the live list is "NOW — open lanes" at the top; rows below are kept for evidence)

| # | Task | Depends on | Done when |
|---|---|---|---|
| A | COMPLETE: v0.8.46 wheel auditor 40736324867 passed. | — | Accepted receipt committed; do not repeat. |
| B | COMPLETE: v0.8.47 publication verified: release jobs, 52 native assets, three new GPU wheel legs, `whl/hip` + aarch64 `whl/cuda` index entries, native and wheel audits. | v0.8.47 release run finished | Both verifier runs pass; IDs recorded. For transient failures rerun failed jobs in the original producer. Whole redispatch risks different CPU bytes colliding with immutable PyPI; see handoff. Never re-tag. |
| C | COMPLETE: [final #557 reply prepared for review](docs/historical/issue-557-reply-review-2026-10-29.md); keep the issue open. | B | Both audits support the draft claims; reviewed wording is ready. No posting or closure authorized. |
| D | COMPLETE: data2vec-base Q4_K nightly diagnosis and paired Q4/F16 production gate. | — | Cause retained in same-host arrays; model-free guards and actual production regression 40750908085 pass. |
| F | COMPLETE: bounded OpenVoice2 conditioned-cloning CUDA proof; separate current-runtime structural replay accepted. | — | All three 27/28-stage cases, waveform/cache/clip-mean, WER <=0.2 and speaker improvement >0.01 pass. Publication and high-level integration remain separate. See handoff follow-up scope. |
| G | COMPLETE: real OpenVoice Python Session/C ABI validation over the qualified SDK/model-overlay composition; kernel version 2 accepted. | F | Architecture detection, voice/codec/rates/repeatability, raw and marked synthesis, actual CUDA and unchanged ASR/speaker gates pass. Preset identity stays unknown; full rebuilt-current library and actual CLI remain separate. |
| H | COMPLETE: full current library/CLI, original BERT conditioning repair and managed V2 default qualified. | F/G and hosted current candidate | Original input boundaries, TCC stages, Session/CLI, unchanged speech quality, CPU and CI/Lint gates all accepted on the final source. |
| K | COMPLETE: #560 documented detect-and-exit CLI routing. Full-recording aggregation stays a later feature. | Before I | Three caller/resolver controls and actual hosted CLI 40807940665 accept bypass, providers, failures and ordinary transcription. CI/Lint pass at `bd1e299e1`. |
| I | COMPLETE: v0.8.48 published and verified (native audit **40856997446**, wheel audit **40895402248**). | B, H and K | Accepted receipts committed ([qualification](docs/historical/release-v0848-qualification-2026-10-29.json), [wheel audit](docs/historical/release-v0848-wheel-audit-2026-10-29.json)). Never rewrite v0.8.47 or v0.8.48. |
| J | COMPLETE: PR #559 and full-recording #560 validated and merged to `main` (`777e8ff23`, `641e9bfab`). | I; errors before features | Exact-tree CI/Lint/secret and hosted model checks accepted ([receipt](docs/historical/issue-560-exact-tree-integration-2026-10-29.json)). |
| L | COMPLETE (2026-11-02): Lint Deep green again; four cppcheck 2.7 findings fixed (ArkTTS virtual call in destructor, Mini-BS-RoFormer lambda, parakeet null check, sampler comparator). | — | Lint Deep passes on `main`. |
| M | COMPLETE (2026-11-02): #564 MOSS-Transcribe-Diarize Session/CLI forward beam size and optional temperature/top-k/top-p/seed sampling (`src/core/logit_sampler.h`). Greedy stays default; beam wins over sampling. | — | Hosted CPU acceptance **41417217786** passed (`moss-diarize-sampling.yml`, now dispatch-only). Ships in the next release. |
| N | COMPLETE (2026-11-02): #567 parakeet-unified GGUFs carried parakeet-rnnt-0.6b's tokenizer. Converter takes the tokenizer from the unified `.nemo` tar and asserts the last piece is `¥`. Both HF files had only `tokenizer.ggml.tokens` rewritten; JFK exact on q4_k and f16; card corrected (base model, RNNT, NVIDIA Open Model License). | — | Published files verified by re-download. |
| O | Replies only: #562 (Mini-BS-RoFormer usage posted; close once a release includes it) and draft PR #566 SCNet (review posted: graph-cache miss per chunk, short-input abort, server >2ch 500, process-wide GPU pref, no server length cap, leftover push trigger). | Next release / PR owner | #562 closed after release; #566 owner addresses review. |
| E | Real-hardware qualification of `+vulkan` (AMD/Intel), `+hip` (ROCm) and aarch64 `+cuda`. | Hardware access | Clean-venv install, Session JFK transcript matches, GPU backend selected and used, CPU/GPU compared. Recorded per class. |

## External holds — do not schedule speculative repairs

| Front | Missing input / condition | Resume only with |
|---|---|---|
| #532 Canary | Failing German recording, preceding assertion, startup device/build and selected model filenames. | An exact reproducible case; existing CPU/T4 probes did not reproduce it. |
| #483 MMQ | GTX1660/MX150 device access. | Matched OFF/ON correctness and cold-PTX versus warm timing on each real target. Preserve the verified archive/draft. |
| #461 B390 | Intel Arc B390 access. | Current ten-step timing, complete logs/WAVs and listening/original-reference acceptance. Eight-step quality is poorer; retain ten. |
| MUSA | Authorized S5000 host and applicable terms/permissions. | Actual runtime packaging/dependency and speech checks; full redistribution review before image publication, and permission for benchmark disclosure where required. No ordinary hosted SDK execution absent an applicable exception. |
| #456 Nyra | Appropriate model/output rights and distribution review. | Resolved production/hosted, derivative/recipient, output/training, WavLM-provenance and dependency obligations. No port/conversion behind a plain NC switch. |

The user explicitly confirmed these inputs/devices/new permissions are unavailable.
Refresh complete issue threads before resuming if new evidence arrives. Seven
issues are open at the 2026-10-29 check: #456, #461, #483, #532, #557
(implemented and publication accepted; reply held for review) and #558/#560. New PR #559 is reviewed
in [a scoped checkpoint](docs/historical/qwen3-context-pr559-review-2026-10-28.md); CI and
independent caller/runtime checks remain. Keep this feature after active error
repairs. None was closed merely to finish this batch.

## Parked work and historical detail

The handoff contains a bounded research/API inventory. It is not an active
assignment or a release blocker. Audit code and current evidence before
activating anything from [PLAN-ARCHIVE.md](PLAN-ARCHIVE.md); its old NOW/OPEN and
queued labels are historical. `HISTORY.md` records completed work, not a new queue.
All actual machine paths, credentials/account details, storage and job recovery
instructions remain in gitignored local Markdown.

### Issue #589 neutral prompt oracle — controls complete Codex (2026-11-14)

- Isolated `diag/589-prefix-oracle`: audit the retained 7B Q4 neutral disclosure prompt and initial frame conditioning against the upstream processor; no new GPU run or quality threshold change.

- Exact upstream processor/native prompt parity passes 39/39 in both tokenizer modes. Retained Q4 PCM contains all 28*3200 decoder samples (no trim); fresh/postclone prefix differs only at relative L2 0.000038. No paired hidden/latent intermediates retained, so first numerical divergence remains unlocated. No runtime fix or new model run.

### Issue #589 base diffusion configuration — locally checked Codex (2026-11-14)

- Isolated `diag/589-prefix-oracle`: honor base TTS CFG/step controls already exposed by the API, preserving defaults 1.3/20. Weight-free resolver/production-solver controls only; this does not fix the observed default neutral-prefix failure.

- Base and realtime now share parameter/environment resolution; base uses the selected step count for schedule, loop bounds, and final solver update. Four weight-free native config/solver controls pass; default 20/1.3 scalar solver output is byte-identical, nondefault values affect output, and source wiring guard fails against the pre-fix base branch. Existing six token-selection controls pass. Full translation unit syntax check and clang-format18 pass. No model/GPU rerun; this repairs nondefault controls and does not explain the default Q4 neutral failure.

### Issue #589 first diffusion capture — active Codex (2026-11-14)

- Isolated `diag/589-first-frame`, base `a8151a2e`: opt-in bounded first-frame host-buffer instrumentation and same-GGUF upstream-head/scheduler replay. No default change, GPU run, publication or quality claim.

### Issue #589 tiny upstream first-frame replay prerequisite — checked (2026-11-15)

- Existing `diag/589-first-frame`: isolated local diffusers 0.35.2 fallback with
  user site disabled repairs the stalled shared-storage import prerequisite.
  Tiny F32 GGUF reconstruction matches actual upstream head/scheduler exactly at
  seven boundaries; one first-prediction perturbation is reported as 0.25 there.
  [Receipt](docs/vibevoice/first-frame-replay-tiny-control-2026-11-15.json).
- This is control plumbing only. No native/7B model or GPU run occurred; upstream
  prefill replay and earliest native numerical divergence remain unmeasured.

### Issue #589 39-token upstream prefill preparation — tiny controls (2026-11-15)

- Existing `diag/589-first-frame`: added one-layer-at-a-time actual Qwen2 replay
  from same GGUF values, original decoder config, exact effective-input gate and
  chunked LM head. Native runtime/capture pin remains unchanged.
- Tiny39-token/two-layer full-vs-streamed upstream raw blocks are bit-exact.
  Original F32/default-flash native test FAIL remains recorded; matching F16 KV
  plus retained nonflash native outputs passes all four hidden/logit boundaries
  with relative L2 below3.5e-7. Negative .25 perturbation detected.
  [Receipt](docs/vibevoice/prefill-tiny-control-2026-11-15.json).
- No7B/GPU/Vulkan job or production-default change. Raw native block taps are
  still absent; exact insertion sites/layout and real7B limitations are in the
  [prefill replay note](docs/vibevoice/prefill-replay.md).

### Issue #589 gated39-token native raw prefill taps — tiny A/B checked (2026-11-15)

- Existing `diag/589-first-frame`: opt-in raw post-FFN residual taps, before final
  norm, with39-token/shape/64MiB preserved-payload guards and one-block readback.
  Wrapper `--prefill-blocks` validates every expected raw file, not just marker.
- Tiny CPU tap-off/on outputs and retained native hidden/logits are bit-exact;
  two finite raw blocks total9984bytes. Contract controls and internally locked
  compile/A/B pass with per-stage resource, time and peak-RSS records.
  [Receipt](docs/vibevoice/prefill-taps-control-2026-11-15.json).
- Actual7B capture remains blocked: inspected local Q4 has6,225,581,248bytes;
  exact tested SHAff68... pack has7,225,646,272bytes. No download/7B/GPU job or
  production-default change. Earlier precision-control FAIL artifacts preserved.

### Issue #589 explicit prefill-only capture — source/contracts checked (2026-11-15)

- Existing `diag/589-first-frame`: `--prefill-only` implies raw39-token blocks
  and returns after positive prefill, before negative-history/AR/RNG/diffusion.
  Separate completion marker plus exact prompt/embedding/hidden/logit/block sizes
  are required; frame payloads and first-frame-only markers are rejected.
- Guarded fresh native compile and tiny rawtap-off/on A/B pass;3 capture-contract
  tests include malformed/missing-marker and unexpected-diffusion controls.
  Full7B synthesis exit remains unrun because the exact pack is absent.
  [Receipt](docs/vibevoice/prefill-only-control-2026-11-15.json).
- First-frame mode remains available. Real prefill replay explicitly warns that
  its upstream K/V is F32; no matchedF16 real-replay mode or quality claim added.

### Issue #589 explicit F16-KV upstream prefill replay — tiny-qualified (2026-11-15)

- Existing `diag/589-first-frame`: selectable `--kv-precision f16` uses qualified
  rounded DynamicCache, one layer at a time. F32 remains the default and its
  retained raw outputs are unchanged. This matches KV storage, not flash math.
- Guarded tiny full-vs-streamed rounded raw blocks and retained hidden/logits are
  exact; invalid mode/count/input/F16 overflow controls and0.25 perturbation pass.
  [Receipt](docs/vibevoice/prefill-kv-mode-control-2026-11-15.json).
- No native rebuild,7B/GPU run, production-default or threshold change.

2026-12-03 evidence correction and GPU audit: the downloaded raw receipt shows
English logits, CLI and Session PASS; Korean logits FAIL. Earlier English-failure
attribution came from a generic traceback and was incorrect. Independent raw
array metrics reproduce both outcomes; English transcripts independently match.
User explicitly requested one network-enabled GPU kernel. Prepared CUDA/CPU
retained-array audit with pinned artifacts and existing credential dataset; no
model or native build. No threshold/pin/feature waiver. Runtime result pending.

### Whisper short DTW windows and VAD state reuse

- Recovered the short-window alignment and parallel VAD state fixes from the
  October validation branches. The 15 model-free timeline tests pass,
  including one- to four-frame DTW windows and offsets beyond available audio.
