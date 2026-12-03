# TheWhisper standard-checkpoint CPU qualification

Status: reference producer/audit passed; native qualification failed the Korean logit gate. No promotion.

The first frozen source was `086ae5b7550691363cfe7aef9a8a9034955eceaf`.
Producer [46963069098](https://github.com/CrispStrobe/CrispASR/actions/runs/46963069098),
job `143756271566`, failed in **Install extra pip packages**:
OpenAI Whisper's isolated wheel-requirements hook imports `pkg_resources`,
which is absent from the unconstrained build environment. The actual producer
script did not run; no source weights, converted model, reference or native
acceptance result was produced. Its failed log is preserved; no unchanged
retry or native consumer was submitted.

The repair adds `tools/ci-heavy/thewhisper-build-constraints.txt`, pinning
setuptools80.9.0 only inside the isolated build. The official PyPI wheel was
SHA-verified (`062d34222ad13e0cc312a4c02d73f059e86a4acbfbdea8f8f76b28c99f306922`)
and inspected to confirm it includes `pkg_resources/__init__.py`; no package was
installed/executed locally. Pass
`--build-constraint=tools/ci-heavy/thewhisper-build-constraints.txt` in the
workflow's existing `pip` input along with the unchanged runtime pins.
[Pip's build-constraint mechanism](https://pip.pypa.io/en/stable/user_guide/#build-constraints)
keeps this isolated from the installed runtime package selection. No workflow
or global environment change, build-isolation disable, Whisper/model version
change, SDK change or relaxed gate is part of this repair.

Repaired producer: [46966980070](https://github.com/CrispStrobe/CrispASR/actions/runs/46966980070),
job `143770586751`, source `ddce2cabdab81ea4da2df95cdb5c680a4268d7ba` on
`qualify/623-thewhisper-cpu-20261202`. This run is terminal failed. Both failed
runs remain evidence; no native consumer or model-acceptance claim has been made.
Move the qualification branch only after terminal failure, then freeze the next
producer source for its eventual same-source consumer.

The repaired producer46966980070 passed dependency installation, confirming
the setuptools constraint. It then failed before original-reference inference
because the runner had no `ffmpeg` executable. Its converted F16 and source
metadata remain retained in [artifact15652912896](https://github.com/CrispStrobe/CrispASR/actions/runs/46966980070/artifacts/15652912896),
archive digest `d36cda6187eda62a1a092219bd5030b96f6410ab88d3d0b5a52334726abd9b75`.
The artifact is partial and has no completion marker; it is not native or
reference acceptance and cannot be consumed as a completed producer.

The next source repair declares `imageio-ffmpeg==0.6.0`, resolves its decoder
executable explicitly and runs a version preflight before source-weight
download/conversion. Its exact binary SHA is added to reference provenance.
No model math, converter mapping, precision or numerical/transcript gate changes.
At that repair checkpoint, reference inference and native acceptance had not
completed. The repaired producer uses the unchanged pinned dependency input plus `imageio-ffmpeg==0.6.0` and the
same isolated build constraint. No workflow-wide decoder/package change is needed.

Decoder repair checks: AST and three new pure mock controls pass: preflight
occurs before download/model work, a missing executable fails closed, and a
wrong decoder-package version fails closed. No decoder/model/network execution
was used in these local controls. Hosted decoding was subsequently exercised
by the successful producer below.

Decoder-repaired producer: [46972536328](https://github.com/CrispStrobe/CrispASR/actions/runs/46972536328),
job `143790929708`, frozen source `203ef7fead92786672ca11c4941c1b09dbd8bfe9`.
Submitted after Pages46971792009 succeeded and fresh queued/in-progress lists
were both empty. Both earlier failed results remain excluded as consumer
inputs; their absence of completion markers is not waived.

Producer46972536328 completed successfully (job143790929708,5m18s).
Artifact15657835502, `heavy-46972536328`, archive1,492,984,604bytes;
GitHub archive digest `06cd46c5a77fb933558c4f4039929cd10a88e59152a2aa1e6499e91560e68300`.
Its log records completed original-reference text for both English and Korean.
Independent bounded evidence audit verified COMPLETE → manifest SHA
`3ed82c80f8d3dbe8ab81bb51814d98c05763cdb558dcf376673bd6963e493628`,
both case JSON/logit hashes, finite/nonzero51,866-element arrays and EOS on both
references. Converted-model SHA in the producer manifest is
`9ccf13cbe22483463668ab12b2162a85c298a03b7a21f2e3fdf9f6202d110f26`.
Only376,717 archive-body bytes were transferred to the shared host using explicit
HTTP206 ranges; model payload was not downloaded locally. GitHub's full archive
digest is reported, not independently recomputed locally. The consumer verifies
all prepared payload hashes remotely before using them.

Native consumer [46974908702](https://github.com/CrispStrobe/CrispASR/actions/runs/46974908702)
was submitted at the **same frozen source** after fresh queued/in-progress lists
were empty. Its input is `--phase validate --producer-run 46972536328`, with
`numpy==1.26.4` only. Job143799564161 failed after14m22s at the Korean
logit gate: cosine0.992777336 (required >=0.999), relativeL2 0.135223685
(required <=0.02). The native build and probes ran. English logits/CLI/Session passed; Korean
logits failed and Korean CLI/Session transcript checks were not reached. This is a real
failed qualification; no tolerance, source pin or feature changes are justified
by that aggregate alone.

Consumer artifact15656803701 (`heavy-46974908702`,411,483bytes) is retained;
GitHub archive digest
`bb4a58d22f2426acecc8ae9a79733e20aa0f875eeeca7a38647c6c7a097873b1`.
Raw job log SHA256:
`fb64dbff582e6795ceaaf43b70b551b3781cfd3d21ed879ef43525567457f695`.
On2026-12-03, recovered headroom admitted local acquisition and an independent
stdlib raw-array audit. Both native/reference vectors are finite and51,866-wide;
the recomputed metrics agree with the retained receipt within1e-12. English
cosine0.9999363921088451, relativeL2 0.011668021618322571 passes. Its CLI and
Session texts independently match the reference after the declared normalization.
Korean cosine0.9927773356766457, relativeL2 0.13522368530545328 fails.
The top predicted token agrees, but that does not waive the failed logit gate.
No numerical cause has been established. No local model or native build ran.

Correction: an earlier report attributed the generic traceback to English.
The actual per-case receipt establishes the outcomes above; Korean CLI/Session
alone remain unrun. The earlier attribution was incorrect.

## GPU audit preparation

Independent source work subsequently found and repaired premature F16 rounding
in F32 converter outputs. The [precision repair](whisper-converter-precision-20261203.md)
has a retained failing baseline and4/4 passing bounded controls; actual model
requalification remains unrun. The queued audit uses the original retained
artifacts and cannot validate the repaired converter.
The same four controls also pass using an isolated, SHA-verified NumPy1.26.4
wheel matching the producer pin; its actual-loop baseline reproduces2FAIL/2PASS.
That adds NumPy casting/file-write proof without any Torch/model execution.

The sibling Kaggle guide was read in full. An offline CPU route was prepared
but never published; the user subsequently explicitly requested one GPU kernel
with network access. The [GPU audit source and delivery contract](../../tools/kaggle/thewhisper-623-logit-audit/README.md)
replaces that route. It uses the existing private credential dataset and fetches
pinned owned GitHub evidence directly, avoiding a new staging dataset. Credentials
are not forwarded to artifact storage. Model payload is excluded by bounded
selected-member ranges; the small native archive gets full SHA/CRC verification.

The script performs actual CUDA float64 dot/norm calculations and independent
stdlib calculations, requires agreement with the retained failed run, and keeps
the original thresholds. This is retained-array CUDA evidence, not execution of
the ASR CUDA backend. No model, conversion or native build runs in this kernel.
Preinstalled-torch/P100 incompatibility is an explicit blocker, with no hardware
lottery/re-push loop. GPU audit version1 was accepted by Kaggle and its uploaded source was pulled
back and hash-verified: `93dba311b8a46296201bb7867e7c324591e2bec8a22e5e0bc4b198170e3e8c1d`.
Checkpoint `4b08f8d7d` is pushed on main. Initial provider status is QUEUED;
latest direct status at2026-12-03T04:42:41Z is QUEUED with
`failureMessage=null`; this is not runtime proof or a diagnosed quota issue.
Final AST/import/JSON checks, two pure numeric
controls, both retained-array recomputations, six downloader mocks and an actual
bounded acquisition pass. Five privacy checks pass unskipped. No re-push loop;
await this version's actual terminal report before any new action.

Local prerequisites:16 pure controls pass; the actual C++ probe passes single-TU
syntax; all5 privacy checks pass unskipped. These do not establish model parity.

This task follows [#623 triage](issue623-model-triage.md). It qualifies only the
ordinary root checkpoint at `TheStageAI/thewhisper-large-v3-turbo` revision
`27cace36991425c1836e6c5bc7ed1010a313c74e`, not Elastic XL/L/M/S, CoreML,
compiled engines or the vendor SDK. No registry entry or published quant is
created by this validation.

The [machine-readable receipt](thewhisper-623-cpu-20261202.json) records exact
source/run/artifact identities, retained failures, actual checks and scope.

## Immutable inputs and phase separation

Source safetensors: 3,235,581,408 bytes; SHA256
`e64bba564f1a50277c1731e5b7a4722a8fa6c1bde0c3da4759f642dec0533002`.
The producer downloads only the named root tensor/tokenizer/config/card files,
verifies the exact source size/hash and architecture, and uses the existing
Whisper fine-tune converter. Installed OpenAI Whisper mel assets replace an
external GitHub checkout. The converter child exits before the original
Transformers reference loads, avoiding simultaneous full model instances.

The producer retains the F16 GGML, source metadata/attribution, two canonical
PCM16/16k audio fixtures, reference features, real prompt IDs, teacher-forced
last-position logits, decoded tokens/text and complete hashes in `prepared/`.
`COMPLETE.json` pins `manifest.json` only after every case succeeds. The heavy
workflow uploads this producer result before any native consumer runs. A failed
producer remains failed; no stale marker or unchecked bytes are consumed.

The consumer requires a successful producer run at its exact source commit,
checks completion/manifest/payload/source/ggml identities, downloads that exact
artifact, then builds the actual CPU CLI/library and public-API logit probe.
Producer/source model weights and reference execution never run on the shared
5 GiB host. One native model process runs at a time.

## Cases and declared gates

Only repository public fixtures `samples/jfk.mp3` (English) and
`samples/ko-369.wav` (Korean) are used, with source, decoded WAV and PCM hashes.
Language hints, transcription task, greedy one-beam decoding, no timestamps,
reference precision, attention implementation, prompt IDs and package versions
are recorded. Reference token-budget truncation without EOS is a failure.

- The public `whisper_set_mel`/encode/decode probe receives the exact original
  reference mel and prefill IDs. This isolates a bounded encoder+decoder logit
  comparison from native frontend differences. It is not a separate per-layer
  frontend/encoder diff or a free-running decoding result.
- Logits require equal nonempty shape, all finite values and nonzero norms,
  cosine >=0.999 and relative L2 <=0.02. Norms/ratio survive in the receipt;
  cosine alone cannot hide uniform scale drift. These fixed gates are declared
  before model execution and are not relaxed in response to a failure.
- The actual CLI and public Python Session/C ABI each transcribe the same
  audio on CPU. Both must match the original reference after Unicode NFKC,
  casefold, whitespace and punctuation removal. Letters from every script,
  digits and symbols remain. Nonempty normalized CER0 is required, with raw
  output retained. No phrase-presence shortcut or foreign-script filtering.
- Both cases must complete. Missing output, nonzero exit, timeout, empty text,
  mismatched identity or a failed control produces a failed receipt. The first
  failing stage and unrun later controls remain explicit.

Pure controls include a cosine1/scale2 negative case, shape/empty/nonfinite/zero
rejection, and foreign-script transcript insertion. They run before producer
and consumer work. Local pure-control success and C++ syntax do not qualify a
model, numerical parity, actual native inference or CUDA.

## Scope and artifact retention

The HF reference and CLI arm request no timestamps. The public Session arm
retains its native default timestamped decoding/token-timestamp behavior in
`src/crispasr_c_api.cpp`; it is a separate content/surface gate against the same
reference transcript, not proof of identical decoder conditioning or timestamp
parity. The same-mel logit probe alone uses the exact supplied HF prefill. A
Session-only mismatch must preserve this recipe distinction before attributing
it to model arithmetic; no production defaults or acceptance thresholds are
changed to hide it.

Full converted-binary SHA/header and source/tokenizer identities are checked.
A complete converted tensor-payload equivalence audit is not claimed. Raw
same-mel logits and two decoded-output comparisons are additional real gates,
not universal multilingual/quant/device qualification. Exact source, packages,
model/audio hashes, binaries/dependencies, outputs and phase logs are retained;
failed reference/native outputs must not be overwritten by an unchanged retry.
The prepared artifact uses the workflow's finite retention; durable publication
or registry support needs a separate reviewed attribution/hash/acceptance step.

No latency, RTF, GPU placement, VRAM floor, quantized accuracy or broad supported
language claim follows from this bounded CPU run. All other models/backends,
features, numerical/sanitizer/performance gates and SDK pin remain unchanged.

## Execution

Use `heavy-cpu.yml` only after inspecting the existing queue and duplicate work.
The queue and in-progress lists were empty at task admission. The current usage
policy sends CPU work elsewhere when that queue is occupied; it does not permit
GPU build farms or concurrent local heavy work.

Entry: `tools/ci-heavy/thewhisper_623.py --phase prepare`; after the exact producer
is successful and checkpointed, use the same frozen source with
`--phase validate --producer-run RUN`. Both paths refuse non-hosted execution.
Do not replace an artifact identity with a filename or use another source's
success as current-head proof.


2026-12-03 evidence correction and GPU audit: the downloaded raw receipt shows
English logits, CLI and Session PASS; Korean logits FAIL. Earlier English-failure
attribution came from a generic traceback and was incorrect. Independent raw
array metrics reproduce both outcomes; English transcripts independently match.
User explicitly requested one network-enabled GPU kernel. Prepared CUDA/CPU
retained-array audit with pinned artifacts and existing credential dataset; no
model or native build. No threshold/pin/feature waiver. Runtime result pending.
