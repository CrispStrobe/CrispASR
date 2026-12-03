# Targeted repair qualification — completed, Korean gate failed

Frozen source: `6486d6f8090b832e142e5d25205fc897137dcc1c`.
Qualification ref: `qualify/623-precision-20261203`.
The earlier `qualify/623-thewhisper-cpu-20261202` ref remains at
`203ef7fead92786672ca11c4941c1b09dbd8bfe9` for the existing queued GPU audit.

The repair preserves original F32 data in F32-designated output. Its actual
checkpoint [tensor evidence](thewhisper-tensor-prefix-20261203.json) confirms
the old F32 bias had1280/1280 values rounded through F16. Pure and real
NumPy1.26.4 controls pass. Full model qualification remains unrun.

This plan uses the same standard root checkpoint, immutable revision/source
SHA, two public English/Korean clips, package pins and numerical/transcript
gates as the [existing protocol](thewhisper-623-cpu-qualification.md). It adds
no models, quantizations, languages, hardware matrix or performance sweep.
This is changed-source repair qualification, not an unchanged retry.

## Actual authorization and submission

The user approved the explicit queue exception for this two-phase plan. The
exception covers one producer and its same-head consumer only after the producer
succeeds with a verified complete artifact; it changes no model/package/gate.

Producer [47048610521](https://github.com/CrispStrobe/CrispASR/actions/runs/47048610521),
job144054539821, completed **successfully** at exact head
`6486d6f8090b832e142e5d25205fc897137dcc1c`. Artifact15693267104 is complete;
its manifest SHA is `9b853787ad8b9f50881641933efcd307de2bca93c410dabf308e939238f15ae3`.
The repaired model SHA is
`8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3`.
Independent bounded checks verify completion, both finite51866-value references,
EOS, payload identities and matching runtime-source hashes. Audio/PCM/mel/
prompt/flags/source-file identities match the old reference run; reference
relativeL2 differs only1.54e-5 English/7.12e-6 Korean. Full repaired conversion
has therefore executed, but native model acceptance is not established yet.

The [new artifact's sampled F32 bias](thewhisper-repaired-tensor-prefix-20261203.json)
now matches all1280 original F32 values exactly, whereas the old artifact's
sample matched F32(F16(source)). This sample is not a full-model checksum audit.

Consumer [47057549713](https://github.com/CrispStrobe/CrispASR/actions/runs/47057549713),
job144084624777, was submitted once at2026-12-03T07:23:36Z under the existing
conditional authorization. Its API head is the same frozen6486d6f8. It completed **failure** after12m25s. Configure, native build, probe compilation
and execution passed. The worker reached the post-integrity manifest binding
before native execution, enforcing full producer/model/source hashes; this is
not a root-local full-model digest recomputation.

Independent raw-array and transcript audit confirms:

| Clip | Cosine | RelativeL2 | CLI / Session |
|---|---:|---:|---|
| JFK English | 0.9999360138734117 | 0.011768170954395595 | Both exact normalized match |
| ko369 Korean | 0.9927898238244293 | 0.13512478926789895 | UNRUN after logit failure |

The fixed thresholds remain0.999/0.02. The real serialization repair did not
close the large Korean mismatch. The [terminal audit](thewhisper-repaired-native-20261203.json)
binds both raw reference/native array hashes and actual outcomes. Artifact
15696846117 (411484bytes) is retained, archive digest
`d57ec05519094ff83faeeba9d0049be49668148fe2c04a2626e667186afae683`.
Raw job-log SHA:
`3091e678ec84453e2658c3e7b5ed6b75632a6265e87f39204853d00d58da36f2`.

No duplicate or unchanged retry is scheduled. Candidate publication and registry
remain blocked. The approved two-phase qualification is complete as a failed
qualification; an additional diagnostic requires its own admission/scope.

## Original admission blocker and approved exception

The sibling operator guide says `heavy-cpu.yml` is used only when its queue
is empty. Existing scheduled extended run47023942208 is active at job level:
the complete137-job inventory showed61 successful,2 running and74 queued.
Its run-level `queued` status does not mean all jobs are idle. Preserve this
work and its existing successes; do not cancel or alter its matrix.

The single old-array GPU audit remains queued without a failure message. It
does not validate the repair. No second GPU kernel was submitted. The approved exception allowed the single
producer above while that unrelated matrix remains queued; existing work was
not cancelled or altered. This approval does not authorize extra runs or retries.

## Producer command

After admission, submit exactly once:

```sh
gh workflow run heavy-cpu.yml --repo CrispStrobe/CrispASR \
  --ref qualify/623-precision-20261203 \
  -f script=tools/ci-heavy/thewhisper_623.py \
  -f 'args=--phase prepare' \
  -f 'pip=torch==2.6.0 numpy==1.26.4 transformers==4.52.3 accelerate==1.7.0 safetensors==0.5.3 huggingface_hub==0.36.0 openai-whisper==20240930 soundfile==0.13.1 imageio-ffmpeg==0.6.0 --build-constraint=tools/ci-heavy/thewhisper-build-constraints.txt' \
  -f timeout_minutes=120
```

Keep this ref frozen. Record the actual run/job/head, terminal result and
artifact digest. A new complete producer must retain the repaired converted
bytes, original references, provenance and COMPLETE/manifest identities before
any native consumer. No partial artifact or old converted model qualifies.

## Consumer command

Only after that exact-source producer succeeds with a verified complete
artifact, replace `PRODUCER_RUN_ID` with its actual numeric run ID:

```sh
gh workflow run heavy-cpu.yml --repo CrispStrobe/CrispASR \
  --ref qualify/623-precision-20261203 \
  -f script=tools/ci-heavy/thewhisper_623.py \
  -f 'args=--phase validate --producer-run PRODUCER_RUN_ID' \
  -f 'pip=numpy==1.26.4' \
  -f timeout_minutes=120
```

The native CPU gate remains cosine>=0.999 **and** relativeL2<=0.02, followed
by nonempty normalized exact transcript equality through CLI and Session for
both clips. Independently inspect the raw arrays/text/Session JSON afterward.
Retain every failure and unrun stage; do not relax thresholds or infer success
from workflow completion. No registration, model publication or issue closure
is authorized merely by this prepared plan. All heavy work stays off-host.
