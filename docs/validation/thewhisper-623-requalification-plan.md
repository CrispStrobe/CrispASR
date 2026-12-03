# Targeted repair qualification — producer submitted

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
job144054539821, was submitted once at2026-12-03T06:15:08Z. The API confirms
head `6486d6f8090b832e142e5d25205fc897137dcc1c`; its initial status is queued.
No earlier run existed on this ref. No consumer has been submitted. Keep the
source frozen and await this run's actual terminal result and complete artifact.

At2026-12-03T06:28Z, direct job metadata still reports queued, `runner_id=0`,
empty runner name and no execution steps. The API's queued-job `started_at`
field is not evidence that a worker executed the script. No model result or
failure exists yet. The local read-only status client was stopped; the remote
run was not cancelled. No additional poll loop or duplicate run was created.
The conditional consumer is already authorized; resume from this exact producer
when terminal evidence becomes available, without asking for the same approval.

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
