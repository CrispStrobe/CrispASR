# CPU server cancellation acceptance — December4

User authorized a targeted #615 acceptance and release preparation while CUDA
qualification waits for a worker. Issue description and all comments were read
(no comments at this snapshot). This checks existing code, not a new model port.

The [hosted worker](../../tools/ci-heavy/server_disconnect_acceptance.py) builds
one immutable source with native CPU dispatch disabled and all GPU backends off.
It also builds/runs the existing #617 TXT/SRT speaker-label CTest. Weights and
builds stay on the hosted runner, never the constrained local user.slice.

Models are fixed by full repository revision, size and SHA256 in the worker:
Parakeet v3 Q4_K (417894912 bytes) and Nemotron3 Sortformer Q8_0 (107012128 bytes).
The public source-tree JFK fixture is hashed, verified mono16kHz signed16-bit,
and repeated eight times for a bounded long-form input. No reporter-private
audio, model conversion, quantization, tolerance change or publication.

Five HTTP cases are required on one real CPU server/model worker:

1. A connected short transcription must return nonempty text/segments and
   speaker data; raw logs must show actual Sortformer completion.
2. Default long-form dispatch: close the fully uploaded socket with TCP RST
   after observed busy state and actual Parakeet entry. Require cancellation
   before diarization and return to idle, with no successful-completion log.
3. Another connected transcription/diarization must pass on the same server.
4. Repeat cancellation with explicit imported eight-slice boundaries. Require
   the between-slices cancellation, skipped diarization and idle state.
5. Require another real successful request on that same worker.

No production delays or graph changes are introduced. Imported slices are a
separate deterministic scheduling case, not the reporter's default setup.
Parakeet's default internal chunking hands the backend one whole server slice;
its current check may therefore wait for that backend call to finish. We do
not claim cancellation inside arbitrary backend operations or a30-second stop
bound. The one-worker bounded fixture does not replicate the reporter's
two-hour/two-worker input, demonstrate returned RSS, establish WER/speed or
qualify CUDA. Observed disconnect-to-idle timing is diagnostic only.

Pure rejecting controls exercise the receipt predicate (including rejection of
before-start-only, missing/duplicate cancellation, actual diarization/normal
completion after cancellation, and missing backend entry) and local execution
refusal. They do not prove the real HTTP behavior. All raw native/server logs,
responses, exact source/model/audio identities and partial receipt survive a
failed hosted run. No zero-test CTest success is accepted.

Initial source check:8/8 pure controls PASS; real build, #617 CTest and HTTP
cases UNRUN until the exact-source hosted result is recorded. Do not equate
that result with original-model or release-asset acceptance.

## Submitted source

One exact-source hosted run[47284854658](https://github.com/CrispStrobe/CrispASR/actions/runs/47284854658)
is queued at `c0f125b7b7fa05d2af2cc65b81c02a1d5da7ac38`, job144878952771,
runner_id0 and steps[] at the retained readback. This is a concrete hosted
allocation blocker, not runtime acceptance. See the [combined release
receipt](cpu-release-preparation-20261204.json) for source hashes and actual
checks versus UNRUN work. No unchanged retry.
