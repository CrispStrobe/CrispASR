# CPU acceptance and release preparation — December4

Prepared source: `c0f125b7b7fa05d2af2cc65b81c02a1d5da7ac38`, 117 commits
after v0.8.55. VERSION stays0.8.55; v0.8.56 remains a draft. No bump, tag,
release, model, wheel or registry publication. New model ports deferred.

## Submitted bounded work

| Purpose | Existing run at the exact source | Current proof |
|---|---|---|
| Real CPU #615 HTTP disconnect plus #617 output test | [47284854658](https://github.com/CrispStrobe/CrispASR/actions/runs/47284854658) | Queued; no runner/steps, runtime UNRUN |
| Actual Linux CPU package, release workflow `only=build-linux`, empty `tag` | [47284943826](https://github.com/CrispStrobe/CrispASR/actions/runs/47284943826) | Follow-up: build-linux in progress; checkout/deps PASS, no artifact yet |

Both were dispatched once. The heavy CPU queue was empty before acceptance
dispatch. The source branch is frozen at the tested commit; subsequent docs
checkpoints on main do not change that job. Actual job allocation metadata is
in the [machine receipt](cpu-release-preparation-20261204.json). A queued
`startedAt` value is not proof of worker execution. No new watcher/retry.

The [acceptance method](server-cancellation-cpu-20261204.md) separates default
Parakeet internal dispatch from explicit imported boundaries and requires real
connected/diarization controls and subsequent single-worker reuse. It does not
claim backend-internal instantaneous abort, two-hour/two-worker reproduction,
returned RSS, WER, throughput or GPU correctness. Pure controls8/8 PASS;
privacy5/5 PASS; syntax/diff PASS. Local builds/models UNRUN. Native/HTTP/#617
CTest and final-source normal CI remain unproven until actual hosted results.

## Release content and scope

The draft release notes retain the other owner's Fourier/Whisper additions
from `e7b3c43dee958a32830c0f6805633b17ee91bdb8`. The Whisper padding repair
is merged as `e361fa2b7b1087ad2ee6ca2f995a156c4c5bfa71`: CPU producer
[47101165606](https://github.com/CrispStrobe/CrispASR/actions/runs/47101165606),
consumer[47102800791](https://github.com/CrispStrobe/CrispASR/actions/runs/47102800791)
and operator[47118018328](https://github.com/CrispStrobe/CrispASR/actions/runs/47118018328)
provide the retained scope; both original-reference clips' logits/CLI/Session
passed and operator tests2/2 passed. Exact PR head CI47151858375 and
lint47151880698 passed before merge. These are retained runs, not new checks
of this documentation tip or an uncreated release target.

Kaggle provider version2 remains pending at its prior queued snapshot; no
second GPU submission/cancellation in this phase. CUDA/Metal Whisper, #610
GPU memory behavior and #613 corrected-model CUDA/session behavior remain
explicitly unproven. Do not extend CPU acceptance into those scopes.

## Package inspection and publication gates

The dispatched dry run uses main, not a tag. All native attach steps require
a nonempty tag/tag push, and downstream wheel setup requires a tag-shaped
trigger ref; main does not satisfy it. Rust/Dart publication remains tag-only
or a separate explicit dispatch. None was requested.

When the Linux build completes, inspect `crispasr-linux-x86_64.tar.gz` from
this exact run: binary/version and hash inventory, `$ORIGIN` dependency
resolution for CLI/quantizer, included OpenBLAS/libgomp when linked, LICENSE
and THIRD_PARTY_NOTICES. Preserve the release workflow's actual
`check-bundled-deps.py` gate and any failure. A source build or green unrelated
job cannot certify the archive. Other platform/wheel/binding candidate assets
are UNRUN; no complete release inventory is claimed.

Before a future publication, freeze the selected candidate, run normal
exact-target CI and required acceptance, choose the final version and use
`scripts/bump-version.sh` to synchronize version files and create its annotated
tag. Verify checks on that actual bump/tag target, all intended platform
assets/notices and downstream native/wheel/wrapper readbacks. Publication is
a separate action after these gates, not performed by this preparation.

Follow-up on continuation: Linux job144879249004 started at07:00:10UTC;
checkout/dependency installation passed, Build started07:00:37UTC and remains
in progress in the retained snapshot. Package/upload have not run, and the
artifact listing is empty. Validation helper jobs remain queued. CPU HTTP
acceptance remains queued/steps[]. Fresh Kaggle readback at
2026-12-04T07:04:04.711990+00:00 remains QUEUED/failureMessage null.

Current concrete blocker: awaiting the active Linux build/package result,
allocation for CPU acceptance, and GPU execution. No new failure or source
repair is demonstrated. No controls rerun, additional dispatch, local native
execution or publication. Preserve existing work until actual terminal proof.
