# Compact Redux integration direction

Status: **proposed maintainer direction, source review only**, 2026-12-02.
This document records a concrete recommendation for
[PR #616](https://github.com/CrispStrobe/CrispASR/pull/616). It does not record
contributor agreement, permission to run fork workflows, or merge acceptance.

Reviewed snapshots:

- CrispASR main: `fc2547e8609ba66b533eb7bf4aaa2a4f90dd795f`.
- PR head: `7e72c629cd5e363c74c3436f70e46bacbc2e7487`.
- Both snapshots use ggml `7c0a9284329b168cf29642b5c6b4b47abf6094b2`.
- The complete PR description, five conversation comments, reviews and inline
  comments were read. There are no submitted reviews or inline review comments
  in the retained snapshot. The linked standalone Windows fix, #620, was also
  checked.

## Decision to take forward

Use the **ggml dependency-first route** if support for the original compact
file is accepted as a product goal. Move the format and kernels into the
existing `CrispStrobe/ggml` fork, then have CrispASR consume one reviewed
dependency revision. Split format/CPU, consumer loading and accelerator work
into separately reviewable changes. Preserve the contributor's existing
accelerator code and evidence in those splits.

Do not merge the current configure-time patch/export mechanism as the permanent
integration. Moving it into a dependency branch improves review and dependency
maintenance, but **does not resolve ownership of serialized type ID 96**. An
explicit type-ID and legacy-file compatibility decision is a prerequisite to
shipping support by default.

Keep Q2_0 conversion as a separate fallback proposal. Its performance, memory,
losslessness and actual model compatibility in CrispASR have not been
established by this review. A conversion experiment should answer a specific
product tradeoff after the preferred route is discussed; it is not a reason
to repeat the submitted accelerator campaign now.

## Why this recommendation fits the actual patch

The source review found 38 changed files and seven ggml patch files totaling
**1,892 added patch lines**. `cmake/CrispasrCompactRedux.cmake` requires the exact
ggml pin, exports that revision into a build-local source tree, applies a
configuration-dependent patch set and identifies the result by a digest.
That makes a particular source build reproducible. It also creates a second
ggml source integration that must be maintained as the normal submodule moves.

The CPU patch does more than add a model loader:

- Adds `GGML_TYPE_TQ1_G128 = 96` and changes `GGML_TYPE_COUNT` from 44 to 97.
- Adds the 56-byte, 256-weight packed layout with two FP16 group scales and
  scalar, AVX2 and Arm NEON arithmetic.
- Changes `GGML_BACKEND_API_VERSION` from 3 to `0x43525301`, and adjusts module
  discovery so a rejected stock module does not prevent finding a matching one.
- Adds type-trait, GGUF, conversion and backend handling that has to remain
  consistent across the base library and every shipped plugin.

The consumer profile is deliberately narrow: `parakeet_compact_redux.h`
validates the Redux TDT schema, all 697 tensors, names, types, shapes and
metadata before binding to the existing Parakeet graph. It rejects mixed
native/foreign metadata and keeps the existing Q4_K catalog entry unchanged.
These are useful protections to retain when splitting the work.

The application selects CPU for compact Redux by default. Explicit accelerator
selection probes packed-projection support before allocation, and packed
retention is checked after loading. This is stronger than accepting a matching
transcript from an unnoticed CPU fallback; preserve both placement and
numerical controls.

The [owner's maintenance concerns](https://github.com/CrispStrobe/CrispASR/pull/616#issuecomment-7306634863)
and the [contributor's two alternatives](https://github.com/CrispStrobe/CrispASR/pull/616#issuecomment-7331325704)
are therefore still the relevant decision. Neither calls for a speculative
arithmetic rewrite or relaxed test thresholds.

## Alternatives and consequences

| Route | Preserves | Remaining cost / proof | Disposition |
|---|---|---|---|
| Current build-local patched ggml | Original file and packed execution; submitted per-device code | Separate patch stack, pin-specific CMake staging and module ABI maintenance; type-ID decision | Keep as contributor evidence; replace for permanent integration |
| Reviewed dependency in the existing ggml fork | Original compact file, packed storage and existing consumer graph | Fork owns format/kernels; type-ID/legacy compatibility and dependency-bump regression work remain | Preferred implementation direction |
| Convert original weights to existing Q2_0 | Potential reuse of existing accelerator kernels | Original type96 still needs a reader; per-weight conversion, schema mapping, encoder/speech parity, actual memory and timing need proof | Bounded alternative, unmeasured |
| Existing registered Redux Q4_K | Current released format and supported runtime | Does not satisfy direct original-file loading or establish compact packed execution | Preserve unchanged as a control and available product route |

The contributor estimates roughly 36 MiB additional encoder storage for the
Q2_0 alternative. This is an estimate in the discussion, not a measured total
RAM/VRAM result. The PR's 132,120,576-byte packed-encoder count is likewise
not total process or peak device memory.

## Proposed split and acceptance gates

### 1. Agree on the format and dependency contract

Document who owns the type-ID mapping and how future ggml IDs are handled.
Reserve an agreed identifier through the appropriate dependency process, or
define an explicit legacy-file adapter that recognizes the complete validated
profile and maps original wire ID96 to the chosen internal representation.
Do not globally reinterpret every unknown type96 tensor or renumber existing
ggml types. Upstream ID agreement is not established by this document.

Define the module compatibility boundary with the dependency change. The base,
registry and plugins must come from a compatible build. Keep the tests that
reject stock/stale modules, find a compatible module and preserve ordinary
noncompact model loading. Audit the package surfaces shared with other ggml
consumers before changing a module API identifier.

### 2. Submit format and CPU support as the first dependency change

Keep scalar arithmetic as the oracle, with SIMD checks independent of model
loading. Preserve exact packing/scale order, two-block tests, zero Q8_K
activation blocks, malformed/unassigned type rejection, row/shape bounds and
packed-byte readback. Retain the source attribution and complete MIT notice
already included with the submitted implementation.

Require exact-head dependency build/tests and a stock-model regression control
on supported CPU configurations. New source layout or a passing compilation
does not reuse the contributor's old-head arithmetic or speech result as
current-head proof.

### 3. Pin that dependency and retain a narrow CrispASR consumer change

Remove the shadow-source export/patch application and the hard-coded patched
build provenance. Consume the ordinary pinned submodule through the existing
dependency path. Keep the complete manifest check, graph reuse, source-file
digest, packed-retention and unsupported-schema behavior.

Run the exact original model through the real CLI **and session C ABI**, with
normal mmap and the existing no-mmap control. Keep the current Q4_K Redux,
Haas dispatch and incompatible explicit-backend controls. Preserve optional
feature admission while qualification is incomplete; removing a build scaffold
does not justify removing runtime fallback or regression-bisection gates.

### 4. Review CUDA and Vulkan independently, then other experimental devices

For each retained backend commit, review the exact supports-op shape/layout
contract together with dispatch and launch bounds. Require:

- Independent arithmetic on supported and rejected/partial shapes, guard and
  packed-byte checks; supported cases must demonstrate real device execution.
- The same CPU-prepared mel input for complete encoder-output comparison,
  including shapes, finite values, magnitude/error and the existing declared
  cosine/relative-L2 gates. Preserve the submitted thresholds and failed cases.
- Actual scheduler/device placement for all expected packed projections and
  the real CLI/C ABI speech fixture; hidden/unavailable-device CPU fallback is
  a separate passing control.
- Explicit treatment of failure after submission. Selection-time CPU fallback
  does not establish recovery from an asynchronous device/DSP execution error.

Keep Metal and Hexagon as separately gated candidates until their native
runtime gates pass. This preserves the implementation without presenting
offline compilation, translated Vulkan or HVX emulation as native Metal,
FastRPC or full-model target qualification. Do not remove supported product
backends to make the new format pass.

### 5. Finish normal integration and publication acceptance

Review fork workflow and runner changes before authorizing any pending job.
The retained PR head has **17 completed runs with `action_required`**, and no
reported check rollup; these are neither passed CI nor demonstrated compiler
failures. No runs were approved, dispatched or repeated in this review.

Require the final consumer/dependency combination's normal exact-head CI,
lint, privacy, plugin/package and binding results. Rebase against then-current
main and preserve all current successful features. Merge only the scoped,
qualified change; broader device or multilingual claims require their own
evidence. No default, registry replacement or release inclusion follows from
this recommendation alone.

## Existing evidence and its limits

The contributor reports Windows x64 CPU and real RTX3060 Vulkan/CUDA
CLI/C-ABI inference on the digest-pinned 159,121,504-byte file. It retains
264 packed tensors and reports identical JFK text across those routes. The
same-mel encoder comparisons report cosine about 0.99975 and relative L2
about 0.0224 on the GPU paths. The original implementation's segment end is
10.80s versus CrispASR's 10.88s; exact timestamp parity is not established.

That evidence is valuable and should travel with the split commits, with its
original source/tool/model hashes. This review read the submitted source and
receipts; it did **not** independently execute the kernels, download the
model, validate raw device arrays or reproduce the contributor's measurements.

Native Metal inference, Android/Linux/iOS target execution and Qualcomm
QAIC/QuRT/FastRPC full-model execution remain unqualified in the submitted
record. Translated Metal kernels run on Vulkan, cross-builds and standalone
HVX guests do not close those gates. A single English JFK fixture is not
multilingual accuracy or sustained performance acceptance.

The standalone Windows `near` rename is already in main as `f4ab435bd`.
[#620](https://github.com/CrispStrobe/CrispASR/pull/620) is closed after direct
integration with contributor authorship retained; it is not an outstanding
dependency of this decision and should not be reimplemented.

## Proposed reply for maintainer review

The following is prepared text, **not a posted comment or agreement**:

> We prefer the dependency-first direction for the original compact format:
> put the format/CPU support in our existing ggml fork and split the accelerator
> changes into reviewable follow-ups. The CrispASR change can then pin that
> dependency and keep the narrow validated loader, without configure-time
> patching. Before implementation, let's settle ownership of type ID96 and
> compatibility with the original file and existing backend modules. Please
> preserve the current hardware evidence, packed-byte/placement checks and CPU
> fallback in the split. Q2_0 is a useful separate alternative, but its memory,
> parity and performance in CrispASR remain to be measured. The independent
> Windows fix is already on main; thank you for splitting it out.

## Work performed for this decision

Only bounded read-only PR/source review and this document were added. No new
build, model, backend, performance, provider or CI execution occurred. No
GitHub mutation, external-fork query, workflow approval, public message or
maintainer/contributor acceptance was sent. The next concrete task is review
of this direction, followed by the type-ID/dependency split above if accepted.
