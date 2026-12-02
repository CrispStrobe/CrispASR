# Release readiness and issue reconciliation — 2026-12-02

## Audited source and scope

This audit uses `main` at `fc2547e8609ba66b533eb7bf4aaa2a4f90dd795f`.
`VERSION` is still `0.8.55`; the latest published release is
[v0.8.55](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.55), published
2026-11-21. There are 86 commits from that tag to the audited source. A later
commit containing this report is a different CI head and must be checked as such.

The current snapshot has 14 open issues and one open PR. Issue descriptions,
all retained comments and recent owner/reporter follow-ups were read. Source and
registry entries were checked before classifying a request as implemented.
This work is a read-only source/evidence audit plus documentation changes: no
build, test, model inference, provider job, CI dispatch, version bump, tag,
release publication or issue closure was performed for this report.

## Existing exact-head workflow evidence

All 11 workflow runs reported for the audited commit completed successfully.
This states the reported workflow conclusions, not universal hardware/model
coverage or a new release-asset audit.

| Workflow | Exact existing run | Conclusion |
|---|---|---|
| Docker Smoke | [46932365690](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365690) | success |
| Moonshine ONNX and native stream acceptance | [46932365817](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365817) | success |
| Lint | [46932365724](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365724) | success |
| Piper Windows Live | [46932365643](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365643) | success |
| Secret scan | [46932365722](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365722) | success |
| Bindings Tests (Ruby) | [46932365671](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365671) | success |
| pages-build-deployment | [46932365499](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365499) | success |
| Build WASM | [46932365714](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365714) | success |
| Regression (nightly) | [46932365727](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365727) | success |
| CI | [46932365749](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365749) | success |
| Lint Deep | [46932365707](https://github.com/CrispStrobe/CrispASR/actions/runs/46932365707) | success |

## Implemented work awaiting release or feedback

Open issue state does not imply missing code. None of these rows authorizes an
automatic issue closure or substitutes ordinary CI for the named missing proof.

| Issue | Actual source / existing evidence | Remaining bounded action |
|---|---|---|
| [#615](https://github.com/CrispStrobe/CrispASR/issues/615), stop abandoned transcriptions | `2a4e826d9` passes `req.is_connection_closed` to transcription dispatch; checks occur before processing, between long-form slices, and before diarization. | Include in the next release and retain client-disconnect acceptance on the reporter's long-form/diarization path. This is cooperative cancellation between slices, not an instantaneous interruption of any backend operation. |
| [#617](https://github.com/CrispStrobe/CrispASR/issues/617), clean subtitle text | `7a742d2e4` adds `--no-speaker-labels`; `tests/test-issue-617-speaker-labels.cpp` checks the default and suppressed TXT/SRT writers. Diarization remains enabled. | Release and reporter/Subtitle Edit confirmation. Do not implement the flag again. |
| [#618](https://github.com/CrispStrobe/CrispASR/issues/618), newer GigaAM models | v4 offline port `fe9de1e0d` and Multilingual-v2 offline port `bf0a3e74c` exist; pinned Q8_0 entries are in `src/crispasr_model_registry.cpp` (`db3857a06`, `fc2547e86`). | Release the offline support. Streaming and GigaAM's own long-form VAD remain separate work; do not treat an older “no published GGUF” note as current. |
| [#614](https://github.com/CrispStrobe/CrispASR/issues/614), Jais-ASR | Backend `a91e36977` and pinned Q4_K registry entry `9d23b23a6` exist. The [owner's report](https://github.com/CrispStrobe/CrispASR/issues/614#issuecomment-7344239728) records F16/reference and bounded FLEURS results. | Release and real Arabic-dialect feedback. The owner deliberately left the issue open for feedback; the bounded reference clips are not blanket dialect qualification. |
| [#607](https://github.com/CrispStrobe/CrispASR/issues/607), ARM64 SIGILL | `89664632c` adds portable packaged CPU variants and release QEMU checks for Pi-class CPUs. The [owner reports](https://github.com/CrispStrobe/CrispASR/issues/607#issuecomment-7101072647) packaged transcript checks. | Publish/audit the next packaged assets; physical reporter-board confirmation remains useful. Emulation is not execution on that board. |
| [#606](https://github.com/CrispStrobe/CrispASR/issues/606), silent CPU fallback | `1e65fb8d1` adds loader diagnostics and `3d557d0c7` documents runtime installation. The [reporter confirmed](https://github.com/CrispStrobe/CrispASR/issues/606#issuecomment-7140941648) missing cudart/cuBLAS libraries and GPU operation after installation. | Include diagnostics/docs in the next release; closure can cite the reporter's actual confirmation. No new backend repair is indicated. |
| [#609](https://github.com/CrispStrobe/CrispASR/issues/609), bt2 defects | Length guard, clause-aware long-sentence splitting (`2de2f9ae9`), per-call `max_new_tokens` (`c12523fdf`) and temperature/top-k/top-p/repetition penalty (`93cc8f44c`) are on main. The [latest owner analysis](https://github.com/CrispStrobe/CrispASR/issues/609#issuecomment-7223504230) separates the fixed chunk-boundary bug from model pronunciation/sampling behavior. | Reporter is preparing another corpus pass. Preserve CPU-only scope and residual model errors; no speculative text-normalization or sampling defaults, and no claim that every short insertion was removed. |
| [#613](https://github.com/CrispStrobe/CrispASR/issues/613), Nemotron Q4_K Mandarin degradation | `d4489e1c5` preserves `joint.*`, `decoder.embed.*`, and `prompt_kernel.*` source precision. Re-quantized Q4_K SHA256 `5988af742d78c7801ec6feb41f5b5d3a53be2ea7693316b3c2b56cd0c70a0a72` is reported published in both repos; [CPU/original-pipeline comparison](https://github.com/CrispStrobe/CrispASR/issues/613#issuecomment-7316564929) distinguishes quantizer damage from the checkpoint's own Thai-token leak. | Targeted CUDA/session-stream confirmation on the reporter's setup or another appropriate device, using the corrected exact bytes. Existing CPU evidence does not certify CUDA. |
| [#610](https://github.com/CrispStrobe/CrispASR/issues/610), VibeVoice session behavior | `68f28376d` repairs incomplete transcript handling/encoder retry; `4a49b1ef3` propagates session layer-offload settings. The [owner explicitly limits proof](https://github.com/CrispStrobe/CrispASR/issues/610#issuecomment-7126017509) to CPU truncation acceptance and leaves GPU-memory behavior unrun. | Actual GPU proof of layer placement and genuine OOM/retry behavior, plus reporter feedback. Do not infer this from synthetic controls, an environment variable or CPU transcription. |

## Genuinely pending work and external holds

| Front | Current disposition | Next action and acceptance boundary |
|---|---|---|
| [PR #616](https://github.com/CrispStrobe/CrispASR/pull/616), Compact Redux | Maintainer decision pending on configure-time ggml patch maintenance and unreserved wire type 96. The [owner's direction request](https://github.com/CrispStrobe/CrispASR/pull/616#issuecomment-7306634863) is not a correctness rejection. The independent Win32 fix was split out. All 17 retained upstream workflow runs conclude `action_required`, not success. | Choose and document the integration route, review the fork workflow/code before any approval, then obtain actual exact-head upstream checks. Contributor CPU/CUDA/Vulkan evidence, offline builds and emulation have different scopes. No merge is justified by emulation alone. |
| [#623](https://github.com/CrispStrobe/CrispASR/issues/623), three model requests | New compatibility/license/architecture/size triage; no completed port claimed by this audit. | Audit immutable model metadata and actual inference recipes before choosing work. Separate measured peak RAM/VRAM from checkpoint/quantized weight size. No new model matrix or speculative VRAM claim. |
| [#579](https://github.com/CrispStrobe/CrispASR/issues/579), Ultra and RE-USE | Ultra base auto-download and optional local head already exist, contrary to the older issue comment. See [base](../qwen3-ultra-aligner.md) and [local head](../qwen3-ultra-local-head-port.md). RE-USE remains experimental with bounded CPU evidence. | Broader audio/language/device qualification of the existing implementations. Preserve [RE-USE research scope](../reuse-reconciliation-20261112.md); do not restart already implemented binding or conversion work. |
| [#577](https://github.com/CrispStrobe/CrispASR/issues/577), Haas and 30B Nemotron | Haas is implemented. The large Nemotron ASR/translation request remains a product/resource decision. | Prioritize demand and define a separate architecture/conversion/reference/parity campaign before allocating large-model resources. No quick-port or quantized-accuracy claim. |
| [#532](https://github.com/CrispStrobe/CrispASR/issues/532), Canary allocation abort | The reported private pipeline remains unreproduced. Existing CPU and actual T4 allocation/cache probes pass but are not its reproduction. | Obtain the assertion immediately before the trace, exact startup device/build/model filenames and a shareable failing clip. Keep the issue open until that case is reproduced or the reporter confirms a fix. |
| [#456](https://github.com/CrispStrobe/CrispASR/issues/456), Nyra aligner | Explicitly deferred by the [later maintainer policy clarification](https://github.com/CrispStrobe/CrispASR/issues/456#issuecomment-6291353434). Research/output restrictions need separate review. | Appropriate rights and intended-use/distribution review first. A plain noncommercial opt-in does not resolve the stated hold. No new backend/conversion work. |

## Superseded ASR checkpoint

[PR #599](https://github.com/CrispStrobe/CrispASR/pull/599) merged on 2026-11-20
as `553c067085f7a6a51ff1815342c5cd2505bc6516`; #598 closed immediately afterward.
The old published `82d9daa` result (63 pass / 19 fail / 7 skip) and the
November 18 local-only checkpoint are historical evidence, not the current
queue. Later source includes the pinned NuGet SDK route (`eef58f6b8`), sanitizer
launch fixes (`e51aad029`), constructor-free GPU preference storage for the
GCC15 startup crash (`6fe69ae4b`), and the Conformer bit-exact test's contraction
setting (`26c3a39b9`). The old SDK404/VAD/TSan/Conformer hold must not be copied
into a fresh-agent task list as if nothing landed. Current green CI still does
not imply every optional CUDA/live test has run.

## Draft release artifact

[Draft v0.8.56 release notes](../../RELEASE_NOTES_v0.8.56.md) summarize the actual
post-v0.8.55 delta with model/hardware limits. The patch number is provisional;
no existing v0.8.56 tag or notes were present in the fetched snapshot before
preparation. VERSION remains 0.8.55. No bump, tag or publication was performed.

## Prioritized release-preparation gates

1. Reconcile active PLAN/handoff and issue status against the source above;
   prepare release notes for the actual post-v0.8.55 changes, with the remaining
   hardware/reproducer/research scope explicit. Do not close feedback holds just
   to reduce the open count.
2. Decide PR #616 independently of the release. Its integration direction and
   workflow approval remain separate from the already-green main snapshot.
3. For targeted GPU work, use one suitable authorized device and exact pinned
   source/model/audio/settings. Retain all original controls and terminal
   artifacts. No source-only or emulated result is CUDA runtime proof.
4. Review the real expected native/wheel/container/binding asset inventory and
   third-party notices for the next release. Green main workflows are not a
   verification that new release assets exist.
5. Choose the next version deliberately. Use `scripts/bump-version.sh`; never
   hand-edit version surfaces or create a release tag ad hoc. The script commits
   and creates a local annotated tag, so it is not a read-only readiness check.
6. Require normal CI/lint/secret acceptance on the exact new tag-target commit
   before a normal main/tag push and publication. Run all five privacy guards
   without skips before every push. Inspect publishers and independently verify
   actual distributions/indexes/Pages after publication.
7. Preserve shared-host limits: fresh `user.slice` <= 3.8 GiB before a build,
   at least 1 GiB projected headroom under 5 GiB, at least 12 GiB free fast disk
   for a heavy build, and no heavy builds alongside another active owner. Host
   available memory is not an admission substitute.

The completed part of this audit is source/evidence reconciliation. Remaining
release publication, exact-new-head acceptance, model/hardware qualification and
external holds are explicit work, not implied success.
