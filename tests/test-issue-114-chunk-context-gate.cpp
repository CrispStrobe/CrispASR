// test-issue-114-chunk-context-gate.cpp - unit tests for the overlap-save
// gating logic (issue #114).
//
// The cad4c28a "feat(#89): overlap-save chunking with --chunk-overlap flag"
// change extended each transcribe() slice by +/-chunk_overlap_seconds on
// each side whenever slices.size() > 1. That gate was correct for
// explicit `--chunk-seconds N` runs (where the chunks are arbitrary cuts
// through continuous speech and the encoder genuinely needs left/right
// context to span boundaries), but wrong for VAD-derived multi-slice runs:
// VAD slices are separated by silence, so there is no boundary signal to
// recover. Adding 3 s of neighbour audio pulled the next utterance into the
// current encoder context window, shifted features, and caused short slices
// to be dropped.
//
// The fix gates use_chunk_context on both effective_chunk_seconds > 0 and
// whether the slices came from VAD, so the extension is applied only when
// chunking is the actual reason for having multiple slices.

#include <catch2/catch_test_macros.hpp>

#include "crispasr_chunk_context_gate.h"

using crispasr_chunk_context::backend_allows_chunk_context;
using crispasr_chunk_context::backend_self_chunks_on_explicit;
using crispasr_chunk_context::should_use_chunk_context;

TEST_CASE("issue #114: VAD-derived multi-slice run does NOT extend with context", "[unit][chunk-context][issue-114]") {
    constexpr int effective_chunk_seconds = 0;
    constexpr std::size_t n_slices = 56;
    constexpr float chunk_overlap_seconds = 3.0f;
    REQUIRE_FALSE(should_use_chunk_context(effective_chunk_seconds, n_slices, chunk_overlap_seconds, true));
}

TEST_CASE("issue #114: VAD with default fallback chunk_seconds still gets no context",
          "[unit][chunk-context][issue-114]") {
    // Non-CAP_UNBOUNDED backends such as Cohere keep the CLI default
    // effective_chunk_seconds=30 even when VAD produced the slices. That
    // value is only a later overlong-slice split limit; it must not make
    // VAD slices look like fixed chunks.
    REQUIRE_FALSE(should_use_chunk_context(30, 33, 3.0f, true));
}

TEST_CASE("explicit --chunk-seconds with multiple non-VAD slices uses overlap-save",
          "[unit][chunk-context][issue-114]") {
    constexpr int effective_chunk_seconds = 30;
    constexpr std::size_t n_slices = 10;
    constexpr float chunk_overlap_seconds = 3.0f;
    REQUIRE(should_use_chunk_context(effective_chunk_seconds, n_slices, chunk_overlap_seconds, false));
}

TEST_CASE("backend can opt out of external overlap-save context", "[unit][chunk-context][cohere]") {
    REQUIRE_FALSE(should_use_chunk_context(30, 6, 3.0f, false, false));
}

// Issue #257: routing of an explicit --chunk-seconds for internally-chunking
// backends (parakeet / canary FastConformer) — bypass dispatcher slicing.
TEST_CASE("issue #257: CAP_INTERNAL_CHUNKING backend + explicit --chunk-seconds self-chunks",
          "[unit][chunk-context][issue-257]") {
    // parakeet (has internal chunking), user passed --chunk-seconds 7 → dispatcher
    // must NOT slice; hand the whole clip to the backend.
    REQUIRE(backend_self_chunks_on_explicit(/*has_internal_chunking=*/true, /*explicit=*/true, /*chunk_seconds=*/7));
}

TEST_CASE("issue #257: non-internal-chunking backend keeps dispatcher chunking", "[unit][chunk-context][issue-257]") {
    // cohere / granite lack CAP_INTERNAL_CHUNKING → dispatcher chunking is correct
    // for them (the reporter saw no issue there).
    REQUIRE_FALSE(backend_self_chunks_on_explicit(/*has_internal_chunking=*/false, /*explicit=*/true, 7));
}

TEST_CASE("issue #257: internal-chunking backend without explicit --chunk-seconds uses full-audio path",
          "[unit][chunk-context][issue-257]") {
    // No explicit --chunk-seconds → the CAP_UNBOUNDED_INPUT full-audio / library
    // streaming default already applies; not a forced self-chunk decision.
    REQUIRE_FALSE(backend_self_chunks_on_explicit(/*has_internal_chunking=*/true, /*explicit=*/false, 0));
    // Explicit but chunk_seconds == 0 (== "library-internal streaming") is also not
    // a fixed-size self-chunk request.
    REQUIRE_FALSE(backend_self_chunks_on_explicit(/*has_internal_chunking=*/true, /*explicit=*/true, 0));
}

TEST_CASE("issue #733: Whisper explicit --chunk-seconds delegates to dispatcher", "[unit][chunk-context][issue-733]") {
    // Whisper sets CAP_INTERNAL_CHUNKING (so default runs stay on whisper_full's
    // native 30 s seek loop) but overrides honors_explicit_chunk_seconds() to
    // false because whisper_full does not read params.chunk_seconds. Passing
    // honors_explicit_chunk_seconds() == false lets the dispatcher slice explicit
    // --chunk-seconds 15 / 10 windows while Parakeet/Canary (true) still self-chunk.
    REQUIRE_FALSE(backend_self_chunks_on_explicit(/*honors_explicit=*/false, /*explicit=*/true, 15));
    REQUIRE_FALSE(backend_self_chunks_on_explicit(/*honors_explicit=*/false, /*explicit=*/true, 10));
    REQUIRE(backend_self_chunks_on_explicit(/*honors_explicit=*/true, /*explicit=*/true, 15));
}

TEST_CASE("backend_allows_chunk_context: known offenders opt out, others do not",
          "[unit][chunk-context][backend-list]") {
    // Surfaced by tools/check-overlap-save-bug.sh A/B sweep.
    REQUIRE_FALSE(backend_allows_chunk_context(
        "canary-qwen")); // #218: no word timestamps → seam dup; CAP_INTERNAL_CHUNKING makes external context redundant
    REQUIRE_FALSE(backend_allows_chunk_context("cohere"));
    REQUIRE_FALSE(backend_allows_chunk_context("gemma4-e2b"));
    REQUIRE_FALSE(backend_allows_chunk_context("glm-asr"));
    REQUIRE_FALSE(backend_allows_chunk_context("granite")); // #205: [T:N] word-trim drops slices
    REQUIRE_FALSE(backend_allows_chunk_context("kyutai-stt"));
    REQUIRE_FALSE(backend_allows_chunk_context("moss-transcribe")); // #218: no timestamps → seam dup + worse loops
    REQUIRE_FALSE(backend_allows_chunk_context("qwen3"));
    REQUIRE_FALSE(backend_allows_chunk_context("voxtral"));
    // No words and no timed tokens: the text of the context cannot be cut off again, so it came twice.
    for (const char* untimed : {"dolphin", "firered-asr", "funasr", "hojo-asr", "jais-asr", "lfm3-audio", "mimo-asr",
                                "mini-omni2", "moonshine", "moonshine-onnx", "moonshine-streaming", "moss-audio",
                                "omniasr", "sensevoice", "voxtral4b", "xasr"}) {
        CAPTURE(untimed);
        CHECK_FALSE(backend_allows_chunk_context(untimed));
    }
    REQUIRE_FALSE(backend_allows_chunk_context("paraformer")); // times around a pause are ambiguous

    // Spot-check a few known-safe ASR backends from --list-backends-json.
    REQUIRE(backend_allows_chunk_context("whisper"));
    REQUIRE(backend_allows_chunk_context("parakeet"));
    REQUIRE(backend_allows_chunk_context("canary"));
    REQUIRE(backend_allows_chunk_context("wav2vec2"));
    REQUIRE(backend_allows_chunk_context("fastconformer-ctc"));
    REQUIRE(backend_allows_chunk_context("gigaam"));

    // Unknown backend names default to allowed (the gate is opt-out, not allow-list).
    REQUIRE(backend_allows_chunk_context("some-future-backend"));
    REQUIRE(backend_allows_chunk_context(""));

    // Nullptr is treated as allowed (defensive — caller should never pass null).
    REQUIRE(backend_allows_chunk_context(nullptr));

    // Match is exact, not prefix/substring.
    REQUIRE(backend_allows_chunk_context("canary-qwen-v2")); // future variant, not blocked
    REQUIRE(backend_allows_chunk_context("cohere-v2"));
    REQUIRE(backend_allows_chunk_context("glm-asr-streaming"));
    REQUIRE(backend_allows_chunk_context("xglm-asr"));
}

TEST_CASE("backend_allows_chunk_context default preserves pre-opt-out behaviour", "[unit][chunk-context][cohere]") {
    // The 5th parameter defaults to true so existing call sites that
    // pass only 4 args see the same result as explicitly passing true.
    for (int chunk_s : {0, 30}) {
        for (std::size_t n : {std::size_t{1}, std::size_t{6}}) {
            for (float overlap : {0.0f, 3.0f}) {
                for (bool vad : {false, true}) {
                    REQUIRE(should_use_chunk_context(chunk_s, n, overlap, vad) ==
                            should_use_chunk_context(chunk_s, n, overlap, vad, true));
                }
            }
        }
    }
}

TEST_CASE("backend opt-out wins over every other permissive input", "[unit][chunk-context][cohere]") {
    // Opt-out is a master gate: even with chunking on, multiple slices,
    // positive overlap, and non-VAD slicing, false must short-circuit.
    REQUIRE_FALSE(should_use_chunk_context(30, 6, 3.0f, false, false));
    REQUIRE_FALSE(should_use_chunk_context(120, 100, 10.0f, false, false));
    // And opt-out doesn't accidentally flip false→true when other gates already say false.
    REQUIRE_FALSE(should_use_chunk_context(0, 6, 3.0f, false, false));
    REQUIRE_FALSE(should_use_chunk_context(30, 1, 3.0f, false, false));
    REQUIRE_FALSE(should_use_chunk_context(30, 6, 0.0f, false, false));
    REQUIRE_FALSE(should_use_chunk_context(30, 6, 3.0f, true, false));
}

TEST_CASE("single slice never gets context", "[unit][chunk-context][issue-114]") {
    REQUIRE_FALSE(should_use_chunk_context(30, 1, 3.0f, false));
    REQUIRE_FALSE(should_use_chunk_context(0, 1, 3.0f, false));
}

// Name does not start with `--` so catch_discover_tests can pass it to the
// Catch2 binary as a positional test-name without it being parsed as a CLI
// option. The previous name ("--chunk-overlap 0 ...") was registered to
// CTest as `test-issue-114-chunk-context-gate "--chunk-overlap 0 ..."`,
// which Catch2 then rejected with `Unrecognised token: --chunk-overlap`.
TEST_CASE("chunk-overlap=0 disables overlap-save", "[unit][chunk-context][issue-114]") {
    REQUIRE_FALSE(should_use_chunk_context(30, 10, 0.0f, false));
    REQUIRE_FALSE(should_use_chunk_context(30, 10, -1.0f, false));
}

TEST_CASE("gate is purely a function of its inputs", "[unit][chunk-context][issue-114]") {
    for (int chunk_s : {0, 1, 5, 30, 120}) {
        for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{56}}) {
            for (float overlap : {-1.0f, 0.0f, 0.1f, 3.0f, 10.0f}) {
                const bool a = should_use_chunk_context(chunk_s, n, overlap, false);
                const bool b = should_use_chunk_context(chunk_s, n, overlap, false);
                const bool vad = should_use_chunk_context(chunk_s, n, overlap, true);
                REQUIRE(a == b);
                REQUIRE_FALSE(vad);

                const bool expected = (chunk_s > 0) && (n > 1) && (overlap > 0.0f);
                REQUIRE(a == expected);
            }
        }
    }
}

TEST_CASE("gate including backend-opt-out dimension is purely a function of its inputs",
          "[unit][chunk-context][cohere]") {
    for (int chunk_s : {0, 1, 5, 30, 120}) {
        for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{56}}) {
            for (float overlap : {-1.0f, 0.0f, 0.1f, 3.0f, 10.0f}) {
                for (bool vad : {false, true}) {
                    for (bool backend_ok : {false, true}) {
                        const bool a = should_use_chunk_context(chunk_s, n, overlap, vad, backend_ok);
                        const bool b = should_use_chunk_context(chunk_s, n, overlap, vad, backend_ok);
                        REQUIRE(a == b);

                        const bool expected = backend_ok && !vad && (chunk_s > 0) && (n > 1) && (overlap > 0.0f);
                        REQUIRE(a == expected);
                    }
                }
            }
        }
    }
}
