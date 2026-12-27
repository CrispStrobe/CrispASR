// crispasr_chunk_context_gate.h — gate for overlap-save context extension.
//
// Extracted from crispasr_run.cpp into a header so unit tests can exercise
// the decision without standing up the full processing pipeline.
//
// The gate decides whether each slice should be transcribed with ±
// chunk_overlap_seconds of acoustic context on each side ("overlap-save
// chunking"), or with just the bare slice samples.
//
// Issue #114: VAD-derived slices are separated by silence, so there is
// no boundary signal to recover. Adding context to a VAD slice pulls
// the *next* speech segment into the current encoder's context window,
// which shifts the FastConformer features and makes the TDT decoder
// pick a different — and worse — token path. The user-visible symptom
// on parakeet-tdt-0.6b-ja was kanji collapsing to bare hiragana plus
// entire short slices being dropped.
//
// The fix is to gate overlap-save on the actual slice source:
// it's a chunking-only mitigation, and VAD slicing is not chunking even
// when the CLI's fallback chunk_seconds value is non-zero.

#pragma once

#include <cstddef>
#include <cstring>

namespace crispasr_chunk_context {

// Backends whose own transcribe() does additional internal chunking near a
// ~30 s boundary. Wrapping their fallback chunks in extra acoustic context
// pushes the per-call input over that boundary, with backend-specific bad
// outcomes: cohere, voxtral, and qwen3 drop follow-up chunks via word-
// timestamp trimming (voxtral collapses a 5 min clip down to ~60 s of
// output; qwen3 truncates a 90 s clip mid-sentence in chunk 1);
// gemma4-e2b, glm-asr, and kyutai-stt blow past a 15 min wallclock on a
// 5 min clip (LLM-decode retry loop on the over-long buffer).
// granite-speech-4.1-2b-plus emits native [T:N] word timestamps that do not
// align with the overlap-save slice boundaries, so the word-level trim drops
// most of each slice — a 2.5 min clip collapsed to ~36 s of output, missing
// whole passages (#205); the bare-slice path recovers them. moss-transcribe is
// an LLM decoder (Qwen3-1.7B) that emits neither word nor token timestamps, so
// the overlap-save trim falls back to segment-level filtering that keeps the
// whole extended segment — the ±chunk_overlap acoustic context gets transcribed
// twice and duplicates at every 30 s seam ("...of the fence. Don't move much to
// the fence.", #218); the over-long (30 s + 2×3 s) buffer also pushes the
// greedy decoder further out of its trained window and worsens the repeated-
// phrase loops the same issue is about. The bare-slice path avoids both.
// canary-qwen (FastConformer + Qwen3-1.7B LLM decoder) emits no per-token or
// word timestamps — all tokens receive the segment-level t0/t1, so the
// word-level overlap-save trim cannot excise the context region and the acoustic
// overlap is decoded twice, duplicating text at every seam (#218). The backend
// also declares CAP_INTERNAL_CHUNKING, meaning overlap-save context from the
// external chunker is redundant as well as harmful. The blocked backends were
// caught by the A/B sweep in tools/check-overlap-save-bug.sh.
//
// In general: without words or timed tokens nothing tells which part of a text belongs to the context
// (crispasr_context_trim.h). Comparing the runs of tokens at a seam (crispasr_lcs_dedup.h) finds the repetition only if
// both pieces word it alike. Word error rate for speech with a known text, 63 and 126 s, with context and without:
// omniasr 32 and 14 %, sensevoice 29 and 11 %, funasr 15 and 6 %, moonshine-tiny 8 and 2 %. wav2vec2, whose tokens have
// times: 3.6 and 4.1 %. So every backend without times is listed, also those that were not measured: dolphin,
// firered-asr, hojo-asr, jais-asr, lfm3-audio, mimo-asr, mini-omni2, moonshine-onnx, moonshine-streaming, moss-audio,
// voxtral4b, xasr.
// paraformer has times, but the token before and the one after a pause can both be marked at its start, so a word at
// the seam came back twice or not at all.
inline bool backend_allows_chunk_context(const char* backend_name) {
    if (backend_name == nullptr) {
        return true;
    }
    static const char* const kBlocked[] = {"canary-qwen",
                                           "cohere",
                                           "dolphin",
                                           "firered-asr",
                                           "funasr",
                                           "gemma4-e2b",
                                           "glm-asr",
                                           "granite",
                                           "hojo-asr",
                                           "jais-asr",
                                           "kyutai-stt",
                                           "lfm3-audio",
                                           "mimo-asr",
                                           "mini-omni2",
                                           "moonshine",
                                           "moonshine-onnx",
                                           "moonshine-streaming",
                                           "moss-audio",
                                           "moss-transcribe",
                                           "omniasr",
                                           "paraformer",
                                           "qwen3",
                                           "sensevoice",
                                           "voxtral",
                                           "voxtral4b",
                                           "xasr"};
    for (const char* b : kBlocked) {
        if (std::strcmp(backend_name, b) == 0) {
            return false;
        }
    }
    return true;
}

// Returns true iff the per-slice transcribe call should be wrapped in an
// overlap-save context window (`be.transcribe(samples + sl.start - ctx,
// sl.size + 2*ctx, ...)`), then trimmed back via word-level filtering.
//
// Returns false (no context, transcribe the bare slice) when:
//   - the slices came from VAD. VAD-derived slices are already speech
//     boundaries and must not pull neighbouring utterances into context.
//   - the backend does not safely support external overlap-save context.
//   - chunking is not in effect (effective_chunk_seconds == 0). The
//     CAP_UNBOUNDED_INPUT default for non-VAD runs.
//   - there is only one slice (no boundary to mitigate).
//   - the user has set --chunk-overlap 0 explicitly.
inline bool should_use_chunk_context(int effective_chunk_seconds, std::size_t n_slices, float chunk_overlap_seconds,
                                     bool vad_slicing, bool backend_allows_chunk_context = true) {
    return backend_allows_chunk_context && !vad_slicing && effective_chunk_seconds > 0 && n_slices > 1 &&
           chunk_overlap_seconds > 0.0f;
}

// Issue #257: a backend that chunks internally (CAP_INTERNAL_CHUNKING — parakeet
// / canary FastConformer) produces coherent output only when it sees the whole
// clip and slices at the encoder-frame level. When the user forces
// --chunk-seconds on such a backend, the dispatcher's per-slice transcribe +
// overlap-save trim + LCS merge corrupts it (degraded short-chunk decodes,
// dropped boundary words). Returns true iff the dispatcher should BYPASS its own
// slicing and hand the whole clip to the backend, which honours the requested
// chunk size via its internal chunker. cohere/granite lack CAP_INTERNAL_CHUNKING,
// so their dispatcher chunking is unchanged.
inline bool backend_self_chunks_on_explicit(bool has_internal_chunking, bool chunk_seconds_explicit,
                                            int chunk_seconds) {
    return has_internal_chunking && chunk_seconds_explicit && chunk_seconds > 0;
}

} // namespace crispasr_chunk_context
