// Model-free controls for the production Cohere v2 decode/recovery orchestration.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "core/repetition_guard.h"

constexpr const char* kTag = "cohere_v2";
constexpr int kSpan = 800;

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::abort();
    }
}

struct ctc_shadow_draft {
    std::vector<int32_t> ids;
    double draft_ms = 0;
};

// PRODUCTION_CHUNK_STATE

struct model {
    struct {
        int sample_rate = 100, hop = 10, max_length = 128, max_ctx = 128;
    } hp;
};

struct cohere_v2_context {
    model m;
    struct {
        int beam_size = 1, max_new_tokens = 64, verbosity = 0;
    } params;
    bool batch = false, leaves = false, fail_decoder = false, fail_replay = false;
    int requested_beam = 1, batch_calls = 0, original_calls = 0, split_calls = 0, retry_calls = 0;
    std::vector<const float*> batch_addresses;
    std::vector<int> batch_lengths;
};

static std::string detok(const model&, const std::vector<int32_t>& ids) {
    return ids.empty() ? "" : "fixture";
}

// PRODUCTION_REPETITION

static bool original_span(int a, int b) {
    return a % kSpan == 0 && b - a == kSpan;
}

static bool fails_split(const cohere_v2_context& c, int parent) {
    return !c.leaves && (!c.batch || parent == 2 || parent == 3);
}

static std::vector<int32_t> original_tokens(const cohere_v2_context& c, int parent) {
    if (c.batch && parent == 0)
        return {10, 11, 12};
    // Keep a non-repetitive tail: truncating at the detected loop would lose it.
    std::vector<int32_t> ids(40, 20 + parent);
    ids.insert(ids.end(), {70 + parent, 80 + parent});
    return ids;
}

static std::vector<float> probabilities(const std::vector<int32_t>& ids, int a) {
    std::vector<float> lp;
    for (size_t i = 0; i < ids.size(); ++i)
        lp.push_back(-0.001f * (float)(a + 3 * ids[i] + (int)i + 1));
    return lp;
}

static void append_output(const std::vector<int32_t>& generated, int a, std::vector<int32_t>& ids,
                          std::vector<float>& lp) {
    const auto scores = probabilities(generated, a);
    // Match greedy(): callers must clear an incomplete result before a replay.
    ids.insert(ids.end(), generated.begin(), generated.end());
    lp.insert(lp.end(), scores.begin(), scores.end());
}

static bool controlled_decode(cohere_v2_context* c, const float* enc, int T_enc, int max_new, std::vector<int32_t>& ids,
                              std::vector<float>& lp, int* repetition_step, bool batched = false) {
    require(enc && enc[2] == 12345.f, "encoder storage did not survive earlier moves or splits");
    const int a = (int)enc[0], b = (int)enc[1], parent = a / kSpan;
    require(T_enc == b - a && max_new == 64, "replay changed encoder length or token limit");
    if (repetition_step)
        *repetition_step = 0;
    const bool original = original_span(a, b);
    const bool retry = !batched && c->params.beam_size == 5 && c->requested_beam < 5;
    if (retry) {
        ++c->retry_calls;
        if (c->batch && parent == 4 && original) {
            append_output({304, 404}, a, ids, lp);
            return true;
        }
        if (repetition_step) {
            *repetition_step = 33; // An aborted HF search returns no winning tokens.
            return true;
        }
        append_output(std::vector<int32_t>(40, 90 + parent), a, ids, lp);
        return true;
    }
    if (original && !batched) {
        ++c->original_calls;
        if (c->fail_replay && c->original_calls > 1)
            return false;
    }
    if (!original) {
        ++c->split_calls;
        if (c->fail_decoder && fails_split(*c, parent) && a % kSpan != 0)
            return false;
    }
    auto generated =
        original || c->leaves ? original_tokens(*c, parent) : std::vector<int32_t>{100 + parent, a / 10, b / 10};
    if (repetition_step && excessive_repetition(generated)) {
        *repetition_step = 32;
        if (c->requested_beam > 1)
            generated.clear();
        else
            generated.resize(32);
    }
    append_output(generated, a, ids, lp);
    return true;
}

static bool greedy(cohere_v2_context* c, const float* enc, int T_enc, const std::vector<int32_t>&, int max_new,
                   std::vector<int32_t>& ids, std::vector<float>* lp, std::vector<float>*, double* = nullptr,
                   const ctc_shadow_draft* = nullptr, int* repetition_step = nullptr) {
    return controlled_decode(c, enc, T_enc, max_new, ids, *lp, repetition_step);
}

static bool greedy_batch(cohere_v2_context* c, const std::vector<const float*>& encs, const std::vector<int>& tes,
                         const std::vector<int32_t>&, int max_new, std::vector<std::vector<int32_t>>& outs,
                         std::vector<std::vector<float>>& lps, std::vector<int>* steps = nullptr) {
    require(encs.size() == 5 && tes.size() == encs.size(), "replay changed the original batch size");
    if (++c->batch_calls == 1) {
        c->batch_addresses = encs;
        c->batch_lengths = tes;
    } else {
        require(encs == c->batch_addresses && tes == c->batch_lengths,
                "replay changed original encoder addresses, order, or lengths");
        require(!steps, "replay must disable early abort");
        if (c->fail_replay)
            return false;
    }
    outs.assign(encs.size(), {});
    lps.assign(encs.size(), {});
    if (steps)
        steps->assign(encs.size(), 0);
    for (size_t i = 0; i < encs.size(); ++i) {
        require(encs[i][0] == (float)(i * kSpan), "batch slot no longer has its original chunk");
        if (!controlled_decode(c, encs[i], tes[i], max_new, outs[i], lps[i], steps ? &(*steps)[i] : nullptr, true))
            return false;
    }
    return true;
}

// PRODUCTION_RECOVERY_FUNCTIONS

static bool decode_spec_head(cohere_v2_context*, chunk_state&, const std::vector<int32_t>&, int) {
    std::abort(); // This fixture exercises ordinary transcription only.
}

static void free_workspace(cohere_v2_context*) {
    std::abort();
}

static bool run(cohere_v2_context* c, bool early_abort, size_t group, std::vector<chunk_state>& result) {
    const auto& hp = c->m.hp;
    const size_t count = c->batch ? 5 : 1, g0 = 0;
    std::vector<std::pair<int, int>> spans;
    for (size_t i = 0; i < count; ++i)
        spans.emplace_back((int)i * kSpan, (int)(i + 1) * kSpan);
    std::vector<float> pcm(count * kSpan, 0.f);
    const float* samples = pcm.data();
    const std::vector<int32_t> prompt = {1};
    const int decode_width = 0;
    const bool bench = false;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto encode = [&](chunk_state& st, bool = false) {
        const int parent = st.a / kSpan;
        if (!c->fail_decoder && fails_split(*c, parent) && !original_span(st.a, st.b) && st.a % kSpan != 0)
            return false; // The first split part already succeeded and entered the partial result.
        st.T = st.T_enc = st.b - st.a;
        st.enc = {(float)st.a, (float)st.b, 12345.f};
        return true;
    };
    // PRODUCTION_DECODE_AND_RECOVERY
    result = std::move(done);
    return true;
}

static void same_outputs(const std::vector<chunk_state>& off, const std::vector<chunk_state>& on) {
    require(off.size() == on.size(), "early abort changed the final split count");
    for (size_t i = 0; i < off.size(); ++i) {
        require(off[i].a == on[i].a && off[i].b == on[i].b && off[i].T_enc == on[i].T_enc,
                "early abort changed the recovered chunk boundaries or encoder lengths");
        require(off[i].ids == on[i].ids && off[i].lp == on[i].lp,
                "early abort changed final tokens or their probabilities");
        require(off[i].looping == on[i].looping && !off[i].repetition_step && !on[i].repetition_step,
                "an incomplete decode escaped recovery");
        require(on[i].ids.size() == on[i].lp.size(), "token/probability pairing was lost");
    }
}

int main(int argc, char** argv) {
    require(argc == 2, "expected a recovery case");
    const std::string mode = argv[1];
    cohere_v2_context off, on;
    off.batch = on.batch = mode == "batch" || mode == "decoder-failure" || mode == "batch-replay-failure";
    off.leaves = on.leaves = mode == "leaves";
    off.fail_decoder = on.fail_decoder = mode == "decoder-failure";
    on.fail_replay = mode == "single-replay-failure" || mode == "batch-replay-failure";
    if (mode == "beam")
        off.requested_beam = off.params.beam_size = on.requested_beam = on.params.beam_size = 5;
    const size_t group = on.batch || mode == "lone" ? 8 : 1;
    std::vector<chunk_state> baseline, candidate;
    require(run(&off, false, group, baseline), "complete baseline failed");
    const bool ok = run(&on, true, group, candidate);
    require(off.params.beam_size == off.requested_beam && on.params.beam_size == on.requested_beam,
            "recovery did not restore requested beam size");
    if (on.fail_replay) {
        require(!ok && candidate.empty(), "failed full replay published a truncated or partial result");
        return 0;
    }
    require(ok, "early-abort recovery failed");
    same_outputs(baseline, candidate);
    if (on.batch) {
        require(off.batch_calls == 1 && on.batch_calls == 2, "failed chunks did not share exactly one full replay");
        require(candidate.size() == 6 && candidate[0].ids == std::vector<int32_t>({10, 11, 12}) &&
                    candidate[1].a == kSpan && candidate[2].b == 2 * kSpan &&
                    candidate[3].ids == original_tokens(on, 2) && candidate[4].ids == original_tokens(on, 3) &&
                    candidate[5].ids == std::vector<int32_t>({304, 404}),
                "clean, split, full-replay, or successful retry outputs were lost or reordered");
        require(on.original_calls == 0, "batched fallback switched to independent single decodes");
    } else if (on.leaves) {
        require(candidate.size() > 2 && off.original_calls == 1 && on.original_calls == 1,
                "recursive recovery unexpectedly replayed the top-level original");
        for (const auto& st : candidate)
            require(st.b - st.a < 2 * on.m.hp.sample_rate && st.ids == original_tokens(on, 0) && st.looping,
                    "short recursive leaf did not retain its complete original decode");
    } else {
        require(candidate.size() == 1 && candidate[0].ids == original_tokens(on, 0),
                "failed split did not retain exactly one complete original");
        require(off.original_calls == 1 && on.original_calls == 2,
                "single-chunk failed split did not replay exactly once");
    }
    std::printf("case=%s output_chunks=%zu batch_replays=%d single_original_calls=%d\n", mode.c_str(), candidate.size(),
                on.batch ? on.batch_calls - 1 : 0, on.original_calls);
}
