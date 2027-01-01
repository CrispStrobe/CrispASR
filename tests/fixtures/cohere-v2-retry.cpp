// Production beam search and acceptance policy, with controlled decoder calls.
// No neural decoder or device-allocation behavior is reproduced here.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/beam_decode.h"
#include "core/utf8.h"

constexpr const char* kTag = "cohere_v2";

struct tensor {
    int64_t ne[4] = {1, 64, 1, 1};
};

struct model {
    struct {
        int eos = 7, vocab = 8, max_length = 64;
    } hp;
    std::vector<std::string> vocab = {"a", "b", "c", "d", "e", "f", "g", "<|eos|>"};
};

struct ctc_shadow_draft; // opt-in speculative shadow, always null here

struct cohere_v2_context {
    model m;
    struct {
        int beam_size = 1, max_new_tokens = 8;
    } params;
    bool batch_beam = true, flash = false;
    tensor kv_k_storage, kv_v_storage;
    tensor* kv_k = &kv_k_storage;
    tensor* kv_v = &kv_v_storage;
    struct {
        tensor* kv_k = nullptr;
    } bt;
    int fail_at = 2, failures = 0, calls = 0;
    bool loop = false;
};

struct decode_scratch {
    cohere_v2_context* c;
};

namespace core_attn {
struct kv_snapshot {};
struct kv_snapshot_pool {
    kv_snapshot_pool(tensor*, tensor*) {}
    kv_snapshot* save() { return new kv_snapshot; }
    void restore(kv_snapshot*) {}
    void release(kv_snapshot* s) { delete s; }
};
} // namespace core_attn

static bool prepare_batch(cohere_v2_context* c, const std::vector<const float*>&, const std::vector<int>&, int) {
    c->bt.kv_k = c->kv_k;
    return true;
}
static bool ensure_kv(cohere_v2_context*) {
    return true;
}
static bool prepare_cross(cohere_v2_context*, const float*, int) {
    return true;
}

static bool controlled_decoder(cohere_v2_context* c, int n_past, size_t count, std::vector<float>& logits) {
    ++c->calls;
    if (n_past >= c->fail_at) {
        ++c->failures;
        return false;
    }
    const int v = c->m.hp.vocab;
    logits.resize(count * v);
    for (size_t row = 0; row < count; ++row) {
        for (int tok = 0; tok < v; ++tok)
            logits[row * v + tok] = 5.f - tok;
        if (c->loop) {
            // Five distinct seeds, then only token 0. All five loop by step 33.
            if (n_past)
                logits[row * v] = 100.f;
            continue;
        }
        // Prefill cannot finish. The next step puts EOS in the top five,
        // leaving a nonempty finished hypothesis while other beams continue.
        logits[row * v + c->m.hp.eos] = n_past == 0 ? -100.f : (n_past >= 4 ? 20.f : 4.5f);
    }
    return true;
}

static bool decoder_step_batch(cohere_v2_context* c, const std::vector<int32_t>& ids, int T, int n_past,
                               std::vector<float>& logits, const std::vector<int32_t>* = nullptr) {
    return controlled_decoder(c, n_past, ids.size() / (size_t)T, logits);
}
static bool decoder_step(cohere_v2_context* c, const std::vector<int32_t>&, int n_past, std::vector<float>& logits) {
    return controlled_decoder(c, n_past, 1, logits);
}

// PRODUCTION_BEAM_BRANCHES
// PRODUCTION_RETRY_POLICY

static void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    require(argc == 3, "expected beam route and failure stage");
    const std::string route = argv[1], stage = argv[2];
    require(route == "batched" || route == "snapshot", "unknown beam route");
    require(stage == "prefill" || stage == "first" || stage == "late" || stage == "success" ||
                stage == "loop" || stage == "aborted", "unknown stage");
    cohere_v2_context c;
    c.batch_beam = route == "batched";
    c.fail_at = stage == "prefill" ? 0 : stage == "first" ? 1 : stage == "late" ? 2 : 100;
    c.loop = stage == "loop";
    if (c.loop)
        c.params.max_new_tokens = 60;
    int stopped = stage == "aborted" ? 33 : 0;
    std::vector<int32_t> ids(stopped ? 0 : 32, 0);
    std::vector<float> lp(ids.size());
    for (size_t i = 0; i < lp.size(); ++i)
        lp[i] = -.1f - (float)i * .01f;
    const auto original_ids = ids;
    const auto original_lp = lp;
    const auto original_text = detok(c.m, ids);
    const bool recovered = retry_repetitive_decode(&c, nullptr, 1, {1}, ids, lp, &stopped);
    std::printf("route=%s stage=%s failed_expansions=%d decoder_calls=%d retry_accepted=%d output_tokens=%zu\n",
                route.c_str(), stage.c_str(), c.failures, c.calls, recovered, ids.size());
    require(c.params.beam_size == 1, "retry did not restore requested beam size");
    if (c.loop) {
        require(!recovered && !c.failures && !stopped, "looping retry changed the original status");
        require(ids == original_ids && lp == original_lp, "looping retry replaced the original");
        require(c.calls == (c.batch_beam ? 33 : 1 + 32 * 5), "unexpected expansion after a loop");
    } else if (stage == "success" || stage == "aborted") {
        require(!stopped, "successful retry left the result marked incomplete");
        require(c.failures == 0 && recovered, "successful retry was rejected");
        require(ids == std::vector<int32_t>(4, 0) && detok(c.m, ids) == "aaaa", "unexpected successful output");
        require(lp.size() == ids.size(), "successful retry lost token probabilities");
        for (float p : lp)
            require(std::isfinite(p) && p <= 0.f, "invalid successful token log probability");
    } else {
        require(c.failures > 0, "controlled decoder failure was not reached");
        require(!recovered, "failed decoder expansion was accepted as a successful retry");
        require(ids == original_ids, "failed retry replaced original tokens");
        require(lp == original_lp, "failed retry replaced original probabilities");
        require(detok(c.m, ids) == original_text, "failed retry replaced original transcript");
    }
}
