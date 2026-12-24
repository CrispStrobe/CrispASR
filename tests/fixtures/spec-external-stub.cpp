// Model-free mock of the backend stage ABI. The real Qwen bridge and verifier
// run against a causal cache whose rejected suffix must be overwritten.
#include "../../src/cohere_v2.h"
#include "../../src/parakeet.h"
#include "../../src/qwen3_asr.h"
#include "../../src/core/spec_external.h"
#include "../../src/core/spec_external_result.h"

#include <cstdlib>
#include <cstring>

struct qwen3_asr_context { std::vector<int> kv; };
struct cohere_v2_context {};
struct parakeet_context {};
namespace {
constexpr int V = 100000;
using Tokens = core_spec_decode::Tokens;
const Tokens target = {2, 3, 4, 5, 0};

Tokens encode(const std::string& str) {
    if (str == "<|im_end|>")
        return {0};
    if (str == "<|audio_pad|>")
        return {11};
    if (str.find("<|im_start|>system") == 0)
        return {10, 11, 12};
    Tokens out;
    for (char c : str)
        out.push_back(c == 'A' ? 2 : c == 'B' ? 3 : c == 'C' ? 4 : c == 'D' ? 5 : 6);
    return out;
}
const char* piece(int i) {
    switch (i) {
    case 0: return "<|im_end|>";
    case 2: return "A";
    case 3: return "B";
    case 4: return "C";
    case 5: return "D";
    case 6: return "X";
    case 11: return "<|audio_pad|>";
    default: return "";
    }
}
float* one(float x) {
    auto* a = (float*)std::malloc(sizeof(float));
    *a = x;
    return a;
}
float* logits(const Tokens& next) {
    auto* p = (float*)std::calloc(next.size() * V, sizeof(float));
    for (size_t i = 0; i < next.size(); ++i)
        p[i * V + next[i]] = 10;
    return p;
}
} // namespace

extern "C" qwen3_asr_context_params qwen3_asr_context_default_params() { return {}; }
extern "C" qwen3_asr_context* qwen3_asr_init_from_file(const char*, qwen3_asr_context_params) {
    return new qwen3_asr_context;
}
extern "C" void qwen3_asr_free(qwen3_asr_context* c) { delete c; }
extern "C" int qwen3_asr_lm_head_dim(qwen3_asr_context*) { return V; }
extern "C" bool qwen3_asr_is_raon_speech(qwen3_asr_context*) { return false; }
extern "C" const char* qwen3_asr_token_text(qwen3_asr_context*, int id) { return piece(id); }
extern "C" int32_t* qwen3_asr_tokenize(qwen3_asr_context*, const char* str, int* n) {
    auto ids = encode(str);
    *n = (int)ids.size();
    auto* p = (int32_t*)std::malloc(ids.size() * sizeof(int32_t));
    std::memcpy(p, ids.data(), ids.size() * sizeof(int32_t));
    return p;
}
extern "C" float* qwen3_asr_compute_mel(qwen3_asr_context*, const float*, int, int* nm, int* tm) {
    *nm = *tm = 1;
    return one(1);
}
extern "C" float* qwen3_asr_run_encoder(qwen3_asr_context*, const float*, int, int, int* n, int* dim) {
    *n = *dim = 1;
    return one(11);
}
extern "C" float* qwen3_asr_embed_tokens(qwen3_asr_context*, const int32_t* ids, int n) {
    auto* p = (float*)std::malloc(n * sizeof(float));
    for (int i = 0; i < n; ++i)
        p[i] = (float)ids[i];
    return p;
}
extern "C" bool qwen3_asr_kv_init(qwen3_asr_context* c, int n) {
    c->kv.assign(n, -1);
    return true;
}
extern "C" void qwen3_asr_kv_reset(qwen3_asr_context* c) { std::fill(c->kv.begin(), c->kv.end(), -1); }
extern "C" float* qwen3_asr_run_llm_kv(qwen3_asr_context* c, const float* e, int n, int past, int* nt, int* v) {
    if (past || n != 3 || e[0] != 10 || e[1] != 11 || e[2] != 12)
        return nullptr;
    for (int i = 0; i < 3; ++i)
        c->kv[i] = (int)e[i];
    *nt = 1;
    *v = V;
    return logits({2});
}
extern "C" float* qwen3_asr_run_llm_kv_rows(qwen3_asr_context* c, const float* e, int n, int past, int* nt, int* v) {
    if (past < 3 || past + n > (int)c->kv.size() || c->kv[0] != 10)
        return nullptr;
    for (int i = 3; i < past; ++i)
        if (c->kv[i] != target.at(i - 3))
            return nullptr;
    Tokens next;
    for (int i = 0; i < n; ++i) {
        c->kv[past + i] = (int)e[i];
        const size_t j = (size_t)(past + i - 3);
        next.push_back(j + 1 < target.size() ? target[j + 1] : 0);
    }
    *nt = n;
    *v = V;
    return logits(next);
}

extern "C" cohere_v2_context_params cohere_v2_context_default_params() { return {}; }
extern "C" cohere_v2_context* cohere_v2_init_from_file(const char*, cohere_v2_context_params) {
    return new cohere_v2_context;
}
extern "C" void cohere_v2_free(cohere_v2_context* c) { delete c; }
extern "C" bool cohere_v2_spec_external(cohere_v2_context*, const float*, int, const char*, const char* text,
                                        int width, crispasr_spec_external_result* r) {
    Tokens draft, replay;
    r->usable = core_spec_external::retokenize(text, 512, encode, [](int id) { return id >= 2 && id <= 6; },
        [](const Tokens& ids) { std::string s; for (int id : ids) s += piece(id); return s; }, draft);
    core_spec_decode::Stats stats;
    auto verify = [](const Tokens& ids, size_t past, Tokens& predictions) {
        for (size_t i = 0; i < ids.size(); ++i)
            predictions.push_back(past + i + 1 < target.size() ? target[past + i + 1] : 0);
        return true;
    };
    if (!core_spec_decode::run(2, 0, 0, 512, width, draft, verify, replay, stats))
        return false;
    r->tokens = 4;
    r->exact = replay == Tokens({2,3,4,5});
    r->eos = stats.eos;
    r->draft_tokens = (int)draft.size();
    r->forwards = (int)stats.passes;
    r->proposed = (int)stats.proposed;
    r->accepted = (int)stats.accepted;
    r->corrections = (int)stats.corrections;
    r->encoder_ms = 10;
    r->prefill_ms = 1;
    r->greedy_ms = 5;
    r->replay_ms = 2;
    return r->exact && r->eos;
}
extern "C" parakeet_context_params parakeet_context_default_params() { return {}; }
extern "C" parakeet_context* parakeet_init_from_file(const char*, parakeet_context_params) {
    return new parakeet_context;
}
extern "C" void parakeet_free(parakeet_context* c) { delete c; }
extern "C" char* parakeet_transcribe(parakeet_context*, const float*, int) {
    auto* p = (char*)std::malloc(5);
    std::memcpy(p, "ABXD", 5);
    return p;
}
