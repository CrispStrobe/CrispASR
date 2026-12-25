// test-chat-ggml.cpp — end-to-end smoke for the crispasr_chat_* C ABI.
//
// Gated on CRISPASR_CHAT_TEST_MODEL — a path to a small GGUF chat model
// (e.g. harrier-270m-q4_k.gguf, qwen2.5-0.5b-instruct, smollm2-360m).
// When unset the test is reported as SKIPPED so unrelated builds stay
// green without a model on disk.
//
// Verifies in one pass:
//   • crispasr_chat_open with default params returns a session
//   • crispasr_chat_n_ctx / _template_name return non-trivial values
//   • crispasr_chat_generate returns non-empty UTF-8 (one-shot path)
//   • crispasr_chat_generate_stream fires on_token at least once and
//     the concatenated chunks equal the one-shot output for the same
//     seed (regression guard against streaming drift)
//   • crispasr_chat_reset clears history without crashing
//   • a prompt longer than n_batch still prefills, and the result does
//     not depend on how many prompt batches it was split across

#include <catch2/catch_test_macros.hpp>

#include "crispasr_chat.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace {

void set_reuse_output(const char* value) {
#ifdef _WIN32
    _putenv_s("CRISPASR_CHAT_REUSE_OUTPUT", value);
#else
    setenv("CRISPASR_CHAT_REUSE_OUTPUT", value, 1);
#endif
}

const char* test_model_path() {
    return std::getenv("CRISPASR_CHAT_TEST_MODEL");
}

void on_token_appender(const char* chunk, void* user) {
    auto* out = static_cast<std::string*>(user);
    out->append(chunk);
}

// Whitespace-separated words are never fewer tokens than words, so a
// 1080-word body is at least 1080 prompt tokens — comfortably above the
// 512-token default n_batch and comfortably below the 2048-token n_ctx
// the long-prompt cases open with.
constexpr int kLongPromptSentences = 120;

std::string long_user_message() {
    std::string body;
    body.reserve(kLongPromptSentences * 45);
    for (int i = 0; i < kLongPromptSentences; ++i) {
        body += "The quick brown fox jumps over the lazy dog. ";
    }
    body += "\nReply with the single word: fox.";
    return body;
}

// Greedy generation over the long prompt, opened with the given prompt
// batch size. Returns the generated text; asserts the whole path
// succeeded.
std::string generate_over_long_prompt(const char* model, int32_t n_batch) {
    crispasr_chat_open_params op;
    crispasr_chat_open_params_default(&op);
    op.n_gpu_layers = -1;
    op.n_ctx = 2048;
    op.n_batch = n_batch;

    crispasr_chat_error err{};
    crispasr_chat_session_t s = crispasr_chat_open(model, &op, &err);
    REQUIRE(s != nullptr);
    REQUIRE(err.code == 0);

    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.max_tokens = 16;
    gp.temperature = 0.0f; // greedy → reproducible across batch splits
    gp.seed = 1;

    const std::string user = long_user_message();
    crispasr_chat_message messages[] = {
        {"system", "You are a terse assistant. Answer in one word."},
        {"user", user.c_str()},
    };

    char* out = crispasr_chat_generate(s, messages, 2, &gp, &err);
    REQUIRE(out != nullptr);
    REQUIRE(err.code == 0);
    const std::string text = out;
    crispasr_chat_string_free(out);
    crispasr_chat_close(s);
    return text;
}

crispasr_chat_session_t open_session(const char* model, int32_t n_ctx, int32_t n_batch) {
    crispasr_chat_open_params op;
    crispasr_chat_open_params_default(&op);
    op.n_gpu_layers = -1;
    op.n_ctx = n_ctx;
    op.n_batch = n_batch;
    op.n_ubatch = n_batch;

    crispasr_chat_error err{};
    crispasr_chat_session_t s = crispasr_chat_open(model, &op, &err);
    REQUIRE(s != nullptr);
    REQUIRE(err.code == 0);
    return s;
}

// Greedy generation over `messages` on an already-open session. Asserts
// the call succeeded and returns the generated text.
std::string generate_text(crispasr_chat_session_t s, const crispasr_chat_message* messages, size_t n_messages) {
    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.max_tokens = 24;
    gp.temperature = 0.0f; // greedy → the same prompt always yields the same text
    gp.seed = 1;

    crispasr_chat_error err{};
    char* out = crispasr_chat_generate(s, messages, n_messages, &gp, &err);
    REQUIRE(out != nullptr);
    REQUIRE(err.code == 0);
    const std::string text = out;
    crispasr_chat_string_free(out);
    return text;
}

// The same generation on a session that has seen nothing else — the
// reference every prefix-reuse case is measured against.
std::string generate_on_fresh_session(const char* model, const crispasr_chat_message* messages, size_t n_messages) {
    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    const std::string text = generate_text(s, messages, n_messages);
    crispasr_chat_close(s);
    return text;
}

// A prompt whose greedy reply is fixed and made of short, distinct pieces,
// so a stop substring can be placed inside it and the truncation pinned
// exactly. The Python and Go chat suites pin the same reply for the same
// prompt and sampler settings.
const crispasr_chat_message* counting_messages() {
    static const crispasr_chat_message msgs[] = {
        {"user", "Count from 1 to 8. Write only the numbers, one per line, nothing else."},
    };
    return msgs;
}
constexpr size_t kCountingMessages = 1;
constexpr const char* kCountingReply = "1\n2\n3\n4\n5\n6\n7\n8\n";
// What the counting prompt yields once generation stops on "5" — the match
// itself is cut off.
constexpr const char* kCountingStoppedAtFive = "1\n2\n3\n4\n";

crispasr_chat_generate_params counting_params(int32_t max_tokens) {
    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.max_tokens = max_tokens;
    gp.temperature = 0.0f; // greedy → the reply above is reproducible
    gp.seed = 1;
    return gp;
}

// Records how many pieces were delivered and aborts once that reaches
// `abort_at_pieces`. Returns false to abort — the ABI's convention.
struct abort_after_pieces {
    int pieces = 0;
    int abort_at_pieces = 0;
};

} // namespace

TEST_CASE("crispasr_chat one-shot generate", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping chat smoke");
    }

    crispasr_chat_open_params op;
    crispasr_chat_open_params_default(&op);
    op.n_gpu_layers = -1;
    op.n_ctx = 1024;

    crispasr_chat_error err{};
    crispasr_chat_session_t s = crispasr_chat_open(model, &op, &err);
    REQUIRE(s != nullptr);
    REQUIRE(err.code == 0);

    REQUIRE(crispasr_chat_n_ctx(s) > 0);
    const char* tmpl = crispasr_chat_template_name(s);
    REQUIRE(tmpl != nullptr);
    REQUIRE(std::strlen(tmpl) > 0);

    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.max_tokens = 16;
    gp.temperature = 0.0f; // greedy → reproducible across one-shot + stream
    gp.seed = 1;

    crispasr_chat_message messages[] = {
        {"system", "You are a terse assistant. Answer in one word."},
        {"user", "Say hello."},
    };

    char* out = crispasr_chat_generate(s, messages, 2, &gp, &err);
    REQUIRE(out != nullptr);
    REQUIRE(err.code == 0);
    REQUIRE(std::strlen(out) > 0);
    const std::string one_shot = out;
    crispasr_chat_string_free(out);

    // Streaming path with the same seed + greedy must reproduce one-shot.
    REQUIRE(crispasr_chat_reset(s, &err) == 0);
    std::string streamed;
    int32_t rc = crispasr_chat_generate_stream(s, messages, 2, &gp, on_token_appender, &streamed, &err);
    REQUIRE(rc == 0);
    REQUIRE(err.code == 0);
    REQUIRE_FALSE(streamed.empty());
    REQUIRE(streamed == one_shot);

    crispasr_chat_close(s);
}

TEST_CASE("crispasr_chat prompt longer than the prompt batch", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping long-prompt prefill");
    }

    // The prompt exceeds the default 512-token n_batch and fits the 2048
    // context, so it must be prefilled in several prompt batches rather
    // than one oversized decode.
    const std::string text = generate_over_long_prompt(model, /*n_batch=*/512);
    REQUIRE_FALSE(text.empty());
}

TEST_CASE("crispasr_chat long-prompt output is independent of the prompt batch size", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping prompt-batch equivalence");
    }

    // n_batch == n_ctx prefills in a single batch; the 512 default needs
    // several. Greedy sampling must not notice the difference.
    const std::string one_batch = generate_over_long_prompt(model, /*n_batch=*/2048);
    const std::string many_batches = generate_over_long_prompt(model, /*n_batch=*/512);
    REQUIRE_FALSE(one_batch.empty());
    REQUIRE(one_batch == many_batches);
}

TEST_CASE("crispasr_chat_memory_estimate sizes weights plus a context-scaled KV cache", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping memory estimate");
    }

    // std::filesystem, not fseek/ftell: ftell's `long` is 32-bit on 64-bit
    // Windows, so this oracle would report nothing for the GGUFs over 2 GiB
    // that the estimate exists to guard against.
    std::error_code ec;
    const std::uintmax_t file_size = std::filesystem::file_size(std::filesystem::path(model), ec);
    REQUIRE_FALSE(ec);
    REQUIRE(file_size > 0);

    // Default params (NULL) — the model's own trained context.
    crispasr_chat_error err{};
    const size_t at_default = crispasr_chat_memory_estimate(model, nullptr, &err);
    REQUIRE(err.code == 0);
    REQUIRE(at_default > file_size);

    // The KV term is linear in n_ctx, so doubling the context doubles the
    // amount by which the estimate grows. A load path that returned before
    // reading the context / layer / embedding metadata would leave every
    // difference at zero and fail here while still reporting success.
    auto estimate_at = [&](int32_t n_ctx) {
        crispasr_chat_open_params p;
        crispasr_chat_open_params_default(&p);
        p.n_ctx = n_ctx;
        crispasr_chat_error e{};
        const size_t bytes = crispasr_chat_memory_estimate(model, &p, &e);
        REQUIRE(e.code == 0);
        return bytes;
    };

    const size_t at_1k = estimate_at(1024);
    const size_t at_2k = estimate_at(2048);
    const size_t at_4k = estimate_at(4096);

    REQUIRE(at_1k > file_size);
    REQUIRE(at_2k > at_1k);
    REQUIRE(at_4k > at_2k);
    REQUIRE(at_4k - at_2k == 2 * (at_2k - at_1k));

    // Everything outside the KV term is context-independent, so back it out
    // and the remainder still has to cover the weights on disk.
    const size_t kv_per_1k = at_2k - at_1k;
    REQUIRE(at_1k - kv_per_1k > file_size);

    // llama_context rounds the requested context up to a multiple of 256
    // before it allocates, so the estimate has to size the context the runtime
    // will really take, not the one that was asked for.
    REQUIRE(estimate_at(1000) == at_1k);
    REQUIRE(estimate_at(1024) == at_1k);
    REQUIRE(estimate_at(1025) > at_1k);
    REQUIRE(estimate_at(1025) == estimate_at(1280));

    // A missing path is rejected rather than estimated.
    crispasr_chat_error bad{};
    REQUIRE(crispasr_chat_memory_estimate(nullptr, nullptr, &bad) == 0);
    REQUIRE(bad.code != 0);
}

TEST_CASE("crispasr_chat_count_tokens counts the templated prompt", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping token counting");
    }

    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    crispasr_chat_error err{};

    crispasr_chat_message one[] = {{"user", "Say hello."}};
    const int32_t n_one = crispasr_chat_count_tokens(s, one, 1, &err);
    REQUIRE(n_one > 0);
    REQUIRE(err.code == 0);

    // Monotone: the same message with more text on the end, then with a
    // second message after it, never counts fewer tokens.
    crispasr_chat_message longer[] = {{"user", "Say hello. Then say it again, more slowly, in a full sentence."}};
    const int32_t n_longer = crispasr_chat_count_tokens(s, longer, 1, &err);
    REQUIRE(n_longer > n_one);

    crispasr_chat_message two[] = {
        {"user", "Say hello. Then say it again, more slowly, in a full sentence."},
        {"assistant", "Hello."},
    };
    const int32_t n_two = crispasr_chat_count_tokens(s, two, 2, &err);
    REQUIRE(n_two > n_longer);

    // An empty conversation counts the template's own opening. It is never
    // an error — see the template table below for the families that render
    // nothing there — and for this model's template it is a real cost a
    // caller budgeting a context window can see.
    // Whether it is more than zero depends on the model's template (gemma's
    // opens the assistant turn, Hy-MT2's renders nothing): the per-family
    // split is pinned by the template table below, with overrides.
    const int32_t n_empty = crispasr_chat_count_tokens(s, nullptr, 0, &err);
    REQUIRE(n_empty >= 0);
    REQUIRE(err.code == 0);
    REQUIRE(n_empty < n_one);

    // Counting neither prefills nor extends the history: a generation run
    // after all of the above still produces the same text as one run on a
    // session that was only ever counted against.
    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.max_tokens = 16;
    gp.temperature = 0.0f;
    gp.seed = 1;

    char* after_counting = crispasr_chat_generate(s, one, 1, &gp, &err);
    REQUIRE(after_counting != nullptr);
    REQUIRE(err.code == 0);
    const std::string counted = after_counting;
    crispasr_chat_string_free(after_counting);
    crispasr_chat_close(s);

    crispasr_chat_session_t fresh = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    char* untouched = crispasr_chat_generate(fresh, one, 1, &gp, &err);
    REQUIRE(untouched != nullptr);
    const std::string baseline = untouched;
    crispasr_chat_string_free(untouched);
    crispasr_chat_close(fresh);

    REQUIRE(counted == baseline);
}

TEST_CASE("Hy-MT chat prompts start with BOS exactly once", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping the Hy BOS check");
    }
    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/512, /*n_batch=*/512);
    const std::string tmpl = crispasr_chat_template_name(s);
    // The family whose template writes BOS itself, in a GGUF that therefore
    // tells the tokenizer not to (Hy-MT2-1.8B, Hy-MT3-1.8B). The 30B's hy-v3
    // template is recognised by its reasoning mode.
    if (tmpl.find("<｜hy_begin▁of▁sentence｜>") == std::string::npos) {
        crispasr_chat_close(s);
        SKIP("not a Hy-MT model with the hy_ template");
    }
    const char* family = tmpl.find("<｜reasoning_mode｜>") != std::string::npos ? "hy-v3" : "hunyuan-dense";
    crispasr_chat_message one[] = {{"user", "Say hello."}};
    crispasr_chat_error err{};
    const int32_t n_model = crispasr_chat_count_tokens(s, one, 1, &err);
    crispasr_chat_close(s);

    // The same template by name is taken as written, i.e. without BOS.
    crispasr_chat_open_params op;
    crispasr_chat_open_params_default(&op);
    op.n_ctx = 512;
    op.chat_template = family;
    crispasr_chat_session_t bare = crispasr_chat_open(model, &op, &err);
    REQUIRE(bare != nullptr);
    const int32_t n_bare = crispasr_chat_count_tokens(bare, one, 1, &err);
    crispasr_chat_close(bare);
    REQUIRE(n_bare > 0);
    REQUIRE(n_model == n_bare + 1);
}

TEST_CASE("crispasr_chat_count_tokens rejects bad arguments", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        // The NULL-session half needs no model, but the executable's exit
        // code is the gate ctest reads: skipping every case keeps a
        // model-less machine reporting SKIPPED rather than a partial pass.
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping token-count argument checks");
    }

    crispasr_chat_message one[] = {{"user", "Say hello."}};
    crispasr_chat_error err{};
    REQUIRE(crispasr_chat_count_tokens(nullptr, one, 1, &err) < 0);
    REQUIRE(err.code != 0);

    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    crispasr_chat_error msg_err{};
    REQUIRE(crispasr_chat_count_tokens(s, nullptr, 2, &msg_err) < 0);
    REQUIRE(msg_err.code != 0);

    // A NULL error pointer is allowed on every other entry point.
    REQUIRE(crispasr_chat_count_tokens(nullptr, one, 1, nullptr) < 0);

    // Counting an empty conversation is meaningful; generating from one is
    // not, and rendering the template for the count must not have made it
    // so — the model would be continuing from nowhere.
    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.max_tokens = 4;
    crispasr_chat_error gen_err{};
    REQUIRE(crispasr_chat_generate(s, nullptr, 0, &gp, &gen_err) == nullptr);
    REQUIRE(gen_err.code != 0);

    crispasr_chat_close(s);
}

TEST_CASE("crispasr_chat_count_tokens on an empty conversation is template-dependent", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping empty-conversation template table");
    }

    // What a template emits for zero messages is its own business, and the
    // families split two ways. Some open the assistant turn under `add_ass`;
    // the rest write only from inside their loop over the messages and so
    // render nothing at all. Both are legitimate, so both have to be a count
    // rather than a failure — the header promises the caller a number.
    //
    // The template is an open-param override, so one model exercises the whole
    // table: the count is a property of the template, not of these weights.
    struct row {
        const char* tmpl;
        bool has_opening;
    };
    const row rows[] = {
        {"gemma", true},       {"chatml", true},      {"llama3", true}, {"zephyr", true},
        {"mistral-v7", false}, {"mistral-v1", false}, {"orion", false}, {"minicpm", false},
    };

    for (const row& r : rows) {
        crispasr_chat_open_params op;
        crispasr_chat_open_params_default(&op);
        op.n_gpu_layers = -1;
        op.n_ctx = 512;
        op.chat_template = r.tmpl;

        crispasr_chat_error open_err{};
        crispasr_chat_session_t s = crispasr_chat_open(model, &op, &open_err);
        INFO("template " << r.tmpl);
        REQUIRE(s != nullptr);

        crispasr_chat_error err{};
        const int32_t n_empty = crispasr_chat_count_tokens(s, nullptr, 0, &err);
        REQUIRE(err.code == 0);
        REQUIRE(n_empty >= 0);
        if (r.has_opening) {
            REQUIRE(n_empty > 0);
        } else {
            REQUIRE(n_empty == 0);
        }

        // Whatever the empty count is, a real conversation still counts.
        crispasr_chat_message one[] = {{"user", "Say hello."}};
        crispasr_chat_error one_err{};
        const int32_t n_one = crispasr_chat_count_tokens(s, one, 1, &one_err);
        REQUIRE(one_err.code == 0);
        REQUIRE(n_one > n_empty);

        crispasr_chat_close(s);
    }
}

TEST_CASE("crispasr_chat_count_tokens matches what a prefill really decodes", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping count-vs-prefill agreement");
    }

    // A count that is merely positive and monotone can still be wrong by a
    // fixed amount — a missing generation prompt, a missing BOS — and a
    // caller sizing a context window from it would overflow. The KV cache
    // is what reads the true prompt length back: with generation
    // suppressed, a prefill fills exactly one cell per prompt token, so it
    // succeeds while the prompt fits the context and fails as soon as it
    // does not. Growing the prompt one token at a time across that
    // boundary pins the count against the prefill.
    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/256, /*n_batch=*/64);
    const int32_t capacity = crispasr_chat_n_ctx(s);
    REQUIRE(capacity >= 256);

    crispasr_chat_error err{};
    std::string fits;
    std::string over;
    int32_t n_fits = 0;
    int32_t n_over = 0;
    std::string body = "Count the tokens in this sentence.";
    for (int i = 0; i < 4 * 256; ++i) {
        crispasr_chat_message m[] = {{"user", body.c_str()}};
        const int32_t n = crispasr_chat_count_tokens(s, m, 1, &err);
        REQUIRE(n > 0);
        if (n > capacity) {
            over = body;
            n_over = n;
            break;
        }
        fits = body;
        n_fits = n;
        body += " x"; // one token per copy for a SentencePiece vocabulary
    }
    REQUIRE(n_fits > 0);
    // Asserted rather than assumed: a test model whose vocabulary spends
    // more than one token on " x" would step over the boundary instead of
    // landing on it, and would fail here rather than silently weakening the
    // two generate assertions below.
    REQUIRE(n_over == n_fits + 1);
    // This equality holds on a property of the vendored llama.cpp, not of
    // the counter: n_ctx is padded up to a multiple of 256 and reported
    // padded, so asking for 256 yields exactly 256 usable cells, and a
    // prefill reserves none of them. A future llama.cpp vintage that
    // changes the padding, or reserves a cell for its own use, moves this
    // line first — re-derive the capacity here when it does. Do not relax
    // it into an inequality: the generate assertions below only pin the
    // count against the prefill while the boundary is known exactly.
    REQUIRE(n_fits == capacity);

    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.prefill_only = true;
    gp.temperature = 0.0f;

    crispasr_chat_message fitting[] = {{"user", fits.c_str()}};
    char* out = crispasr_chat_generate(s, fitting, 1, &gp, &err);
    REQUIRE(out != nullptr);
    REQUIRE(err.code == 0);
    crispasr_chat_string_free(out);

    REQUIRE(crispasr_chat_reset(s, &err) == 0);

    crispasr_chat_message overflowing[] = {{"user", over.c_str()}};
    crispasr_chat_error over_err{};
    out = crispasr_chat_generate(s, overflowing, 1, &gp, &over_err);
    REQUIRE(out == nullptr);
    REQUIRE(over_err.code != 0);
    REQUIRE(over_err.code != CRISPASR_CHAT_ERR_ABORTED);

    crispasr_chat_close(s);
}

TEST_CASE("crispasr_chat branches two prompts off a shared system prefix", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping shared-prefix reuse");
    }

    // Two questions under one instruction block: the second diverges from
    // the first at the user turn, so only the instruction block is
    // reusable. Reusing it must not change a single sampled token.
    const char* system = "You are a terse assistant. Answer with one word and nothing else.";
    crispasr_chat_message first[] = {{"system", system}, {"user", "Name a colour."}};
    crispasr_chat_message second[] = {{"system", system}, {"user", "Name a fruit."}};

    const std::string ref_first = generate_on_fresh_session(model, first, 2);
    const std::string ref_second = generate_on_fresh_session(model, second, 2);
    REQUIRE_FALSE(ref_first.empty());
    REQUIRE_FALSE(ref_second.empty());

    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    const std::string reused_first = generate_text(s, first, 2);
    const std::string reused_second = generate_text(s, second, 2);
    // Back to the first question. Its tokens are still in the history the
    // second turn was branched off, so a session whose history no longer
    // describes its cache keeps the second turn's tokens here and answers
    // the wrong question.
    const std::string reused_again = generate_text(s, first, 2);
    crispasr_chat_close(s);

    REQUIRE(reused_first == ref_first);
    REQUIRE(reused_second == ref_second);
    REQUIRE(reused_again == ref_first);
}

TEST_CASE("crispasr_chat extends a growing conversation", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping append-only reuse");
    }

    // The append-only case: the second prompt contains the whole first
    // prompt plus the reply it produced, so nothing in the cache is stale.
    const char* system = "You are a terse assistant. Answer with one word and nothing else.";
    crispasr_chat_message first[] = {{"system", system}, {"user", "Name a colour."}};

    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    const std::string reply = generate_text(s, first, 2);
    REQUIRE_FALSE(reply.empty());

    crispasr_chat_message grown[] = {
        {"system", system},
        {"user", "Name a colour."},
        {"assistant", reply.c_str()},
        {"user", "Name a fruit."},
    };
    const std::string continued = generate_text(s, grown, 4);
    crispasr_chat_close(s);

    REQUIRE(continued == generate_on_fresh_session(model, grown, 4));
}

TEST_CASE("crispasr_chat regenerates a prompt that is a prefix of its history", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping prefix-of-history regeneration");
    }

    // Asking the same question twice: the second prompt is a strict prefix
    // of the history, whose tail is the first reply. With no prompt token
    // left to decode the model would sample from the logits of the last
    // token of that reply and continue it, so one token must always be
    // re-decoded.
    const char* system = "You are a terse assistant. Answer with one word and nothing else.";
    crispasr_chat_message ask[] = {{"system", system}, {"user", "Name a colour."}};

    const std::string reference = generate_on_fresh_session(model, ask, 2);
    REQUIRE_FALSE(reference.empty());

    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    const std::string once = generate_text(s, ask, 2);
    const std::string twice = generate_text(s, ask, 2);
    crispasr_chat_close(s);

    REQUIRE(once == reference);
    REQUIRE(twice == reference);
}

TEST_CASE("CRISPASR_CHAT_REUSE_OUTPUT does not change greedy output", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping output reuse");
    }

    // A growing sentence, a repeat, a reworded one, a stop sequence that ends
    // generation among guessed tokens, and what follows it: each call's guess
    // is the previous call's output.
    const char* prompts[] = {
        "Translate into German: The train to Hamburg is",
        "Translate into German: The train to Hamburg is twenty minutes late",
        "Translate into German: The train to Hamburg is twenty minutes late today.",
        "Translate into German: The train to Hamburg is twenty minutes late today.",
        "Translate into German: The bus to Bremen is twenty minutes late today.",
    };
    auto run = [&](const char* gate) {
        set_reuse_output(gate);
        crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
        std::string all;
        auto say = [&](const char* text, const char* stop) {
            crispasr_chat_generate_params gp;
            crispasr_chat_generate_params_default(&gp);
            gp.temperature = 0.0f;
            gp.repeat_penalty = 1.0f;
            gp.max_tokens = 40;
            gp.stop = &stop;
            gp.n_stop = stop ? 1 : 0;
            crispasr_chat_message msg{"user", text};
            crispasr_chat_error err{};
            char* out = crispasr_chat_generate(s, &msg, 1, &gp, &err);
            REQUIRE(out != nullptr);
            all += std::string(out) + "\n--\n";
            crispasr_chat_string_free(out);
        };
        for (const char* p : prompts)
            say(p, nullptr);
        say(prompts[4], "in");
        say(prompts[4], nullptr);
        say(prompts[2], "e");
        say(prompts[2], nullptr);
        crispasr_chat_close(s);
        set_reuse_output("0");
        return all;
    };
    const std::string off = run("0");
    REQUIRE(off.size() > 40);
    REQUIRE(run("1") == off);
}

// Raw prompts have no template, so this also runs with a model that has none
// (PLaMo 3 Translate, whose cache has a sliding window).
TEST_CASE("crispasr_chat_complete_many continues each raw prompt on its own", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping complete_many");
    }
    const std::vector<const char*> prompts = {
        "The three primary colours are red, green and", "One, two, three, four, five, six,",
        "Monday, Tuesday, Wednesday, Thursday,", "The capital of France is the city of"};
    const size_t n = prompts.size();
    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.temperature = 0.0f;
    gp.repeat_penalty = 1.0f;
    gp.max_tokens = 12;
    crispasr_chat_error err{};
    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);

    std::vector<std::string> single(n);
    for (size_t i = 0; i < n; ++i) {
        REQUIRE(crispasr_chat_complete_stream(
                    s, prompts[i], &gp,
                    [](const char* chunk, void* user) { *static_cast<std::string*>(user) += chunk; }, &single[i],
                    &err) == 0);
    }
    for (int parallel : {1, 3}) {
        std::vector<char*> out(n, nullptr);
        REQUIRE(crispasr_chat_complete_many(s, prompts.data(), n, parallel, &gp, out.data(), &err) == 0);
        size_t same = 0;
        for (size_t i = 0; i < n; ++i) {
            REQUIRE(out[i] != nullptr);
            INFO("parallel " << parallel << ", prompt " << i << ": " << out[i] << " / " << single[i]);
            same += out[i] == single[i];
            crispasr_chat_string_free(out[i]);
        }
        REQUIRE(same >= (parallel == 1 ? n : n - 1)); // batched arithmetic may tip a near-tie
    }

    const char* bad[] = {prompts[0], ""};
    char* out[2] = {nullptr, nullptr};
    REQUIRE(crispasr_chat_complete_many(s, bad, 2, 2, &gp, out, &err) == 21);
    REQUIRE((out[0] == nullptr && out[1] == nullptr));
    REQUIRE(crispasr_chat_complete_many(s, nullptr, 2, 2, &gp, out, &err) == 1);
    REQUIRE(crispasr_chat_complete_many(s, nullptr, 0, 2, &gp, nullptr, &err) == 0);
    crispasr_chat_close(s);
}

TEST_CASE("crispasr_chat_generate_many answers each message on its own", "[chat][gguf]") {
    const char* model = test_model_path();
    if (!model) {
        SKIP("CRISPASR_CHAT_TEST_MODEL not set; skipping generate_many");
    }

    const char* texts[] = {
        "Translate into German: The train is twenty minutes late.",
        "Translate into German: We have three points on the agenda today.",
        "Translate into German: The library opens at nine.",
        "Translate into German: She bought the painting for four million dollars.",
        "Translate into German: The coffee machine is in the kitchen.",
    };
    const size_t n = sizeof(texts) / sizeof(texts[0]);
    std::vector<crispasr_chat_message> msgs;
    for (const char* t : texts)
        msgs.push_back({"user", t});
    crispasr_chat_generate_params gp;
    crispasr_chat_generate_params_default(&gp);
    gp.temperature = 0.0f;
    gp.repeat_penalty = 1.0f;
    gp.max_tokens = 40;
    crispasr_chat_error err{};

    auto many = [&](crispasr_chat_session_t s, int parallel) {
        std::vector<char*> raw(n, nullptr);
        REQUIRE(crispasr_chat_generate_many(s, msgs.data(), n, parallel, &gp, raw.data(), &err) == 0);
        std::vector<std::string> out;
        for (char* r : raw) {
            REQUIRE(r != nullptr);
            out.push_back(r);
            crispasr_chat_string_free(r);
        }
        return out;
    };

    crispasr_chat_session_t s = open_session(model, /*n_ctx=*/1024, /*n_batch=*/512);
    auto one = [&](size_t i) {
        char* r = crispasr_chat_generate(s, &msgs[i], 1, &gp, &err);
        REQUIRE(r != nullptr);
        const std::string text = r;
        crispasr_chat_string_free(r);
        return text;
    };
    std::vector<std::string> single;
    for (size_t i = 0; i < n; ++i)
        single.push_back(one(i));

    // Wording may differ from one-by-one answers (batched arithmetic rounds
    // differently), but no reply may be empty or belong to another message.
    // Fewer slots than messages: slots are refilled as replies finish.
    for (int parallel : {1, 2, 3, 8}) {
        const std::vector<std::string> out = many(s, parallel);
        size_t same = 0;
        for (size_t i = 0; i < n; ++i) {
            INFO("parallel " << parallel << ", message " << i << ": " << out[i] << " / " << single[i]);
            REQUIRE_FALSE(out[i].empty());
            for (size_t k = 0; k < n; ++k)
                REQUIRE((k == i || out[i] != single[k]));
            same += out[i] == single[i];
        }
        REQUIRE(same >= 1);
    }
    // The session is an ordinary one again afterwards.
    REQUIRE(one(2) == single[2]);
    crispasr_chat_close(s);

    // A window that holds one reply at a time, and a message that fits in none.
    s = open_session(model, /*n_ctx=*/256, /*n_batch=*/64);
    REQUIRE(many(s, 4).size() == n);
    std::string huge;
    for (int i = 0; i < 400; ++i)
        huge += "word ";
    crispasr_chat_message mixed[] = {msgs[0], {"user", huge.c_str()}, msgs[2]};
    char* out[3] = {nullptr, nullptr, nullptr};
    REQUIRE(crispasr_chat_generate_many(s, mixed, 3, 4, &gp, out, &err) == 0);
    REQUIRE(out[0] != nullptr);
    REQUIRE(out[1] == nullptr);
    REQUIRE(out[2] != nullptr);
    crispasr_chat_string_free(out[0]);
    crispasr_chat_string_free(out[2]);

    // A cancel frees everything and leaves the session usable.
    int left = 3;
    crispasr_chat_set_abort_callback(s, [](void* user) { return --*static_cast<int*>(user) > 0; }, &left);
    REQUIRE(crispasr_chat_generate_many(s, msgs.data(), 3, 2, &gp, out, &err) == CRISPASR_CHAT_ERR_ABORTED);
    REQUIRE((out[0] == nullptr && out[1] == nullptr && out[2] == nullptr));
    crispasr_chat_set_abort_callback(s, nullptr, nullptr);
    REQUIRE(many(s, 2).size() == n);

    REQUIRE(crispasr_chat_generate_many(s, msgs.data(), n, 0, &gp, std::vector<char*>(n).data(), &err) != 0);
    crispasr_chat_close(s);
}
