// SPDX-License-Identifier: MIT
// Qualification-only Linux CPU native replay. Compile the actual private
// Whisper implementation in this isolated executable to access all decoder
// rows and the exact existing logit filters without exporting a new ABI.
#include "../../src/crispasr.cpp"
#include "core/spec_decode.h"
#if defined(__x86_64__) && !defined(_MSC_VER)
#define GGML_REPACK_X86_VARIANTS
#include "ggml-cpu/arch/x86/repack-variants.h"
#endif

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <tuple>

namespace {
using core_spec_decode::Tokens;
using Clock = std::chrono::steady_clock;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Window {
    std::vector<whisper_token_data> history;
    int seek_delta = 100 * CRISPASR_CHUNK_SIZE;
    int result_len = 0;
    bool has_ts = false;
    bool completed = false;
    Tokens ids() const {
        Tokens result;
        for (const auto& t : history) result.push_back(t.id);
        return result;
    }
};
// Mirror just the ordinary, no-grammar/no-callback, zero-temperature,
// one-window state update. Unsupported high-level modes are not exposed.
// This is not a replacement for whisper_full's multi-window or retry loop.
void advance(Window& w, whisper_context& ctx, const whisper_full_params& p,
             int seek_end, whisper_token_data token) {
    require(!w.completed, "attempted to commit beyond window boundary");
    const int i = int(w.history.size());
    w.history.push_back(token);
    if (token.id > whisper_token_beg(&ctx) && ctx.vocab.is_timestamp(token.id)) {
        const int next = 2 * (token.id - whisper_token_beg(&ctx));
        require(!(w.has_ts && w.seek_delta > next && w.result_len < i), "timestamp went backwards");
        w.seek_delta = next;
        w.result_len = i + 1;
        w.has_ts = true;
    }
    if (token.id == whisper_token_eot(&ctx) || (w.has_ts && w.seek_delta + 10 >= seek_end)) {
        if (w.result_len == 0 && !p.no_timestamps) {
            require(w.seek_delta + 10 >= seek_end, "no legal completed timestamp window");
            w.result_len = i + 1;
        }
        if (p.single_segment || p.no_timestamps) {
            w.result_len = i + 1;
            w.seek_delta = 100 * CRISPASR_CHUNK_SIZE;
        }
        w.completed = true;
    }
}

// The scalar legacy API only retrieves the last row. Here all rows are
// explicitly marked and the private native decoder builds the causal mask.
// Remove the uncommitted suffix before every pass (same legacy KV contract).
void decode(whisper_context& ctx, whisper_state& st, const Tokens& ids, int past, int threads, bool every_row) {
    require(!ids.empty() && past >= 0 && past < ctx.model.hparams.n_text_ctx &&
                ids.size() <= size_t(ctx.model.hparams.n_text_ctx - past), "KV capacity");
    require(std::all_of(ids.begin(), ids.end(), [&](int t) { return t >= 0 && t < ctx.vocab.n_vocab; }), "invalid input ID");
    whisper_batch_prep_legacy(st.batch, ids.data(), int(ids.size()), past, 0);
    if (every_row) std::fill_n(st.batch.logits, ids.size(), 1);
    whisper_kv_cache_seq_rm(st.kv_self, 0, past, -1);
    require(whisper_decode_internal(ctx, st, st.batch, threads, false, nullptr, nullptr), "native decoder failed");
    require(st.logits.size() == ids.size() * size_t(ctx.vocab.n_vocab), "logit row shape");
}

// Never commit a raw argmax: production Whisper suppresses tokens and applies
// prefix-dependent timestamp pairing / monotonicity / timestamp mass rules.
whisper_token_data select(whisper_context& ctx, whisper_state& st, whisper_decoder& filter,
                          const Window& w, int row, const whisper_full_params& params) {
    filter.sequence.tokens = w.history;
    filter.sequence.result_len = w.result_len;
    filter.has_ts = w.has_ts;
    filter.seek_delta = w.seek_delta;
    filter.i_batch = row;
    const auto* raw = st.logits.data() + size_t(row) * ctx.vocab.n_vocab;
    require(std::all_of(raw, raw + ctx.vocab.n_vocab, [](float x) { return std::isfinite(x); }), "nonfinite raw row");
    whisper_process_logits(ctx, st, filter, params, 0.0f);
    auto t = whisper_sample_token(ctx, filter, true);
    require(t.id >= 0 && t.id < ctx.vocab.n_vocab && std::isfinite(t.plog) && t.p > 0, "invalid filtered choice");
    return t;
}

struct Result {
    Window window;
    size_t passes = 0, proposed = 0, accepted = 0, corrections = 0;
    double milliseconds = 0;
};

Result run(whisper_context& ctx, whisper_state& st, const Tokens& prompt, const whisper_full_params& p,
           int seek_end, int k, const Tokens* draft, const Window* oracle) {
    Result r;
    whisper_decoder filter{};
    const int threads = p.n_threads;
    const int capacity = ctx.model.hparams.n_text_ctx - int(prompt.size());
    require(capacity > 1, "no decoder capacity");
    whisper_kv_cache_clear(st.kv_self);
    decode(ctx, st, prompt, 0, threads, false);
    const auto first = select(ctx, st, filter, r.window, int(prompt.size()) - 1, p);
    advance(r.window, ctx, p, seek_end, first);
    const auto started = Clock::now();
    if (!draft) {
        while (!r.window.completed && r.window.history.size() < size_t(std::min(capacity, 128))) {
            const int past = int(prompt.size() + r.window.history.size() - 1);
            decode(ctx, st, {r.window.history.back().id}, past, threads, false);
            ++r.passes;
            advance(r.window, ctx, p, seek_end, select(ctx, st, filter, r.window, 0, p));
        }
    } else {
        require(oracle && oracle->completed && oracle->history.size() <= size_t(capacity), "incomplete oracle");
        require(first.id == oracle->history.front().id, "prefill seed differs");
        // Core verifier ignores EOS in its output; retain the selected native
        // EOS record separately. Non-EOS audio boundaries are capacity stops
        // at the oracle length, and must agree with the recorded native state.
        const int eot = whisper_token_eot(&ctx);
        Tokens out;
        core_spec_decode::Stats stats;
        std::vector<Window> rows;
        Window eos;
        bool eos_seen = false;
        const auto verify = [&](const Tokens& in, size_t past, Tokens& predictions) {
            if (r.window.completed || past != prompt.size() + r.window.history.size() - 1 ||
                in.front() != r.window.history.back().id) return false;
            decode(ctx, st, in, int(past), threads, true);
            predictions.assign(in.size(), eot); // unread rows after a rejection are never committed
            rows.clear();
            Window trial = r.window;
            for (size_t i = 0; i < in.size(); ++i) {
                auto t = select(ctx, st, filter, trial, int(i), p);
                advance(trial, ctx, p, seek_end, t);
                predictions[i] = t.id;
                rows.push_back(trial);
                if (t.id == eot) {
                    eos = trial;
                    eos_seen = true;
                }
                if (trial.completed || i + 1 == in.size() || t.id != in[i + 1]) break;
            }
            // A non-EOS terminal token may only be the final oracle slot;
            // never fake an EOT or allow later speculative rows to be used.
            if (rows.back().completed && rows.back().history.back().id != eot &&
                rows.back().history.size() != oracle->history.size()) return false;
            return true;
        };
        const auto commit = [&](size_t row, int id) {
            if (row >= rows.size() || rows[row].history.back().id != id ||
                rows[row].history.size() != r.window.history.size() + 1) return false;
            r.window = rows[row];
            return true;
        };
        require(core_spec_decode::run(first.id, eot, prompt.size(), oracle->history.size(), k,
                                        *draft, verify, out, stats, commit), "spec verifier failed");
        if (stats.eos && first.id != eot) {
            require(eos_seen && eos.history.size() == r.window.history.size() + 1, "missing EOS evidence");
            r.window = eos;
        }
        // Require independent cursor and output accounting, including EOS.
        auto ids = r.window.ids();
        if (stats.eos) ids.pop_back();
        require(ids == out, "committed token accounting differs");
        r.passes = stats.passes;
        r.proposed = stats.proposed;
        r.accepted = stats.accepted;
        r.corrections = stats.corrections;
    }
    r.milliseconds = milliseconds(started);
    require(r.window.completed && !r.window.history.empty(), "window did not complete");
    return r;
}

// Independent complete draft. No reference output, length or EOS is an input.
// This diagnostic variant uses the shared cursor/realignment policy, but
// terminates on the target's genuine non-EOS window boundary as well as EOS.
Result run_independent(whisper_context& ctx, whisper_state& st, const Tokens& prompt,
                       const whisper_full_params& p, int seek_end, int k, const Tokens& draft) {
    Result r;
    whisper_decoder filter{};
    const int threads = p.n_threads;
    const int capacity = ctx.model.hparams.n_text_ctx - int(prompt.size());
    require(capacity > 1 && k > 1 && !draft.empty(), "invalid independent replay capacity/draft");
    const size_t limit = size_t(std::min(128, capacity));
    whisper_kv_cache_clear(st.kv_self);
    decode(ctx, st, prompt, 0, threads, false);
    advance(r.window, ctx, p, seek_end, select(ctx, st, filter, r.window, int(prompt.size()) - 1, p));
    Tokens out = r.window.ids(), in;
    auto cursor = core_spec_decode::initial_cursor(out.front(), draft);
    const auto started = Clock::now();
    while (!r.window.completed && out.size() < limit) {
        core_spec_decode::prepare_rows(out, draft, limit, size_t(k), cursor, in);
        decode(ctx, st, in, int(prompt.size() + out.size() - 1), threads, true);
        ++r.passes;
        const size_t n = in.size() - 1;
        r.proposed += n;
        for (size_t i = 0; i <= n; ++i) {
            auto t = select(ctx, st, filter, r.window, int(i), p);
            advance(r.window, ctx, p, seek_end, t);
            out.push_back(t.id);
            const bool match = i < n && t.id == in[i + 1];
            r.accepted += match;
            r.corrections += i < n && !match;
            if (r.window.completed) break;
            if (match) continue;
            // Correction or bonus: new cursor uses only committed target IDs.
            const size_t base = cursor.draft_pos < draft.size() ? cursor.draft_pos : cursor.expected;
            cursor.expected = base + i + 1;
            if (i == n && cursor.draft_pos + i < draft.size() && t.id == draft[cursor.draft_pos + i])
                cursor.draft_pos += i + 1;
            else
                cursor.draft_pos = core_spec_decode::align_suffix(out, draft, cursor.expected);
            break;
        }
        require(out.size() <= limit, "target committed beyond capacity");
    }
    r.milliseconds = milliseconds(started);
    require(r.window.completed && out == r.window.ids(), "independent target failed to reach real window boundary");
    return r;
}
void require_compatible_vocab(const whisper_context& target, const whisper_context& draft) {
    const auto& a = target.vocab;
    const auto& b = draft.vocab;
    require(a.multilingual && b.multilingual && !a.has_speakers && !b.has_speakers &&
            a.n_vocab == b.n_vocab && a.n_lang == b.n_lang && a.id_to_token == b.id_to_token &&
            a.token_to_id == b.token_to_id && a.token_eot == b.token_eot && a.token_sot == b.token_sot &&
            a.token_translate == b.token_translate && a.token_transcribe == b.token_transcribe &&
            a.token_solm == b.token_solm && a.token_prev == b.token_prev && a.token_nosp == b.token_nosp &&
            a.token_not == b.token_not && a.token_beg == b.token_beg && a.timestamp_end() == b.timestamp_end(),
            "independent draft tokenizer is not exactly compatible");
}

// Rebuild the ordinary timestamp-only single-window segments, then call the
// real legacy timestamp postprocessor (including signal-energy/VAD). This
// does not exercise whisper_full retry, prompt carryover, callbacks or DTW.
using TimedToken = std::tuple<int, int64_t, int64_t>;
struct TimedSegment {
    int64_t t0, t1;
    std::string text;
    std::vector<TimedToken> tokens;
};
std::vector<TimedSegment> timestamp_segments(whisper_context& ctx, whisper_state& st, const Window& w,
                                             int seek_end, float pt, float ptsum) {
    st.result_all.clear();
    st.t_beg = st.t_last = 0;
    st.tid_last = 0;
    require(w.result_len > 0 && size_t(w.result_len) <= w.history.size(), "bad committed window length");
    const auto bound = [&](int64_t t) { return std::clamp<int64_t>(t, 0, seek_end); };
    const auto& tokens = w.history;
    const auto beg = whisper_token_beg(&ctx);
    int i0 = 0;
    int64_t t0 = 2 * (tokens.front().tid - beg);
    std::string text;
    const auto emit = [&](int last, int64_t end) {
        if (text.empty()) return;
        const auto start = bound(t0);
        st.result_all.push_back({start, std::max(start, bound(end)), text, 0.0f,
                                 {tokens.begin() + i0, tokens.begin() + last + 1}, false, {}});
        auto& seg = st.result_all.back();
        whisper_exp_compute_token_level_timestamps(ctx, st, int(st.result_all.size()) - 1, pt, ptsum);
        for (auto& t : seg.tokens) {
            if (t.t0 >= 0) t.t0 = std::clamp(t.t0, seg.t0, seg.t1);
            if (t.t1 >= 0) t.t1 = std::clamp(t.t1, seg.t0, seg.t1);
            if (t.t0 >= 0 && t.t1 >= 0) t.t1 = std::max(t.t0, t.t1);
        }
        text.clear();
    };
    for (int i = 0; i < w.result_len; ++i) {
        if (tokens[i].id < whisper_token_eot(&ctx)) text += whisper_token_to_str(&ctx, tokens[i].id);
        if (tokens[i].id > beg && ctx.vocab.is_timestamp(tokens[i].id)) {
            const int64_t end = 2 * (tokens[i].tid - beg);
            emit(i, end);
            t0 = end;
            while (i + 1 < w.result_len && tokens[i + 1].id > beg && ctx.vocab.is_timestamp(tokens[i + 1].id)) {
                ++i;
                t0 = 2 * (tokens[i].tid - beg);
            }
            i0 = i + 1;
        }
    }
    emit(w.result_len - 1, w.seek_delta);
    std::vector<TimedSegment> out;
    for (const auto& seg : st.result_all) {
        TimedSegment ts{seg.t0, seg.t1, seg.text, {}};
        for (const auto& t : seg.tokens) {
            require(t.t0 >= seg.t0 && t.t1 >= t.t0 && t.t1 <= seg.t1, "unresolved or out-of-bounds token timestamp");
            ts.tokens.emplace_back(t.id, t.t0, t.t1);
        }
        require(!ts.tokens.empty(), "empty timed segment");
        out.push_back(std::move(ts));
    }
    st.result_all.clear();
    require(!out.empty(), "no timed segments");
    return out;
}
void report_timestamps(whisper_context& ctx, whisper_state& st, const whisper_full_params& p, int seek_end,
                       const std::string& mode, const char* draft, int k, const Window& a, const Window& b) {
    for (bool stress : {false, true}) {
        const float pt = stress ? 0.0f : p.thold_pt, ptsum = stress ? 0.0f : p.thold_ptsum;
        auto x = timestamp_segments(ctx, st, a, seek_end, pt, ptsum);
        auto y = timestamp_segments(ctx, st, b, seek_end, pt, ptsum);
        require(x.size() == y.size(), "timed segment count mismatch");
        int count = 0, differences = 0;
        int64_t max_delta = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            require(x[i].t0 == y[i].t0 && x[i].t1 == y[i].t1 && x[i].text == y[i].text &&
                        x[i].tokens.size() == y[i].tokens.size(), "timed segment boundary/text mismatch");
            for (size_t j = 0; j < x[i].tokens.size(); ++j) {
                const auto [id1, a0, a1] = x[i].tokens[j];
                const auto [id2, b0, b1] = y[i].tokens[j];
                require(id1 == id2, "timed token ID mismatch");
                ++count;
                if (a0 != b0 || a1 != b1) {
                    ++differences;
                    max_delta = std::max({max_delta, std::abs(a0 - b0), std::abs(a1 - b1)});
                    std::cout << "TS_DIFF\t" << mode << '\t' << draft << '\t' << k << '\t' << stress << '\t'
                              << i << '\t' << j << '\t' << id1 << '\t' << a0 << '\t' << a1 << '\t' << b0 << '\t' << b1 << '\n';
                }
            }
        }
        std::cout << "TS_POST\t" << mode << '\t' << draft << '\t' << k << '\t' << stress << '\t' << x.size()
                  << '\t' << count << '\t' << differences << '\t' << max_delta << '\t' << pt << '\t' << ptsum << '\n';
    }
}

void report(const std::string& mode, const char* draft, int k, const Result& base, const Result& actual) {
    const auto& a = base.window;
    const auto& b = actual.window;
    bool exact = a.ids() == b.ids() && a.completed == b.completed && a.has_ts == b.has_ts &&
                 a.seek_delta == b.seek_delta && a.result_len == b.result_len;
    double max_logp = 0, max_p = 0;
    size_t timestamp_aux_differences = 0;
    if (exact) for (size_t i = 0; i < a.history.size(); ++i) {
        max_logp = std::max(max_logp, double(std::abs(a.history[i].plog - b.history[i].plog)));
        max_p = std::max(max_p, double(std::abs(a.history[i].p - b.history[i].p)));
        if (a.history[i].tid != b.history[i].tid) {
            ++timestamp_aux_differences;
            // Keep auxiliary timestamp divergences visible even for identical
            // selected tokens and segment boundaries (word timestamps unqualified).
            const auto& x = a.history[i];
            const auto& y = b.history[i];
            std::cout << "AUX_DIFF\t" << mode << '\t' << draft << '\t' << k << '\t' << i
                      << '\t' << x.id << '\t' << x.tid << '\t' << y.tid
                      << '\t' << x.pt << '\t' << y.pt << '\t' << x.ptsum << '\t' << y.ptsum << '\n';
        }
    }
    std::cout << "SPEC_WHISPER\t" << mode << '\t' << draft << '\t' << k << '\t' << a.history.size()
              << '\t' << a.seek_delta << '\t' << a.result_len << '\t' << base.passes << '\t' << actual.passes
              << '\t' << actual.proposed << '\t' << actual.accepted << '\t' << actual.corrections
              << '\t' << base.milliseconds << '\t' << actual.milliseconds << '\t' << max_logp << '\t' << max_p
              << '\t' << timestamp_aux_differences << '\t' << exact << '\n' << std::flush;
    require(exact, "token, EOS or timestamp boundary mismatch");
    if (std::string(draft) != "oracle" && std::string(draft) != "independent" && k > 1) require(actual.corrections > 0, "corrupted draft did not exercise rejection");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 5 && argc <= 7, "usage: probe model.bin mono-16k-f32.raw threads en|de [draft.bin [bounded]]");
        const bool independent = argc >= 6;
        const bool bounded_draft = argc == 7;
        require(!bounded_draft || std::string(argv[6]) == "bounded", "unknown draft context policy");
        const int threads = std::stoi(argv[3]);
        const std::string language = argv[4];
        require(language == "en" || language == "de", "explicit EN/DE only");
        require(threads >= 1 && threads <= 8, "invalid threads");
#if defined(__x86_64__) && !defined(_MSC_VER)
        const char* level = std::getenv("GGML_REPACK_X86_LEVEL");
        require(level && std::to_string(ggml_repack_x86_level()) == level,
                "requested x86 ISA ceiling not detected");
        std::cout << "ISA_LEVEL\t" << ggml_repack_x86_level() << '\n';
#else
        throw std::runtime_error("this qualification requires x86-64 ISA evidence");
#endif
        std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
        const auto bytes = in.tellg();
        require(bytes >= std::streamoff(16000 * sizeof(float)) && bytes <= std::streamoff(29 * 16000 * sizeof(float)) &&
                    bytes % std::streamoff(sizeof(float)) == 0, "expected 1-29s mono PCM F32");
        std::vector<float> pcm(size_t(bytes) / sizeof(float));
        in.seekg(0);
        require(bool(in.read(reinterpret_cast<char*>(pcm.data()), bytes)), "PCM read failed");
        require(std::all_of(pcm.begin(), pcm.end(), [](float x) { return std::isfinite(x) && std::abs(x) <= 1.0f; }), "invalid PCM");
        auto cp = whisper_context_default_params();
        cp.use_gpu = false;
        std::unique_ptr<whisper_context, decltype(&whisper_free)> ctx(whisper_init_from_file_with_params(argv[1], cp), whisper_free);
        require(bool(ctx) && ctx->state && !ctx->vocab.has_speakers && ctx->model.hparams.n_text_layer == (independent ? 6 : 4),
                "expected standard Whisper Base target or Tiny/Tiny.en replay");
        const bool multi = whisper_is_multilingual(ctx.get());
        require(multi || language == "en", "English-only model cannot qualify German");
        std::unique_ptr<whisper_context, decltype(&whisper_free)> draft_ctx(nullptr, whisper_free);
        if (independent) {
            draft_ctx.reset(whisper_init_from_file_with_params(argv[5], cp));
            require(bool(draft_ctx) && draft_ctx->state && draft_ctx->model.hparams.n_text_layer == 4,
                    "expected standard multilingual Tiny draft");
            require_compatible_vocab(*ctx, *draft_ctx);
            std::cout << "VOCAB_MATCH\t" << ctx->vocab.n_vocab << '\n';
            const int full_ctx = draft_ctx->model.hparams.n_audio_ctx;
            require(full_ctx == 1500, "unexpected Tiny audio context");
            // Whisper encodes one context position per 20 ms (320 samples).
            // Include the complete signal, at least two seconds right padding,
            // rounded up to 32 positions and capped by the model context.
            const int needed = int((pcm.size() + 319) / 320) + 100;
            const int effective_ctx = bounded_draft ? std::min(full_ctx, ((needed + 31) / 32) * 32) : full_ctx;
            require(effective_ctx >= int((pcm.size() + 319) / 320), "draft context truncates the input");
            if (bounded_draft) draft_ctx->state->exp_n_audio_ctx = effective_ctx;
            std::cout << "DRAFT_AUDIO_CTX\t" << effective_ctx << '\t' << full_ctx << '\n';
            const auto draft_encode_start = Clock::now();
            require(whisper_pcm_to_mel_with_state(draft_ctx.get(), draft_ctx->state, pcm.data(), int(pcm.size()), threads) == 0 &&
                    whisper_encode_with_state(draft_ctx.get(), draft_ctx->state, 0, threads) == 0, "draft encoder failed");
            std::cout << "DRAFT_ENCODE_MS\t" << milliseconds(draft_encode_start) << '\n';
        }
        auto& st = *ctx->state;
        const auto encode_start = Clock::now();
        require(whisper_pcm_to_mel_with_state(ctx.get(), &st, pcm.data(), int(pcm.size()), threads) == 0 &&
                whisper_encode_with_state(ctx.get(), &st, 0, threads) == 0, "native encoder failed");
        std::cout << "ENCODE_MS\t" << milliseconds(encode_start) << '\n';
        st.energy = get_signal_energy(pcm.data(), int(pcm.size()), 32);
        for (bool timestamps : {false, true}) for (bool with_prompt : {false, true}) {
            auto params = whisper_full_default_params(CRISPASR_SAMPLING_GREEDY);
            params.n_threads = threads;
            params.language = language.c_str();
            params.translate = false;
            params.no_timestamps = !timestamps;
            params.single_segment = !timestamps;
            params.temperature = 0;
            params.temperature_inc = 0;
            params.suppress_nst = true;
            Tokens prompt;
            if (with_prompt) {
                std::vector<whisper_token> prior(32);
                const int n = whisper_tokenize(ctx.get(), language == "de" ? " Eine Rede." : " A speech.",
                                               prior.data(), int(prior.size()));
                require(n > 0, "prompt tokenization failed");
                prompt.push_back(whisper_token_prev(ctx.get()));
                prompt.insert(prompt.end(), prior.begin(), prior.begin() + n);
            }
            prompt.push_back(whisper_token_sot(ctx.get()));
            if (multi) {
                prompt.push_back(whisper_token_lang(ctx.get(), whisper_lang_id(language.c_str())));
                prompt.push_back(whisper_token_transcribe(ctx.get()));
            }
            if (!timestamps) prompt.push_back(whisper_token_not(ctx.get()));
            const auto mode = std::string(timestamps ? "timestamps" : "text") + (with_prompt ? "+prompt" : "");
            const int seek_end = int(pcm.size() / 160);
            Tokens proposal;
            double draft_ms = 0.0;
            if (independent) {
                const auto started = Clock::now();
                const auto generated = run(*draft_ctx, *draft_ctx->state, prompt, params, seek_end, 1, nullptr, nullptr);
                draft_ms = milliseconds(started);
                proposal = generated.window.ids();
                std::cout << "INDEPENDENT_DRAFT\t" << mode << '\t' << draft_ms << '\t' << generated.passes << '\t';
                for (auto t : proposal) std::cout << t << ',';
                std::cout << '\n';
            }
            const auto scalar_start = Clock::now();
            const Result base = run(*ctx, st, prompt, params, seek_end, 1, nullptr, nullptr);
            const double scalar_ms = milliseconds(scalar_start);
            auto oracle = base.window.ids();
            require(oracle.size() >= 3, "too short to qualify rejection");
            std::cout << "ORACLE\t" << mode << '\t';
            for (auto t : prompt) std::cout << t << ',';
            std::cout << '\t';
            for (auto t : oracle) std::cout << t << ',';
            std::cout << '\t' << (oracle.back() == whisper_token_eot(ctx.get())) << '\n';
            if (independent) {
                for (int k : {2, 4, 8, 16, 32}) {
                    const auto started = Clock::now();
                    auto actual = run_independent(*ctx, st, prompt, params, seek_end, k, proposal);
                    const double target_ms = milliseconds(started);
                    report(mode, "independent", k, base, actual);
                    std::cout << "INDEPENDENT_WALL\t" << mode << '\t' << k << '\t' << scalar_ms << '\t' << target_ms << '\n';
                    if (timestamps) report_timestamps(*ctx, st, params, seek_end, mode, "independent", k, base.window, actual.window);
                }
                continue;
            }
            // Wrong second token and an early spurious EOT must be rejected.
            auto early = oracle, control = oracle;
            early[1] = oracle[1] == 1 ? 2 : 1;
            control[1] = whisper_token_eot(ctx.get());
            require(control[1] != oracle[1], "premature EOS negative control unavailable");
            for (int k : {2, 4, 8, 16, 32}) {
                // Force a late mismatch in a proposed slot, not the bonus
                // slot at index k, 2k, etc. on the ideal trajectory.
                auto late = oracle;
                size_t at = (oracle.size() - 1) / 2;
                if (at % k == 0) --at;
                require(at >= 1, "late correction unavailable");
                late[at] = oracle[at] == 1 ? 2 : 1;
                for (auto item : {std::make_pair("oracle", &oracle), std::make_pair("early", &early),
                                  std::make_pair("late", &late), std::make_pair("control", &control)}) {
                    auto actual = run(*ctx, st, prompt, params, seek_end, k, item.second, &base.window);
                    report(mode, item.first, k, base, actual);
                    if (timestamps) report_timestamps(*ctx, st, params, seek_end, mode, item.first, k, base.window, actual.window);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "probe: " << e.what() << '\n';
        return 1;
    }
}
