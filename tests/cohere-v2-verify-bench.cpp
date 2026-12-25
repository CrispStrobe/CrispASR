// What does checking a T-token draft cost against one decoder step, for one clip and for a batch?
// Runs the real encoder and the real batched decoder graph on one clip, repeated B times. Prints one JSON
// object per line. Includes the implementation because these functions are private.
#include "cohere_v2.cpp"
#include "core/ggml_cpu_backend.h"

#include <chrono>
#include <fstream>
#include <sstream>

namespace {

std::vector<int> int_list(const char* text) {
    std::vector<int> out;
    std::stringstream s(text);
    for (std::string item; std::getline(s, item, ',');)
        out.push_back(std::stoi(item));
    return out;
}

// 16 kHz mono PCM16 only.
std::vector<float> read_wav(const char* path) {
    std::ifstream f(path, std::ios::binary);
    const std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 44 || b.compare(0, 4, "RIFF") || b.compare(8, 4, "WAVE"))
        return {};
    bool format_ok = false;
    for (size_t at = 12; at + 8 <= b.size();) {
        uint32_t size;
        std::memcpy(&size, &b[at + 4], 4);
        const size_t body = at + 8, n = std::min<size_t>(size, b.size() - body);
        if (!b.compare(at, 4, "fmt ") && n >= 16) {
            uint16_t kind, channels, bits;
            uint32_t rate;
            std::memcpy(&kind, &b[body], 2);
            std::memcpy(&channels, &b[body + 2], 2);
            std::memcpy(&rate, &b[body + 4], 4);
            std::memcpy(&bits, &b[body + 14], 2);
            format_ok = kind == 1 && channels == 1 && rate == 16000 && bits == 16;
        } else if (!b.compare(at, 4, "data")) {
            std::vector<int16_t> pcm(n / 2);
            std::memcpy(pcm.data(), &b[body], pcm.size() * 2);
            return format_ok ? std::vector<float>(pcm.begin(), pcm.end()) : std::vector<float>();
        }
        at = body + n + (n & 1);
    }
    return {};
}

using bench_clock = std::chrono::steady_clock;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Median time of `reps` calls after two untimed ones, or a negative value on failure.
template <class F> double timed(int reps, F&& call) {
    std::vector<double> t;
    for (int i = -2; i < reps; i++) {
        const auto t0 = bench_clock::now();
        if (!call())
            return -1;
        if (i >= 0)
            t.push_back(std::chrono::duration<double, std::milli>(bench_clock::now() - t0).count());
    }
    return median(t);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "usage: %s MODEL WAV gpu|cpu THREADS REPS BATCHES ROWS\n", argv[0]);
        return 2;
    }
    const bool gpu = !std::strcmp(argv[3], "gpu");
    const int reps = std::max(1, std::atoi(argv[5]));
    const std::vector<int> batches = int_list(argv[6]), widths = int_list(argv[7]);
    std::vector<float> pcm = read_wav(argv[2]);
    for (float& v : pcm)
        v /= 32768.0f;
    auto params = cohere_v2_context_default_params();
    params.use_gpu = gpu;
    params.n_threads = std::atoi(argv[4]);
    params.verbosity = 0;
    std::unique_ptr<cohere_v2_context, decltype(&cohere_v2_free)> owner(cohere_v2_init_from_file(argv[1], params),
                                                                        cohere_v2_free);
    cohere_v2_context* c = owner.get();
    std::vector<int32_t> prompt;
    if (!c || pcm.empty() || !build_prompt(c->m, "en", "verbatim", prompt)) {
        std::fprintf(stderr, "cannot load the model or the clip\n");
        return 1;
    }
    if (gpu && core_cpu_backend::is_cpu(c->backend)) {
        std::fprintf(stderr, "no GPU backend: refusing to report CPU times as GPU times\n");
        return 1;
    }

    int frames = 0, T_enc = 0;
    const std::vector<float> mel = compute_mel(c->m, pcm.data(), (int)pcm.size(), frames, params.n_threads);
    std::vector<float> enc, lps;
    std::vector<int32_t> tokens;
    const double enc_ms = timed(reps, [&] { return run_encoder(c, mel.data(), frames, enc, T_enc, nullptr, 0); });
    const double dec_ms = timed(reps, [&] {
        tokens.clear();
        lps.clear();
        return greedy(c, enc.data(), T_enc, prompt, 0, tokens, &lps, nullptr);
    });
    if (enc_ms < 0 || dec_ms < 0)
        return 1;
    std::printf("{\"kind\":\"clip\",\"backend\":\"%s\",\"audio_s\":%.2f,\"tokens\":%zu,\"encoder_ms\":%.3f,"
                "\"greedy_decode_ms\":%.3f}\n",
                ggml_backend_name(c->backend), pcm.size() / 16000.0, tokens.size(), enc_ms, dec_ms);
    std::fflush(stdout);

    const int P = (int)prompt.size(), start = 4; // the check begins after four generated tokens
    const int widest = *std::max_element(widths.begin(), widths.end());
    if ((int)tokens.size() < start + widest) {
        std::fprintf(stderr, "the clip has too few tokens for %d rows\n", widest);
        return 1;
    }
    for (const int B : batches) {
        const std::vector<const float*> encs(B, enc.data());
        const std::vector<int> lengths(B, T_enc);
        std::vector<std::vector<int32_t>> outs;
        std::vector<std::vector<float>> out_lps;
        const double greedy_ms =
            timed(std::max(1, reps / 5), [&] { return greedy_batch(c, encs, lengths, prompt, 0, outs, out_lps); });
        if (greedy_ms < 0) {
            std::printf("{\"kind\":\"batch\",\"batch\":%d,\"error\":\"batched greedy failed (memory?)\"}\n", B);
            break;
        }
        // Batched and single greedy may differ in a token, so the check uses the batch's own.
        const std::vector<int32_t>& own = outs[0];
        std::printf(
            "{\"kind\":\"batch\",\"batch\":%d,\"tokens\":%zu,\"same_as_single\":%s,\"greedy_decode_ms\":%.3f}\n", B,
            own.size(), own == tokens ? "true" : "false", greedy_ms);
        if ((int)own.size() < start + widest)
            return 1;
        decode_scratch guard{c};
        std::vector<int32_t> ids, best;
        std::vector<float> unused;
        for (int b = 0; b < B; b++) {
            ids.insert(ids.end(), prompt.begin(), prompt.end());
            ids.insert(ids.end(), own.begin(), own.begin() + start);
        }
        if (!prepare_batch(c, encs, lengths) || !decoder_step_batch(c, ids, P + start, 0, unused)) {
            std::printf("{\"kind\":\"verify\",\"batch\":%d,\"error\":\"setup failed (memory?)\"}\n", B);
            break;
        }
        for (const int T : widths) {
            ids.clear();
            for (int b = 0; b < B; b++)
                ids.insert(ids.end(), own.begin() + start, own.begin() + start + T);
            const double t =
                timed(reps, [&] { return decoder_step_batch(c, ids, T, P + start, unused, nullptr, &best); });
            if (t < 0) {
                std::printf("{\"kind\":\"verify\",\"batch\":%d,\"rows\":%d,\"error\":\"step failed (memory?)\"}\n", B,
                            T);
                break;
            }
            int agree = 0;
            for (int i = 0; i < B * T; i++) {
                const size_t next = size_t(start + i % T + 1);
                agree += best[i] == (next < own.size() ? own[next] : c->m.hp.eos);
            }
            std::printf("{\"kind\":\"verify\",\"batch\":%d,\"rows\":%d,\"ms\":%.4f,\"agree\":%d,\"checked\":%d}\n", B,
                        T, t, agree, B * T);
            std::fflush(stdout);
        }
    }
    return 0;
}
