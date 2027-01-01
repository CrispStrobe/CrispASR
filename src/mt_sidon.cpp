// mt_sidon.cpp — see mt_sidon.h.
#include "mt_sidon.h"

#include "core/ggml_cpu_backend.h"
#include "core/cpu_ops.h"
#include "core/crispasr_env.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"
#include "core/mt_sidon_plan.h"
#include "core/torchaudio_resample.h"
#include "nemotron3_diar.h"
#include "sidon.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace plan = mt_sidon_plan;

struct mt_sidon_context {
    mt_sidon_params params{};
    sidon_context* sidon = nullptr;
    nemotron3_diar_context* diar = nullptr;
    int diar_speakers = 0;
};

namespace {

constexpr int k_rate16 = 16000;
constexpr float k_single_pass_s = 120.0f;

const char* const k_names[] = {"speaker1", "speaker2", "speaker3", "speaker4",
                               "speaker5", "speaker6", "speaker7", "speaker8"};
constexpr int k_n_names = (int)(sizeof(k_names) / sizeof(k_names[0]));

std::vector<float> to_16k(const std::vector<float>& wave) {
    return core_torchaudio::resample(wave.data(), (int)wave.size(), plan::k_sample_rate, k_rate16);
}

struct Probs {
    std::vector<float> p; // [t][n_spk]
    int t = 0, n_spk = 0;
};

bool diarize(mt_sidon_context* ctx, const std::vector<float>& wave16, bool single_pass, Probs& out) {
    if (nemotron3_diar_set_mode(ctx->diar, single_pass ? "single_pass" : "offline") != 0)
        return false;
    float* p = nemotron3_diar_probs(ctx->diar, wave16.data(), (int)wave16.size(), &out.t, &out.n_spk);
    if (!p || out.t <= 0 || out.n_spk <= 0) {
        std::free(p);
        std::fprintf(stderr, "mtsidon: the diarizer failed\n");
        return false;
    }
    // The matrix has one row past the audio (the centred STFT's last frame).
    const int valid = nemotron3_diar_n_valid_frames(ctx->diar, (int)wave16.size());
    if (valid > 0 && valid < out.t)
        out.t = valid;
    out.p.assign(p, p + (size_t)out.t * out.n_spk);
    std::free(p);
    return true;
}

struct Tracks {
    std::vector<std::vector<float>> waves;
    int n_samples = 0;
};

void log_speakers(const mt_sidon_context* ctx, const std::vector<plan::Speaker>& speakers) {
    if (ctx->params.verbosity < 1)
        return;
    for (size_t k = 0; k < speakers.size(); k++)
        std::fprintf(stderr, "mtsidon: speaker%zu: %.1f s of speech\n", k + 1, speakers[k].seconds);
}

// One pass over the whole input (separate_window / separate_known).
bool separate_single(mt_sidon_context* ctx, const std::vector<float>& wave, int n_speakers, Tracks& out) {
    const std::vector<float> wave16 = to_16k(wave);
    int T = 0;
    const std::vector<float> feats = sidon_mt_features(ctx->sidon, wave16.data(), (int)wave16.size(), &T);
    Probs probs;
    if (feats.empty() || T <= 0 || !diarize(ctx, wave16, /*single_pass=*/true, probs))
        return false;
    const plan::Activity act = plan::at_frames(probs.p.data(), probs.t, probs.n_spk);
    std::vector<plan::Speaker> speakers =
        n_speakers > 0 ? plan::most_active(act, T, n_speakers) : plan::detected(act, T);
    if (speakers.empty()) // nobody has a second of speech: the most active channel, as upstream
        speakers = plan::most_active(act, T, 1);
    log_speakers(ctx, speakers);
    out.n_samples = (int)wave.size();
    const int dim = sidon_latent_dim(ctx->sidon);
    if (ctx->params.batch_speakers && speakers.size() > 1) {
        const int K = (int)speakers.size();
        std::vector<float> target((size_t)K * T), background((size_t)K * T);
        for (int k = 0; k < K; ++k) {
            std::copy_n(speakers[(size_t)k].target.data(), T, target.data() + (size_t)k * T);
            std::copy_n(speakers[(size_t)k].background.data(), T, background.data() + (size_t)k * T);
        }
        const std::vector<float> all =
            sidon_mt_latents_batch(ctx->sidon, feats, T, target.data(), background.data(), K);
        if (all.size() == (size_t)K * T * dim) {
            std::vector<std::vector<float>> waves;
            waves.reserve((size_t)K);
            for (int k = 0; k < K; ++k) {
                const auto lo = all.begin() + (std::ptrdiff_t)k * T * dim;
                const std::vector<float> z(lo, lo + (std::ptrdiff_t)T * dim);
                std::vector<float> pcm = sidon_mt_decode(ctx->sidon, z, T);
                if (pcm.empty())
                    return false;
                pcm.resize(wave.size(), 0.0f);
                waves.push_back(std::move(pcm));
            }
            for (auto& pcm : waves)
                out.waves.push_back(std::move(pcm));
            return true;
        }
        // Allocation / compute failure in the batched graph: keep going with
        // the low-memory per-speaker path instead of failing the file.
        if (ctx->params.verbosity >= 1)
            std::fprintf(stderr, "mtsidon: batched speaker pass failed — retrying per speaker\n");
    }
    for (const plan::Speaker& s : speakers) {
        const std::vector<float> z = sidon_mt_latents(ctx->sidon, feats, T, s.target.data(), s.background.data());
        std::vector<float> pcm = z.empty() ? std::vector<float>() : sidon_mt_decode(ctx->sidon, z, T);
        if (pcm.empty())
            return false;
        pcm.resize(wave.size(), 0.0f);
        out.waves.push_back(std::move(pcm));
    }
    return true;
}

// Any length (separate_recording): one streaming diarizer pass names the
// speakers, every window restores its own, the latents are joined and decoded.
bool separate_windows(mt_sidon_context* ctx, const std::vector<float>& input, int n_speakers, Tracks& out) {
    const int total = (int)(input.size() / plan::k_hop);
    const std::vector<float> wave(input.begin(), input.begin() + (std::ptrdiff_t)total * plan::k_hop);
    std::vector<float> wave16 = to_16k(wave);
    plan::scale_peak(wave16);
    Probs probs;
    if (!diarize(ctx, wave16, /*single_pass=*/false, probs))
        return false;
    wave16 = {};

    const plan::Activity act = plan::at_frames(probs.p.data(), probs.t, probs.n_spk);
    // Upstream takes a speaker count only up to 120 s. Here it limits a longer
    // recording to its n most active channels.
    std::vector<char> allowed((size_t)probs.n_spk, n_speakers > 0 ? 0 : 1);
    if (n_speakers > 0)
        for (const plan::Speaker& s : plan::most_active(act, probs.t / 2, n_speakers))
            allowed[(size_t)s.channel] = 1;

    const int window = (int)(plan::k_window_s * plan::k_frames_per_second);
    const std::vector<int> starts = plan::plan_windows(total, window, window);
    std::vector<plan::Window> windows;
    for (size_t k = 0; k < starts.size(); k++) {
        plan::Window w;
        w.start = starts[k];
        const size_t a = (size_t)w.start * plan::k_hop;
        std::vector<float> piece(wave.begin() + (std::ptrdiff_t)a,
                                 wave.begin() +
                                     (std::ptrdiff_t)std::min(wave.size(), a + (size_t)window * plan::k_hop));
        plan::scale_peak(piece);
        const std::vector<float> piece16 = to_16k(piece);
        const std::vector<float> feats = sidon_mt_features(ctx->sidon, piece16.data(), (int)piece16.size(), &w.frames);
        if (feats.empty() || w.frames <= 0)
            return false;
        const int p0 = std::min(probs.t, w.start * 2), p1 = std::min(probs.t, p0 + window * 2);
        const plan::Activity local = plan::at_frames(probs.p.data() + (size_t)p0 * probs.n_spk, p1 - p0, probs.n_spk);
        std::vector<plan::Speaker> active;
        for (plan::Speaker& s : plan::detected(local, w.frames)) {
            if (!allowed[(size_t)s.channel])
                continue;
            active.push_back(std::move(s));
        }
        bool resolved = false;
        if (ctx->params.batch_speakers && active.size() > 1) {
            const int K = (int)active.size();
            const int dim = sidon_latent_dim(ctx->sidon);
            std::vector<float> target((size_t)K * w.frames), background((size_t)K * w.frames);
            for (int k = 0; k < K; ++k) {
                std::copy_n(active[(size_t)k].target.data(), w.frames, target.data() + (size_t)k * w.frames);
                std::copy_n(active[(size_t)k].background.data(), w.frames, background.data() + (size_t)k * w.frames);
            }
            const std::vector<float> all =
                sidon_mt_latents_batch(ctx->sidon, feats, w.frames, target.data(), background.data(), K);
            if (all.size() == (size_t)K * w.frames * dim) {
                for (int k = 0; k < K; ++k) {
                    const auto lo = all.begin() + (std::ptrdiff_t)k * w.frames * dim;
                    w.channels.push_back(active[(size_t)k].channel);
                    w.latents.emplace_back(lo, lo + (std::ptrdiff_t)w.frames * dim);
                }
                resolved = true;
            } else if (ctx->params.verbosity >= 1) {
                std::fprintf(stderr, "mtsidon: batched window pass failed — retrying per speaker\n");
            }
        }
        if (!resolved) {
            for (const plan::Speaker& s : active) {
                std::vector<float> z =
                    sidon_mt_latents(ctx->sidon, feats, w.frames, s.target.data(), s.background.data());
                if (z.empty())
                    return false;
                w.channels.push_back(s.channel);
                w.latents.push_back(std::move(z));
            }
        }
        if (ctx->params.verbosity >= 1)
            std::fprintf(stderr, "mtsidon: window %zu/%zu at %.1f s: %zu speaker(s)\n", k + 1, starts.size(),
                         (double)w.start / plan::k_frames_per_second, w.channels.size());
        windows.push_back(std::move(w));
    }

    std::vector<int> order;
    for (const plan::Window& w : windows)
        for (int c : w.channels)
            if (std::find(order.begin(), order.end(), c) == order.end())
                order.push_back(c);
    // Arrival: the first 10 ms probability above 0.5 in the whole recording.
    const auto first = [&](int c) {
        for (int t = 0; t < probs.t; t++)
            if (probs.p[(size_t)t * probs.n_spk + c] > 0.5f)
                return t;
        return probs.t;
    };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const int fa = first(a), fb = first(b);
        return fa != fb ? fa < fb : a < b;
    });

    out.n_samples = (int)wave.size();
    for (int c : order) {
        const std::vector<float> z =
            plan::join(windows, c, total, sidon_latent_dim(ctx->sidon), sidon_silence_latent(ctx->sidon));
        std::vector<float> pcm = sidon_mt_decode(ctx->sidon, z, total);
        if (pcm.empty())
            return false;
        pcm.resize(wave.size(), 0.0f);
        out.waves.push_back(std::move(pcm));
    }
    return true;
}

std::string default_diarizer(const char* model_path) {
    if (const char* e = crispasr_env::get("CRISPASR_MTSIDON_DIARIZER"); e && e[0])
        return e;
    const std::string model = model_path;
    const size_t slash = model.find_last_of("/\\");
    return (slash == std::string::npos ? std::string() : model.substr(0, slash + 1)) +
           "Nemotron-3-Diarization.q8_0.gguf";
}

} // namespace

extern "C" {

struct mt_sidon_params mt_sidon_default_params(void) {
    mt_sidon_params p{};
    p.n_threads = 0;
    p.use_gpu = true;
    p.gpu_device = 0;
    p.verbosity = 1;
    p.diarizer_path = nullptr;
    p.batch_speakers = false;
    p.match_input_level = false;
    p.refresh_cache = true;
    return p;
}

void mt_sidon_free(struct mt_sidon_context* ctx) {
    if (!ctx)
        return;
    if (ctx->sidon)
        sidon_free(ctx->sidon);
    if (ctx->diar)
        nemotron3_diar_free(ctx->diar);
    delete ctx;
}

struct mt_sidon_context* mt_sidon_init_from_file(const char* path, struct mt_sidon_params params) {
    if (!path)
        return nullptr;
    const std::string diarizer =
        params.diarizer_path && params.diarizer_path[0] ? params.diarizer_path : default_diarizer(path);
    auto* ctx = new mt_sidon_context;
    ctx->params = params;
    ctx->params.diarizer_path = nullptr; // not owned
    if (const char* e = std::getenv("CRISPASR_MTSIDON_BATCH_SPEAKERS"); e && e[0])
        ctx->params.batch_speakers = std::atoi(e) != 0;
    if (const char* e = std::getenv("CRISPASR_MTSIDON_MATCH_INPUT_LEVEL"); e && e[0])
        ctx->params.match_input_level = std::atoi(e) != 0;
    if (const char* e = std::getenv("CRISPASR_MTSIDON_REFRESH_CACHE"); e && e[0])
        ctx->params.refresh_cache = std::atoi(e) != 0;
    if (params.use_gpu)
        crispasr_set_gpu_device_pref(params.gpu_device);

    nemotron3_diar_params dp = nemotron3_diar_default_params();
    if (params.n_threads > 0)
        dp.n_threads = params.n_threads;
    dp.use_gpu = params.use_gpu;
    dp.verbosity = params.verbosity > 1 ? 1 : 0;
    dp.refresh_cache = ctx->params.refresh_cache;
    ctx->diar = nemotron3_diar_init_from_file(diarizer.c_str(), dp);
    if (!ctx->diar) {
        std::fprintf(stderr,
                     "mtsidon: cannot load the diarizer '%s'. MT-Sidon needs "
                     "https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/"
                     "Nemotron-3-Diarization.q8_0.gguf next to the model (or --diarize-model / "
                     "CRISPASR_MTSIDON_DIARIZER)\n",
                     diarizer.c_str());
        mt_sidon_free(ctx);
        return nullptr;
    }
    ctx->diar_speakers = nemotron3_diar_n_speakers(ctx->diar);

    sidon_context_params sp = sidon_context_default_params();
    if (params.n_threads > 0)
        sp.n_threads = params.n_threads;
    sp.use_gpu = params.use_gpu;
    sp.verbosity = params.verbosity;
    ctx->sidon = sidon_init_from_file(path, sp);
    if (!ctx->sidon || !sidon_is_multi_speaker(ctx->sidon)) {
        std::fprintf(stderr, "mtsidon: '%s' is not an MT-Sidon GGUF\n", path);
        mt_sidon_free(ctx);
        return nullptr;
    }
    return ctx;
}

struct mt_sidon_result* mt_sidon_separate(struct mt_sidon_context* ctx, const float* pcm, int n_samples,
                                          int in_channels, int n_speakers) {
    if (!ctx || !pcm || n_samples <= 0 || in_channels <= 0)
        return nullptr;
    if (n_speakers > std::min(ctx->diar_speakers, k_n_names)) {
        std::fprintf(stderr, "mtsidon: %d speakers requested, the diarizer knows at most %d\n", n_speakers,
                     std::min(ctx->diar_speakers, k_n_names));
        return nullptr;
    }
    std::vector<float> wave((size_t)n_samples);
    for (int i = 0; i < n_samples; i++) {
        float sum = 0.0f;
        for (int c = 0; c < in_channels; c++)
            sum += pcm[(size_t)i * in_channels + c];
        wave[(size_t)i] = sum / (float)in_channels;
        if (!std::isfinite(wave[(size_t)i])) {
            std::fprintf(stderr, "mtsidon: the input holds non-finite samples\n");
            return nullptr;
        }
    }
    std::vector<float> raw_mix;
    if (ctx->params.match_input_level)
        raw_mix = wave;
    plan::scale_peak(wave);

    const bool too_long = (double)n_samples > (double)k_single_pass_s * plan::k_sample_rate;
    const bool too_big = n_samples / plan::k_hop > sidon_max_frames();
    if (too_big && !too_long)
        std::fprintf(stderr,
                     "mtsidon: %.1f s exceed the single-pass memory cap; using 30 s windows "
                     "(CRISPASR_SIDON_MEM_BUDGET_MB raises the cap)\n",
                     (double)n_samples / plan::k_sample_rate);
    Tracks tracks;
    if (!(too_long || too_big ? separate_windows(ctx, wave, n_speakers, tracks)
                              : separate_single(ctx, wave, n_speakers, tracks)))
        return nullptr;
    if (ctx->params.match_input_level && !raw_mix.empty())
        plan::match_mixture_level(tracks.waves, raw_mix);

    auto* r = static_cast<mt_sidon_result*>(std::calloc(1, sizeof(mt_sidon_result)));
    if (!r)
        return nullptr;
    const size_t n = tracks.waves.size();
    r->n_channels = 1;
    r->n_samples = tracks.n_samples;
    r->sample_rate = plan::k_sample_rate;
    r->sources = static_cast<float**>(std::calloc(n ? n : 1, sizeof(float*)));
    r->source_names = static_cast<const char**>(std::calloc(n ? n : 1, sizeof(char*)));
    if (!r->sources || !r->source_names) {
        mt_sidon_result_free(r);
        return nullptr;
    }
    for (size_t k = 0; k < n; k++) {
        r->sources[k] = static_cast<float*>(std::malloc(tracks.waves[k].size() * sizeof(float)));
        if (!r->sources[k]) {
            mt_sidon_result_free(r);
            return nullptr;
        }
        r->n_sources = (int)k + 1;
        std::copy(tracks.waves[k].begin(), tracks.waves[k].end(), r->sources[k]);
        r->source_names[k] = mt_sidon_source_name((int)k);
        tracks.waves[k] = {};
    }
    return r;
}

void mt_sidon_result_free(struct mt_sidon_result* r) {
    if (!r)
        return;
    if (r->sources)
        for (int i = 0; i < r->n_sources; i++)
            std::free(r->sources[i]);
    std::free(r->sources);
    std::free(r->source_names);
    std::free(r);
}

int mt_sidon_sample_rate(const struct mt_sidon_context* ctx) {
    return ctx ? plan::k_sample_rate : 0;
}

int mt_sidon_max_speakers(const struct mt_sidon_context* ctx) {
    return ctx ? std::min(ctx->diar_speakers, k_n_names) : 0;
}

const char* mt_sidon_source_name(int idx) {
    return idx >= 0 && idx < k_n_names ? k_names[idx] : nullptr;
}

int mt_sidon_diff(const char* model_gguf, const char* ref_gguf, int verbosity) {
    mt_sidon_params p = mt_sidon_default_params();
    p.verbosity = verbosity;
    p.use_gpu = crispasr_env::get("CRISPASR_DIFF_GPU") != nullptr;
    std::unique_ptr<mt_sidon_context, void (*)(mt_sidon_context*)> ctx(mt_sidon_init_from_file(model_gguf, p),
                                                                       mt_sidon_free);
    if (!ctx)
        return 2;
    ggml_backend_t cpu = core_cpu_backend::init();
    core_gguf::WeightLoad ref;
    if (!cpu || !core_gguf::load_weights(ref_gguf, cpu, "mt_sidon_ref", ref)) {
        if (cpu)
            ggml_backend_free(cpu);
        return 2;
    }
    const auto want = [&](const std::string& name) {
        const auto it = ref.tensors.find(name);
        return it == ref.tensors.end() ? std::vector<float>() : core_cpu::to_f32(it->second);
    };
    int failures = 0;
    // min_cos <= 0 reports without a gate. The shorter length is compared, and a
    // difference beyond `slack` values is a failure.
    const auto compare = [&](const std::string& name, const std::vector<float>& mine, const std::vector<float>& theirs,
                             float min_cos, size_t slack = 0) {
        const size_t n = std::min(mine.size(), theirs.size());
        const size_t d = std::max(mine.size(), theirs.size()) - n;
        if (n == 0 || d > slack) {
            std::fprintf(stderr, "  %-24s SIZE mine=%zu ref=%zu FAIL\n", name.c_str(), mine.size(), theirs.size());
            failures++;
            return;
        }
        double dot = 0, a2 = 0, b2 = 0, e2 = 0, mx = 0;
        for (size_t i = 0; i < n; i++) {
            const double a = mine[i], b = theirs[i];
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
            e2 += (a - b) * (a - b);
            mx = std::max(mx, std::fabs(a - b));
        }
        const double cs = a2 > 0 && b2 > 0 ? dot / std::sqrt(a2 * b2) : (a2 == b2 ? 1.0 : 0.0);
        const bool ok = std::isfinite(cs) && cs >= min_cos;
        failures += min_cos > 0 && !ok;
        std::fprintf(stderr, "  %-24s cos=%.7f |mine|=%.5g |ref|=%.5g rel_l2=%.2e max_abs=%.2e n=%zu %s\n",
                     name.c_str(), cs, std::sqrt(a2), std::sqrt(b2), std::sqrt(e2 / std::max(1e-30, b2)), mx, n,
                     min_cos <= 0 ? ""
                     : ok         ? "PASS"
                                  : "FAIL");
    };

    const std::vector<float> wave = want("input_24k"), features = want("features"), probs = want("diar_probs");
    const int dim = sidon_latent_dim(ctx->sidon), T = (int)(features.size() / 160), S = ctx->diar_speakers;
    if (wave.empty() || T <= 0 || probs.empty() || S <= 0) {
        std::fprintf(stderr, "mtsidon diff: the reference lacks input_24k, features or diar_probs\n");
        failures = 100;
    } else {
        std::fprintf(stderr, "mtsidon diff: %.2f s, %d frames\n[each stage on the reference's input]\n",
                     (double)wave.size() / plan::k_sample_rate, T);
        const std::vector<float> wave16 = to_16k(wave);
        if (const auto r = want("input_16k"); !r.empty())
            compare("input_16k", wave16, r, 0.999999f);
        int mine_T = 0;
        compare("features", sidon_mt_features(ctx->sidon, wave16.data(), (int)wave16.size(), &mine_T), features,
                0.9999f);
        Probs d;
        if (diarize(ctx.get(), wave16, /*single_pass=*/true, d))
            compare("diar_probs", d.p, probs, 0.99f, (size_t)16 * S);
        else
            failures++;
        // The reference keeps every row of the last 80 ms diarizer frame.
        const plan::Activity act = plan::at_frames(probs.data(), (int)(probs.size() / S), S);
        const std::vector<plan::Speaker> speakers = plan::detected(act, T);
        const std::vector<float> target = want("target"), background = want("background");
        if (speakers.size() * (size_t)T != target.size()) {
            std::fprintf(stderr, "  speakers: mine=%zu ref=%zu FAIL\n", speakers.size(), target.size() / (size_t)T);
            failures++;
        }
        for (size_t k = 0; k * T < target.size(); k++) {
            const auto row = [&](const std::vector<float>& x, size_t width) {
                return std::vector<float>(x.begin() + (std::ptrdiff_t)(k * width),
                                          x.begin() + (std::ptrdiff_t)((k + 1) * width));
            };
            const std::string n = std::to_string(k + 1);
            const std::vector<float> a = row(target, (size_t)T), b = row(background, (size_t)T);
            if (k < speakers.size()) {
                compare("target" + n, speakers[k].target, a, 0.999999f);
                compare("background" + n, speakers[k].background, b, 0.999999f);
            }
            const std::vector<float> z = want("latents" + n), w = want("wave" + n);
            compare("latents" + n, sidon_mt_latents(ctx->sidon, features, T, a.data(), b.data()), z, 0.99f);
            if (z.size() == (size_t)T * dim)
                compare("wave" + n, sidon_mt_decode(ctx->sidon, z, T), w, 0.999f, (size_t)plan::k_hop);
        }
        if (const auto s = want("silence"); !s.empty())
            compare("silence", sidon_silence_latent(ctx->sidon), s, 0.9999f);

        std::fprintf(stderr, "[end to end]\n");
        mt_sidon_result* r = mt_sidon_separate(ctx.get(), wave.data(), (int)wave.size(), 1, 0);
        if (!r) {
            failures++;
        } else {
            for (int k = 0; k < r->n_sources; k++)
                compare("track" + std::to_string(k + 1),
                        std::vector<float>(r->sources[k], r->sources[k] + r->n_samples),
                        want("wave" + std::to_string(k + 1)), 0.0f, (size_t)plan::k_hop);
            mt_sidon_result_free(r);
        }
    }
    core_gguf::free_weights(ref);
    ggml_backend_free(cpu);
    if (failures)
        std::fprintf(stderr, "mtsidon diff: %d FAILED\n", failures);
    else
        std::fprintf(stderr, "mtsidon diff: all stages pass\n");
    return failures ? 1 : 0;
}

} // extern "C"
