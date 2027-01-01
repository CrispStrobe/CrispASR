// crispasr_separate_cli.cpp — see crispasr_separate_cli.h.

#include "crispasr_separate_cli.h"

#include "common-crispasr.h"      // read_audio_data
#include "crispasr_diarize_cli.h" // crispasr_resolve_mt_sidon_diarizer
#include "crispasr_model_mgr_cli.h"
#include "whisper_params.h"

#include "core/gguf_loader.h"   // core_gguf::open_metadata / kv_str
#include "core/separation_io.h" // crispasr_separation_view + stem output
#include "htdemucs.h"
#include "mel_band_roformer.h"
#include "mini_bs_roformer.h"
#include "mt_sidon.h"
#include "scnet.h"
#include "voice_isolator.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace {

// Interleave the model's channels from read_audio_data output. `stereo` holds
// per-channel buffers; when it has fewer channels than `channels`, the last is
// duplicated (mono -> stereo). Returns n_samples per channel.
int interleave(const std::vector<float>& mono, const std::vector<std::vector<float>>& stereo, int channels,
               std::vector<float>& out) {
    const bool have_stereo = stereo.size() >= 2 && !stereo[0].empty();
    const int n = have_stereo ? (int)stereo[0].size() : (int)mono.size();
    out.assign((size_t)n * channels, 0.0f);
    for (int i = 0; i < n; i++)
        for (int s = 0; s < channels; s++) {
            float v;
            if (have_stereo)
                v = stereo[s < (int)stereo.size() ? s : (int)stereo.size() - 1][i];
            else
                v = mono[i];
            out[(size_t)i * channels + s] = v;
        }
    return n;
}

// Write the selected stems of a result view to disk. Returns files written.
int write_stems(const crispasr_separation_view& v, const std::string& input, const whisper_params& params) {
    core_wav_fmt::WavSampleFormat wav_fmt = core_wav_fmt::WavSampleFormat::Pcm16;
    if (!core_wav_fmt::parse_wav_format(params.wav_format, wav_fmt)) {
        fprintf(stderr, "crispasr: --separate: invalid WAV format '%s'\n", params.wav_format.c_str());
        return 0;
    }
    int written = 0;
    for (int s = 0; s < v.n_sources; s++) {
        const std::string name =
            (v.source_names && v.source_names[s]) ? v.source_names[s] : ("stem" + std::to_string(s));
        if (!crispasr_stem_selected(params.stems, name))
            continue;
        const std::string path = crispasr_stem_output_path(input, name, params.sep_output_dir);
        const std::string blob = crispasr_stem_to_wav(v, s, wav_fmt);
        if (blob.empty()) {
            fprintf(stderr, "crispasr: error: cannot encode stem '%s' as %s\n", name.c_str(),
                    core_wav_fmt::wav_format_name(wav_fmt));
            continue;
        }
        std::ofstream f(path, std::ios::binary);
        if (!f) {
            fprintf(stderr, "crispasr: error: cannot write '%s'\n", path.c_str());
            continue;
        }
        f.write(blob.data(), (std::streamsize)blob.size());
        // A buffered write may fail when close flushes the stream.
        f.close();
        if (!f) {
            fprintf(stderr, "crispasr: error: cannot finish writing '%s'\n", path.c_str());
            continue;
        }
        if (!params.no_prints)
            fprintf(stderr, "crispasr: wrote %s (%d ch x %d @ %d Hz)\n", path.c_str(), v.n_channels, v.n_frames,
                    v.sample_rate);
        written++;
    }
    return written;
}

} // namespace

int crispasr_run_separate(const whisper_params& params) {
    if (params.fname_inp.empty()) {
        fprintf(stderr, "crispasr: --separate needs an input file (-f)\n");
        return 2;
    }
    if (!params.sep_output_dir.empty()) {
        // Before the separation, which can take minutes
        std::error_code ec;
        std::filesystem::create_directories(params.sep_output_dir, ec);
        if (!std::filesystem::is_directory(params.sep_output_dir, ec)) {
            fprintf(stderr, "crispasr: error: cannot create the folder '%s'\n", params.sep_output_dir.c_str());
            return 1;
        }
    }
    // Resolve the model. A separation model must be named/pathed or auto-
    // resolved via a separation backend key (--backend htdemucs|mel-band-roformer).
    const std::string backend_key = params.backend.empty() ? "mel-band-roformer" : params.backend;
    const std::string model =
        crispasr_resolve_model_cli(params.model, backend_key, params.no_prints, params.cache_dir, params.auto_download);
    if (model.empty()) {
        fprintf(stderr, "crispasr: --separate: could not resolve a model (pass -m <gguf> or "
                        "--backend htdemucs|mel-band-roformer|mtsidon with --auto-download)\n");
        return 2;
    }

    // Detect architecture from the GGUF.
    gguf_context* meta = core_gguf::open_metadata(model.c_str());
    if (!meta) {
        fprintf(stderr, "crispasr: --separate: cannot open '%s'\n", model.c_str());
        return 2;
    }
    const std::string arch = core_gguf::kv_str(meta, "general.architecture", "");
    core_gguf::free_metadata(meta);

    int rc = 0;
    for (const auto& fname : params.fname_inp) {
        std::vector<float> mono;
        std::vector<std::vector<float>> stereo;

        if (arch == "voice-isolator") {
            // Inworld Voice Isolator (#602): mono 48 kHz; stems voice + background
            // (background = input - voice, upstream's definition).
            auto vp = voice_isolator_default_params();
            vp.use_gpu = params.use_gpu;
            vp.n_threads = params.n_threads;
            vp.gpu_device = params.gpu_device;
            auto* ctx = voice_isolator_init_from_file(model.c_str(), vp);
            if (!ctx) {
                rc = 2;
                break;
            }
            const int sr = voice_isolator_sample_rate(ctx);
            if (!read_audio_data(fname, mono, stereo, /*stereo=*/false, /*target_rate=*/sr)) {
                fprintf(stderr, "crispasr: error: cannot read '%s'\n", fname.c_str());
                voice_isolator_free(ctx);
                rc = 20;
                continue;
            }
            auto* r = voice_isolator_separate(ctx, mono.data(), (int)mono.size(), 1);
            if (!r) {
                fprintf(stderr, "crispasr: --separate failed on '%s'\n", fname.c_str());
                voice_isolator_free(ctx);
                rc = 1;
                continue;
            }
            crispasr_separation_view v;
            v.n_sources = r->n_sources;
            v.n_channels = r->n_channels;
            v.n_frames = r->n_samples;
            v.sample_rate = r->sample_rate;
            v.sources = r->sources;
            v.source_names = r->source_names;
            if (write_stems(v, fname, params) == 0)
                rc = 1;
            voice_isolator_result_free(r);
            voice_isolator_free(ctx);

        } else if (arch == "mtsidon") {
            // MT-Sidon (#675): one mono 24 kHz track per speaker, the speakers
            // found by Nemotron-3-Diarization (--diarize-model, fetched by
            // default). --diarize-num-speakers N restores the N most active.
            const std::string diarizer = crispasr_resolve_mt_sidon_diarizer(params, model);
            auto mp = mt_sidon_default_params();
            mp.use_gpu = params.use_gpu;
            mp.n_threads = params.n_threads;
            mp.gpu_device = params.gpu_device;
            mp.verbosity = params.no_prints ? 0 : 1;
            mp.diarizer_path = diarizer.c_str();
            mp.batch_speakers = params.mtsidon_batch_speakers;
            mp.match_input_level = params.mtsidon_match_input_level;
            mp.refresh_cache = params.mtsidon_refresh_cache;
            auto* ctx = mt_sidon_init_from_file(model.c_str(), mp);
            if (!ctx) {
                rc = 2;
                break;
            }
            if (!read_audio_data(fname, mono, stereo, /*stereo=*/false, mt_sidon_sample_rate(ctx))) {
                fprintf(stderr, "crispasr: error: cannot read '%s'\n", fname.c_str());
                mt_sidon_free(ctx);
                rc = 20;
                continue;
            }
            auto* r = mt_sidon_separate(ctx, mono.data(), (int)mono.size(), 1, params.diarize_num_speakers);
            if (!r) {
                fprintf(stderr, "crispasr: --separate failed on '%s'\n", fname.c_str());
                mt_sidon_free(ctx);
                rc = 1;
                continue;
            }
            crispasr_separation_view v;
            v.n_sources = r->n_sources;
            v.n_channels = r->n_channels;
            v.n_frames = r->n_samples;
            v.sample_rate = r->sample_rate;
            v.sources = r->sources;
            v.source_names = r->source_names;
            if (r->n_sources == 0)
                fprintf(stderr, "crispasr: --separate: no speaker found in '%s'\n", fname.c_str());
            if (write_stems(v, fname, params) == 0)
                rc = 1;
            mt_sidon_result_free(r);
            mt_sidon_free(ctx);

        } else if (arch == "scnet") {
            auto mp = scnet_default_params();
            mp.use_gpu = params.use_gpu;
            mp.n_threads = params.n_threads;
            mp.gpu_device = params.gpu_device;
            mp.shift_seed = params.seed;
            auto* ctx = scnet_init_from_file(model.c_str(), mp);
            if (!ctx) {
                rc = 2;
                break;
            }
            const int sr = scnet_sample_rate(ctx);
            if (!read_audio_data(fname, mono, stereo, /*stereo=*/true, /*target_rate=*/sr)) {
                fprintf(stderr, "crispasr: error: cannot read '%s'\n", fname.c_str());
                scnet_free(ctx);
                rc = 20;
                continue;
            }
            std::vector<float> pcm;
            const int n = interleave(mono, stereo, 2, pcm);
            auto* r = scnet_separate(ctx, pcm.data(), n, 2);
            if (!r) {
                fprintf(stderr, "crispasr: --separate failed on '%s'\n", fname.c_str());
                scnet_free(ctx);
                rc = 1;
                continue;
            }
            crispasr_separation_view v;
            v.n_sources = r->n_sources;
            v.n_channels = r->n_channels;
            v.n_frames = r->n_samples;
            v.sample_rate = r->sample_rate;
            v.sources = r->sources;
            v.source_names = r->source_names;
            if (write_stems(v, fname, params) == 0)
                rc = 1;
            scnet_result_free(r);
            scnet_free(ctx);

        } else if (arch == "mini-bs-roformer") {
            auto mp = mini_bs_roformer_default_params();
            mp.use_gpu = params.use_gpu;
            mp.n_threads = params.n_threads;
            mp.gpu_device = params.gpu_device;
            auto* ctx = mini_bs_roformer_init_from_file(model.c_str(), mp);
            if (!ctx) {
                rc = 2;
                break;
            }
            const int sr = mini_bs_roformer_sample_rate(ctx);
            if (!read_audio_data(fname, mono, stereo, /*stereo=*/true, /*target_rate=*/sr)) {
                fprintf(stderr, "crispasr: error: cannot read '%s'\n", fname.c_str());
                mini_bs_roformer_free(ctx);
                rc = 20;
                continue;
            }
            std::vector<float> pcm;
            const int n = interleave(mono, stereo, 2, pcm);
            auto* r = mini_bs_roformer_separate(ctx, pcm.data(), n, 2);
            if (!r) {
                fprintf(stderr, "crispasr: --separate failed on '%s'\n", fname.c_str());
                mini_bs_roformer_free(ctx);
                rc = 1;
                continue;
            }
            crispasr_separation_view v;
            v.n_sources = r->n_sources;
            v.n_channels = r->n_channels;
            v.n_frames = r->n_samples;
            v.sample_rate = r->sample_rate;
            v.sources = r->sources;
            v.source_names = r->source_names;
            if (write_stems(v, fname, params) == 0)
                rc = 1;
            mini_bs_roformer_result_free(r);
            mini_bs_roformer_free(ctx);

        } else if (arch == "mel-band-roformer") {
            // #414: forward the CLI's GPU intent — zero-initialized default
            // params carry use_gpu=false, which silently pinned separation to
            // CPU even on GPU builds (the moonshine "encoder gap" trap).
            // Graph/fused/segment toggles come from default_params + the
            // CRISPASR_MELBAND_* env overrides (Change 176), resolved in init.
            auto mp = mel_band_roformer_default_params();
            mp.use_gpu = params.use_gpu;
            mp.n_threads = params.n_threads;
            mp.gpu_device = params.gpu_device;
            auto* ctx = mel_band_roformer_init_from_file(model.c_str(), mp);
            if (!ctx) {
                rc = 2;
                break;
            }
            const int sr = mel_band_roformer_sample_rate(ctx);
            if (!read_audio_data(fname, mono, stereo, /*stereo=*/true, /*target_rate=*/sr)) {
                fprintf(stderr, "crispasr: error: cannot read '%s'\n", fname.c_str());
                mel_band_roformer_free(ctx);
                rc = 20;
                continue;
            }
            std::vector<float> pcm;
            const int n = interleave(mono, stereo, 2, pcm);
            auto* r = mel_band_roformer_separate(ctx, pcm.data(), n, 2);
            if (!r) {
                fprintf(stderr, "crispasr: --separate failed on '%s'\n", fname.c_str());
                mel_band_roformer_free(ctx);
                rc = 1;
                continue;
            }
            crispasr_separation_view v;
            v.n_sources = r->n_sources;
            v.n_channels = r->n_channels;
            v.n_frames = r->n_samples;
            v.sample_rate = r->sample_rate;
            v.sources = r->sources;
            v.source_names = r->source_names;
            if (write_stems(v, fname, params) == 0)
                rc = 1;
            mel_band_roformer_result_free(r);
            mel_band_roformer_free(ctx);

        } else if (arch == "htdemucs") {
            // #414: same forwarding — without it the AUTO gates in
            // htdemucs_gates.h see use_gpu=false and never probe the GPU
            // (caught by the Kaggle proof kernel: all arms ran BLAS).
            auto hp = htdemucs_default_params();
            hp.use_gpu = params.use_gpu;
            hp.n_threads = params.n_threads;
            hp.gpu_device = params.gpu_device;
            auto* ctx = htdemucs_init_from_file(model.c_str(), hp);
            if (!ctx) {
                rc = 2;
                break;
            }
            const int sr = htdemucs_sample_rate(ctx);
            if (!read_audio_data(fname, mono, stereo, /*stereo=*/true, /*target_rate=*/sr)) {
                fprintf(stderr, "crispasr: error: cannot read '%s'\n", fname.c_str());
                htdemucs_free(ctx);
                rc = 20;
                continue;
            }
            std::vector<float> pcm;
            const int n = interleave(mono, stereo, 2, pcm);
            auto* r = htdemucs_separate(ctx, pcm.data(), n);
            if (!r) {
                fprintf(stderr, "crispasr: --separate failed on '%s'\n", fname.c_str());
                htdemucs_free(ctx);
                rc = 1;
                continue;
            }
            crispasr_separation_view v;
            v.n_sources = r->n_sources;
            v.n_channels = r->n_channels;
            v.n_frames = r->n_samples;
            v.sample_rate = r->sample_rate;
            v.sources = r->sources;
            v.source_names = r->source_names;
            if (write_stems(v, fname, params) == 0)
                rc = 1;
            htdemucs_result_free(r);
            htdemucs_free(ctx);

        } else {
            fprintf(stderr,
                    "crispasr: --separate: '%s' is not a separation model (arch='%s'). "
                    "Expected scnet, mini-bs-roformer, mel-band-roformer, htdemucs, voice-isolator or mtsidon.\n",
                    model.c_str(), arch.c_str());
            return 2;
        }
    }
    return rc;
}
