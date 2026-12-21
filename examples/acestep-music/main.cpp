// acestep-music — standalone end-to-end ACE-Step 1.5 Turbo text-to-music CLI
// (MIT / Apache-2.0, behind explicit GenerativeAudio licence acceptance).

#include "acestep_dit.h"
#include "acestep_text.h"
#include "acestep_vae.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s --dit <dit.gguf> --vae <vae.gguf> --accept-license <mit|apache-2.0> [options]\n"
            "\n"
            "Options:\n"
            "  --dit PATH              ACE-Step 1.5 Turbo DiT GGUF (required)\n"
            "  --vae PATH              ACE-Step 1.5 Oobleck VAE GGUF (required)\n"
            "  --text-encoder PATH     Optional Qwen3-Embedding-0.6B text encoder GGUF\n"
            "  --token-ids CSV         Comma-separated BPE token IDs for --text-encoder\n"
            "  --accept-license TAG    Explicit GenerativeAudio licence tag (required, e.g. 'mit')\n"
            "  --seconds F             Target audio duration in seconds (default: 5.0, max: 60.0)\n"
            "  --steps N               Turbo Euler flow steps (default: 8)\n"
            "  --seed U64              Deterministic RNG seed (default: 42)\n"
            "  --threads N             CPU threads (default: 4)\n"
            "  --no-gpu                Force CPU execution\n"
            "  --output PATH           Output 48 kHz stereo PCM16 WAV (default: acestep_output.wav)\n",
            prog);
}

bool write_wav_pcm16_stereo(const std::string& path, const std::vector<float>& interleaved, int sample_rate,
                            int channels) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;

    const uint32_t num_samples = (uint32_t)interleaved.size();
    const uint32_t data_bytes = num_samples * sizeof(int16_t);
    const uint32_t riff_size = 36u + data_bytes;
    const uint16_t audio_fmt = 1;
    const uint16_t ch = (uint16_t)channels;
    const uint32_t sr = (uint32_t)sample_rate;
    const uint32_t byte_rate = sr * ch * 2u;
    const uint16_t block_align = (uint16_t)(ch * 2u);
    const uint16_t bits_per_sample = 16;

    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&riff_size), 4);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    const uint32_t fmt_size = 16;
    out.write(reinterpret_cast<const char*>(&fmt_size), 4);
    out.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    out.write(reinterpret_cast<const char*>(&ch), 2);
    out.write(reinterpret_cast<const char*>(&sr), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_bytes), 4);

    std::vector<int16_t> pcm(interleaved.size());
    for (size_t i = 0; i < interleaved.size(); ++i) {
        const float v = std::max(-1.0f, std::min(1.0f, interleaved[i]));
        pcm[i] = (int16_t)std::lrintf(v * 32767.0f);
    }
    out.write(reinterpret_cast<const char*>(pcm.data()), (std::streamsize)data_bytes);
    return out.good();
}

std::vector<int32_t> parse_csv_ids(const std::string& csv) {
    std::vector<int32_t> ids;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty())
            ids.push_back((int32_t)std::strtol(item.c_str(), nullptr, 10));
    }
    return ids;
}

} // namespace

int main(int argc, char** argv) {
    std::string dit_path;
    std::string vae_path;
    std::string text_path;
    std::string token_ids_csv;
    std::string accept_license;
    std::string output_path = "acestep_output.wav";
    double seconds = 5.0;
    int steps = 8;
    uint64_t seed = 42;
    int threads = 4;
    bool use_gpu = true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "acestep-music: missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--dit") {
            dit_path = need("--dit");
        } else if (arg == "--vae") {
            vae_path = need("--vae");
        } else if (arg == "--text-encoder") {
            text_path = need("--text-encoder");
        } else if (arg == "--token-ids") {
            token_ids_csv = need("--token-ids");
        } else if (arg == "--accept-license") {
            accept_license = need("--accept-license");
        } else if (arg == "--seconds") {
            seconds = std::max(0.5, std::min(60.0, std::atof(need("--seconds"))));
        } else if (arg == "--steps") {
            steps = std::max(1, std::min(64, std::atoi(need("--steps"))));
        } else if (arg == "--seed") {
            seed = std::strtoull(need("--seed"), nullptr, 10);
        } else if (arg == "--threads") {
            threads = std::max(1, std::atoi(need("--threads")));
        } else if (arg == "--no-gpu") {
            use_gpu = false;
        } else if (arg == "--output" || arg == "-o") {
            output_path = need("--output");
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "acestep-music: unknown option '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (dit_path.empty() || vae_path.empty() || accept_license.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    acestep_dit_params dit_p = acestep_dit_default_params();
    dit_p.n_threads = threads;
    dit_p.use_gpu = use_gpu;
    dit_p.accepted_gen_audio_license = accept_license;
    acestep_dit_ctx* dit = acestep_dit_init_from_file(dit_path.c_str(), dit_p);
    if (!dit) {
        fprintf(stderr, "acestep-music: failed to load DiT '%s'\n", dit_path.c_str());
        return 1;
    }

    const int hidden = acestep_dit_hidden_size(dit);
    std::vector<float> cond_sd;
    int n_cond = 1;

    if (!text_path.empty()) {
        std::vector<int32_t> ids = parse_csv_ids(token_ids_csv);
        if (ids.empty())
            ids = {151644, 8948, 198, 151645}; // minimal non-empty prompt fallback
        acestep_text_params tp = acestep_text_default_params();
        tp.n_threads = threads;
        tp.use_gpu = use_gpu;
        tp.accepted_gen_audio_license = accept_license;
        acestep_text_ctx* text_ctx = acestep_text_init_from_file(text_path.c_str(), tp);
        if (!text_ctx) {
            fprintf(stderr, "acestep-music: failed to load text encoder '%s'\n", text_path.c_str());
            acestep_dit_free(dit);
            return 1;
        }
        std::vector<float> text_hidden;
        const bool ok_txt = acestep_text_encode_tokens(text_ctx, ids.data(), (int)ids.size(), text_hidden);
        acestep_text_free(text_ctx);
        if (!ok_txt || !acestep_dit_has_text_projector(dit) ||
            !acestep_dit_project_text(dit, text_hidden.data(), (int)ids.size(), cond_sd)) {
            fprintf(stderr, "acestep-music: text conditioning failed\n");
            acestep_dit_free(dit);
            return 1;
        }
        n_cond = (int)ids.size();
    } else {
        cond_sd.assign((size_t)hidden, 0.0f);
    }

    const int n_frames = std::max(2, (int)std::llround(seconds * 25.0));
    std::vector<float> latents;
    fprintf(stderr, "acestep-music: sampling %d frames (%.2fs, %d steps, seed=%llu, cond_tokens=%d)...\n", n_frames,
            (double)n_frames / 25.0, steps, (unsigned long long)seed, n_cond);
    const bool ok_dit =
        acestep_dit_sample_turbo(dit, n_frames, cond_sd.data(), n_cond, nullptr, seed, steps, latents, nullptr);
    acestep_dit_free(dit);
    if (!ok_dit) {
        fprintf(stderr, "acestep-music: DiT sampling failed\n");
        return 1;
    }

    acestep_vae_params vp = acestep_vae_default_params();
    vp.n_threads = threads;
    vp.use_gpu = use_gpu;
    vp.accepted_gen_audio_license = accept_license;
    acestep_vae_ctx* vae = acestep_vae_init_from_file(vae_path.c_str(), vp);
    if (!vae) {
        fprintf(stderr, "acestep-music: failed to load VAE '%s'\n", vae_path.c_str());
        return 1;
    }

    std::vector<float> pcm_stereo;
    const int sr = acestep_vae_sample_rate(vae);
    const int ch = acestep_vae_audio_channels(vae);
    const bool ok_vae = acestep_vae_decode(vae, latents.data(), n_frames, pcm_stereo);
    acestep_vae_free(vae);
    if (!ok_vae) {
        fprintf(stderr, "acestep-music: VAE decode failed\n");
        return 1;
    }

    if (!write_wav_pcm16_stereo(output_path, pcm_stereo, sr, ch)) {
        fprintf(stderr, "acestep-music: failed to write '%s'\n", output_path.c_str());
        return 1;
    }
    fprintf(stderr, "acestep-music: wrote '%s' (%.2fs, %d Hz, %d ch)\n", output_path.c_str(),
            (double)pcm_stereo.size() / (double)(sr * ch), sr, ch);
    return 0;
}
