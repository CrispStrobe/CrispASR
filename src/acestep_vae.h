// acestep_vae.h — ACE-Step 1.5 Turbo AutoencoderOobleck 1D Stereo Audio VAE
// decoder (ggml backend implementation, MIT).
//
// Loads GGUF files produced by `models/convert-acestep-to-gguf.py --component vae`
// and enforces the independent GenerativeAudio commercial-safe licence gate
// (`core/crispasr_license_policy.h`) before allocating weights or executing.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct acestep_vae_ctx;

struct acestep_vae_params {
    int n_threads = 4;
    bool use_gpu = true;
    int verbosity = 1;
    // Explicit generative-audio licence acceptance tag (e.g. "mit");
    // independent of ASR/TTS licence acceptance.
    std::string accepted_gen_audio_license;
};

acestep_vae_params acestep_vae_default_params();

// Load an ACE-Step 1.5 Oobleck VAE GGUF file. Returns nullptr if the file
// cannot be opened, fails architecture/tensor validation, or is refused by
// the commercial-safe GenerativeAudio licence gate.
acestep_vae_ctx* acestep_vae_init_from_file(const char* gguf_path, const acestep_vae_params& params);

void acestep_vae_free(acestep_vae_ctx* ctx);

int acestep_vae_sample_rate(const acestep_vae_ctx* ctx);
int acestep_vae_total_hop(const acestep_vae_ctx* ctx);
int acestep_vae_latent_channels(const acestep_vae_ctx* ctx);
int acestep_vae_audio_channels(const acestep_vae_ctx* ctx);

// Decode continuous latents of shape [latent_channels, n_frames] (channel-major,
// float32) into interleaved stereo float32 PCM of length
// `n_frames * total_hop * audio_channels`. Returns true on success.
bool acestep_vae_decode(acestep_vae_ctx* ctx, const float* latents_ct, int n_frames,
                        std::vector<float>& pcm_interleaved);
