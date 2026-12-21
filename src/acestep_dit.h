// acestep_dit.h — ACE-Step 1.5 Turbo 24-layer Diffusion Transformer (DiT)
// (ggml backend implementation, MIT).
//
// Loads GGUF files produced by `models/convert-acestep-to-gguf.py --component dit`
// and enforces the independent GenerativeAudio commercial-safe licence gate
// (`core/crispasr_license_policy.h`) before allocating weights or executing.

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct acestep_dit_ctx;

struct acestep_dit_params {
    int n_threads = 4;
    bool use_gpu = true;
    int verbosity = 1;
    // Explicit generative-audio licence acceptance tag (e.g. "mit");
    // independent of ASR/TTS licence acceptance.
    std::string accepted_gen_audio_license;
};

acestep_dit_params acestep_dit_default_params();

// Load an ACE-Step 1.5 Turbo DiT GGUF file. Returns nullptr on I/O error,
// architecture/tensor mismatch, or commercial-safe licence gate refusal.
acestep_dit_ctx* acestep_dit_init_from_file(const char* gguf_path, const acestep_dit_params& params);

void acestep_dit_free(acestep_dit_ctx* ctx);

int acestep_dit_hidden_size(const acestep_dit_ctx* ctx);
int acestep_dit_num_layers(const acestep_dit_ctx* ctx);
int acestep_dit_in_channels(const acestep_dit_ctx* ctx);
int acestep_dit_acoustic_dim(const acestep_dit_ctx* ctx);
int acestep_dit_text_hidden_dim(const acestep_dit_ctx* ctx);

// Condition-encoder helpers (weights live inside `acestep-v15-dit-*.gguf` under `encoder.*`):
// `acestep_dit_project_text` projects Qwen3-Embedding-0.6B hidden states [text_hidden_dim (1024), n_tokens]
// into DiT conditioning states [hidden_size (2048), n_tokens].
bool acestep_dit_has_text_projector(const acestep_dit_ctx* ctx);
bool acestep_dit_project_text(acestep_dit_ctx* ctx, const float* text_hidden_sd, int n_tokens,
                              std::vector<float>& cond_sd);

// Bidirectional 8-layer lyric encoder (`encoder.lyric_encoder.*`) mapping
// Qwen3-Embedding-0.6B lyric token states [text_hidden_dim (1024), n_tokens]
// into DiT conditioning states [hidden_size (2048), n_tokens].
bool acestep_dit_has_lyric_encoder(const acestep_dit_ctx* ctx);
bool acestep_dit_encode_lyrics(acestep_dit_ctx* ctx, const float* lyric_hidden_sd, int n_tokens,
                               std::vector<float>& cond_sd);

// Single DiT velocity-prediction step:
//   - `x_in_ct`:  concatenated noisy latent + context channels [in_channels, n_frames]
//   - `cond_sd`:  conditioning sequence [hidden_size, n_cond_tokens] (column-major / ggml [hidden, S])
//   - `t`, `r`:   flow-matching timestep and turbo step-size delta in [0, 1]
//   - `vel_out_ct`: output velocity [acoustic_dim (64), n_frames]
bool acestep_dit_forward_step(acestep_dit_ctx* ctx, const float* x_in_ct, int n_frames, const float* cond_sd,
                              int n_cond_tokens, float t, float r, std::vector<float>& vel_out_ct);

// Deterministic Turbo Euler flow-matching sampler (default 8 steps, no CFG).
// `src_context_ct` supplies the trailing `(in_channels - acoustic_dim)` conditioning
// channels per latent frame (or nullptr for zeros). Supports cancellation between steps.
bool acestep_dit_sample_turbo(acestep_dit_ctx* ctx, int n_frames, const float* cond_sd, int n_cond_tokens,
                              const float* src_context_ct, uint64_t seed, int n_steps,
                              std::vector<float>& latents_out_ct, const std::function<bool()>& is_cancelled = nullptr);
