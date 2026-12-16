// Sidon speech-restoration runtime (w2v-BERT predictor + continuous DAC).
#pragma once

#include <vector>

struct sidon_context;

struct sidon_context_params {
    int n_threads;
    int verbosity;
    bool use_gpu;
};

sidon_context_params sidon_context_default_params();
sidon_context* sidon_init_from_file(const char* path, sidon_context_params params);
void sidon_free(sidon_context* ctx);

// Input is 16 kHz mono float PCM; output is 48 kHz mono float PCM.
std::vector<float> sidon_restore(sidon_context* ctx, const float* samples, int n_samples);

// Encoder-only feature extraction (plain w2v-BERT forward, no restoration
// recipe): 16 kHz mono PCM -> hidden states (n_frames x hidden_size,
// row-major, ~50 frames/s). Works on any sidon GGUF; the encoder-only
// `sidon.encoder_only=1` GGUFs (e.g. confucius4-tts-w2v) exist solely for
// this. Returns empty on failure.
std::vector<float> sidon_extract_hidden(sidon_context* ctx, const float* pcm_16k, int n_samples, int* n_frames_out);

// --- MT-Sidon (arch "mtsidon", #675) building blocks, used by mt_sidon.cpp ---

bool sidon_is_multi_speaker(const sidon_context* ctx);
int sidon_latent_dim(const sidon_context* ctx);
// Longest single encoder pass in 20 ms frames (CRISPASR_SIDON_MEM_BUDGET_MB).
int sidon_max_frames();
// The standardized latent of digital silence [latent_dim].
const std::vector<float>& sidon_silence_latent(const sidon_context* ctx);
// 16 kHz mono PCM -> w2v-BERT input features [T][160], 50 frames/s.
std::vector<float> sidon_mt_features(sidon_context* ctx, const float* pcm_16k, int n_samples, int* n_frames_out);
// One encoder pass for one speaker; target and background are activities [T]
// in [0, 1]. Returns standardized latents [T][latent_dim], empty on failure.
std::vector<float> sidon_mt_latents(sidon_context* ctx, const std::vector<float>& features, int T, const float* target,
                                    const float* background);
// Batched variant: compute K speakers' latents in one predictor pass. `target`
// and `background` are K consecutive [T] activity arrays. Returns K consecutive
// [T][latent_dim] latent blocks (speaker k at k*T*latent_dim), empty on failure.
// Requesting K speakers expands activations by K (the old Python
// serial_speakers=false path); callers opt in.
std::vector<float> sidon_mt_latents_batch(sidon_context* ctx, const std::vector<float>& features, int T,
                                          const float* target, const float* background, int n_speakers);
// Standardized latents [T][latent_dim] -> about T * 480 samples at 24 kHz.
std::vector<float> sidon_mt_decode(sidon_context* ctx, const std::vector<float>& latents, int T);
