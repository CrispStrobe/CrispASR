// acestep_text.h — ACE-Step 1.5 Qwen3-Embedding-0.6B Text Encoder
// (ggml backend implementation, Apache-2.0).
//
// Loads GGUF files produced by `models/convert-acestep-to-gguf.py --component text_encoder`
// and enforces the independent GenerativeAudio commercial-safe licence gate
// (`core/crispasr_license_policy.h`) before allocating weights or executing.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct acestep_text_ctx;

struct acestep_text_params {
    int n_threads = 4;
    bool use_gpu = true;
    int verbosity = 1;
    // Explicit generative-audio licence acceptance tag (e.g. "apache-2.0" or "mit");
    // independent of ASR/TTS licence acceptance.
    std::string accepted_gen_audio_license;
};

acestep_text_params acestep_text_default_params();

// Load an ACE-Step 1.5 Qwen3-Embedding-0.6B GGUF file. Returns nullptr on I/O error,
// architecture/tensor mismatch, or commercial-safe licence gate refusal.
acestep_text_ctx* acestep_text_init_from_file(const char* gguf_path, const acestep_text_params& params);

void acestep_text_free(acestep_text_ctx* ctx);

int acestep_text_hidden_size(const acestep_text_ctx* ctx);
int acestep_text_vocab_size(const acestep_text_ctx* ctx);
int acestep_text_num_layers(const acestep_text_ctx* ctx);

// Encode a sequence of BPE token IDs into hidden states [hidden_size (1024), n_tokens]
// in ggml column-major layout (token `t` occupies hidden_sd[t * hidden_size .. (t+1) * hidden_size]).
bool acestep_text_encode_tokens(acestep_text_ctx* ctx, const int32_t* token_ids, int n_tokens,
                                std::vector<float>& hidden_sd);
