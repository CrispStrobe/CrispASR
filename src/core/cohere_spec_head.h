#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Independent, optional v1 draft head. The caller owns the frozen teacher,
// tokenizer and CPU backend. Draft IDs are never committed without the
// existing exact autoregressive verifier.
namespace core_cohere_spec_head {

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Fail closed on incompatible metadata or weights. A failed reload
    // discards any previous model. Both expected SHA-256 values must identify
    // the actual teacher and tokenizer, not values copied from the head.
    bool load(const char* path, ggml_backend_t cpu_backend, int input_dim, int vocab_size,
              const std::string& teacher_sha256, const std::string& tokenizer_sha256, std::string& error);
    bool ready() const;
    bool supports(const std::string& language) const;
    void reset();

    // features[frames][input_dim], final encoder norm, contiguous frame-major.
    // Optional logits[2*frames][vocab_size+1] use the same layout. Returns
    // greedy CTC-collapsed IDs (repeats merged before blanks removed).
    // Both output containers are cleared on failure; no partial draft escapes.
    // Not thread safe; reset/destroy the model before freeing its backend.
    bool infer(const float* features, int frames, std::vector<int32_t>& draft, std::string& error,
               std::vector<float>* logits = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace core_cohere_spec_head
