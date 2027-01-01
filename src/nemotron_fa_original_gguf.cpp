#include "nemotron_fa_original_gguf.h"

#include "nemotron_fa_gguf.h"
#include "nemotron_fa_heads_gguf.h"
#include "nemotron_fa_tokenizer_gguf.h"
#include "nemotron_fa_unicode.h"

#include <exception>
#include <utility>

namespace nemotron_fa {

struct gguf_original::impl {
    gguf_unit_tokenizer tokenizer;
    gguf_acoustic acoustic;
    gguf_local_heads heads;
    int threads = 0;
};

gguf_original::gguf_original() = default;
gguf_original::~gguf_original() = default;

bool gguf_original::load(const char* path, int threads, std::string& error, bool allow_encoder_candidate) {
    data_.reset();
    error.clear();
    if (!path || !*path || threads <= 0) {
        error = "invalid Original GGUF path or threads";
        return false;
    }
    try {
        auto model = std::make_unique<impl>();
        if (!model->acoustic.load(path, threads, error, allow_encoder_candidate) ||
            !model->tokenizer.load(path, error) || !model->heads.load(path, threads, error))
            return false;
        model->threads = threads;
        data_ = std::move(model);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool gguf_original::align(const std::vector<float>& audio, const std::vector<std::string>& units,
                          const original_options& options, original_alignment& output, std::string& error) const {
    output = {};
    error.clear();
    if (!data_) {
        error = "Original GGUF model is not loaded";
        return false;
    }
    return original_align(data_->tokenizer, clean_unit_unicode, data_->acoustic, &data_->heads, audio, units, options,
                          output, error, data_->threads);
}

} // namespace nemotron_fa
