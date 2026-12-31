#include "nemotron_fa_hybrid_pipeline_gguf.h"

#include "nemotron_fa_gguf.h"
#include "nemotron_fa_heads_gguf.h"
#include "nemotron_fa_hybrid_gguf.h"
#include "nemotron_fa_tokenizer_gguf.h"
#include "nemotron_fa_unicode.h"

#include <exception>
#include <utility>

namespace nemotron_fa {
struct gguf_hybrid_diagnostic::impl {
    gguf_unit_tokenizer tokenizer;
    gguf_acoustic acoustic;
    gguf_local_heads heads;
    gguf_hybrid hybrid;
    hybrid_fusion_method start = hybrid_fusion_method::mean, end = hybrid_fusion_method::mean;
    int threads = 0;
};

gguf_hybrid_diagnostic::gguf_hybrid_diagnostic() = default;
gguf_hybrid_diagnostic::~gguf_hybrid_diagnostic() = default;

bool gguf_hybrid_diagnostic::load(const char* original, const char* hybrid, int threads, std::string& error) {
    data_.reset();
    error.clear();
    if (!original || !*original || !hybrid || !*hybrid || threads <= 0) {
        error = "invalid hybrid diagnostic bundle paths or thread count";
        return false;
    }
    try {
        auto model = std::make_unique<impl>();
        if (!model->hybrid.load(hybrid, threads, error) ||
            !model->hybrid.fusion_method(0, model->start) || !model->hybrid.fusion_method(1, model->end) ||
            !model->tokenizer.load(original, error) || !model->heads.load(original, threads, error) ||
            !model->acoustic.load(original, threads, error))
            return false;
        model->threads = threads;
        data_ = std::move(model);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool gguf_hybrid_diagnostic::align(const std::vector<float>& audio, const std::vector<std::string>& units, int batch,
                                   hybrid_diagnostic_alignment& output, std::string& error) const {
    output = {};
    error.clear();
    if (!data_) {
        error = "hybrid diagnostic GGUF model is not loaded";
        return false;
    }
    return hybrid_align_f32(data_->tokenizer, clean_unit_unicode, data_->acoustic, data_->heads, data_->hybrid,
                            data_->start, data_->end, audio, units, batch, output, error, data_->threads);
}
} // namespace nemotron_fa
