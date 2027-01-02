#include "crispasr_backend.h"
#include "tinyasr_runtime.h"
#include "whisper_params.h"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace {

class TinyasrRealtime final : public CrispasrRealtimeSession {
public:
    TinyasrRealtime(std::shared_ptr<crispasr_tinyasr::Model> model, const whisper_params& params)
        : live_(std::move(model), params.language, params.beam_size, params.prompt) {}

    bool start() {
        std::string error;
        if (live_.reset(error))
            return true;
        fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
        return false;
    }

    bool append(const float* pcm, int samples, bool flush, callback on_text) override {
        std::string error;
        if (live_.append(pcm, samples, flush, on_text, error))
            return true;
        fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
        return false;
    }

    void reset() override { start(); }

private:
    crispasr_tinyasr::Live live_;
};

class TinyasrBackend final : public CrispasrBackend {
public:
    const char* name() const override { return "tinyasr"; }
    bool language_optional() const override { return true; }
    bool prefers_realtime_session() const override { return true; }
    bool honors_explicit_chunk_seconds() const override { return false; }
    uint32_t capabilities() const override {
        return CAP_TIMESTAMPS_NATIVE | CAP_WORD_TIMESTAMPS | CAP_BEAM_SEARCH | CAP_VAD_INTERNAL |
               CAP_PUNCTUATION_NATIVE | CAP_INTERNAL_CHUNKING | CAP_STREAMING | CAP_AUTO_DOWNLOAD;
    }

    bool init(const whisper_params& params) override {
        if (params.translate) {
            fprintf(stderr, "crispasr[tinyasr]: speech translation is unavailable\n");
            return false;
        }
        std::string error;
        auto model = crispasr_tinyasr::Model::load(params.model.c_str(), params.n_threads, error);
        const bool request_language = params.server && (params.language.empty() || params.language == "auto");
        std::string language;
        if (!model || (!request_language && !model->language(params.language, language, error))) {
            fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
            return false;
        }
        model_ = std::move(model);
        return true;
    }

    std::string language_error(const std::string& requested) const override {
        std::string resolved, error;
        if (model_)
            model_->language(requested, resolved, error);
        return error;
    }

    std::vector<crispasr_segment> transcribe(const float* pcm, int samples, int64_t offset,
                                             const whisper_params& params) override {
        std::vector<crispasr_tinyasr::Segment> decoded;
        std::string error;
        if (!model_ || !model_->transcribe(pcm, samples, params.language, params.beam_size,
                                           params.context.empty() ? params.prompt : params.context, decoded, error)) {
            fprintf(stderr, "crispasr[tinyasr]: %s\n", error.c_str());
            return {};
        }
        std::vector<crispasr_segment> segments;
        for (auto& piece : decoded) {
            if (piece.words.empty()) {
                if (!segments.empty())
                    segments.back().text += piece.text;
                continue;
            }
            crispasr_segment segment;
            segment.text = std::move(piece.text);
            segment.t0 = offset + piece.words.front().start_cs;
            segment.t1 = offset + piece.words.back().end_cs;
            for (auto& word : piece.words) {
                segment.words.push_back({std::move(word.text), offset + word.start_cs, offset + word.end_cs});
            }
            segments.push_back(std::move(segment));
        }
        return segments;
    }

    std::unique_ptr<CrispasrRealtimeSession> create_realtime_session(const whisper_params& params) override {
        if (!model_)
            return {};
        auto stream = std::make_unique<TinyasrRealtime>(model_, params);
        if (!stream->start())
            return {};
        return stream;
    }

    void transcribe_streaming(const float* pcm, int samples, int64_t /*offset*/, const whisper_params& params,
                              crispasr_stream_callback on_text) override {
        auto stream = create_realtime_session(params);
        if (!stream)
            return;
        for (int position = 0; position < samples;) {
            const int count = std::min(samples - position, 1600);
            if (!stream->append(pcm + position, count, false, on_text))
                return;
            position += count;
        }
        stream->append(nullptr, 0, true, std::move(on_text));
    }

    void shutdown() override { model_.reset(); }

private:
    std::shared_ptr<crispasr_tinyasr::Model> model_;
};
} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_tinyasr_backend() {
    return std::make_unique<TinyasrBackend>();
}
