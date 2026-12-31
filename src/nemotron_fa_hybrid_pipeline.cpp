#include "nemotron_fa_hybrid_pipeline.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

namespace nemotron_fa {
namespace {

bool valid_request(const std::vector<float>& audio, const std::vector<std::string>& units, int batch,
                   std::string& error) {
    if (audio.size() < 160 || audio.size() > 16000u * 120u || units.empty() || units.size() > 3000 || batch <= 0 ||
        batch > 64 || !std::all_of(audio.begin(), audio.end(), [](float v) { return std::isfinite(v); }) ||
        std::any_of(units.begin(), units.end(), [](const std::string& v) { return v.empty(); })) {
        error = "invalid hybrid diagnostic request";
        return false;
    }
    return true;
}

template <typename T> std::vector<T> rows(const std::vector<T>& data, int first, int count, int width) {
    const auto begin = data.begin() + size_t(first) * width;
    return {begin, begin + size_t(count) * width};
}

start_features start_part(const start_features& raw, int first, int count) {
    start_features part;
    part.words = count;
    part.audio = rows(raw.audio, first, count, local_start_frames * local_channels);
    part.context = rows(raw.context, first, count, 4 * local_context_width);
    part.curves = rows(raw.curves, first, count, local_start_frames * 2);
    part.context_valid = rows(raw.context_valid, first, count, 4);
    part.audio_valid = rows(raw.audio_valid, first, count, local_start_frames);
    part.centers_ms = rows(raw.centers_ms, first, count, 1);
    part.peak_rel_ms = rows(raw.peak_rel_ms, first, count, 1);
    return part;
}

end_features end_part(const end_features& raw, int first, int count) {
    end_features part;
    part.words = count;
    part.audio = rows(raw.audio, first, count, local_end_frames * local_end_channels);
    part.context = rows(raw.context, first, count, 4 * local_context_width);
    part.flux = rows(raw.flux, first, count, local_end_frames);
    part.candidate_valid = rows(raw.candidate_valid, first, count, local_end_offsets);
    part.centers_ms = rows(raw.centers_ms, first, count, 1);
    part.lower_ms = rows(raw.lower_ms, first, count, 1);
    part.upper_ms = rows(raw.upper_ms, first, count, 1);
    part.base_ms = rows(raw.base_ms, first, count, 1);
    return part;
}

bool start_record(const local_head_weights& heads, const start_features& raw, int batch, std::vector<float>& values,
                  std::vector<uint8_t>& valid, std::string& error) {
    values.clear();
    valid.clear();
    const auto* mean = heads.get("start.normalizer.mean", {local_channels});
    const auto* stddev = heads.get("start.normalizer.std", {local_channels});
    if (!mean || !stddev) {
        error = "missing hybrid START normalizer";
        return false;
    }
    const std::vector<float> means(mean, mean + local_channels), stds(stddev, stddev + local_channels);
    for (int first = 0; first < raw.words; first += batch) {
        start_features prepared;
        start_logits logits;
        const int count = std::min(batch, raw.words - first);
        if (!prepare_start_features(start_part(raw, first, count), means, stds, prepared, error) ||
            !start_head_forward(heads, prepared, logits, error))
            return false;
        values.insert(values.end(), logits.offsets.begin(), logits.offsets.end());
        for (int w = 0; w < count; ++w) {
            bool any = false;
            for (int i = 0; i < 33; ++i) {
                const bool keep =
                    std::abs(i - 16) <= 10 && prepared.audio_valid[size_t(w) * local_start_frames + i + 8];
                valid.push_back(uint8_t(keep));
                any = any || keep;
            }
            if (!any) {
                error = "empty hybrid START candidate mask";
                return false;
            }
        }
    }
    return true;
}

bool equal_path(const std::vector<ctc_label_span>& a, const std::vector<ctc_label_span>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const auto& x, const auto& y) {
               return x.start == y.start && x.end == y.end;
           });
}

std::vector<double> candidate_times(const std::vector<double>& centers, int n, int offset) {
    std::vector<double> result;
    result.reserve(centers.size() * n);
    for (double center : centers)
        for (int i = 0; i < n; ++i)
            result.push_back(center + offset + i * 10);
    return result;
}

bool fuse(const local_head_weights& hybrid, const hybrid_dense_scores& dense, const std::vector<float>& logits,
          const std::vector<uint8_t>& valid, const std::vector<double>& raw_start, const std::vector<double>& raw_end,
          const std::vector<double>& lower, const std::vector<double>& upper, const std::vector<double>& fallback,
          int endpoint, hybrid_fusion_method method, std::vector<float>& result, std::string& error) {
    const int n = endpoint == 0 ? 33 : 61;
    const auto times = candidate_times(endpoint == 0 ? raw_start : raw_end, n, endpoint == 0 ? -160 : -120);
    std::vector<double> extra;
    hybrid_fusion_batch features;
    std::vector<float> adaptive, probabilities;
    return hybrid_dense_at(dense, endpoint, n, times, extra, error) &&
           hybrid_fusion_features(endpoint, dense.words, logits, extra, valid, times, raw_start, raw_end, lower, upper,
                                  fallback, features, error) &&
           hybrid_fusion_forward(hybrid, features, method, adaptive, result, probabilities, error);
}
} // namespace

bool hybrid_align_encoded_f32(const local_head_weights& heads, const local_head_weights& hybrid,
                              hybrid_fusion_method start_method, hybrid_fusion_method end_method,
                              const std::vector<float>& audio, const std::vector<std::string>& units,
                              const tokenized_units& tokens, const acoustic_output& acoustic, int batch,
                              hybrid_diagnostic_alignment& output, std::string& error) {
    output = {};
    error.clear();
    if (!valid_request(audio, units, batch, error))
        return false;
    const int frames = acoustic.ctc_frames, words = int(units.size());
    if (tokens.blank != acoustic_vocab - 1 || tokens.cuts.size() != units.size() ||
        tokens.cleaned.size() != units.size() || frames <= 0 || frames > 3000 ||
        acoustic.log_probs.size() != size_t(frames) * acoustic_vocab || acoustic.hidden_frames < frames ||
        acoustic.hidden.size() != size_t(acoustic.hidden_frames) * acoustic_width) {
        error = "invalid hybrid diagnostic tokenizer or acoustic output";
        return false;
    }
    try {
        hybrid_diagnostic_alignment result;
        auto& aligned = result.alignment;
        aligned.ctc_frames = frames;
        aligned.tokens = tokens;
        std::vector<ctc_label_span> initial_words;
        if (!coarse_spans(acoustic.log_probs, frames, acoustic_vocab, tokens.blank, tokens.ids, tokens.cuts,
                          result.initial_path, initial_words)) {
            error = "infeasible initial hybrid CTC path";
            return false;
        }
        // The F32 diagnostic uses the native acoustic log probabilities, not
        // a simulation of CUDA decoder autocast. Match the stored BF16 hidden
        // contract of live_q before the Dense and local context pools.
        std::vector<float> hidden(acoustic.hidden.begin(), acoustic.hidden.begin() + size_t(frames) * acoustic_width);
        for (auto& v : hidden)
            v = round_bfloat16(v);
        local_timeline timeline;
        const auto* mean = hybrid.get("dense.mean", {80});
        const auto* stddev = hybrid.get("dense.std", {80});
        hybrid_dense_input prepared;
        hybrid_dense_scores dense;
        if (!mean || !stddev) {
            error = "missing hybrid Dense normalizer";
            return false;
        }
        if (!make_local_timeline(audio, timeline, error) ||
            !make_hybrid_dense_input(timeline, audio.size(), hidden, frames, tokens.cuts, result.initial_path,
                                     std::vector<float>(mean, mean + 80), std::vector<float>(stddev, stddev + 80),
                                     prepared, error) ||
            !hybrid_dense_forward_f32(hybrid, prepared, dense, error))
            return false;
        start_features shared;
        auto pool = [&](const std::vector<ctc_label_span>& path) {
            return make_start_features(timeline, audio.size(), acoustic.log_probs, frames, acoustic_vocab, tokens.blank,
                                       hidden, tokens.ids, tokens.cuts, path, shared, error);
        };
        std::vector<float> start_logits;
        std::vector<uint8_t> start_valid;
        std::vector<double> scores;
        if (!pool(result.initial_path) || !start_record(heads, shared, batch, start_logits, start_valid, error) ||
            !hybrid_boundary_scores(dense, frames, shared.centers_ms, start_logits, start_valid, scores, error))
            return false;
        // Compact the full-vocabulary emissions without renormalizing them.
        std::vector<int> selected = tokens.ids;
        selected.push_back(tokens.blank);
        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
        std::vector<int> ids;
        for (int id : tokens.ids)
            ids.push_back(int(std::lower_bound(selected.begin(), selected.end(), id) - selected.begin()));
        const int blank = int(std::lower_bound(selected.begin(), selected.end(), tokens.blank) - selected.begin());
        std::vector<float> lp(size_t(frames) * selected.size());
        for (int t = 0; t < frames; ++t)
            for (size_t j = 0; j < selected.size(); ++j)
                lp[size_t(t) * selected.size() + j] = acoustic.log_probs[size_t(t) * acoustic_vocab + selected[j]];
        if (!hybrid_ctc_path(lp, frames, int(selected.size()), blank, ids, tokens.cuts, scores, aligned.token_spans,
                             error))
            return false;
        result.path_changed = !equal_path(result.initial_path, aligned.token_spans);
        if (result.path_changed &&
            (!pool(aligned.token_spans) || !start_record(heads, shared, batch, start_logits, start_valid, error)))
            return false;

        std::vector<double> raw_start, raw_end;
        for (const auto& cut : tokens.cuts) {
            const ctc_label_span span{aligned.token_spans[cut.first_content].start,
                                      aligned.token_spans[cut.end - 1].end};
            aligned.word_spans.push_back(span);
            raw_start.push_back(span.start * 40.0);
            raw_end.push_back(span.end * 40.0);
        }
        const double duration = double(audio.size()) / 16000.0, duration_ms = double(audio.size()) / 16.0;
        std::vector<float> predicted_start;
        if (!fuse(hybrid, dense, start_logits, start_valid, raw_start, raw_end, std::vector<double>(words),
                  std::vector<double>(words, duration_ms), raw_start, 0, start_method, predicted_start, error))
            return false;
        std::vector<local_interval> tentative, repaired;
        for (int w = 0; w < words; ++w)
            tentative.push_back({double(predicted_start[w]) / 1000.0, raw_end[w] / 1000.0});
        if (!repair_local_intervals(tentative, duration, repaired, error))
            return false;
        end_features end;
        if (!make_end_features(timeline, audio.size(), acoustic.log_probs, frames, acoustic_vocab, tokens.blank, hidden,
                               tokens.ids, tokens.cuts, aligned.token_spans, shared, repaired, end, error))
            return false;
        std::vector<float> end_logits;
        for (int first = 0; first < words; first += batch) {
            std::vector<float> part;
            if (!end_head_forward(heads, end_part(end, first, std::min(batch, words - first)), part, error))
                return false;
            end_logits.insert(end_logits.end(), part.begin(), part.end());
        }
        std::vector<float> predicted_end;
        std::vector<double> starts, ends;
        for (const auto& interval : repaired)
            starts.push_back(interval.start * 1000.0);
        if (!fuse(hybrid, dense, end_logits, end.candidate_valid, raw_start, raw_end, end.lower_ms, end.upper_ms,
                  end.base_ms, 1, end_method, predicted_end, error) ||
            !hybrid_exact_end_bounds(starts, predicted_end, end.lower_ms, end.upper_ms, 0, duration_ms, ends, error))
            return false;
        for (int w = 0; w < words; ++w) {
            const double a = repaired[w].start, b = ends[w] / 1000.0;
            const double coarse_start = raw_start[w] / 1000.0, coarse_end = raw_end[w] / 1000.0;
            const double refined_start = double(predicted_start[w]) / 1000.0;
            aligned.words.push_back({units[w], a, b, coarse_start, coarse_end, refined_start,
                                     std::abs(a - refined_start) > 1e-9 || std::abs(b - coarse_end) > 1e-9});
        }
        output = std::move(result);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool hybrid_align_f32(const unit_tokenizer& tokenizer, const unit_cleaner& cleaner, const acoustic_weights& acoustic,
                      const local_head_weights& heads, const local_head_weights& hybrid,
                      hybrid_fusion_method start_method, hybrid_fusion_method end_method,
                      const std::vector<float>& audio, const std::vector<std::string>& units, int batch,
                      hybrid_diagnostic_alignment& output, std::string& error, int threads) {
    output = {};
    error.clear();
    if (!valid_request(audio, units, batch, error))
        return false;
    if (threads <= 0) {
        error = "invalid hybrid diagnostic thread count";
        return false;
    }
    tokenized_units tokens;
    acoustic_output encoded;
    if (!tokenize_units(tokenizer, cleaner, units, tokens, error))
        return false;
    if (tokens.blank != acoustic_vocab - 1) {
        error = "invalid hybrid tokenizer vocabulary";
        return false;
    }
    if (!acoustic_forward(acoustic, audio, encoded, error, {}, threads))
        return false;
    return hybrid_align_encoded_f32(heads, hybrid, start_method, end_method, audio, units, tokens, encoded, batch,
                                    output, error);
}

} // namespace nemotron_fa
