#include "nemotron_fa_original.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

namespace nemotron_fa {
namespace {

bool valid_request(const local_head_weights* heads, const std::vector<float>& audio,
                   const std::vector<std::string>& units, const original_options& options, std::string& error) {
    if (audio.size() < 160 || audio.size() > 16000u * 120u || units.empty() || units.size() > 3000 ||
        options.head_batch_size <= 0 || options.head_batch_size > 64 ||
        ((options.start_head || options.end_head) && !heads)) {
        error = "invalid Original alignment request or missing heads";
        return false;
    }
    if (!std::all_of(audio.begin(), audio.end(), [](float v) { return std::isfinite(v); }) ||
        std::any_of(units.begin(), units.end(), [](const std::string& s) { return s.empty(); })) {
        error = "invalid Original PCM or transcript unit";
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

bool valid_final(const std::vector<local_interval>& intervals, double duration, bool repair) {
    double previous = 0.0;
    for (const auto& interval : intervals) {
        if (!std::isfinite(interval.start) || !std::isfinite(interval.end))
            return false;
        if (repair && !(interval.start >= previous && interval.end > interval.start && interval.end <= duration))
            return false;
        previous = interval.end;
    }
    return true;
}

} // namespace

bool original_align_encoded(const local_head_weights* heads, const std::vector<float>& audio,
                            const std::vector<std::string>& units, const tokenized_units& tokens,
                            const acoustic_output& acoustic, const original_options& options,
                            original_alignment& output, std::string& error) {
    output = {};
    error.clear();
    if (!valid_request(heads, audio, units, options, error))
        return false;
    if (tokens.blank != acoustic_vocab - 1 || tokens.cuts.size() != units.size() ||
        tokens.cleaned.size() != units.size() || acoustic.ctc_frames <= 0 || acoustic.ctc_frames > 3000 ||
        acoustic.log_probs.size() != size_t(acoustic.ctc_frames) * acoustic_vocab ||
        ((options.start_head || options.end_head) &&
         (acoustic.hidden_frames < acoustic.ctc_frames ||
          acoustic.hidden.size() != size_t(acoustic.hidden_frames) * acoustic_width))) {
        error = "invalid Original tokenizer or acoustic output";
        return false;
    }
    try {
        original_alignment result;
        result.ctc_frames = acoustic.ctc_frames;
        result.tokens = tokens;
        if (!coarse_spans(acoustic.log_probs, acoustic.ctc_frames, acoustic_vocab, tokens.blank, tokens.ids,
                          tokens.cuts, result.token_spans, result.word_spans)) {
            error = "Original CTC path is infeasible";
            return false;
        }
        const int words = int(units.size());
        const double duration = double(audio.size()) / 16000.0;
        std::vector<local_interval> coarse, raw, fixed;
        for (const auto& span : result.word_spans)
            coarse.push_back({span.start * .04, span.end * .04});
        raw = coarse;

        local_timeline timeline;
        start_features shared;
        if (options.start_head || options.end_head) {
            // The context pools cover the complete original path. Slice the
            // already-built feature batches, never independently pool chunks.
            if (!make_local_timeline(audio, timeline, error) ||
                !make_start_features(timeline, audio.size(), acoustic.log_probs, acoustic.ctc_frames, acoustic_vocab,
                                     tokens.blank, acoustic.hidden, tokens.ids, tokens.cuts, result.token_spans, shared,
                                     error))
                return false;
        }
        if (options.start_head) {
            const auto* mean = heads->get("start.normalizer.mean", {local_channels});
            const auto* stddev = heads->get("start.normalizer.std", {local_channels});
            if (!mean || !stddev) {
                error = "missing Original START normalizer";
                return false;
            }
            const std::vector<float> means(mean, mean + local_channels), stds(stddev, stddev + local_channels);
            for (int first = 0; first < words; first += options.head_batch_size) {
                const int count = std::min(options.head_batch_size, words - first);
                const auto part = start_part(shared, first, count);
                start_features prepared;
                start_logits logits;
                std::vector<double> refined;
                if (!prepare_start_features(part, means, stds, prepared, error) ||
                    !start_head_forward(*heads, prepared, logits, error) ||
                    !decode_start_logits(prepared, logits, refined, error))
                    return false;
                for (int i = 0; i < count; ++i)
                    raw[first + i].start = refined[i];
            }
        }
        if (options.repair || options.end_head) {
            if (!repair_local_intervals(raw, duration, fixed, error))
                return false;
        } else {
            fixed = raw;
        }

        if (options.end_head) {
            end_features all;
            if (!make_end_features(timeline, audio.size(), acoustic.log_probs, acoustic.ctc_frames, acoustic_vocab,
                                   tokens.blank, acoustic.hidden, tokens.ids, tokens.cuts, result.token_spans, shared,
                                   fixed, all, error))
                return false;
            std::vector<double> ends;
            for (int first = 0; first < words; first += options.head_batch_size) {
                const int count = std::min(options.head_batch_size, words - first);
                const auto part = end_part(all, first, count);
                std::vector<float> logits;
                std::vector<double> predicted;
                if (!end_head_forward(*heads, part, logits, error) ||
                    !decode_end_logits(part, logits, predicted, error))
                    return false;
                ends.insert(ends.end(), predicted.begin(), predicted.end());
            }
            // Condition END on repaired STARTs even when raw START output is
            // requested. Read the next repaired anchor before overwriting it.
            for (int i = 0; i < words; ++i) {
                const double a = fixed[i].start;
                const double limit = i + 1 < words ? fixed[i + 1].start : duration;
                fixed[i] = {options.repair ? a : raw[i].start, std::max(a, std::min(ends[i], limit))};
            }
        }
        if (!valid_final(fixed, duration, options.repair)) {
            error = "invalid Original final intervals";
            return false;
        }
        for (int i = 0; i < words; ++i) {
            const double a = fixed[i].start, b = fixed[i].end;
            result.words.push_back({units[i], a, b, coarse[i].start, coarse[i].end, raw[i].start,
                                    std::abs(a - raw[i].start) > 1e-9 || std::abs(b - coarse[i].end) > 1e-9});
        }
        output = std::move(result);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool original_align(const unit_tokenizer& tokenizer, const unit_cleaner& cleaner, const acoustic_weights& acoustic,
                    const local_head_weights* heads, const std::vector<float>& audio,
                    const std::vector<std::string>& units, const original_options& options, original_alignment& output,
                    std::string& error, int threads) {
    output = {};
    error.clear();
    if (!valid_request(heads, audio, units, options, error))
        return false;
    if (threads <= 0) {
        error = "invalid Original thread count";
        return false;
    }
    tokenized_units tokens;
    if (!tokenize_units(tokenizer, cleaner, units, tokens, error))
        return false;
    if (tokens.blank != acoustic_vocab - 1) {
        error = "invalid Original tokenizer vocabulary";
        return false;
    }
    acoustic_output encoded;
    if (!acoustic_forward(acoustic, audio, encoded, error, {}, threads))
        return false;
    return original_align_encoded(heads, audio, units, tokens, encoded, options, output, error);
}

} // namespace nemotron_fa
