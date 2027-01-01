#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace core_tinyasr {

inline constexpr int tdt_durations = 5;
inline constexpr int tdt_max_zero_emissions = 5;

struct TdtToken {
    int32_t id;
    size_t frame;
    float log_probability;
};

struct TdtScores {
    std::vector<float> tokens;
    std::array<float, tdt_durations> durations;
};

struct TdtTransition {
    size_t frame;
    size_t round;
    size_t parent;
    int32_t token;
    unsigned duration;
    size_t destination;
    float token_log_probability;
    float score;
};

namespace tdt_detail {

inline bool higher(float a, float b) {
    // Match total-order comparisons on finite scores, including signed zero.
    return a > b || (a == b && std::signbit(b) && !std::signbit(a));
}

inline void validate_scores(const TdtScores& scores, size_t vocabulary) {
    const auto finite = [](float score) { return std::isfinite(score); };
    if (scores.tokens.size() != vocabulary || !std::all_of(scores.tokens.begin(), scores.tokens.end(), finite) ||
        !std::all_of(scores.durations.begin(), scores.durations.end(), finite))
        throw std::invalid_argument("invalid TinyASR TDT scores");
}

// TinyASR's normalized scores use a degree-five approximation to 2^x.
// Using the system exponential changes probabilities and can reorder beam ties.
inline float score_exp(float value) {
    constexpr float log2_e = 1.4426950408889634f;
    const float exponent = std::clamp(value * log2_e, -126.0f, 126.0f);
    const float integer = std::floor(exponent);
    const float fraction = exponent - integer;
    const float partial = 0.009618129f + fraction * 0.001333355f;
    const float cubic = 0.05550411f + fraction * partial;
    const float slope = 0.6931472f + fraction * (0.2402265f + fraction * cubic);
    return std::ldexp(1.0f + fraction * slope, static_cast<int>(integer));
}

template <class Range> float log_sum_exp(const Range& values) {
    const float max = *std::max_element(values.begin(), values.end());
    float sum = 0;
    for (float value : values)
        sum += score_exp(value - max);
    return max + std::log(sum);
}

template <class Candidate, class Compare>
void retain_top(std::vector<Candidate>& best, Candidate candidate, size_t width, Compare better) {
    if (best.size() == width && !better(candidate, best.back()))
        return;
    auto position = std::find_if(best.begin(), best.end(), [&](const auto& next) { return better(candidate, next); });
    best.insert(position, std::move(candidate));
    if (best.size() > width)
        best.pop_back();
}

struct Hypothesis {
    std::vector<TdtToken> tokens;
    float score = 0;
};

inline void add_path(std::vector<Hypothesis>& list, Hypothesis path) {
    // Keep the first representative's frames and per-token probabilities.
    const auto equal_ids = [](const TdtToken& a, const TdtToken& b) { return a.id == b.id; };
    auto match = std::find_if(list.begin(), list.end(), [&](const Hypothesis& other) {
        return std::equal(path.tokens.begin(), path.tokens.end(), other.tokens.begin(), other.tokens.end(), equal_ids);
    });
    if (match == list.end()) {
        list.push_back(std::move(path));
        return;
    }
    const auto pair = std::minmax(match->score, path.score);
    match->score = pair.second + std::log(1.0f + score_exp(pair.first - pair.second));
}

} // namespace tdt_detail

// Full-context acoustic search. The callback scores a frame and an ordered
// prefix of nonblank tokens, using its predictor state for that prefix. Blank
// transitions never change history. The caller owns the graph and its cache.
// This diagnostic excludes contextual bias, streaming carry and EOU.
template <class Score, class Observe>
std::vector<TdtToken> tdt_search(size_t frames, const std::vector<int32_t>& ids, size_t beam, Score score,
                                 Observe observe) {
    using namespace tdt_detail;
    if (ids.empty() || ids.front() != 0 || !std::is_sorted(ids.begin(), ids.end()) ||
        std::adjacent_find(ids.begin(), ids.end()) != ids.end() || beam == 0)
        throw std::invalid_argument("invalid TinyASR TDT vocabulary or beam width");
    if (frames == 0)
        return {};
    if (beam == 1) {
        std::vector<TdtToken> result;
        size_t frame = 0;
        unsigned zero_emissions = 0;
        while (frame < frames) {
            auto scores = score(frame, result);
            validate_scores(scores, ids.size());
            const size_t index = std::max_element(scores.tokens.begin(), scores.tokens.end()) - scores.tokens.begin();
            const int32_t id = ids[index];
            const auto start = scores.durations.begin();
            const unsigned duration = std::max_element(start + (id == 0), scores.durations.end()) - start;
            const float token_lp = scores.tokens[index] - log_sum_exp(scores.tokens);
            if (id != 0)
                result.push_back({id, frame, token_lp});
            const unsigned round = zero_emissions;
            zero_emissions = duration == 0 ? zero_emissions + 1 : 0;
            const bool force_advance = zero_emissions == tdt_max_zero_emissions;
            const size_t next = frame + (force_advance ? 1 : duration);
            observe(TdtTransition{frame, round, 0, id, duration, next, token_lp, token_lp});
            if (force_advance)
                zero_emissions = 0;
            frame = next;
        }
        return result;
    }

    struct RankedToken {
        float log_probability;
        size_t index;
    };
    struct Extension {
        float score;
        RankedToken token;
        unsigned duration;
    };
    std::vector<RankedToken> top;
    std::vector<Extension> extensions;
    std::array<std::vector<Hypothesis>, tdt_durations> arrivals;
    std::vector<Hypothesis> terminal;
    arrivals.front().emplace_back();
    const auto route = [&](size_t destination, Hypothesis path) {
        auto& target = destination >= frames ? terminal : arrivals[destination % arrivals.size()];
        add_path(target, std::move(path));
    };
    for (size_t frame = 0; frame < frames; ++frame) {
        auto current = std::exchange(arrivals[frame % arrivals.size()], {});
        for (size_t round = 0; round <= tdt_max_zero_emissions && !current.empty(); ++round) {
            const auto keep = std::min(beam, current.size());
            // Selection swaps match the reference when moving a higher path
            // ahead of tied entries. A stable sort can reorder those entries.
            for (size_t i = 0; i < keep; ++i) {
                auto best = std::max_element(current.begin() + i, current.end(),
                                             [](const auto& a, const auto& b) { return higher(b.score, a.score); });
                std::iter_swap(current.begin() + i, best);
            }
            current.resize(keep);
            std::vector<Hypothesis> same_frame;
            for (size_t parent = 0; parent < current.size(); ++parent) {
                const auto& base = current[parent];
                const auto scores = score(frame, base.tokens);
                validate_scores(scores, ids.size());
                const float token_norm = log_sum_exp(scores.tokens);
                const float duration_norm = log_sum_exp(scores.durations);
                top.clear();
                for (size_t i = 0; i < ids.size(); ++i)
                    retain_top(top, {scores.tokens[i] - token_norm, i}, beam,
                               [](const auto& a, const auto& b) { return a.log_probability > b.log_probability; });
                extensions.clear();
                for (const auto& token : top) {
                    // A blank cannot stay on the same frame.
                    for (unsigned d = ids[token.index] == 0; d < scores.durations.size(); ++d) {
                        const float cumulative =
                            base.score + token.log_probability + (scores.durations[d] - duration_norm);
                        retain_top(extensions, {cumulative, token, d}, beam,
                                   [](const auto& a, const auto& b) { return higher(a.score, b.score); });
                    }
                }
                for (const auto& next : extensions) {
                    const int32_t id = ids[next.token.index];
                    const size_t destination = frame + next.duration;
                    observe(TdtTransition{frame, round, parent, id, next.duration, destination,
                                          next.token.log_probability, next.score});
                    auto path = base;
                    path.score = next.score;
                    if (id != 0)
                        path.tokens.push_back({id, frame, next.token.log_probability});
                    if (next.duration == 0)
                        add_path(same_frame, std::move(path));
                    else
                        route(destination, std::move(path));
                }
            }
            current = std::move(same_frame);
        }
        for (auto& pending : current)
            route(frame + 1, std::move(pending));
    }
    // Rust max_by retains the last element on an exact tie.
    const auto best = std::max_element(terminal.rbegin(), terminal.rend(),
                                       [](const auto& a, const auto& b) { return higher(b.score, a.score); });
    return best == terminal.rend() ? std::vector<TdtToken>{} : std::move(best->tokens);
}

} // namespace core_tinyasr
