#include "core/tinyasr_tdt_search.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

namespace {
using namespace core_tinyasr;

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class T> T read(std::istream& source) {
    T value{};
    if (!(source >> value))
        throw std::runtime_error("invalid or missing TDT trace value");
    return value;
}

void replay(const std::string& path) {
    std::ifstream input(path);
    require(read<std::string>(input) == "TDT1", "invalid TDT capture format");
    const auto frames = read<size_t>(input);
    const auto beam = read<size_t>(input);
    const auto vocabulary = read<size_t>(input);
    require(frames > 0 && frames <= 4096 && (beam == 1 || beam == 4) && vocabulary > 0 && vocabulary <= 3104,
            "invalid TDT capture dimensions");
    require(read<char>(input) == 'I', "missing allowed token IDs");
    std::vector<int32_t> ids(vocabulary);
    for (auto& id : ids)
        id = read<int32_t>(input);

    size_t scored = 0;
    size_t transitions = 0;
    size_t blank_steps = 0;
    size_t zero_steps = 0;
    float largest_logp_difference = 0;
    float largest_score_difference = 0;
    const auto score = [&](size_t frame, const std::vector<TdtToken>& history) {
        const auto row = std::to_string(++scored);
        require(read<char>(input) == 'S' && read<size_t>(input) == frame && read<size_t>(input) == history.size(),
                "different frame or prefix length at score row " + row);
        for (const auto& tok : history)
            require(read<int32_t>(input) == tok.id, "different prefix token at score row " + row);
        TdtScores scores{std::vector<float>(vocabulary), {}};
        for (auto& value : scores.tokens)
            value = read<float>(input);
        for (auto& value : scores.durations)
            value = read<float>(input);
        return scores;
    };
    const auto advance = [&](const TdtTransition& step) {
        const auto row = std::to_string(++transitions);
        require(read<char>(input) == 'E' && read<size_t>(input) == step.frame && read<size_t>(input) == step.round &&
                    read<size_t>(input) == step.parent && read<int32_t>(input) == step.token &&
                    read<unsigned>(input) == step.duration && read<size_t>(input) == step.destination,
                "different frame, token, or duration at transition " + row);
        const float token_delta = std::abs(step.token_log_probability - read<float>(input));
        const float score_delta = std::abs(step.score - read<float>(input));
        require(token_delta <= 2e-5f && score_delta <= 2e-4f, "different probability at transition " + row);
        largest_logp_difference = std::max(largest_logp_difference, token_delta);
        largest_score_difference = std::max(largest_score_difference, score_delta);
        blank_steps += step.token == 0;
        zero_steps += step.duration == 0;
    };
    const auto words = tdt_search(frames, ids, beam, score, advance);
    require(read<char>(input) == 'W' && read<size_t>(input) == words.size() && !words.empty(),
            "different or empty selected token history");
    for (const auto& token : words) {
        require(read<char>(input) == 'W' && read<int32_t>(input) == token.id && read<size_t>(input) == token.frame &&
                    std::abs(read<float>(input) - token.log_probability) <= 2e-5f,
                "different final token, timestamp, or probability");
    }
    require((input >> std::ws).eof(), "unexpected data after the selected token history");
    std::cout << "PASS beam=" << beam << " frames=" << frames << " scored_prefixes=" << scored
              << " transitions=" << transitions << " blank_steps=" << blank_steps << " zero_steps=" << zero_steps
              << " final_tokens=" << words.size() << " max_token_logp_delta=" << largest_logp_difference
              << " max_score_delta=" << largest_score_difference << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: tinyasr-tdt-search-diff beam-1.tsv beam-4.tsv");
        replay(argv[1]);
        replay(argv[2]);
    } catch (const std::exception& error) {
        std::cerr << "TinyASR search trace: " << error.what() << '\n';
        return 1;
    }
}
