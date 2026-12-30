#include "nemotron_fa_tokenizer.h"

#include <algorithm>
#include <exception>
#include <utility>

namespace nemotron_fa {
namespace {

constexpr size_t max_units = 4000;
constexpr size_t max_tokens = 4000;
constexpr size_t max_text_bytes = 1024 * 1024;

bool valid_ids(const std::vector<int>& ids, int blank, int unknown) {
    return !ids.empty() && std::all_of(ids.begin(), ids.end(), [&](int id) {
        return id >= 0 && id < blank && id != unknown;
    });
}

} // namespace

bool tokenize_units(const unit_tokenizer& model, const unit_cleaner& clean, const std::vector<std::string>& units,
                    tokenized_units& output, std::string& error) {
    output = {};
    error.clear();
    if (!clean || units.empty() || units.size() > max_units) {
        error = "invalid or empty explicit transcript units";
        return false;
    }
    try {
        tokenized_units result;
        result.blank = model.piece_count();
        const int unknown = model.unknown_id();
        const int spacing = model.spacing_id();
        if (result.blank <= 1 || unknown < 0 || unknown >= result.blank || spacing < 0 || spacing >= result.blank ||
            spacing == unknown) {
            error = "invalid tokenizer vocabulary or spacing ID";
            return false;
        }
        size_t input_bytes = 0;
        std::string full;
        for (size_t u = 0; u < units.size(); ++u) {
            const auto& original = units[u];
            if (original.empty() || original.size() > max_text_bytes - input_bytes) {
                error = "empty or oversized transcript";
                return false;
            }
            input_bytes += original.size();
            std::string word;
            if (!clean(original, word, error) || word.empty()) {
                if (error.empty())
                    error = "invalid cleaned transcript unit";
                return false;
            }
            const size_t separator = u ? 1 : 0;
            if (separator > max_text_bytes - full.size() || word.size() > max_text_bytes - full.size() - separator) {
                error = "oversized cleaned transcript";
                return false;
            }
            if (u)
                full.push_back(' ');
            full += word;
            std::vector<int> ids;
            if (!model.encode(word, ids) || !valid_ids(ids, result.blank, unknown) ||
                ids.size() > max_tokens - result.ids.size()) {
                error = "unknown, invalid or excessive SentencePiece tokens";
                return false;
            }
            const auto first = std::find_if(ids.begin(), ids.end(), [&](int id) { return id != spacing; });
            if (first == ids.end()) {
                error = "transcript unit has no content token";
                return false;
            }
            const int begin = int(result.ids.size());
            result.cuts.push_back({begin, begin + int(ids.size()), begin + int(first - ids.begin())});
            result.ids.insert(result.ids.end(), ids.begin(), ids.end());
            result.cleaned.push_back(std::move(word));
        }
        std::vector<int> full_ids;
        if (!model.encode(full, full_ids) || full_ids != result.ids) {
            error = "wordwise/full transcript tokenization mismatch";
            return false;
        }
        output = std::move(result);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

} // namespace nemotron_fa
