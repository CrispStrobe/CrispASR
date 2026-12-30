#include "nemotron_fa_tokenizer.h"

#include <map>

namespace {

class fake_tokenizer final : public nemotron_fa::unit_tokenizer {
public:
    std::map<std::string, std::vector<int>> model = {
        {"one", {1, 4}},           {"two", {5}},        {"one two", {1, 4, 5}},
        {"one one", {1, 4, 1, 4}}, {"only-space", {1}}, {"unknown", {0}},
        {"invalid", {8}},          {"negative", {-1}},  {"empty", {}},
    };

    int piece_count() const override { return 8; }
    int unknown_id() const override { return 0; }
    int spacing_id() const override { return 1; }
    bool encode(const std::string& text, std::vector<int>& ids) const override {
        auto it = model.find(text);
        if (it == model.end())
            return false;
        ids = it->second;
        return true;
    }
};

bool mock_clean(const std::string& text, std::string& cleaned, std::string& error) {
    if (text == "BAD") {
        error = "invalid unit";
        return false;
    }
    cleaned = text == "ONE!" ? "one" : text;
    return !cleaned.empty();
}

} // namespace

int main() {
    using namespace nemotron_fa;
    fake_tokenizer model;
    tokenized_units output;
    std::string error;
    const std::vector<std::string> units = {"ONE!", "two"};
    if (!tokenize_units(model, mock_clean, units, output, error) || !error.empty() || output.blank != 8 ||
        output.ids != std::vector<int>({1, 4, 5}) || output.cleaned != std::vector<std::string>({"one", "two"}) ||
        output.cuts.size() != 2 || output.cuts[0].begin != 0 || output.cuts[0].end != 2 ||
        output.cuts[0].first_content != 1 || output.cuts[1].begin != 2 || output.cuts[1].end != 3 ||
        output.cuts[1].first_content != 2 || units[0] != "ONE!")
        return 1;
    if (!tokenize_units(model, mock_clean, {"one", "one"}, output, error) ||
        output.ids != std::vector<int>({1, 4, 1, 4}) || output.cuts[1].first_content != 3)
        return 2;
    const std::vector<std::vector<std::string>> failures = {
        {},          {""},         {"one", "BAD"}, {"only-space"},     {"unknown"},
        {"invalid"}, {"negative"}, {"empty"},      {"one", "missing"}, {"one", "two", "one"}};
    for (const auto& words : failures) {
        output.ids = {99};
        if (tokenize_units(model, mock_clean, words, output, error) || error.empty() || !output.ids.empty() ||
            !output.cuts.empty() || !output.cleaned.empty() || output.blank != -1)
            return 3;
    }
    model.model["one two"] = {1, 4, 1, 5};
    if (tokenize_units(model, mock_clean, units, output, error) || error.find("mismatch") == std::string::npos)
        return 4;
    model.model["many"] = std::vector<int>(4001, 4);
    if (tokenize_units(model, mock_clean, {"many"}, output, error) ||
        tokenize_units(model, mock_clean, {std::string(1024 * 1024 + 1, 'a')}, output, error) ||
        tokenize_units(model, mock_clean, std::vector<std::string>(4001, "two"), output, error))
        return 5;
    return 0;
}
