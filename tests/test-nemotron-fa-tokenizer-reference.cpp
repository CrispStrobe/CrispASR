#include "nemotron_fa_tokenizer_gguf.h"
#include "nemotron_fa_unicode.h"

#include <fstream>
#include <iostream>

namespace {

int nibble(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return -1;
}

bool unhex(const std::string& hex, std::string& text) {
    text.clear();
    if (hex.size() % 2 || hex.size() > 2 * 1024 * 1024)
        return false;
    for (size_t i = 0; i < hex.size(); i += 2) {
        const int hi = nibble(hex[i]), lo = nibble(hex[i + 1]);
        if (hi < 0 || lo < 0)
            return false;
        text.push_back(char((hi << 4) | lo));
    }
    return true;
}

std::string hex(const std::string& text) {
    static constexpr char alphabet[] = "0123456789abcdef";
    std::string output;
    for (unsigned char c : text) {
        output.push_back(alphabet[c >> 4]);
        output.push_back(alphabet[c & 15]);
    }
    return output;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4)
        return 1;
    std::ifstream input(argv[2], std::ios::binary);
    if (!input)
        return 2;
    std::string line, unit, error;
    std::vector<std::string> units;
    size_t bytes = 0;
    while (std::getline(input, line)) {
        if (units.size() >= 4000 || !unhex(line, unit) || unit.size() > 1024 * 1024 - bytes)
            return 3;
        bytes += unit.size();
        units.push_back(unit);
    }
    if (!input.eof())
        return 4;
    nemotron_fa::gguf_unit_tokenizer model;
    if (!model.load(argv[1], error)) {
        std::cerr << error << '\n';
        return 5;
    }
    nemotron_fa::tokenized_units result;
    if (!nemotron_fa::tokenize_units(model, nemotron_fa::clean_unit_unicode, units, result, error)) {
        std::cerr << error << '\n';
        return 6;
    }
    std::ofstream output(argv[3], std::ios::binary);
    if (!output)
        return 7;
    output << result.blank << ' ' << result.ids.size() << ' ' << result.cuts.size() << ' '
           << nemotron_fa::tokenizer_unicode_version() << '\n';
    for (int id : result.ids)
        output << id << ' ';
    output << '\n';
    for (size_t i = 0; i < result.cuts.size(); ++i) {
        const auto& c = result.cuts[i];
        output << c.begin << ' ' << c.end << ' ' << c.first_content << ' ' << hex(result.cleaned[i]) << '\n';
    }
    return output ? 0 : 8;
}
