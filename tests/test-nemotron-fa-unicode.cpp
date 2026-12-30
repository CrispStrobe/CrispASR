#include "nemotron_fa_unicode.h"

#include <algorithm>
#include <iostream>
#include <utility>
#include <vector>

namespace {

int stream_units() {
    std::string hex, input, output, error;
    static constexpr char alphabet[] = "0123456789abcdef";
    while (std::getline(std::cin, hex)) {
        input.clear();
        if (hex.size() % 2 || hex.size() > 2 * 1024 * 1024)
            return 4;
        for (size_t i = 0; i < hex.size(); i += 2) {
            const auto* hi = std::find(alphabet, alphabet + 16, hex[i]);
            const auto* lo = std::find(alphabet, alphabet + 16, hex[i + 1]);
            if (hi == alphabet + 16 || lo == alphabet + 16)
                return 5;
            input.push_back(char((hi - alphabet) * 16 + (lo - alphabet)));
        }
        if (!nemotron_fa::clean_unit_unicode(input, output, error)) {
            std::cout << "-\n";
            continue;
        }
        for (unsigned char c : output)
            std::cout << alphabet[c >> 4] << alphabet[c & 15];
        std::cout << '\n';
    }
    return std::cin.eof() ? 0 : 6;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--stream")
        return stream_units();
    if (argc != 1)
        return 7;
    using nemotron_fa::clean_unit_unicode;
    const std::vector<std::pair<std::string, std::string>> examples = {
        {"And!", "And"},
        {"\xe2\x80\x98"
         "don\xe2\x80\x99t"
         "\xe2\x80\x99",
         "don't"},
        {"---wow---", "wow"},
        {u8"自然主義者、", u8"自然主義者"},
        {u8"ﾗﾃﾝ語", u8"ラテン語"},
        {u8"ＡＢＣ１２３", "ABC123"},
        {"Cafe\xcc\x81", "Caf\xc3\xa9"},
        {"\xef\xac\x83", "ffi"},
        {"\xe2\x85\xa2", "III"},
        {"a\xf0\x9f\x98\x81"
         "b",
         "ab"},
        {"a\xcc\x81", "\xc3\xa1"},
        {"\xc2\xa8", "\xcc\x88"}, // NFKC space + combining diaeresis: trim the space.
        {"\xc2\xbd", "12"},       // NFKC 1 + fraction slash + 2, filter slash.
        {std::string("a\0b", 3), "ab"},
    };
    std::string actual, error;
    for (const auto& example : examples) {
        if (!clean_unit_unicode(example.first, actual, error) || actual != example.second || !error.empty())
            return 1;
    }
    const std::vector<std::string> rejected = {
        "",
        "-",
        u8"。、",
        "a b",
        "a\tb",
        " a",
        "a\x1c"
        "b",
        "a\xc2\xa0"
        "b",
        "\xff",
        "\xed\xa0\x80",
        "\xef\xb7\xba", // U+FDFA NFKC expands to multiple words.
    };
    for (const auto& text : rejected) {
        actual = "previous";
        if (clean_unit_unicode(text, actual, error) || !actual.empty() || error.empty())
            return 2;
    }
    if (nemotron_fa::tokenizer_unicode_version().empty())
        return 3;
    return 0;
}
