// pokka-ja-sudachi-dump -- one JSON line per input line: SudachiPy-equivalent mode C tokenization (surface,
// reading_form) and the normalized input, for the parity check against SudachiPy itself
// (tools/pokka_ja_parity.py --sudachi).
//   pokka-ja-sudachi-dump <sudachi dir: system.dic char.def unk.def rewrite.def> <lines.txt>
#include "pokka_ja_sudachi.h"

#include "../examples/json.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <sudachi dir> <lines.txt>\n", argv[0]);
        return 2;
    }
    pokka_ja::Sudachi s;
    std::string err;
    if (!s.load(argv[1], &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::ifstream in(argv[2]);
    std::string line;
    while (std::getline(in, line)) {
        nlohmann::json j;
        j["text"] = line;
        try {
            j["norm"] = s.normalize(line);
            nlohmann::json m = nlohmann::json::array();
            for (const auto& x : s.tokenize(line))
                m.push_back({x.surface, x.reading});
            j["morphs"] = m;
        } catch (const std::exception& e) {
            j["error"] = e.what();
        }
        std::cout << j.dump() << "\n";
    }
    return 0;
}
