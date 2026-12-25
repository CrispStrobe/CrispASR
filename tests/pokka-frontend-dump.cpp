// pokka-frontend-dump.cpp -- print the C++ Pokka frontend's output for a corpus, one JSON object per line:
//   {"i": <line index>, "norm": "<normalize()>", "ids": [<encode()>], "chunks": [[text, paragraph_end], ...]}
// Used by tools/pokka_frontend_parity.py (token-id parity vs pokka._native) and the live parity test.
//
//   pokka-frontend-dump <pokka.gguf | frontend-only.gguf> <corpus.txt> [--variety en-US|en-GB|en-AU|none]
//                       [--chunks] [--lang en]

#include "pokka_frontend.h"
#ifdef POKKA_HAVE_JA
#include "pokka_ja.h"
#endif

#include "../examples/json.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <gguf> <corpus.txt> [--variety V|none] [--chunks] [--lang L] [--ja-dict DIR] "
                     "[--ja-sudachi DIR]\n",
                     argv[0]);
        return 2;
    }
    std::string variety, lang = "en", ja_dict, ja_sudachi;
    bool chunks = false;
    for (int i = 3; i < argc; i++) {
        if (!std::strcmp(argv[i], "--variety") && i + 1 < argc) {
            variety = argv[++i];
            if (variety == "none") {
                variety.clear();
            }
        } else if (!std::strcmp(argv[i], "--lang") && i + 1 < argc) {
            lang = argv[++i];
        } else if (!std::strcmp(argv[i], "--ja-dict") && i + 1 < argc) {
            ja_dict = argv[++i];
        } else if (!std::strcmp(argv[i], "--ja-sudachi") && i + 1 < argc) {
            ja_sudachi = argv[++i];
        } else if (!std::strcmp(argv[i], "--chunks")) {
            chunks = true;
        }
    }
    pokka_fe::Frontend fe;
    std::string err;
    if (!fe.load_gguf(argv[1], &err)) {
        std::fprintf(stderr, "pokka-frontend-dump: %s\n", err.c_str());
        return 1;
    }
#ifdef POKKA_HAVE_JA
    pokka_ja::Analyzer ja;
    if (!ja_dict.empty()) {
        if (!ja.load(ja_dict, &err) || (!ja_sudachi.empty() && !ja.load_sudachi(ja_sudachi, &err))) {
            std::fprintf(stderr, "pokka-frontend-dump: %s\n", err.c_str());
            return 1;
        }
        fe.set_japanese_reader([&ja](const std::string& span) { return ja.tokens(span); });
    }
#endif
    std::ifstream in(argv[2]);
    if (!in) {
        std::fprintf(stderr, "pokka-frontend-dump: cannot open %s\n", argv[2]);
        return 1;
    }
    std::string line;
    int idx = 0;
    while (std::getline(in, line)) {
        // corpus lines may encode paragraph breaks as a literal "\n" escape
        std::string text;
        for (size_t k = 0; k < line.size(); k++) {
            if (line[k] == '\\' && k + 1 < line.size() && line[k + 1] == 'n') {
                text.push_back('\n');
                k++;
            } else {
                text.push_back(line[k]);
            }
        }
        nlohmann::json j;
        j["i"] = idx++;
        try {
            j["norm"] = fe.normalize(lang, text, variety);
            j["ids"] = fe.encode(lang, text, variety);
            if (chunks) {
                nlohmann::json cj = nlohmann::json::array();
                for (const auto& c : fe.split_text_for_tts(text, lang, variety, pokka_fe::default_max_tokens(lang))) {
                    cj.push_back({c.first, c.second});
                }
                j["chunks"] = cj;
            }
        } catch (const std::exception& e) {
            j["error"] = e.what();
        }
        std::cout << j.dump() << "\n";
    }
    return 0;
}
