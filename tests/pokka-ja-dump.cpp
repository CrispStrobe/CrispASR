// pokka-ja-dump: one Japanese span per input line -> one JSON line with the stages tools/pokka_ja_parity.py compares
// against the pyopenjtalk-plus oracle: {"span", "mecab", "v_njd", "v_labels", "v_tokens"[, "f_njd", "f_labels",
// "f_tokens"]} ("v" = use_vanilla, "f" = full post-processing; the f stages are emitted once ported).
//   pokka-ja-dump <open_jtalk dictionary dir> <spans.txt> [--full] [--sudachi <dir>]
#include "pokka_ja.h"

#include "../examples/json.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

static nlohmann::json njd(const std::vector<pokka_ja::Feature>& fs) {
    nlohmann::json a = nlohmann::json::array();
    for (const auto& f : fs)
        a.push_back({f.string, f.pos, f.pos_group1, f.pos_group2, f.pos_group3, f.ctype, f.cform, f.orig, f.read,
                     f.pron, f.acc, f.mora_size, f.chain_rule, f.chain_flag});
    return a;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <dict dir> <spans.txt> [--full] [--sudachi <dir>]\n", argv[0]);
        return 2;
    }
    bool full = false;
    const char* sudachi = nullptr;
    for (int i = 3; i < argc; i++) {
        if (!std::strcmp(argv[i], "--full"))
            full = true;
        else if (!std::strcmp(argv[i], "--sudachi") && i + 1 < argc)
            sudachi = argv[++i];
    }
    pokka_ja::Analyzer a;
    std::string err;
    if (!a.load(argv[1], &err) || (sudachi && !a.load_sudachi(sudachi, &err))) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    if (full) {
        std::string un;
        for (const auto& u : pokka_ja::unported_passes())
            un += (un.empty() ? "" : ",") + u;
        std::fprintf(stderr, "pokka-ja-dump: unported (identity) passes: %s\n", un.empty() ? "none" : un.c_str());
    }
    std::ifstream in(argv[2]);
    std::string span;
    while (std::getline(in, span)) {
        nlohmann::json j;
        j["span"] = span;
        try {
            j["mecab"] = a.run_mecab(span);
            const auto v = a.run_frontend(span, true);
            j["v_njd"] = njd(v);
            j["v_labels"] = a.make_label(v);
            j["v_tokens"] = a.tokens(span, true);
            if (full) {
                const auto f = a.run_frontend(span, false);
                j["f_njd"] = njd(f);
                j["f_labels"] = a.make_label(f);
                j["f_tokens"] = a.tokens(span, false);
            }
        } catch (const std::exception& e) {
            j["error"] = e.what();
        }
        std::cout << j.dump() << "\n";
    }
    return 0;
}
