// Standalone CPU speech synthesis driver. Build with a C++17 compiler.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "synthesis.h"

namespace {
using std::string;

struct Options {
    string model, output, dump;
    std::vector<int> ids;
};

Options parse(int argc, char **argv) {
    std::vector<string> args;
    for (int i = 1; i < argc; ++i) {
        string arg(argv[i]);
        if (arg.empty() || arg.front() != '@') {
            args.push_back(arg);
            continue;
        }
        std::ifstream response(arg.substr(1));
        if (!response) throw std::runtime_error("Cannot open " + arg.substr(1));
        for (string line; std::getline(response, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) args.push_back(line);
        }
        if (response.bad()) throw std::runtime_error("Failed reading " + arg.substr(1));
    }
    Options opt;
    for (size_t i = 0; i < args.size(); i += 2) {
        const auto &key = args[i];
        if (i + 1 == args.size()) throw std::runtime_error("Missing value for " + key);
        const auto &value = args[i + 1];
        if (key == "--model") opt.model = value;
        else if (key == "--output") opt.output = value;
        else if (key == "--dump") opt.dump = value;
        else if (key == "--ids") {
            std::string_view remaining(value);
            for (;;) {
                auto pos = remaining.find(',');
                auto item = remaining.substr(0, pos);
                int id = 0;
                auto end = item.data() + item.size();
                auto parsed = std::from_chars(item.data(), end, id);
                if (parsed.ec != std::errc{} || parsed.ptr != end || id < 0)
                    throw std::runtime_error("Invalid token ID: " + string(item));
                opt.ids.push_back(id);
                if (pos == std::string_view::npos) break;
                remaining.remove_prefix(pos + 1);
            }
        } else throw std::runtime_error("Unknown flag: " + key);
    }
    if (opt.model.empty() || opt.output.empty() || opt.ids.empty())
        throw std::runtime_error("Usage: voice --model PATH --ids N,N,... --output FILE.wav [--dump PREFIX]");
    return opt;
}

void little(std::ostream &out, uint32_t bits, int count = 4) {
    for (int i = 0; i < count; ++i) {
        out.put(static_cast<char>(bits & 255));
        bits >>= 8;
    }
}

template<class T>
void dump(const string &path, const std::vector<T> &values) {
    static_assert(sizeof(T) == 4);
    std::ofstream out(path, std::ios::binary);
    for (const T &v : values) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        little(out, bits);
    }
    out.close();
    if (!out) throw std::runtime_error("Failed writing " + path);
}

void wav(const string &path, const std::vector<float> &samples) {
    if (samples.size() > (std::numeric_limits<uint32_t>::max() - 36) / 2)
        throw std::runtime_error("Audio exceeds RIFF size limit");
    auto bytes = static_cast<uint32_t>(2 * samples.size());
    std::ofstream out(path, std::ios::binary);
    out.write("RIFF", 4);
    little(out, 36 + bytes);
    out.write("WAVEfmt ", 8);
    little(out, 16);
    little(out, 1, 2);
    little(out, 1, 2);
    little(out, 24000);
    little(out, 48000);
    little(out, 2, 2);
    little(out, 16, 2);
    out.write("data", 4);
    little(out, bytes);
    for (float x : samples) {
        if (!std::isfinite(x)) throw std::runtime_error("Non-finite audio sample");
        auto pcm = std::lround(32768.0f * std::clamp(x, -1.0f, 1.0f));
        little(out, static_cast<uint16_t>(std::min(pcm, 32767L)), 2);
    }
    out.close();
    if (!out) throw std::runtime_error("Failed writing " + path);
}
} // namespace

int main(int argc, char **argv) {
    try {
        Options opt = parse(argc, argv);
        auto result = voice::synthesize(opt.model, opt.ids);
        if (!opt.dump.empty()) {
            dump(opt.dump + ".dur", result.duration);
            dump(opt.dump + ".mel", result.mel);
            dump(opt.dump + ".ctrl", result.controls);
            dump(opt.dump + ".raw", result.samples);
        }
        wav(opt.output, result.samples);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "voice: " << error.what() << '\n';
        return 1;
    }
}
