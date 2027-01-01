// MIT license; see LICENSE. Optional native CPU evaluation harness for #818.
// Input: model.gguf jobs.json; each job specifies case, pcm (16 kHz float32),
// repair (bool), and optional offset (centiseconds). Not a hosted CI target.
#include "parakeet_orchestrate.h"
#include "json.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
#include <limits>
#include <memory>
#include <stdexcept>
using nlohmann::json;
int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "usage: haas-recovery-probe model.gguf jobs.json\n";
        return 2;
    }
    auto p = parakeet_context_default_params();
    p.n_threads = 4;
    p.use_gpu = false;
    p.verbosity = 0;
    std::unique_ptr<parakeet_context, decltype(&parakeet_free)> ctx(parakeet_init_from_file(argv[1], p), parakeet_free);
    if (!ctx)
        return 3;
    std::ifstream manifest(argv[2]);
    json jobs;
    manifest >> jobs;
    for (auto& job : jobs) {
        std::ifstream f(job["pcm"].get<std::string>(), std::ios::binary | std::ios::ate);
        auto bytes = f.tellg();
        if (bytes <= 0 || bytes % sizeof(float) || bytes / sizeof(float) > std::numeric_limits<int>::max())
            throw std::runtime_error("Missing, empty or invalid float32 PCM input");
        f.seekg(0);
        std::vector<float> pcm((size_t)bytes / sizeof(float));
        if (!f.read((char*)pcm.data(), bytes))
            throw std::runtime_error("Incomplete PCM read");
#ifdef _WIN32
        _putenv_s("CRISPASR_GAP_FILL", job.value("repair", false) ? "1" : "0");
#else
        setenv("CRISPASR_GAP_FILL", job.value("repair", false) ? "1" : "0", 1);
#endif
        parakeet_orchestrate_opts o;
        o.no_prints = false;
        auto start = std::chrono::steady_clock::now();
        auto out = parakeet_transcribe_segments(ctx.get(), pcm.data(), (int)pcm.size(), job.value("offset", int64_t{0}),
                                                true, o);
        json result;
        result["case"] = job["case"];
        result["segments"] = json::array();
        result["text"] = "";
        std::string text;
        for (auto& s : out) {
            json seg = {{"text", s.text}, {"t0", s.t0}, {"t1", s.t1}};
            seg["tokens"] = json::array();
            seg["words"] = json::array();
            text += s.text;
            for (auto& t : s.tokens)
                seg["tokens"].push_back({{"text", t.text}, {"t0", t.t0}, {"t1", t.t1}, {"p", t.p}});
            for (auto& w : s.words)
                seg["words"].push_back({{"text", w.text}, {"t0", w.t0}, {"t1", w.t1}, {"p", w.p}});
            result["segments"].push_back(seg);
        }
        result["text"] = text;
        result["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << result.dump() << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
