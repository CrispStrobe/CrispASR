// One process per configuration. Report the main scheduler and decoder K/V
// separately from Linux RSS. Include the selected implementation for private
// buffer inspection. Neither the model nor the runtime ABI needs test hooks.
#include "core/gpu_backend_pref.h"

// The base build compiles an older cohere_v2.cpp with the headers of this tree. Before #782 this function took no
// thread count, and a CPU backend from it had ggml's 4 threads.
inline ggml_backend_t crispasr_init_gpu_backend() {
    return crispasr_init_gpu_backend(4);
}

#include "cohere_v2.cpp"
#include "core/ggml_cpu_backend.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

namespace {

size_t buffer_bytes(ggml_backend_buffer_t buffer) {
    return buffer ? ggml_backend_buffer_get_size(buffer) : 0;
}

struct rss_reading {
    long current_kib = -1;
    long peak_kib = -1;
};

// One /proc snapshot. A worker can release pages between two separate reads,
// so comparing a previous VmRSS against a later VmHWM can fail spuriously.
rss_reading read_rss() {
    std::ifstream status("/proc/self/status");
    rss_reading rss;
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0)
            std::istringstream(line.substr(6)) >> rss.current_kib;
        if (line.rfind("VmHWM:", 0) == 0)
            std::istringstream(line.substr(6)) >> rss.peak_kib;
        if (rss.current_kib > 0 && rss.peak_kib > 0)
            break;
    }
    return rss;
}

// Linux clear_refs value 5 starts a new VmHWM interval at current RSS.
// Save the previous peak first. Loading and repacking can dwarf inference.
bool start_interval() {
    std::ofstream reset("/proc/self/clear_refs");
    reset << "5\n";
    reset.close();
    return reset.good();
}

// Exact output comparison includes each token's score and all returned times.
void save_output(std::ostream& out, const cohere_v2_result& r) {
    out << std::quoted(r.text) << ' ' << r.n_tokens << ' ' << r.n_words << std::hexfloat;
    for (int i = 0; i < r.n_tokens; ++i)
        out << ' ' << r.tokens[i] << ' ' << r.token_logprobs[i];
    for (int i = 0; i < r.n_words; ++i)
        out << ' ' << std::quoted(r.words[i].text) << ' ' << r.words[i].t0 << ' ' << r.words[i].t1;
    out << '\n';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " model.gguf audio.f32le outputs.txt\n";
        return 2;
    }
    constexpr int sr = 16000;
    std::vector<float> pcm(264 * sr);
    std::ifstream audio(argv[2], std::ios::binary);
    std::ofstream outputs(argv[3]);
    if (!outputs || !audio.read(reinterpret_cast<char*>(pcm.data()), pcm.size() * sizeof(float)))
        return 2;
    auto params = cohere_v2_context_default_params();
    params.n_threads = 4;
    params.word_timestamps = true;
    params.use_gpu = false;
    std::unique_ptr<cohere_v2_context, decltype(&cohere_v2_free)> ctx(cohere_v2_init_from_file(argv[1], params),
                                                                    cohere_v2_free);
    if (!ctx || !core_cpu_backend::is_cpu(ctx->backend))
        return 1;
    const auto& hp = ctx->m.hp;
    const long load_peak = read_rss().peak_kib;
    std::cout << "step,seconds,ms,tokens,words,scheduler,self_kv,cross_kv,batch,rss_kib,load_peak_kib,"
                 "call_peak_kib,window,batch_limit,chunks\n";
    // At the default window, 44 s tests two uneven chunks and 264 s fills
    // all eight slots. Keep the same model context through the short replays.
    std::vector<int> lengths = {6, 44, 264};
    lengths.insert(lengths.end(), 20, 6);
    int i = 0;
    for (int seconds : lengths) {
        const auto count = chunks(pcm.data(), seconds * sr, sr, hp.max_clip_s, hp.chunk_search_s).size();
        if (!start_interval()) {
            std::cerr << "cannot reset this process's RSS high-water mark\n";
            return 1;
        }
        const auto start = std::chrono::steady_clock::now();
        std::unique_ptr<cohere_v2_result, decltype(&cohere_v2_result_free)> result(
            cohere_v2_transcribe_ex(ctx.get(), pcm.data(), seconds * sr, "en", "verbatim"), cohere_v2_result_free);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (!result || !result->text || !*result->text || result->n_tokens < 1 || result->n_words < 1 ||
            result->align_error) {
            std::cerr << "missing transcription or alignment on call " << i << '\n';
            return 1;
        }
        save_output(outputs, *result);
        const int tokens = result->n_tokens, words = result->n_words;
        result.reset();
        const size_t arena = ctx->sched ? ggml_backend_sched_get_buffer_size(ctx->sched, ctx->backend) : 0;
        const auto rss = read_rss();
        std::cout << i++ << ',' << seconds << ',' << std::chrono::duration<double, std::milli>(elapsed).count()
                  << ',' << tokens << ',' << words << ',' << arena << ',' << buffer_bytes(ctx->kv_buf) << ','
                  << buffer_bytes(ctx->cross_buf) << ',' << buffer_bytes(ctx->bt.buf) << ',' << rss.current_kib
                  << ',' << load_peak << ',' << rss.peak_kib << ',' << hp.max_clip_s << ',' << ctx->batch
                  << ',' << count << std::endl;
    }
    outputs.close();
    return outputs ? 0 : 1;
}
