// One process per configuration. Report the main scheduler and decoder K/V
// separately from Linux RSS. Include the selected implementation for private
// buffer inspection. Neither the model nor the runtime ABI needs test hooks.
#include "cohere_v2.cpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

namespace {

size_t buffer_bytes(ggml_backend_buffer_t buffer) {
    return buffer ? ggml_backend_buffer_get_size(buffer) : 0;
}

long rss_kib(const char* key) {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind(key, 0) == 0) {
            long kib = 0;
            if (std::istringstream(line.substr(std::strlen(key))) >> kib)
                return kib;
        }
    }
    return -1;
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
    const long load_peak = rss_kib("VmHWM:");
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
        std::cout << i++ << ',' << seconds << ',' << std::chrono::duration<double, std::milli>(elapsed).count()
                  << ',' << tokens << ',' << words << ',' << arena << ',' << buffer_bytes(ctx->kv_buf) << ','
                  << buffer_bytes(ctx->cross_buf) << ',' << buffer_bytes(ctx->bt.buf) << ',' << rss_kib("VmRSS:")
                  << ',' << load_peak << ',' << rss_kib("VmHWM:") << ',' << hp.max_clip_s << ',' << ctx->batch
                  << ',' << count << std::endl;
    }
    outputs.close();
    return outputs ? 0 : 1;
}
