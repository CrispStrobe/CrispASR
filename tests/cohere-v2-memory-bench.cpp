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
    std::vector<float> pcm(44 * sr);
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
    std::cout << "step,seconds,ms,tokens,words,scheduler,self_kv,cross_kv,batch,rss_kib,peak_kib,window,batch_limit\n";
    // The first short call warms the model. A long call exercises multiple slots,
    // followed by five identical short calls in the same context.
    const int lengths[] = {6, 44, 6, 6, 6, 6, 6};
    int i = 0;
    for (int seconds : lengths) {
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
                  << ',' << rss_kib("VmHWM:") << ',' << ctx->m.hp.max_clip_s << ',' << ctx->batch << std::endl;
    }
    outputs.close();
    return outputs ? 0 : 1;
}
