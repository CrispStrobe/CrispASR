// Hosted-only CPU logit capture from an explicitly supplied mel/prefill pair.
// Emits data and dimensions, not a transcript or numerical-parity verdict.
#include "crispasr.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static int parse_int(std::string_view text, bool allow_zero, const char* message) {
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    check(!text.empty() && parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
              value >= (allow_zero ? 0 : 1),
          message);
    return value;
}

static std::vector<whisper_token> parse_tokens(std::string_view text, int n_vocab, int n_text_ctx) {
    std::vector<whisper_token> tokens;
    while (true) {
        const auto comma = text.find(',');
        const auto item = text.substr(0, comma);
        const int token = parse_int(item, true, "prefill IDs must be nonempty comma-separated nonnegative integers");
        check(token < n_vocab, "prefill token outside model vocabulary");
        check(tokens.size() < static_cast<size_t>(n_text_ctx), "prefill exceeds model text context");
        tokens.push_back(static_cast<whisper_token>(token));
        if (comma == std::string_view::npos) {
            return tokens;
        }
        text.remove_prefix(comma + 1);
    }
}

int main(int argc, char** argv) {
    try {
        check(argc == 8 || argc == 9,
              "usage: thewhisper-logit-probe model.bin mel.f32 n_mels n_frames prefill_ids logits.f32 threads "
              "[no-flash-attn]");
        const bool disable_flash_attn = argc == 9;
        check(!disable_flash_attn || std::string_view(argv[8]) == "no-flash-attn", "unknown attention mode");
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "requires IEEE float32");
        const uint32_t endian = 1;
        check(*reinterpret_cast<const unsigned char*>(&endian) == 1, "raw f32 files require a little-endian host");

        const int n_mels = parse_int(argv[3], false, "n_mels must be a positive int");
        const int n_frames = parse_int(argv[4], false, "n_frames must be a positive int");
        const int threads = parse_int(argv[7], false, "threads must be a positive int");
        check(n_frames <= std::numeric_limits<int>::max() / n_mels, "mel dimensions overflow the public API");
        const size_t n_values = static_cast<size_t>(n_mels) * n_frames;
        check(n_values <= static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float),
              "mel byte count exceeds stream range");
        const auto mel_bytes = static_cast<std::streamsize>(n_values * sizeof(float));
        check(std::filesystem::is_regular_file(argv[1]), "model must be an existing regular file");
        check(std::filesystem::is_regular_file(argv[2]), "mel input must be an existing regular file");
        check(!std::filesystem::exists(argv[6]), "output must be a fresh path; refusing to overwrite an artifact");

        std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
        check(bool(input) && input.tellg() == std::streampos(mel_bytes),
              "mel file byte count does not match dimensions");
        std::unique_ptr<whisper_context_params, decltype(&whisper_free_context_params)> params(
            whisper_context_default_params_by_ref(), whisper_free_context_params);
        check(bool(params), "context params allocation failed");
        params->use_gpu = false;
        if (disable_flash_attn) {
            params->flash_attn = false;
        }
        std::unique_ptr<whisper_context, decltype(&whisper_free)> context(
            whisper_init_from_file_with_params_by_ref(argv[1], params.get()), whisper_free);
        check(bool(context), "model initialization failed");
        const int n_vocab = whisper_n_vocab(context.get());
        const int n_text_ctx = whisper_n_text_ctx(context.get());
        const int n_audio_ctx = whisper_model_n_audio_ctx(context.get());
        check(n_vocab > 0 && n_text_ctx > 0 && n_audio_ctx > 0 && n_audio_ctx <= std::numeric_limits<int>::max() / 2,
              "model reports invalid context or vocabulary dimensions");
        check(n_mels == whisper_model_n_mels(context.get()), "mel bands differ from the loaded model");
        check(n_frames <= 2 * n_audio_ctx, "mel input exceeds one encoder context and would be truncated");
        const auto tokens = parse_tokens(argv[5], n_vocab, n_text_ctx);
        check(tokens.size() <= std::numeric_limits<size_t>::max() / static_cast<size_t>(n_vocab),
              "logit row offset overflows");

        // Validate against the loaded model before allocating the input vector.
        input.seekg(0);
        std::vector<float> mel(n_values);
        input.read(reinterpret_cast<char*>(mel.data()), mel_bytes);
        check(input.gcount() == mel_bytes && bool(input), "mel input read failed");
        check(input.peek() == std::char_traits<char>::eof(), "mel file contains unexpected trailing bytes");
        for (const float value : mel) {
            check(std::isfinite(value), "mel input contains a nonfinite value");
        }

        // Input is contiguous [n_mels, n_frames], matching whisper_set_mel.
        check(whisper_set_mel(context.get(), mel.data(), n_frames, n_mels) == 0, "whisper_set_mel failed");
        check(whisper_encode(context.get(), 0, threads) == 0, "whisper_encode failed");
        check(whisper_decode(context.get(), tokens.data(), static_cast<int>(tokens.size()), 0, threads) == 0,
              "whisper_decode failed");
        const float* logits = whisper_get_logits(context.get());
        check(logits != nullptr, "whisper_get_logits returned null");
        // The header promises n_tokens rows. Decode's legacy batch requests
        // only the last row, while its internal vector retains all row slots.
        const float* last = logits + (tokens.size() - 1) * static_cast<size_t>(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            check(std::isfinite(last[i]), "last-row logits contain a nonfinite value");
        }
        check(static_cast<size_t>(n_vocab) <=
                  static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float),
              "logit byte count exceeds stream range");
        const auto logits_bytes = static_cast<std::streamsize>(static_cast<size_t>(n_vocab) * sizeof(float));
        std::ofstream output(argv[6], std::ios::binary | std::ios::trunc);
        check(bool(output), "cannot create logits output");
        output.write(reinterpret_cast<const char*>(last), logits_bytes);
        output.flush();
        check(bool(output), "logits output write failed");
        output.close();
        check(bool(output), "logits output close failed");
        check(std::filesystem::file_size(argv[6]) == static_cast<uintmax_t>(logits_bytes),
              "logits output has an unexpected byte count");
        std::cout << "{\"n_vocab\":" << n_vocab << ",\"n_tokens\":" << tokens.size() << ",\"n_mels\":" << n_mels
                  << ",\"n_frames\":" << n_frames << ",\"mel_bytes\":" << mel_bytes
                  << ",\"logits_bytes\":" << logits_bytes << ",\"threads\":" << threads
                  << ",\"flash_attn\":" << (params->flash_attn ? "true" : "false") << "}\n"
                  << std::flush;
        check(bool(std::cout), "metadata output failed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "thewhisper-logit-probe: " << error.what() << '\n';
        return 1;
    }
}
