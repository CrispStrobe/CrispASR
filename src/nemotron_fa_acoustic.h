#pragma once

#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace nemotron_fa {

constexpr int acoustic_width = 1280;
constexpr int acoustic_vocab = 23863;

// Internal CPU numerical reference interface. All views are contiguous F32
// in the original PyTorch order; weights remain owned by the provider.
// A provider may implement linear with an optimized native matrix kernel.
class acoustic_weights {
public:
    virtual ~acoustic_weights() = default;
    virtual const float* get(const std::string& name, std::initializer_list<int> shape) const = 0;
    virtual bool linear(const std::string& name, const std::vector<float>& input, int rows, int in, int out, bool bias,
                        bool pointwise, std::vector<float>& output) const;
};

// Every callback observes a complete, time-major [rows, width] tensor before
// it is reused. Window index is local to the encoder or adapter respectively.
using acoustic_observer = std::function<void(const std::string&, int, int, int, const std::vector<float>&)>;

struct acoustic_output {
    int encoder_frames = 0;
    // Full, untrimmed projection input (like Original).
    int hidden_frames = 0;
    // Cropped to the input sample grid.
    int ctc_frames = 0;
    std::vector<float> hidden;
    std::vector<float> log_probs;
};

struct ctc_window {
    int left, right, core_begin, core_end;
};
std::vector<ctc_window> acoustic_ctc_windows(int encoder_frames);

// Plain-text, unquantized Original base only; not a full Ultra V2 aligner.
// The frontend currently supports 0.01–120 s audio at 16 kHz.
bool acoustic_forward(const acoustic_weights& weights, const std::vector<float>& audio, acoustic_output& output,
                      std::string& error, const acoustic_observer& observe = {}, int threads = 1);

namespace acoustic_detail {
// Exposed internally for small deterministic controls exercising the same
// implementation as the 32 encoder / two timestamp-adapter blocks.
struct transformer_config {
    int width, heads, inner, layers;
};
bool transformer(const acoustic_weights& weights, const std::string& prefix, transformer_config config,
                 std::vector<float>& x, int rows, int window, const acoustic_observer& observe, int threads,
                 std::string& error);
bool upsample(const acoustic_weights& weights, const std::vector<float>& x, int rows, int width,
              std::vector<float>& output, int threads);
bool log_softmax(std::vector<float>& x, int rows, int width);
} // namespace acoustic_detail
} // namespace nemotron_fa
