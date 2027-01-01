#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace voice {
using Values = std::vector<float>;
using Shape = std::vector<size_t>;
using std::string;

struct Tensor {
    Shape shape;
    Values data;
};

inline void require(bool valid, const string &message) {
    if (!valid) throw std::runtime_error(message);
}

class Model {
    std::unordered_map<string, Tensor> tensors;

    static uint32_t read32(std::istream &in) {
        unsigned char bytes[4];
        in.read(reinterpret_cast<char *>(bytes), 4);
        return uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 |
               uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
    }

public:
    explicit Model(const string &path) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        require(bool(in), "Cannot open model " + path);
        auto end = in.tellg();
        in.exceptions(std::ios::badbit | std::ios::failbit);
        in.seekg(0);
        char magic[8];
        in.read(magic, 8);
        require(std::memcmp(magic, "CFVOICE1", 8) == 0, "Invalid model header");
        auto count = read32(in);
        require(count <= 65536, "Invalid tensor count");
        for (uint32_t t = 0; t < count; ++t) {
            auto length = read32(in);
            require(length && length <= 1024, "Invalid tensor name length");
            string name(length, '\0');
            in.read(name.data(), length);
            auto it = tensors.try_emplace(name);
            require(it.second, "Duplicate tensor " + name);
            auto &tensor = it.first->second;
            auto rank = read32(in);
            require(rank <= 8, "Invalid rank for " + name);
            size_t elements = 1;
            for (uint32_t i = 0; i < rank; ++i) {
                size_t d = read32(in);
                require(d && elements <= (size_t(1) << 28) / d, "Invalid size for " + name);
                elements *= d;
                tensor.shape.push_back(d);
            }
            require(end - in.tellg() >= std::streamoff(elements * 4), "Truncated tensor " + name);
            tensor.data.resize(elements);
            uint32_t one = 1;
            if (*reinterpret_cast<const unsigned char *>(&one) == 1) {
                in.read(reinterpret_cast<char *>(tensor.data.data()), elements * 4);
            } else {
                for (auto &x : tensor.data) {
                    auto bits = read32(in);
                    std::memcpy(&x, &bits, 4);
                }
            }
        }
        require(in.tellg() == end, "Trailing model data");
    }

    const Tensor &get(const string &name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor " + name);
        return it->second;
    }

    const Values &operator()(const string &name, const Shape &shape) const {
        const auto &tensor = get(name);
        require(tensor.shape == shape, "Unexpected shape for " + name);
        return tensor.data;
    }
};

// All intermediate activations are stored as contiguous rows, one per time step.
struct Sequence {
    size_t frames, channels;
    Values data;
    Sequence(size_t rows, size_t width) : frames(rows), channels(width), data(rows * width) {}
    float *operator[](size_t i) { return data.data() + i * channels; }
    const float *operator[](size_t i) const { return data.data() + i * channels; }
};

inline void add_scaled(float *dst, const float *src, float scale, size_t width) {
    for (size_t i = 0; i < width; ++i) dst[i] += scale * src[i];
}

// Pack output channels together so the inner loop is vectorizable on CPU.
inline Sequence convolution(const Model &m, const string &name, const Sequence &x,
                            size_t outputs, size_t kernel = 1, size_t dilation = 1) {
    const auto inputs = x.channels;
    const auto &w = m(name + "_W", kernel == 1 ? Shape{outputs, inputs} : Shape{outputs, inputs, kernel});
    const auto &b = m(name + "_B", {outputs});
    Values packed(w.size());
    for (size_t o = 0; o < outputs; ++o)
        for (size_t i = 0; i < inputs; ++i)
            for (size_t k = 0; k < kernel; ++k)
                packed[(k * inputs + i) * outputs + o] = w[(o * inputs + i) * kernel + k];

    Sequence y(x.frames, outputs);
    for (size_t t = 0; t < x.frames; ++t) {
        float *row = y[t];
        std::copy(b.begin(), b.end(), row);
        for (size_t k = 0; k < kernel; ++k) {
            size_t src = t + k * dilation - (kernel / 2) * dilation;
            if (src >= x.frames) continue; // includes left padding via unsigned wraparound
            const float *weights = packed.data() + k * inputs * outputs;
            for (size_t i = 0; i < inputs; ++i)
                add_scaled(row, weights + i * outputs, x[src][i], outputs);
        }
    }
    return y;
}

inline void silu(Sequence &x) {
    for (auto &v : x.data) v /= 1.0f + std::exp(-v);
}
} // namespace voice
