
#include "scnet.cpp"
#include <cassert>

std::vector<float> exercise(bool blas, int requested, int actual, int projection_padding = -1) {
    constexpr int h = 3, b = 7, t = 5;
    std::array<std::vector<float>, 8> inputs;
    for (int i = 0; i < 8; ++i) {
        const int n = i < 2 ? t*b*4*h : i < 4 ? 4*h*h : 4*h;
        inputs[i].resize(n);
        for (int j = 0; j < n; ++j) inputs[i][j] = i >= 6 ? 0.0f : float((j*7+i*11)%23-11)/50;
    }
    std::array<ggml_tensor, 8> source{};
    ggml_tensor output{};
    std::vector<float> values(t*b*2*h, std::numeric_limits<float>::quiet_NaN());
    output.ne[0] = 2*h;
    output.ne[1] = b;
    output.ne[2] = t;
    output.ne[3] = 1;
    output.data = values.data();
    for (int i = 0; i < 8; ++i) {
        source[i].data = inputs[i].data();
        output.src[i] = &source[i];
    }
    for (int i = 0; i < 2; ++i) {
        source[i].nb[0] = sizeof(float);
        source[i].nb[1] = 4*h*sizeof(float);
        source[i].nb[2] = b*source[i].nb[1];
    }
    std::vector<float> joined;
    if (projection_padding >= 0) {
        const int stride = 8*h + projection_padding;
        joined.resize(t*b*stride, std::numeric_limits<float>::quiet_NaN());
        for (int row = 0; row < t*b; ++row)
            for (int direction = 0; direction < 2; ++direction)
                std::copy_n(inputs[direction].data() + row*4*h, 4*h,
                            joined.data() + row*stride + direction*4*h);
        for (int direction = 0; direction < 2; ++direction) {
            source[direction].data = joined.data() + direction*4*h;
            source[direction].nb[1] = stride*sizeof(float);
            source[direction].nb[2] = b*source[direction].nb[1];
        }
    }
    RecurrentNode node(b, h, requested, blas ? RecurrentMode::cblas : RecurrentMode::portable);
    for (int ith = 0; ith < actual; ++ith) recurrent_compute(&output, ith, actual, &node);
    for (float v : values) assert(std::isfinite(v));
    return values;
}

int main() {
    HParams small, large;
    small.dims = {4,32,64,128};
    large.dims = {4,64,128,256};
    // Exact grids from the two author configurations and pinned SDlayer math.
    // This calls the same production helper used by every encoder layer.
    const std::array<std::array<int,4>,3> small_borders = {{{0,359,1162,2049},
                                                         {0,108,350,616}, {0,33,106,186}}};
    const std::array<std::array<int,4>,3> large_borders = {{{0,462,1224,2049},
                                                         {0,159,421,705}, {0,55,146,243}}};
    for (const auto& boundaries : small_borders)
        assert(small.band_boundaries(boundaries[3]) == boundaries);
    for (const auto& boundaries : large_borders)
        assert(large.band_boundaries(boundaries[3]) == boundaries);
    // Promoting rounded GGUF F32 fractions would incorrectly produce 598.
    assert(large.band_boundaries(1000)[2] == 597);
    const auto expected = exercise(false, 1, 1);
    // The production CBLAS dispatch branch is tested without a BLAS dependency:
    // the header retains portable arithmetic, while the single scratch slot and
    // actual production callback follow the accelerated worker ownership path.
    assert(exercise(true, 4, 1) == expected);
    assert(exercise(true, 4, 4) == expected);
    // Emscripten/WASI can reduce a requested worker budget to one worker.
    assert(exercise(false, 8, 1) == expected);
    assert(exercise(false, 8, 2) == expected);
    assert(exercise(false, 8, 8) == expected);
    // The same production callback must consume offset directional views,
    // including extra poison padding, through their actual row strides.
    for (int padding : {0, 3}) {
        assert(exercise(true, 4, 1, padding) == expected);
        assert(exercise(true, 4, 4, padding) == expected);
        assert(exercise(false, 8, 1, padding) == expected);
        assert(exercise(false, 8, 2, padding) == expected);
        assert(exercise(false, 8, 8, padding) == expected);
    }
}
