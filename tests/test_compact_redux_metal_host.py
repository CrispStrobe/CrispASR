"""Run the packed Metal decoder and reused FP32 tile on a host C++20 compiler.

Pass a staged ggml tree (CPU patch, then Metal patch) and an ignored output
directory. This exercises shader arithmetic and indexing; it is not an MSL or
Metal runtime test.
"""

import argparse
import os
from pathlib import Path
import re
import subprocess


HARNESS = r"""
#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

#include "ggml-metal-impl.h"

#define device
#define thread
#define constant const
#define kernel
#define FOR_UNROLL(x) for (x)
#define QK_K 256
using ushort = unsigned short;
struct uint3 { unsigned x, y, z; };
struct alignas(16) float4 : std::array<float, 4> {};
using float4x4 = std::array<float4, 4>;

struct ggml_half {
    uint16_t bits;
    operator float() const {
        const int exponent = (bits >> 10) & 31;
        const int magnitude = (bits & 1023) + (exponent ? 1024 : 0);
        return std::ldexp(float(bits & 32768 ? -magnitude : magnitude), (exponent ? exponent : 1) - 25);
    }
};

constexpr short FC_mul_mv_nsg = N_SG_TQ1_G128;
constexpr short FC_mul_mv_nxpsg = N_XPSG_TQ1_G128;
constexpr short FC_mul_mv_ne12 = 1;
constexpr short FC_mul_mv_r2 = 1;
constexpr short FC_mul_mv_r3 = 1;
constexpr unsigned simd_width = 32;

static float dot(const float4 & a, const float4 & b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
}

static std::barrier shuffle_barrier(simd_width);
static std::array<float, simd_width> shuffle_values;
static thread_local unsigned lane;

static float simd_shuffle_down(float v, unsigned offset) {
    shuffle_values[lane] = v;
    shuffle_barrier.arrive_and_wait();
    const float result = shuffle_values[lane + offset < simd_width ? lane + offset : lane];
    shuffle_barrier.arrive_and_wait();
    return result;
}

// @EXTRACTED@

#undef thread

template<short tile_n, auto run_tile>
static bool check(int blocks, int rows, int columns) {
    const int k = QK_K * blocks;
    const int stride = k + 16;
    const float scales[] = {0.f, 0.0625f, 1.5f, 3.125f};
    const uint16_t scale_bits[] = {0, 0x2c00, 0x3e00, 0x4240};
    std::vector<block_tq1_g128> weights(rows * blocks);
    std::vector<float> reference(rows * k);
    std::vector<float4x4> activations(columns * stride / 16);
    std::vector<float> output(rows * columns, std::numeric_limits<float>::quiet_NaN());
    unsigned state = 19291;
    for (size_t b = 0; b < weights.size(); ++b) {
        for (int g = 0; g < 2; ++g) {
            const int scale = (b + g + 1) % 4;
            weights[b].d[g].bits = scale_bits[scale];
            // Build each byte from independent trits and retain the dense oracle before packing.
            for (int byte = 0; byte < 26; ++byte) {
                const int span = byte < 16 ? 16 : byte < 24 ? 8 : 2;
                const int first = byte < 16 ? byte : byte < 24 ? byte + 64 : byte + 96;
                const int count = byte < 24 ? 5 : 4;
                unsigned code = 0;
                for (int t = 0; t < count; ++t) {
                    state = 1664525u * state + 1013904223u;
                    const int trit = (state >> 16) % 3;
                    reference[b*QK_K + g*128 + first + t*span] = scales[scale] * (trit - 1);
                    code = 3*code + trit;
                }
                if (count == 4) {
                    code *= 3;
                }
                const uint8_t packed = (code * 256 + 242) / 243;
                if (byte < 24) {
                    weights[b].qs[24*g + byte] = packed;
                } else {
                    weights[b].qh[2*g + byte - 24] = packed;
                }
            }
        }
    }
    const auto input = [&](int col, int i) -> float & {
        const int offset = col*stride + i;
        return activations[offset/16][(offset%16)/4][offset%4];
    };
    for (int col = 0; col < columns; ++col) {
        for (int i = 0; i < k; ++i) {
            // Include an FP32-only magnitude as well as fractional F32 input and a zero column.
            input(col, i) = col == 1 ? 0.f : i == 87 ? 65537.125f : ((i*49 + col*17) % 509 - 254) / 113.f;
        }
    }

    ggml_metal_kargs_mul_mv_ext args{};
    args.ne00 = k;
    args.ne01 = args.ne0 = rows;
    args.ne11 = args.ne1 = columns;
    args.nb01 = blocks * sizeof(block_tq1_g128);
    args.nb11 = stride * sizeof(float);
    constexpr unsigned tile_m = simd_width / FC_mul_mv_nxpsg * FC_mul_mv_nsg;
    std::vector<std::jthread> lanes;
    for (unsigned t = 0; t < simd_width; ++t) {
        lanes.emplace_back([&, t] {
            lane = t;
            for (unsigned n = 0; n*tile_n < unsigned(columns); ++n) {
                for (unsigned m = 0; m*tile_m < unsigned(rows); ++m) {
                    for (ushort group = 0; group < FC_mul_mv_nsg; ++group) {
                        run_tile(
                            args, reinterpret_cast<const char *>(weights.data()), reinterpret_cast<const char *>(activations.data()),
                            reinterpret_cast<char *>(output.data()), uint3{m, n, 0}, t, group);
                    }
                }
            }
        });
    }
    lanes.clear();

    double max_error = 0;
    for (int n = 0; n < columns; ++n) {
        for (int m = 0; m < rows; ++m) {
            double expected = 0;
            for (int i = 0; i < k; ++i) {
                expected += double(reference[m*k + i]) * input(n, i);
            }
            const float actual = output[n*rows + m];
            const double error = std::abs(expected - actual);
            if (!(error <= 0.0002 + std::abs(expected) * 0.0000003)) {
                std::fprintf(stderr, "K=%d M=%d N=%d output[%d,%d]: %g != %.12g\n", k, rows, columns, m, n, actual, expected);
                return false;
            }
            if (error > max_error) {
                max_error = error;
            }
        }
    }
    std::printf("K=%d M=%d N=%d: %d outputs, max_abs=%g\n", k, rows, columns, rows*columns, max_error);
    return true;
}

int main() {
    return check<1, @VECTOR@>(4, 11, 1) &&
           check<4, @MATRIX@>(2, 9, 2) &&
           check<4, @MATRIX@>(3, 13, 9) &&
           check<4, @MATRIX@>(2, 9, 64) ? 0 : 1;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ggml", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = parser.parse_args()
    metal = (args.ggml / "src/ggml-metal").resolve()

    common = (metal.parent / "ggml-common.h").read_text(encoding="utf-8")
    mul_mv = (metal / "kernels/mul_mv.metal").read_text(encoding="utf-8")
    block = re.search(r"#define QK_TQ1_G128\b.*?static_assert[^\n]+", common, re.S)
    decoder = re.search(r"void dequantize_tq1_g128\b.*?\n}", mul_mv, re.S)
    tile = re.search(r"template[^\n]+\nvoid kernel_mul_mv_ext_q4x4_f32_impl\b.*?\n}", mul_mv, re.S)
    wrapper = re.search(r"template[^\n]+\nkernel void kernel_mul_mv_ext_q4x4_f32_disp\b.*?\n}", mul_mv, re.S)
    variants = dict(re.findall(r'host_name\("kernel_mul_mv_ext_tq1_g128_f32_r1_(\d+)"\).* (kernel_mul_mv_ext_q4x4_f32_disp<[^>]+>)', mul_mv))
    if not all((block, decoder, tile, wrapper)) or variants.keys() != {"1", "4"}:
        parser.exit(1, "Missing the packed block, Metal decoder, or both Metal FP32 kernel variants.\n")

    # Use equivalent host syntax for MSL attributes, loop pragmas and the zero-array initializer.
    tile_cpp = re.sub(r"\[\[\w+\]\]", "", tile.group()).replace("[ 0 ... r1ptg - 1 ] = 0.0f", "")
    tile_cpp = re.sub(r"^#pragma unroll\(.*\)\n", "", tile_cpp, flags=re.M)
    wrapper_cpp = re.sub(r"\[\[\w+\]\]", "", wrapper.group())
    source = HARNESS.replace("// @EXTRACTED@", "\n".join((block.group(), decoder.group(), tile_cpp, wrapper_cpp)))
    source = source.replace("@VECTOR@", variants["1"]).replace("@MATRIX@", variants["4"])
    work = args.output_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "metal_host.cpp").write_text(source, encoding="utf-8")
    executable = work / ("metal_host.exe" if os.name == "nt" else "metal_host")
    if Path(args.cxx).stem.lower() == "cl":
        flags = ["/nologo", "/std:c++20", "/EHsc", "/O2", f"/I{metal}", f"/Fe:{executable}"]
    else:
        flags = ["-std=c++20", "-O2", "-pthread", "-I", str(metal), "-o", str(executable)]
    subprocess.run([args.cxx, *flags, "metal_host.cpp"], cwd=work, check=True)
    subprocess.run([executable], cwd=work, check=True, timeout=30)


if __name__ == "__main__":
    main()
