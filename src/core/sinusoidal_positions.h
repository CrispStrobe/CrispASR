// core/sinusoidal_positions.h: go on past the end of a stored table of sinusoidal positions.
//
// Models that calculate sin(t f) and cos(t f) for any length come with a table of a fixed length in the file. The rows
// after it follow from the table: sin((a + b) f) = sin(a f) cos(b f) + cos(a f) sin(b f), and the same for the cosine.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace core_sinusoidal {

// `table` has `rows` rows of `dim` values. Adds the positions 0 .. n - 1 to `x` (n rows of `dim` values). The sines come
// first and then the cosines, or they take turns; row 0 tells which. False, with x unchanged, for any other table.
inline bool add_positions(const float* table, int rows, int dim, float* x, int n) {
    if (rows < 2 || dim < 2 || dim % 2)
        return false;
    const int half = dim / 2;
    const auto is_row0 = [&](bool turns) {
        for (int i = 0; i < half; i++)
            if (std::fabs(table[turns ? 2 * i : i]) > 1e-6f ||
                std::fabs(table[turns ? 2 * i + 1 : half + i] - 1) > 1e-6f)
                return false;
        return true;
    };
    const bool turns = is_row0(true);
    if (!turns && !is_row0(false))
        return false;
    const auto sin_at = [&](int i) { return turns ? 2 * i : i; };
    const auto cos_at = [&](int i) { return turns ? 2 * i + 1 : half + i; };

    const int step = rows - 1; // the last row moves a position by `step`
    const float* last = table + (std::size_t)step * dim;
    std::vector<double> s((std::size_t)half, 0.0), c((std::size_t)half, 1.0); // of the start of the block
    for (int start = 0; start < n; start += step) {
        for (int t = start; t < n && t < start + step; t++) {
            const float* row = table + (std::size_t)(t - start) * dim;
            float* to = x + (std::size_t)t * dim;
            for (int i = 0; i < half; i++) {
                const double a = row[sin_at(i)], b = row[cos_at(i)];
                to[sin_at(i)] += (float)(a * c[(std::size_t)i] + b * s[(std::size_t)i]);
                to[cos_at(i)] += (float)(b * c[(std::size_t)i] - a * s[(std::size_t)i]);
            }
        }
        for (int i = 0; i < half; i++) {
            const double a = last[sin_at(i)], b = last[cos_at(i)], s0 = s[(std::size_t)i], c0 = c[(std::size_t)i];
            s[(std::size_t)i] = a * c0 + b * s0;
            c[(std::size_t)i] = b * c0 - a * s0;
        }
    }
    return true;
}

} // namespace core_sinusoidal
