// The monotonic rational-quadratic spline of the duration predictors of VITS models (Durkan et al., Neural Spline Flows,
// 2019; transforms.py of VITS), in the direction that speaking needs. Used by Piper and MeloTTS.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace core_rq_spline {

// The x in [range_min, range_max] that the spline maps to y_in. `w_bins` and `h_bins` are the unnormalized widths and
// heights of the bins, `d_knots` the num_bins - 1 unnormalized slopes between them; at both ends the slope is 1.
inline float inverse(float y_in, const float* w_bins, const float* h_bins, const float* d_knots, int num_bins,
                     float range_min, float range_max) {
    // The minima apply to the shares of the bins, before these are stretched to the range.
    constexpr float min_bin = 1e-3f;
    constexpr float min_derivative = 1e-3f;
    std::vector<float> widths(num_bins), heights(num_bins), derivatives(num_bins + 1);

    float max_w = *std::max_element(w_bins, w_bins + num_bins);
    float sum_w = 0;
    for (int i = 0; i < num_bins; i++) {
        widths[i] = expf(w_bins[i] - max_w);
        sum_w += widths[i];
    }
    for (int i = 0; i < num_bins; i++)
        widths[i] = (min_bin + (1.0f - min_bin * num_bins) * widths[i] / sum_w) * (range_max - range_min);

    float max_h = *std::max_element(h_bins, h_bins + num_bins);
    float sum_h = 0;
    for (int i = 0; i < num_bins; i++) {
        heights[i] = expf(h_bins[i] - max_h);
        sum_h += heights[i];
    }
    for (int i = 0; i < num_bins; i++)
        heights[i] = (min_bin + (1.0f - min_bin * num_bins) * heights[i] / sum_h) * (range_max - range_min);

    derivatives[0] = 1.0f;
    derivatives[num_bins] = 1.0f;
    for (int i = 0; i < num_bins - 1; i++)
        derivatives[i + 1] = std::max(d_knots[i], 0.0f) + log1pf(expf(-fabsf(d_knots[i]))) + min_derivative;

    std::vector<float> cum_w(num_bins + 1), cum_h(num_bins + 1);
    cum_w[0] = range_min;
    cum_h[0] = range_min;
    for (int i = 0; i < num_bins; i++) {
        cum_w[i + 1] = cum_w[i] + widths[i];
        cum_h[i + 1] = cum_h[i] + heights[i];
    }
    cum_w[num_bins] = range_max;
    cum_h[num_bins] = range_max;
    for (int i = 0; i < num_bins; i++) {
        widths[i] = cum_w[i + 1] - cum_w[i];
        heights[i] = cum_h[i + 1] - cum_h[i];
    }

    int bin_idx = num_bins - 1;
    for (int i = 0; i < num_bins; i++) {
        if (y_in < cum_h[i + 1]) {
            bin_idx = i;
            break;
        }
    }

    float w_k = widths[bin_idx], h_k = heights[bin_idx];
    float d_k = derivatives[bin_idx], d_k1 = derivatives[bin_idx + 1];
    float s_k = h_k / w_k;
    float y_yk = y_in - cum_h[bin_idx];
    float t2 = d_k1 + d_k - 2.0f * s_k;

    float a = h_k * (s_k - d_k) + y_yk * t2;
    float b = h_k * d_k - y_yk * t2;
    float c = -s_k * y_yk;
    float disc = b * b - 4.0f * a * c;
    if (disc < 0)
        disc = 0;
    float xi = (2.0f * c) / (-b - sqrtf(disc));
    xi = std::clamp(xi, 0.0f, 1.0f);

    return xi * w_k + cum_w[bin_idx];
}

} // namespace core_rq_spline
