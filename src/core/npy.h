// core/npy.h: integer arrays in NumPy's .npy format
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core_npy {

// Parse a .npy buffer: magic, version, header dict -> raw data.
// Returns int32 vector in C order (casts from int64/int32/int16/int8 as needed).
// shape_out: filled with dimensions; empty on failure.
inline std::vector<int32_t> to_int32(const uint8_t* data, size_t len, std::vector<int>& shape_out) {
    shape_out.clear();
    if (len < 10 || data[0] != 0x93 || data[1] != 'N' || data[2] != 'U' || data[3] != 'M' || data[4] != 'P' ||
        data[5] != 'Y') {
        return {};
    }

    // Version 1.0 or 2.0
    uint8_t major = data[6];
    uint32_t hdr_len = 0;
    size_t hdr_off = 0;
    if (major == 1) {
        hdr_len = (uint32_t)data[8] | ((uint32_t)data[9] << 8);
        hdr_off = 10;
    } else if (major == 2) {
        if (len < 12)
            return {};
        hdr_len =
            (uint32_t)data[8] | ((uint32_t)data[9] << 8) | ((uint32_t)data[10] << 16) | ((uint32_t)data[11] << 24);
        hdr_off = 12;
    } else {
        return {};
    }

    if (hdr_off + hdr_len > len)
        return {};

    // Parse header dict: {'descr': '<i8', 'fortran_order': False, 'shape': (N,), }
    std::string hdr((const char*)data + hdr_off, hdr_len);
    size_t data_start = hdr_off + hdr_len;

    // Find dtype
    int elem_bytes = 0;
    bool is_signed = true;
    auto descr_pos = hdr.find("'descr'");
    if (descr_pos == std::string::npos)
        descr_pos = hdr.find("\"descr\"");
    if (descr_pos != std::string::npos) {
        // Find the dtype string like '<i8', '<i4', '<i2'
        auto q1 = hdr.find('\'', descr_pos + 7);
        if (q1 == std::string::npos)
            q1 = hdr.find('"', descr_pos + 7);
        if (q1 != std::string::npos) {
            auto q2 = hdr.find(hdr[q1], q1 + 1);
            if (q2 != std::string::npos) {
                std::string dtype = hdr.substr(q1 + 1, q2 - q1 - 1);
                if (dtype.find_first_of("f>") != std::string::npos)
                    return {}; // not integers, or big-endian
                // Parse: [<|][iu][1248]
                for (char c : dtype) {
                    if (c == 'u')
                        is_signed = false;
                    if (c == '1' || c == '2' || c == '4' || c == '8')
                        elem_bytes = c - '0';
                }
            }
        }
    }
    if (elem_bytes == 0)
        return {};

    // Parse shape
    auto shape_pos = hdr.find("'shape'");
    if (shape_pos == std::string::npos)
        shape_pos = hdr.find("\"shape\"");
    if (shape_pos != std::string::npos) {
        auto p1 = hdr.find('(', shape_pos);
        auto p2 = hdr.find(')', shape_pos);
        if (p1 != std::string::npos && p2 != std::string::npos) {
            std::string shape_str = hdr.substr(p1 + 1, p2 - p1 - 1);
            // Parse comma-separated integers
            size_t pos = 0;
            while (pos < shape_str.size()) {
                while (pos < shape_str.size() && (shape_str[pos] == ' ' || shape_str[pos] == ','))
                    pos++;
                if (pos >= shape_str.size())
                    break;
                int val = 0;
                while (pos < shape_str.size() && shape_str[pos] >= '0' && shape_str[pos] <= '9') {
                    val = val * 10 + (shape_str[pos] - '0');
                    pos++;
                }
                shape_out.push_back(val);
            }
        }
    }

    // Compute total elements
    int64_t n_elements = 1;
    for (int s : shape_out) {
        if (s <= 0 || n_elements > (int64_t)len / s)
            return {};
        n_elements *= s;
    }

    size_t data_bytes = (size_t)(n_elements * elem_bytes);
    if (data_start + data_bytes > len)
        return {};

    // The elements in C order, whatever the order in the file
    const uint8_t* raw = data + data_start;
    const auto order = hdr.find("fortran_order");
    const bool transposed =
        order != std::string::npos && shape_out.size() > 1 && hdr.find("True", order) < hdr.find(',', order);
    std::vector<int32_t> result((size_t)n_elements);
    for (int64_t i = 0; i < n_elements; i++) {
        int64_t from = i;
        if (transposed) {
            from = 0;
            int64_t rest = i, stride = n_elements;
            for (size_t d = shape_out.size(); d-- > 0;) {
                stride /= shape_out[d];
                from += rest % shape_out[d] * stride;
                rest /= shape_out[d];
            }
        }
        const uint8_t* p = raw + from * elem_bytes;
        uint64_t v = 0;
        for (int b = 0; b < elem_bytes; b++)
            v |= (uint64_t)p[b] << (8 * b);
        if (is_signed && elem_bytes < 8 && (v >> (8 * elem_bytes - 1)))
            v |= ~(uint64_t)0 << (8 * elem_bytes);
        result[(size_t)i] = (int32_t)v;
    }
    return result;
}

} // namespace core_npy
