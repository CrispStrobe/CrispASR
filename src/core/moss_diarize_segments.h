// Shared native MOSS diarization parser. No inference or timestamp interpolation.
#pragma once

#include "../moss_transcribe_diarize.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Most tokens to decode for a recording when the caller sets no limit. Speech with
// time stamps takes 4 to 7 tokens per second; a runaway loop should still end.
inline int moss_diarize_token_budget(int n_samples, int sample_rate) {
    return std::max(1024, (int)std::min<int64_t>((int64_t)n_samples * 12 / std::max(1, sample_rate), 131072));
}

// "[12.34]" at pos: the position after it, and the seconds. npos when there is none.
// Hand-written: std::regex recurses per character and overflows the stack on a long segment.
inline size_t moss_diarize_read_stamp(const std::string& text, size_t pos, double& seconds) {
    if (pos >= text.size() || text[pos] != '[')
        return std::string::npos;
    const size_t begin = pos + 1;
    size_t end = text.find_first_not_of("0123456789", begin);
    if (end == std::string::npos || end == begin)
        return std::string::npos;
    if (text[end] == '.')
        end = text.find_first_not_of("0123456789", end + 1);
    if (end == std::string::npos || text[end] != ']')
        return std::string::npos;
    seconds = 0.0;
    double unit = 0.0; // 0 before the decimal point; no strtod, which follows the locale
    for (size_t i = begin; i < end; i++) {
        if (text[i] == '.')
            unit = 1.0;
        else if (unit > 0.0)
            seconds += (text[i] - '0') * (unit /= 10.0);
        else
            seconds = std::min(seconds * 10.0 + (text[i] - '0'), 1e9);
    }
    return end + 1;
}

// "[S01]" at pos: the position after it, and the number. npos when there is none.
inline size_t moss_diarize_read_speaker(const std::string& text, size_t pos, int& speaker) {
    if (text.compare(pos, 2, "[S") != 0)
        return std::string::npos;
    const size_t end = text.find_first_not_of("0123456789", pos + 2);
    if (end == std::string::npos || end == pos + 2 || text[end] != ']')
        return std::string::npos;
    speaker = 0;
    for (size_t i = pos + 2; i < end; i++)
        speaker = std::min(speaker * 10 + (text[i] - '0'), 1000000);
    return end + 1;
}

// Append the output of a window that starts at offset_s: "[1.5]" becomes "[601.5]".
inline void moss_diarize_append_window(std::string& out, const std::string& part, double offset_s) {
    if (offset_s <= 0.0) {
        out += part;
        return;
    }
    size_t copied = 0;
    double seconds = 0.0;
    for (size_t pos = part.find('['); pos != std::string::npos; pos = part.find('[', pos)) {
        const size_t end = moss_diarize_read_stamp(part, pos, seconds);
        if (end == std::string::npos) {
            pos++;
            continue;
        }
        const long long cs = std::llround((seconds + offset_s) * 100.0);
        char stamp[48];
        snprintf(stamp, sizeof(stamp), "[%lld.%02lld]", cs / 100, cs % 100);
        out.append(part, copied, pos - copied).append(stamp);
        copied = pos = end;
    }
    out.append(part, copied, std::string::npos);
}

inline std::vector<moss_diarize_segment> moss_diarize_parse_output(const std::string& text) {
    std::vector<moss_diarize_segment> segs;
    // [start_time][Sxx]text[end_time]
    size_t pos = 0;
    while ((pos = text.find('[', pos)) != std::string::npos) {
        double t0 = 0.0, t1 = 0.0;
        moss_diarize_segment seg = {};
        const size_t speaker = moss_diarize_read_stamp(text, pos, t0);
        const size_t begin =
            speaker == std::string::npos ? speaker : moss_diarize_read_speaker(text, speaker, seg.speaker_id);
        if (begin == std::string::npos) {
            pos++;
            continue;
        }
        size_t end = text.find('[', begin), next = std::string::npos;
        while (end != std::string::npos && (next = moss_diarize_read_stamp(text, end, t1)) == std::string::npos)
            end = text.find('[', end + 1);
        if (end == std::string::npos)
            break; // no closing time here, so none further on
        pos = next;
        seg.t0_cs = (int64_t)(t0 * 100.0 + 0.5);
        seg.t1_cs = (int64_t)(t1 * 100.0 + 0.5);
        std::string seg_text = text.substr(begin, end - begin);
        // Trim whitespace
        size_t s = seg_text.find_first_not_of(" \t\n");
        size_t e = seg_text.find_last_not_of(" \t\n");
        if (s != std::string::npos && e != std::string::npos)
            seg_text = seg_text.substr(s, e - s + 1);
        // Text that does not fit goes on in a segment with the same times; never cut a character.
        size_t at = 0;
        do {
            size_t n = std::min(seg_text.size() - at, sizeof(seg.text) - 1);
            if (at + n < seg_text.size()) {
                const size_t space = seg_text.rfind(' ', at + n);
                if (space != std::string::npos && space > at + n / 2)
                    n = space - at;
                while (n > 1 && ((unsigned char)seg_text[at + n] & 0xC0) == 0x80)
                    n--;
            }
            memcpy(seg.text, seg_text.data() + at, n);
            seg.text[n] = '\0';
            segs.push_back(seg);
            at = seg_text.find_first_not_of(' ', at + n);
        } while (at != std::string::npos && at < seg_text.size());
    }
    return segs;
}
