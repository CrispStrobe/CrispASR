// ws_auth.h — HTTP upgrade request parsing and API-key authentication helpers
// shared by the raw WebSocket streaming server (ws_stream.cpp) and the vLLM
// Realtime API WebSocket server (realtime_server.cpp).
//
// Header-only, no socket or platform dependencies so it can be unit-tested
// directly without models or network setup.

#pragma once

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace ws_auth {

inline std::string trim_copy(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start])))
        ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1])))
        --end;
    return s.substr(start, end - start);
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

inline bool fixed_time_equal(const std::string& a, const std::string& b) {
    unsigned char diff = static_cast<unsigned char>(a.size() ^ b.size());
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i)
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0 && a.size() == b.size();
}

// Extract the trimmed value of an HTTP header (case-insensitive `lower_name`,
// e.g. "authorization", "x-api-key", "sec-websocket-key") from a raw HTTP/1.1
// request buffer. Inspects only the header block (up to \r\n\r\n).
inline std::string extract_header_value(const std::string& req, const std::string& lower_name) {
    const size_t header_end = req.find("\r\n\r\n");
    const size_t limit = header_end == std::string::npos ? req.size() : header_end;
    size_t line_start = req.find("\r\n");
    if (line_start == std::string::npos || line_start >= limit)
        return "";
    line_start += 2;

    while (line_start < limit) {
        size_t line_end = req.find("\r\n", line_start);
        if (line_end == std::string::npos || line_end > limit)
            line_end = limit;
        const size_t colon = req.find(':', line_start);
        if (colon != std::string::npos && colon < line_end) {
            const std::string name = to_lower_copy(trim_copy(req.substr(line_start, colon - line_start)));
            if (name == lower_name)
                return trim_copy(req.substr(colon + 1, line_end - (colon + 1)));
        }
        line_start = line_end + 2;
    }
    return "";
}

inline int hex_digit_value(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F')
        return 10 + (c - 'A');
    return -1;
}

inline std::string percent_decode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            const int hi = hex_digit_value(s[i + 1]);
            const int lo = hex_digit_value(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

// Extract a query parameter value from the HTTP/1.1 request line
// (e.g. "GET /v1/realtime?api_key=secret HTTP/1.1").
inline std::string extract_query_param(const std::string& req, const std::string& param_name) {
    const size_t line_end = req.find("\r\n");
    const std::string first_line = req.substr(0, line_end);
    const size_t sp1 = first_line.find(' ');
    if (sp1 == std::string::npos)
        return "";
    const size_t sp2 = first_line.find(' ', sp1 + 1);
    const std::string target =
        sp2 == std::string::npos ? first_line.substr(sp1 + 1) : first_line.substr(sp1 + 1, sp2 - (sp1 + 1));
    const size_t q = target.find('?');
    if (q == std::string::npos)
        return "";
    size_t query_end = target.find('#', q + 1);
    if (query_end == std::string::npos)
        query_end = target.size();
    const std::string query = target.substr(q + 1, query_end - (q + 1));

    size_t pos = 0;
    while (pos <= query.size()) {
        size_t amp = query.find('&', pos);
        if (amp == std::string::npos)
            amp = query.size();
        const std::string pair = query.substr(pos, amp - pos);
        const size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            if (pair.substr(0, eq) == param_name)
                return percent_decode(pair.substr(eq + 1));
        }
        if (amp == query.size())
            break;
        pos = amp + 1;
    }
    return "";
}

// Parse Sec-WebSocket-Protocol for OpenAI Realtime browser auth tokens
// (`openai-insecure-api-key.<key>`) and detect whether `realtime` was offered.
inline std::string extract_subprotocol_api_key(const std::string& req, bool* has_realtime_proto = nullptr) {
    if (has_realtime_proto)
        *has_realtime_proto = false;
    const std::string proto_hdr = extract_header_value(req, "sec-websocket-protocol");
    if (proto_hdr.empty())
        return "";
    const std::string key_prefix = "openai-insecure-api-key.";
    std::string found_key;
    size_t pos = 0;
    while (pos <= proto_hdr.size()) {
        size_t comma = proto_hdr.find(',', pos);
        if (comma == std::string::npos)
            comma = proto_hdr.size();
        const std::string token = trim_copy(proto_hdr.substr(pos, comma - pos));
        if (token == "realtime") {
            if (has_realtime_proto)
                *has_realtime_proto = true;
        } else if (found_key.empty() && token.rfind(key_prefix, 0) == 0 && token.size() > key_prefix.size()) {
            found_key = token.substr(key_prefix.size());
        }
        if (comma == proto_hdr.size())
            break;
        pos = comma + 1;
    }
    return found_key;
}

// Extract the client-supplied API key from a WebSocket HTTP upgrade request.
// Checks, in order:
//   1. Authorization: Bearer <key>
//   2. X-API-Key: <key>
//   3. ?api_key=<key> query parameter
//   4. Sec-WebSocket-Protocol: openai-insecure-api-key.<key>
inline std::string extract_api_key(const std::string& req) {
    const std::string auth = extract_header_value(req, "authorization");
    if (auth.size() > 7) {
        const std::string prefix = to_lower_copy(auth.substr(0, 7));
        if (prefix == "bearer " || prefix == "bearer\t") {
            const std::string token = trim_copy(auth.substr(7));
            if (!token.empty())
                return token;
        }
    }
    const std::string x_key = extract_header_value(req, "x-api-key");
    if (!x_key.empty())
        return x_key;
    const std::string q_key = trim_copy(extract_query_param(req, "api_key"));
    if (!q_key.empty())
        return q_key;
    const std::string sub_key = extract_subprotocol_api_key(req);
    if (!sub_key.empty())
        return sub_key;
    return "";
}

inline bool is_authorized(const std::string& req, const std::vector<std::string>& api_keys) {
    if (api_keys.empty())
        return true;
    const std::string key = extract_api_key(req);
    if (key.empty())
        return false;
    for (const std::string& expected : api_keys) {
        if (fixed_time_equal(key, expected))
            return true;
    }
    return false;
}

inline std::string unauthorized_response() {
    const std::string body =
        "{\"error\":{\"message\":\"invalid or missing API key\",\"type\":\"authentication_error\"}}\n";
    return "HTTP/1.1 401 Unauthorized\r\n"
           "Content-Type: application/json\r\n"
           "Content-Length: " +
           std::to_string(body.size()) +
           "\r\n"
           "Connection: close\r\n\r\n" +
           body;
}

} // namespace ws_auth
