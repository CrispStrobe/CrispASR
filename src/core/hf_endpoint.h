// core/hf_endpoint.h — Hugging Face mirror support for automatic downloads
// (issue #648).
//
// huggingface_hub lets users point every download at a mirror with
// HF_ENDPOINT (e.g. https://hf-mirror.com). CrispASR's own downloader
// (crispasr_cache::fetch) honours the same variable: a URL that starts with
// https://huggingface.co/ is rewritten to <HF_ENDPOINT>/<rest>; every other
// URL is left alone.
//
// Security: the downloader attaches `Authorization: Bearer $HF_TOKEN`. A
// mirror is a third party, so the token is only sent when the final URL's host
// is huggingface.co itself, unless the user explicitly opts in with
// CRISPASR_HF_ENDPOINT_SEND_TOKEN=1 (which only ever extends to the rewritten
// mirror URL, never to unrelated hosts such as github.com).
//
// Pure functions over strings — the caller passes the environment values in —
// so the whole policy is unit-testable without network or setenv
// (tests/test-hf-endpoint.cpp).

#pragma once

#include <string>

namespace core_hf_endpoint {

inline constexpr const char* kHfOrigin = "https://huggingface.co";

inline bool starts_with_ci(const std::string& s, const char* prefix) {
    size_t i = 0;
    for (; prefix[i]; ++i) {
        if (i >= s.size())
            return false;
        char a = s[i], b = prefix[i];
        if (a >= 'A' && a <= 'Z')
            a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z')
            b = (char)(b - 'A' + 'a');
        if (a != b)
            return false;
    }
    return true;
}

// Lower-cased host of an absolute http(s) URL, without userinfo or port.
// Returns "" if the URL has no "scheme://" part.
inline std::string url_host(const std::string& url) {
    const size_t sep = url.find("://");
    if (sep == std::string::npos)
        return "";
    const size_t start = sep + 3;
    size_t end = url.find_first_of("/?#", start);
    if (end == std::string::npos)
        end = url.size();
    std::string authority = url.substr(start, end - start);
    const size_t at = authority.rfind('@');
    if (at != std::string::npos)
        authority = authority.substr(at + 1);
    std::string host;
    if (!authority.empty() && authority[0] == '[') { // IPv6 literal
        const size_t close = authority.find(']');
        host = authority.substr(0, close == std::string::npos ? authority.size() : close + 1);
    } else {
        host = authority.substr(0, authority.find(':'));
    }
    for (char& c : host)
        if (c >= 'A' && c <= 'Z')
            c = (char)(c - 'A' + 'a');
    return host;
}

// Normalise an HF_ENDPOINT value: trim surrounding whitespace and trailing
// slashes. Returns "" when unset, empty, or not an absolute http(s) URL with a
// host (the caller then downloads from huggingface.co as before).
inline std::string normalize_endpoint(const char* env) {
    if (!env)
        return "";
    std::string e = env;
    while (!e.empty() && (e.back() == ' ' || e.back() == '\t' || e.back() == '\n' || e.back() == '\r'))
        e.pop_back();
    size_t lead = 0;
    while (lead < e.size() && (e[lead] == ' ' || e[lead] == '\t'))
        ++lead;
    e = e.substr(lead);
    while (!e.empty() && e.back() == '/')
        e.pop_back();
    if (!starts_with_ci(e, "https://") && !starts_with_ci(e, "http://"))
        return "";
    if (url_host(e).empty())
        return "";
    return e;
}

struct Resolved {
    std::string url;     // URL to actually request
    bool rewritten;      // true iff `url` points at the HF_ENDPOINT mirror
    bool may_send_token; // whether an HF_TOKEN Authorization header may be attached
};

// Decide the URL to fetch and whether the HF token may accompany it.
//   url          — the URL the caller asked for
//   hf_endpoint  — getenv("HF_ENDPOINT") (may be null)
//   send_token   — getenv("CRISPASR_HF_ENDPOINT_SEND_TOKEN") (may be null);
//                  only the exact value "1" opts in
inline Resolved resolve(const std::string& url, const char* hf_endpoint, const char* send_token) {
    Resolved r{url, false, false};
    const std::string ep = normalize_endpoint(hf_endpoint);
    const std::string prefix = std::string(kHfOrigin) + "/";
    if (!ep.empty() && url.compare(0, prefix.size(), prefix) == 0) {
        r.url = ep + url.substr(prefix.size() - 1); // keep the leading '/'
        r.rewritten = url_host(r.url) != "huggingface.co";
    }
    const bool to_hf = url_host(r.url) == "huggingface.co" && starts_with_ci(r.url, "https://");
    const bool opted_in = send_token && std::string(send_token) == "1";
    r.may_send_token = to_hf || (r.rewritten && opted_in);
    return r;
}

} // namespace core_hf_endpoint
