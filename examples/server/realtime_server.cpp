#include "realtime_server.h"
#include "ws_auth.h"
#include "ws_bind.h"
#include "core/realtime_turn_buffer.h"
#include "core/crispasr_env.h"
#include "crispasr_turn_names.h"
#include "crispasr_vad.h"
#include "../cli/crispasr_strict.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <thread>
#include <vector>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../json.hpp"
#include "crispasr.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
typedef SOCKET socket_t;
#define CLOSE_SOCKET closesocket
#define SOCKET_ERRNO WSAGetLastError()
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
typedef int socket_t;
#define INVALID_SOCKET (-1)
#define CLOSE_SOCKET close
#define SOCKET_ERRNO errno
#endif

static std::atomic<bool> g_rt_running{false};
static std::thread g_rt_thread;
static socket_t g_rt_listen_fd = INVALID_SOCKET;
static std::vector<std::string> g_rt_api_keys;

// SHA-1 for WebSocket handshake (minimal, RFC 3174 compliant)
namespace {
struct sha1_ctx {
    uint32_t h[5];
    uint64_t len;
    uint8_t buf[64];
    int buf_len;
};
static void sha1_init(sha1_ctx& c) {
    c.h[0] = 0x67452301;
    c.h[1] = 0xEFCDAB89;
    c.h[2] = 0x98BADCFE;
    c.h[3] = 0x10325476;
    c.h[4] = 0xC3D2E1F0;
    c.len = 0;
    c.buf_len = 0;
}
static uint32_t rotl(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}
static void sha1_block(sha1_ctx& c, const uint8_t* d) {
    uint32_t w[80], a = c.h[0], b = c.h[1], cc = c.h[2], dd = c.h[3], e = c.h[4];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)d[i * 4] << 24 | (uint32_t)d[i * 4 + 1] << 16 | (uint32_t)d[i * 4 + 2] << 8 | d[i * 4 + 3];
    for (int i = 16; i < 80; i++)
        w[i] = rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) {
            f = (b & cc) | ((~b) & dd);
            k = 0x5A827999;
        } else if (i < 40) {
            f = b ^ cc ^ dd;
            k = 0x6ED9EBA1;
        } else if (i < 60) {
            f = (b & cc) | (b & dd) | (cc & dd);
            k = 0x8F1BBCDC;
        } else {
            f = b ^ cc ^ dd;
            k = 0xCA62C1D6;
        }
        uint32_t t = rotl(a, 5) + f + e + k + w[i];
        e = dd;
        dd = cc;
        cc = rotl(b, 30);
        b = a;
        a = t;
    }
    c.h[0] += a;
    c.h[1] += b;
    c.h[2] += cc;
    c.h[3] += dd;
    c.h[4] += e;
}
static void sha1_update(sha1_ctx& c, const void* data, size_t len) {
    auto* p = (const uint8_t*)data;
    c.len += len;
    while (len > 0) {
        int space = 64 - c.buf_len;
        int take = (int)len < space ? (int)len : space;
        memcpy(c.buf + c.buf_len, p, take);
        c.buf_len += take;
        p += take;
        len -= take;
        if (c.buf_len == 64) {
            sha1_block(c, c.buf);
            c.buf_len = 0;
        }
    }
}
static void sha1_final(sha1_ctx& c, uint8_t out[20]) {
    uint64_t bits = c.len * 8;
    uint8_t pad = 0x80;
    sha1_update(c, &pad, 1);
    pad = 0;
    while (c.buf_len != 56)
        sha1_update(c, &pad, 1);
    uint8_t be[8];
    for (int i = 0; i < 8; i++)
        be[i] = (uint8_t)(bits >> (56 - 8 * i));
    sha1_update(c, be, 8);
    for (int i = 0; i < 5; i++) {
        out[i * 4] = (uint8_t)(c.h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c.h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c.h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)c.h[i];
    }
}

static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static std::string base64_encode(const uint8_t* d, int n) {
    std::string r;
    for (int i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)d[i] << 16;
        if (i + 1 < n)
            v |= (uint32_t)d[i + 1] << 8;
        if (i + 2 < n)
            v |= d[i + 2];
        r += b64[(v >> 18) & 63];
        r += b64[(v >> 12) & 63];
        r += (i + 1 < n) ? b64[(v >> 6) & 63] : '=';
        r += (i + 2 < n) ? b64[v & 63] : '=';
    }
    return r;
}

static std::string ws_accept_key(const std::string& client_key) {
    std::string cat = client_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    sha1_ctx c;
    sha1_init(c);
    sha1_update(c, cat.data(), cat.size());
    uint8_t hash[20];
    sha1_final(c, hash);
    return base64_encode(hash, 20);
}

static bool recv_exact(socket_t fd, void* buf, size_t n) {
    auto* p = (uint8_t*)buf;
    while (n > 0) {
        auto r = recv(fd, (char*)p, (int)n, 0);
        if (r <= 0)
            return false;
        p += r;
        n -= r;
    }
    return true;
}

static bool send_all(socket_t fd, const void* buf, size_t n) {
    auto* p = (const uint8_t*)buf;
    while (n > 0) {
        auto r = send(fd, (const char*)p, (int)n, 0);
        if (r <= 0)
            return false;
        p += r;
        n -= r;
    }
    return true;
}

static bool ws_send_text(socket_t fd, const std::string& text) {
    size_t n = text.size();
    uint8_t head[10];
    int hlen = 0;
    head[0] = 0x81; // FIN + text
    if (n < 126) {
        head[1] = (uint8_t)n;
        hlen = 2;
    } else if (n <= 65535) {
        head[1] = 126;
        head[2] = (uint8_t)(n >> 8);
        head[3] = (uint8_t)n;
        hlen = 4;
    } else {
        head[1] = 127;
        for (int i = 0; i < 8; i++)
            head[2 + i] = (uint8_t)(n >> (56 - 8 * i));
        hlen = 10;
    }
    if (!send_all(fd, head, hlen))
        return false;
    return send_all(fd, text.data(), n);
}

static void ws_send_close(socket_t fd) {
    uint8_t f[2] = {0x88, 0x00};
    send_all(fd, f, 2);
}

// Answer a Ping with a Pong that carries the same payload.
static bool ws_send_pong(socket_t fd, const std::vector<uint8_t>& payload) {
    uint8_t head[2] = {0x8A, (uint8_t)payload.size()};
    if (!send_all(fd, head, 2))
        return false;
    return payload.empty() || send_all(fd, payload.data(), payload.size());
}

static int ws_read_frame(socket_t fd, std::vector<uint8_t>& payload, uint8_t* out_opcode) {
    uint8_t h[2];
    if (!recv_exact(fd, h, 2))
        return -1;
    bool fin = (h[0] & 0x80) != 0;
    uint8_t opcode = h[0] & 0x0F;
    bool masked = (h[1] & 0x80) != 0;
    uint64_t len = h[1] & 0x7F;
    if (len == 126) {
        uint8_t e[2];
        if (!recv_exact(fd, e, 2))
            return -1;
        len = ((uint64_t)e[0] << 8) | e[1];
    } else if (len == 127) {
        uint8_t e[8];
        if (!recv_exact(fd, e, 8))
            return -1;
        len = 0;
        for (int i = 0; i < 8; i++)
            len = (len << 8) | e[i];
    }
    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked) {
        if (!recv_exact(fd, mask, 4))
            return -1;
    }
    if (len > 1024 * 1024 * 10)
        return -1; // 10MB limit
    payload.resize((size_t)len);
    if (len > 0) {
        if (!recv_exact(fd, payload.data(), (size_t)len))
            return -1;
        if (masked) {
            for (size_t i = 0; i < len; i++)
                payload[i] ^= mask[i % 4];
        }
    }
    if (out_opcode)
        *out_opcode = opcode;
    return (int)len;
}

static std::vector<uint8_t> base64_decode(const std::string& in) {
    std::vector<uint8_t> out;
    std::vector<int> T(256, -1);
    for (int i = 0; i < 64; i++)
        T[(int)b64[i]] = i;

    int val = 0, valb = -8;
    for (char c : in) {
        if (T[(unsigned char)c] == -1)
            break;
        val = (val << 6) + T[(unsigned char)c];
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

} // namespace

struct rt_session {
    socket_t client_fd;
    CrispasrBackend* backend;
    std::mutex* model_mutex;
    whisper_params rp;
    int max_turn_seconds = 30;
    core_realtime::TurnBuffer turn{16000 * 30};
    std::unique_ptr<CrispasrRealtimeSession> realtime;
    std::string text_sent;
    double turn_processing_ms = 0.0;
    double turn_queue_wait_ms = 0.0;
    bool server_vad = false;
    bool vad_failed = false; // terminal for this connection when VAD is required
    bool speech_active = false;
    std::vector<float> vad_window;
    size_t vad_samples_since_eval = 0;
    size_t vad_pending_samples = 0; // strict mode: audio not yet submitted to VAD
    size_t audio_received_samples = 0;
    size_t vad_dropped_samples = 0;
    // Euphon VAD-R looks back a minute, so it scores each frame once and keeps
    // its state; the other detectors score the whole window at every check.
    std::unique_ptr<crispasr_stream_vad, void (*)(crispasr_stream_vad*)> stream_vad{nullptr, crispasr_stream_vad_free};
    int64_t vad_window_start = 0; // position of vad_window[0] in the audio received
    int64_t stream_samples = 0;   // audio received in this session

    // turn_detection "semantic_vad": Euphon VAD-R decides whose turn it is, from the
    // client's audio and what it says it is playing. vad_window then holds the
    // audio that is not (yet) part of a turn.
    std::unique_ptr<crispasr_turns, void (*)(crispasr_turns*)> turns{nullptr, crispasr_turns_free};
    int64_t turns_start = 0;      // position in the audio received at which `turns` began
    int64_t committed_until = 0;  // position of the client's last own commit
    int64_t user_speech_from = 0; // while user_speaking
    bool user_speaking = false;

    rt_session(socket_t fd, CrispasrBackend* b, std::mutex* m, whisper_params p)
        : client_fd(fd), backend(b), model_mutex(m), rp(std::move(p)), realtime(backend->create_realtime_session(rp)) {
        server_vad = vad_configured();
        if (crispasr_compute_strict_reqs(rp).vad && !server_vad) {
            fail_required_vad("the required VAD model could not be resolved");
            return;
        }
        if (server_vad && crispasr_vad_model_is_euphon(rp.vad_model))
            stream_vad.reset(crispasr_stream_vad_new());
        if (realtime && std::strcmp(backend->name(), "nemotron") == 0) {
            if (const char* value = crispasr_env::get("CRISPASR_NEMOTRON_MAX_TURN_SECONDS")) {
                char* end = nullptr;
                const long seconds = std::strtol(value, &end, 10);
                if (end != value && *end == '\0' && seconds >= 1 && seconds <= 300) {
                    max_turn_seconds = (int)seconds;
                    turn = core_realtime::TurnBuffer((size_t)16000 * max_turn_seconds);
                } else {
                    fprintf(stderr, "realtime: CRISPASR_NEMOTRON_MAX_TURN_SECONDS must be 1..300; using 30\n");
                }
            }
        }
    }

    const char* turn_detection() const { return turns ? "semantic_vad" : server_vad ? "server_vad" : "client_commit"; }

    void send_error(const std::string& message) {
        nlohmann::json evt;
        evt["type"] = "error";
        evt["error"] = {{"type", "invalid_request_error"}, {"message", message}};
        ws_send_text(client_fd, evt.dump());
    }

    // This session is handled by one connection thread. The model lock also
    // protects destruction/reset of native ASR state shared with other sessions.
    void fail_required_vad(const char* message) {
        if (vad_failed)
            return;
        vad_failed = true;
        server_vad = speech_active = user_speaking = false;
        turns.reset();
        stream_vad.reset();
        {
            std::unique_lock<std::mutex> lock(*model_mutex);
            realtime.reset();
        }
        clear_turn();
        vad_window.clear();
        vad_samples_since_eval = vad_pending_samples = 0;
        send_simple_event("input_audio_buffer.vad_failed");
        send_error(std::string(message) + " (require_vad/strict_pipeline); reconnect to start a new session");
    }

    // session.update: `config` is OpenAI's turn_detection object, or null for
    // client commits. An open turn is committed before the mode changes.
    void set_turn_detection(const nlohmann::json& config) {
        if (vad_failed)
            return;
        if (config.is_null() && crispasr_compute_strict_reqs(rp).vad) {
            send_error("turn detection cannot be disabled while VAD is required");
            return;
        }
        const std::string type = config.is_object() ? config.value("type", "") : "";
        decltype(turns) next{nullptr, crispasr_turns_free};
        nlohmann::json ignored = nlohmann::json::array();
        if (type == "semantic_vad") {
            if (!crispasr_vad_model_is_euphon(rp.vad_model)) {
                send_error("semantic_vad needs a server started with an Euphon VAD-R model (-vm euphon)");
                return;
            }
            next.reset(crispasr_turns_open(rp.vad_model.c_str(), rp.n_threads));
            if (!next) {
                if (crispasr_compute_strict_reqs(rp).vad)
                    fail_required_vad("the required turn detection model could not be loaded");
                else
                    send_error("the turn detection model could not be loaded");
                return;
            }
        } else if (type == "server_vad" ? !vad_configured() : !config.is_null()) {
            send_error(type == "server_vad" ? "server_vad needs a server started with --vad"
                                            : "turn_detection must be semantic_vad, server_vad or null");
            return;
        }
        if (config.is_object()) {
            for (const auto& [name, value] : config.items()) {
                const bool known = next && (value.is_number() || value.is_boolean()) &&
                                   crispasr_turns_set_option(next.get(), name.c_str(),
                                                             value.is_boolean() ? (double)value.get<bool>()
                                                                                : value.get<double>()) == 0;
                if (!known && name != "type")
                    ignored.push_back(name);
            }
        }
        if (server_vad && crispasr_compute_strict_reqs(rp).vad && vad_pending_samples > 0) {
            append_with_vad(nullptr, 0, true);
            if (vad_failed)
                return;
        }
        if (!turn.empty())
            handle_commit();
        turns = std::move(next);
        server_vad = type == "server_vad";
        speech_active = user_speaking = false;
        vad_window.clear();
        vad_samples_since_eval = vad_pending_samples = 0;
        vad_window_start = turns_start = committed_until = stream_samples;

        nlohmann::json evt;
        evt["type"] = "session.updated";
        evt["turn_detection"] = turn_detection();
        evt["ignored"] = ignored;
        ws_send_text(client_fd, evt.dump());
    }

    bool vad_configured() const { return (rp.vad || crispasr_compute_strict_reqs(rp).vad) && !rp.vad_model.empty(); }

    void send_simple_event(const char* type) {
        nlohmann::json evt;
        evt["type"] = type;
        ws_send_text(client_fd, evt.dump());
    }

    void emit_partial(const std::string& partial) {
        std::string diff;
        if (partial.size() > text_sent.size() && partial.compare(0, text_sent.size(), text_sent) == 0)
            diff = partial.substr(text_sent.size());
        else if (partial != text_sent)
            diff = partial;
        if (!diff.empty()) {
            nlohmann::json evt;
            evt["type"] = "conversation.item.input_audio_transcription.delta";
            evt["delta"] = diff;
            ws_send_text(client_fd, evt.dump());
            text_sent = partial;
        }
    }

    bool append_realtime(const float* samples, int n_samples, bool flush) {
        if (!realtime)
            return false;
        const auto queued = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(*model_mutex);
        const auto started = std::chrono::steady_clock::now();
        turn_queue_wait_ms += std::chrono::duration<double, std::milli>(started - queued).count();
        const bool ok = realtime->append(samples, n_samples, flush,
                                         [&](const std::string& partial, bool) { emit_partial(partial); });
        turn_processing_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        return ok;
    }

    void append_asr(const float* samples, size_t count) {
        if (vad_failed)
            return;
        size_t offset = 0;
        while (offset < count) {
            const auto appended = turn.append(samples + offset, count - offset);
            audio_received_samples += appended.consumed;
            if (realtime && appended.consumed > 0 &&
                !append_realtime(samples + offset, (int)appended.consumed, false)) {
                realtime.reset();
                text_sent.clear();
                nlohmann::json evt;
                evt["type"] = "session.updated";
                evt["partial_transcription"] = false;
                evt["reason"] = "native_stream_failed_commit_fallback";
                ws_send_text(client_fd, evt.dump());
            }
            offset += appended.consumed;
            if (appended.full)
                handle_commit();
            else if (appended.consumed == 0)
                break;
        }
    }

    void trim_vad_window(size_t keep) {
        const size_t drop = vad_window.size() - std::min(keep, vad_window.size());
        vad_window.erase(vad_window.begin(), vad_window.begin() + (ptrdiff_t)drop);
        vad_window_start += (int64_t)drop;
    }

    // Starts the next turn. A stateful VAD keeps the samples after the last whole
    // frame, which it has not scored: without them it would have to start over.
    void clear_vad_window() {
        vad_pending_samples = vad_samples_since_eval = 0;
        const int64_t end = vad_window_start + (int64_t)vad_window.size();
        trim_vad_window(stream_vad ? (size_t)(end % 320) : 0);
    }

    // Samples to milliseconds of the audio received.
    static int64_t ms(int64_t samples) { return samples / 16; }

    void send_boundary(const char* type, const char* field, int64_t at) {
        nlohmann::json evt;
        evt["type"] = type;
        evt[field] = ms(at);
        ws_send_text(client_fd, evt.dump());
    }

    // `agent` has as many samples as `samples`, or is null while the agent is silent.
    void append_with_turns(const float* samples, const float* agent, size_t count) {
        if (vad_failed)
            return;
        constexpr size_t kStep = 1600; // 100 ms
        constexpr int64_t kPreRoll = 8000;
        for (size_t offset = 0; offset < count; offset += kStep) {
            const size_t n = std::min(kStep, count - offset);
            vad_window.insert(vad_window.end(), samples + offset, samples + offset + n);
            if (crispasr_turns_push(turns.get(), samples + offset, agent ? agent + offset : nullptr, (int)n) < 0) {
                if (crispasr_compute_strict_reqs(rp).vad) {
                    fail_required_vad("the required turn detection model failed to run");
                    return;
                }
                turns.reset(); // the client has to commit from here on
                send_simple_event("input_audio_buffer.vad_failed");
                append_asr(vad_window.data(), vad_window.size());
                append_asr(samples + offset + n, count - offset - n);
                vad_window.clear();
                return;
            }
            crispasr_turn_event e;
            while (crispasr_turns_next(turns.get(), &e) == 1) {
                const int64_t at = turns_start + std::llround(e.at_s * 16000);
                send_turn_event(e, at);
                if (e.type == CRISPASR_TURN_SPEECH_START) {
                    user_speaking = true;
                    user_speech_from = at;
                } else if (e.type == CRISPASR_TURN_SPEECH_END) {
                    user_speaking = false;
                } else if (e.type == CRISPASR_TURN_END_OF_TURN && speech_active) {
                    append_asr(vad_window.data(), vad_window.size());
                    speech_active = false;
                    send_boundary("input_audio_buffer.speech_stopped", "audio_end_ms", at);
                    if (at > committed_until)
                        handle_commit();
                    else
                        clear_turn(); // only silence since the client's own commit
                }
            }
            if (!speech_active && crispasr_turns_turn_open(turns.get())) {
                speech_active = true;
                const int64_t from = std::max(vad_window_start, user_speech_from - kPreRoll);
                vad_dropped_samples += (size_t)(from - vad_window_start);
                trim_vad_window(vad_window.size() - (size_t)(from - vad_window_start));
                send_boundary("input_audio_buffer.speech_started", "audio_start_ms", user_speech_from);
            }
            if (speech_active) {
                append_asr(vad_window.data(), vad_window.size());
                trim_vad_window(0);
            } else {
                // While the user speaks over the agent it is open whether this becomes a turn.
                const int64_t end = vad_window_start + (int64_t)vad_window.size();
                const int64_t speech = user_speaking ? end - user_speech_from : 0;
                const size_t keep = (size_t)std::min<int64_t>(speech, (int64_t)max_turn_seconds * 16000) + 16000;
                if (vad_window.size() > keep) {
                    vad_dropped_samples += vad_window.size() - keep;
                    trim_vad_window(keep);
                }
            }
        }
    }

    void send_turn_event(const crispasr_turn_event& e, int64_t at) {
        nlohmann::json evt;
        evt["type"] = "crispasr.turn_event";
        evt["event"] = crispasr_turn_event_name(e.type);
        evt["at_ms"] = ms(at);
        evt["decided_ms"] = ms(turns_start + std::llround(e.time_s * 16000));
        evt["probability"] = e.probability;
        if (e.type == CRISPASR_TURN_END_OF_TURN)
            evt["by_timeout"] = e.by_timeout != 0;
        ws_send_text(client_fd, evt.dump());
    }

    void append_audio(const std::vector<float>& samples, std::vector<float> agent) {
        if (vad_failed)
            return;
        stream_samples += (int64_t)samples.size();
        if (!turns) {
            append_with_vad(samples.data(), samples.size());
            return;
        }
        if (!agent.empty())
            agent.resize(samples.size(), 0.0f);
        append_with_turns(samples.data(), agent.empty() ? nullptr : agent.data(), samples.size());
    }

    void client_commit() {
        if (vad_failed)
            return;
        // Validate the last sub-100ms append before acknowledging a strict
        // turn; otherwise a client commit could bypass the next VAD check.
        if (server_vad && crispasr_compute_strict_reqs(rp).vad && vad_pending_samples > 0) {
            append_with_vad(nullptr, 0, true);
            if (vad_failed)
                return;
        }
        committed_until = stream_samples;
        if (!turns) { // with semantic_vad the turn goes on until the user has finished
            clear_vad_window();
            speech_active = false;
        }
        handle_commit();
    }

    void append_with_vad(const float* samples, size_t count, bool force_eval = false) {
        if (vad_failed)
            return;
        if (!server_vad) {
            append_asr(samples, count);
            return;
        }
        const bool required = crispasr_compute_strict_reqs(rp).vad;
        if (count > 0)
            vad_window.insert(vad_window.end(), samples, samples + count);
        vad_samples_since_eval += count;
        if (required)
            vad_pending_samples += count;
        else if (speech_active)
            append_asr(samples, count);
        const size_t eval_step = 1600; // 100 ms
        if (!force_eval && vad_samples_since_eval < eval_step)
            return;
        vad_samples_since_eval = 0;

        crispasr_vad_options opts;
        opts.threshold = rp.vad_threshold;
        opts.threshold_explicit = rp.vad_threshold_explicit;
        opts.min_speech_duration_ms = rp.vad_min_speech_duration_ms;
        opts.min_silence_duration_ms = rp.vad_min_silence_duration_ms;
        opts.speech_pad_ms = rp.vad_speech_pad_ms;
        opts.chunk_seconds = 0;
        opts.n_threads = rp.n_threads;
        bool load_failed = false;
        bool incremental_failed = false;
        std::vector<crispasr_audio_slice> slices;
        if (force_eval || !stream_vad ||
            !crispasr_stream_vad_slices(stream_vad.get(), vad_window.data(), (int)vad_window.size(), vad_window_start,
                                        vad_window_start, 16000, rp.vad_model.c_str(), opts, slices,
                                        &incremental_failed)) {
            if (incremental_failed && required) {
                fail_required_vad("the required incremental VAD model failed to load or run");
                return;
            }
            slices = crispasr_compute_vad_slices(vad_window.data(), (int)vad_window.size(), 16000, rp.vad_model.c_str(),
                                                 opts, &load_failed);
        }
        if (load_failed) {
            if (required) {
                fail_required_vad("the required VAD model failed to load or run");
                return;
            }
            server_vad = false;
            send_simple_event("input_audio_buffer.vad_failed");
            append_asr(vad_window.data(), vad_window.size());
            vad_window.clear();
            return;
        }
        const size_t pending = std::min(vad_pending_samples, vad_window.size());
        vad_pending_samples = 0;
        if (!speech_active && !slices.empty()) {
            speech_active = true;
            send_simple_event("input_audio_buffer.speech_started");
            // The inactive probe is capped at one second, so forwarding it all
            // gives the model a robust onset/pre-roll without unbounded silence.
            append_asr(vad_window.data(), vad_window.size());
        } else if (speech_active) {
            // Submit each strict batch to VAD before ASR callbacks or automatic
            // commits can observe it, including several accumulated small appends.
            // A successful incremental call may buffer its final partial frame.
            if (required && pending > 0)
                append_asr(vad_window.data() + vad_window.size() - pending, pending);
            const int silence_samples = rp.vad_min_silence_duration_ms * 16;
            const int trailing = slices.empty() ? (int)vad_window.size() : (int)vad_window.size() - slices.back().end;
            if (trailing >= silence_samples) {
                send_simple_event("input_audio_buffer.speech_stopped");
                // A forced check belongs to client_commit/session.update,
                // which will commit once after this validation succeeds.
                if (!force_eval)
                    handle_commit();
                speech_active = false;
                clear_vad_window();
                return;
            }
        }
        const size_t keep = speech_active ? 16000 * 3 : 16000;
        if (vad_window.size() > keep) {
            if (!speech_active)
                vad_dropped_samples += vad_window.size() - keep;
            trim_vad_window(keep);
        }
    }

    double process_audio() {
        if (turn.empty())
            return 0.0;
        const auto queued = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(*model_mutex);
        const auto started = std::chrono::steady_clock::now();
        turn_queue_wait_ms += std::chrono::duration<double, std::milli>(started - queued).count();
        backend->transcribe_streaming(turn.audio().data(), (int)turn.size(), 0, rp,
                                      [&](const std::string& partial, bool /*is_final*/) { emit_partial(partial); });
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    }

    void handle_commit() {
        if (vad_failed)
            return;
        const size_t committed_samples = turn.size();
        double processing_ms = 0.0;
        if (realtime && append_realtime(nullptr, 0, true)) {
            processing_ms = turn_processing_ms;
        } else {
            if (realtime) {
                realtime.reset();
                text_sent.clear();
            }
            processing_ms = turn_processing_ms + process_audio();
        }
        nlohmann::json evt;
        evt["type"] = "conversation.item.input_audio_transcription.completed";
        evt["transcript"] = text_sent;
        evt["audio_duration_ms"] = committed_samples * 1000 / 16000;
        evt["audio_received_duration_ms"] = (audio_received_samples + vad_dropped_samples) * 1000 / 16000;
        evt["audio_processed_duration_ms"] = committed_samples * 1000 / 16000;
        evt["queue_backlog_duration_ms"] = 0;
        evt["model_queue_wait_ms"] = turn_queue_wait_ms;
        evt["processing_ms"] = processing_ms;
        evt["end_to_end_processing_ms"] = processing_ms + turn_queue_wait_ms;
        evt["realtime_factor"] = processing_ms > 0.0 ? (committed_samples / 16.0) / processing_ms : 0.0;
        ws_send_text(client_fd, evt.dump());

        clear_turn();
    }

    void clear_turn() {
        turn.clear();
        if (realtime)
            realtime->reset();
        text_sent.clear();
        turn_processing_ms = 0.0;
        turn_queue_wait_ms = 0.0;
        audio_received_samples = 0;
        vad_dropped_samples = 0;
    }
};

static void rt_handle_connection(socket_t client_fd, CrispasrBackend* backend, std::mutex* model_mutex,
                                 whisper_params base_params) {
    char req_buf[8192];
    int req_len = 0;
    while (req_len < (int)sizeof(req_buf) - 1) {
        int n = recv(client_fd, req_buf + req_len, sizeof(req_buf) - 1 - req_len, 0);
        if (n <= 0)
            break;
        req_len += n;
        req_buf[req_len] = '\0';
        if (strstr(req_buf, "\r\n\r\n"))
            break;
    }
    if (req_len <= 0) {
        CLOSE_SOCKET(client_fd);
        return;
    }
    req_buf[req_len] = '\0';

    std::string req(req_buf);
    if (!ws_auth::is_authorized(req, g_rt_api_keys)) {
        const std::string unauth = ws_auth::unauthorized_response();
        send_all(client_fd, unauth.data(), unauth.size());
        CLOSE_SOCKET(client_fd);
        return;
    }

    const std::string ws_key = ws_auth::extract_header_value(req, "sec-websocket-key");
    if (ws_key.empty()) {
        const char* bad = "HTTP/1.1 400 Bad Request\r\n\r\n";
        send_all(client_fd, bad, strlen(bad));
        CLOSE_SOCKET(client_fd);
        return;
    }

    bool has_realtime_proto = false;
    (void)ws_auth::extract_subprotocol_api_key(req, &has_realtime_proto);

    std::string accept = ws_accept_key(ws_key);
    std::string resp = "HTTP/1.1 101 Switching Protocols\r\n"
                       "Upgrade: websocket\r\n"
                       "Connection: Upgrade\r\n"
                       "Sec-WebSocket-Accept: " +
                       accept + "\r\n";
    if (has_realtime_proto)
        resp += "Sec-WebSocket-Protocol: realtime\r\n";
    resp += "\r\n";
    if (!send_all(client_fd, resp.data(), resp.size())) {
        CLOSE_SOCKET(client_fd);
        return;
    }

    // Only allocate the backend realtime session after auth and handshake succeed.
    auto* sess = new rt_session(client_fd, backend, model_mutex, std::move(base_params));

    if (sess->vad_failed) {
        ws_send_close(sess->client_fd);
        CLOSE_SOCKET(sess->client_fd);
        delete sess;
        return;
    }

    nlohmann::json created;
    created["type"] = "session.created";
    created["turn_detection"] = sess->turn_detection();
    created["semantic_vad_available"] = crispasr_vad_model_is_euphon(sess->rp.vad_model);
    created["server_vad"] = sess->server_vad;
    created["partial_transcription"] = sess->realtime != nullptr;
    created["max_turn_seconds"] = sess->max_turn_seconds;
    ws_send_text(sess->client_fd, created.dump());

    std::vector<uint8_t> payload;
    while (g_rt_running.load() && !sess->vad_failed) {
        uint8_t opcode = 0;
        int len = ws_read_frame(sess->client_fd, payload, &opcode);
        if (len < 0)
            break;
        if (opcode == 0x08)
            break; // close
        if (opcode == 0x09) {
            if (payload.size() > 125)
                break; // a Ping carries at most 125 bytes
            if (!ws_send_pong(sess->client_fd, payload))
                break;
            continue;
        }

        if (opcode == 0x01 && len > 0) { // text
            std::string msg(payload.begin(), payload.end());
            try {
                auto j = nlohmann::json::parse(msg);
                std::string type = j.value("type", "");
                if (type == "input_audio_buffer.append") {
                    auto pcm = [&](const char* field) {
                        const auto pcm16 = base64_decode(j.value(field, ""));
                        std::vector<float> decoded(pcm16.size() / 2);
                        for (size_t i = 0; i < decoded.size(); i++) {
                            int16_t v;
                            std::memcpy(&v, pcm16.data() + 2 * i, 2);
                            decoded[i] = (float)v / 32768.0f;
                        }
                        return decoded;
                    };
                    const std::vector<float> audio = pcm("audio");
                    if (!audio.empty())
                        sess->append_audio(audio, pcm("agent_audio"));
                } else if (type == "input_audio_buffer.commit") {
                    sess->client_commit();
                } else if (type == "session.update") {
                    // Where OpenAI's API has turn_detection, now and in its beta.
                    // Without one, as vLLM clients send it, nothing changes.
                    for (const char* path : {"/session/audio/input/turn_detection", "/session/turn_detection"}) {
                        const nlohmann::json::json_pointer at(path);
                        if (j.contains(at)) {
                            sess->set_turn_detection(j.at(at));
                            break;
                        }
                    }
                }
            } catch (...) {
            }
        }
    }

    ws_send_close(sess->client_fd);
    CLOSE_SOCKET(sess->client_fd);
    delete sess;
}

static void rt_listener_thread(CrispasrBackend* backend, std::mutex* model_mutex, whisper_params base_params) {
    while (g_rt_running.load()) {
        // select() with a timeout, not a bare accept(): closing a listening socket
        // does not wake a blocked accept() on Linux, so realtime_server_stop()'s
        // join would hang and the server could not shut down.
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(g_rt_listen_fd, &rfds);
        struct timeval tv = {1, 0};
        if (select((int)g_rt_listen_fd + 1, &rfds, nullptr, nullptr, &tv) <= 0)
            continue;
        struct sockaddr_storage addr;
        socklen_t addr_len = sizeof(addr);
        socket_t client = accept(g_rt_listen_fd, (struct sockaddr*)&addr, &addr_len);
        if (client == INVALID_SOCKET) {
            continue;
        }
        std::thread(rt_handle_connection, client, backend, model_mutex, base_params).detach();
    }
}

int realtime_server_start(CrispasrBackend* backend, std::mutex& model_mutex, const whisper_params& base_params,
                          int port, const std::string& host, const std::vector<std::string>& api_keys) {
    if (g_rt_running.load())
        return 0;
    if (crispasr_compute_strict_reqs(base_params).vad && base_params.vad_model.empty()) {
        fprintf(stderr, "realtime: required VAD model was not resolved; refusing to start\n");
        return -1;
    }
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif

    g_rt_api_keys = api_keys;
    std::string bind_host;
    g_rt_listen_fd = ws_bind::listen_tcp(host.c_str(), port, &bind_host);
    if (g_rt_listen_fd == INVALID_SOCKET) {
        fprintf(stderr, "realtime: bind(%s:%d) failed (errno=%d)\n", bind_host.c_str(), port, SOCKET_ERRNO);
        g_rt_api_keys.clear();
        return -1;
    }

    g_rt_running.store(true);
    g_rt_thread = std::thread(rt_listener_thread, backend, &model_mutex, base_params);

    fprintf(stderr, "realtime: vLLM Realtime WebSocket listening on ws://%s:%d/v1/realtime\n", bind_host.c_str(), port);
    return 0;
}

void realtime_server_stop() {
    if (!g_rt_running.load())
        return;
    g_rt_running.store(false);
    if (g_rt_thread.joinable())
        g_rt_thread.join(); // the select() loop exits within ~1 s
    if (g_rt_listen_fd != INVALID_SOCKET) {
        CLOSE_SOCKET(g_rt_listen_fd);
        g_rt_listen_fd = INVALID_SOCKET;
    }
    g_rt_api_keys.clear();
}
