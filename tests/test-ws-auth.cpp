// test-ws-auth.cpp — unit + socket tests for WebSocket host binding and API-key
// authentication (#699).

#include <catch2/catch_test_macros.hpp>

#include "ws_auth.h"
#include "ws_bind.h"

#include <string>
#include <vector>

namespace {

std::string make_upgrade_req(const std::string& path = "/v1/realtime", const std::string& extra_headers = "") {
    return "GET " + path +
           " HTTP/1.1\r\n"
           "Host: 127.0.0.1:8082\r\n"
           "Upgrade: websocket\r\n"
           "Connection: Upgrade\r\n"
           "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
           "Sec-WebSocket-Version: 13\r\n" +
           extra_headers + "\r\n";
}

} // namespace

TEST_CASE("ws_auth: open when no API keys are configured", "[unit][realtime][ws]") {
    const std::vector<std::string> no_keys;
    REQUIRE(ws_auth::is_authorized(make_upgrade_req(), no_keys));
}

TEST_CASE("ws_auth: rejects missing or wrong API key", "[unit][realtime][ws]") {
    const std::vector<std::string> keys = {"secret-one", "secret-two"};
    REQUIRE_FALSE(ws_auth::is_authorized(make_upgrade_req(), keys));
    REQUIRE_FALSE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime", "Authorization: Bearer wrong\r\n"), keys));
    REQUIRE_FALSE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime", "X-API-Key: wrong\r\n"), keys));
    REQUIRE_FALSE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime?api_key=wrong"), keys));
    REQUIRE_FALSE(ws_auth::is_authorized(
        make_upgrade_req("/v1/realtime", "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.wrong\r\n"), keys));
}

TEST_CASE("ws_auth: accepts Authorization Bearer, X-API-Key, query param, and subprotocol", "[unit][realtime][ws]") {
    const std::vector<std::string> keys = {"secret-one", "sec+ret/two"};

    // Authorization: Bearer (standard + lowercase)
    REQUIRE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime", "Authorization: Bearer secret-one\r\n"), keys));
    REQUIRE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime", "authorization: bearer   secret-one \r\n"), keys));

    // X-API-Key
    REQUIRE(ws_auth::is_authorized(make_upgrade_req("/", "X-API-Key: secret-one\r\n"), keys));
    REQUIRE(ws_auth::is_authorized(make_upgrade_req("/", "x-api-key: sec+ret/two\r\n"), keys));

    // ?api_key= query parameter (plain, multi-param, percent-encoded, with fragment)
    REQUIRE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime?api_key=secret-one"), keys));
    REQUIRE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime?model=nemotron&api_key=secret-one&lang=en"), keys));
    REQUIRE(ws_auth::is_authorized(make_upgrade_req("/v1/realtime?api_key=sec%2Bret%2Ftwo#frag"), keys));

    // OpenAI Realtime browser subprotocol convention
    bool has_realtime = false;
    const std::string sub_req =
        make_upgrade_req("/v1/realtime", "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.secret-one\r\n");
    REQUIRE(ws_auth::extract_subprotocol_api_key(sub_req, &has_realtime) == "secret-one");
    REQUIRE(has_realtime);
    REQUIRE(ws_auth::is_authorized(sub_req, keys));
}

TEST_CASE("ws_auth: ignores fake headers after end-of-headers", "[unit][realtime][ws]") {
    const std::vector<std::string> keys = {"secret-one"};
    const std::string req = make_upgrade_req() + "Authorization: Bearer secret-one\r\n";
    REQUIRE_FALSE(ws_auth::is_authorized(req, keys));
}

TEST_CASE("ws_auth: unauthorized_response is well-formed HTTP 401", "[unit][realtime][ws]") {
    const std::string resp = ws_auth::unauthorized_response();
    REQUIRE(resp.rfind("HTTP/1.1 401 Unauthorized\r\n", 0) == 0);
    const size_t sep = resp.find("\r\n\r\n");
    REQUIRE(sep != std::string::npos);
    const std::string body = resp.substr(sep + 4);
    REQUIRE(resp.find("Content-Length: " + std::to_string(body.size()) + "\r\n") != std::string::npos);
}

TEST_CASE("ws_bind: honors loopback host instead of binding 0.0.0.0", "[unit][realtime][ws]") {
#ifdef _WIN32
    WSADATA wsa;
    REQUIRE(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
#endif
    auto check_loopback = [](const char* host_arg) {
        std::string bound_host;
        ws_bind::socket_t fd = ws_bind::listen_tcp(host_arg, 0, &bound_host);
        REQUIRE(fd != ws_bind::invalid_socket());

        struct sockaddr_storage ss = {};
        socklen_t len = sizeof(ss);
        REQUIRE(getsockname(fd, reinterpret_cast<struct sockaddr*>(&ss), &len) == 0);
        if (ss.ss_family == AF_INET) {
            const auto* sin = reinterpret_cast<const struct sockaddr_in*>(&ss);
            REQUIRE(ntohl(sin->sin_addr.s_addr) == INADDR_LOOPBACK);
        } else {
            REQUIRE(ss.ss_family == AF_INET6);
            const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(&ss);
            REQUIRE(IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr) != 0);
        }
        ws_bind::close_socket(fd);
    };

    check_loopback("127.0.0.1");
    check_loopback("");
    check_loopback(nullptr);
    check_loopback("localhost");

    // Explicit 0.0.0.0 binds INADDR_ANY.
    ws_bind::socket_t any_fd = ws_bind::listen_tcp("0.0.0.0", 0);
    REQUIRE(any_fd != ws_bind::invalid_socket());
    struct sockaddr_in sin = {};
    socklen_t sin_len = sizeof(sin);
    REQUIRE(getsockname(any_fd, reinterpret_cast<struct sockaddr*>(&sin), &sin_len) == 0);
    REQUIRE(sin.sin_family == AF_INET);
    REQUIRE(ntohl(sin.sin_addr.s_addr) == INADDR_ANY);
    ws_bind::close_socket(any_fd);
}
