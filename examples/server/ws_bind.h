// ws_bind.h — cross-platform TCP listener bind helper for WebSocket servers.
//
// Resolves `host` via getaddrinfo() so `--host 127.0.0.1`, `--host 0.0.0.0`,
// `--host ::1`, `--host localhost`, or a specific interface IP binds only the
// requested interface instead of hardcoding INADDR_ANY (0.0.0.0).

#pragma once

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace ws_bind {

#ifdef _WIN32
using socket_t = SOCKET;
inline void close_socket(socket_t fd) {
    closesocket(fd);
}
inline int last_socket_errno() {
    return WSAGetLastError();
}
#else
using socket_t = int;
constexpr socket_t kInvalidSocket = -1;
inline void close_socket(socket_t fd) {
    close(fd);
}
inline int last_socket_errno() {
    return errno;
}
#endif

inline socket_t invalid_socket() {
#ifdef _WIN32
    return INVALID_SOCKET;
#else
    return kInvalidSocket;
#endif
}

// Create, bind, and listen on a TCP socket for (host, port).
// Empty/null `host` defaults to "127.0.0.1" (loopback-only).
// For non-IPv6-literal hosts (including "localhost"), prefers AF_INET first so
// IPv4 clients connecting to 127.0.0.1 match httplib::Server::listen().
inline socket_t listen_tcp(const char* host, int port, std::string* resolved_host_out = nullptr) {
    const std::string bind_host = (host && host[0] != '\0') ? std::string(host) : std::string("127.0.0.1");
    if (resolved_host_out)
        *resolved_host_out = bind_host;

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);

    const bool is_ipv6_literal = bind_host.find(':') != std::string::npos;
    const int families[2] = {is_ipv6_literal ? AF_INET6 : AF_INET, AF_UNSPEC};
    const int n_passes = is_ipv6_literal ? 1 : 2;

    for (int pass = 0; pass < n_passes; ++pass) {
        struct addrinfo hints = {};
        hints.ai_family = families[pass];
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_protocol = IPPROTO_TCP;
        hints.ai_flags = AI_PASSIVE;

        struct addrinfo* res = nullptr;
        if (getaddrinfo(bind_host.c_str(), port_str, &hints, &res) != 0 || !res)
            continue;

        for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            socket_t fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (fd == invalid_socket())
                continue;
            int opt = 1;
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
            if (bind(fd, rp->ai_addr, static_cast<int>(rp->ai_addrlen)) == 0 && listen(fd, 4) == 0) {
                freeaddrinfo(res);
                return fd;
            }
            close_socket(fd);
        }
        freeaddrinfo(res);
    }
    return invalid_socket();
}

} // namespace ws_bind
