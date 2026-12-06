#include "server.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mi {

namespace {

constexpr size_t MAX_HEADER_BYTES = 256ull * 1024ull;
constexpr size_t MAX_BODY_BYTES   = 64ull * 1024ull * 1024ull;
constexpr size_t MAX_TRAILER_BYTES = 64ull * 1024ull;
constexpr int    MAX_ACTIVE_CONNS = 32;
constexpr size_t MAX_IMAGES_PER_REQUEST = 128;

std::atomic<bool> g_shutdown_requested{false};

void handle_shutdown_signal(int) {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

using SteadyClock = std::chrono::steady_clock;

ssize_t recv_some_interruptible(int fd, char* buf, size_t cap,
                                SteadyClock::time_point deadline,
                                bool& timed_out) {
    timed_out = false;
    while (true) {
        if (g_shutdown_requested.load(std::memory_order_relaxed)) {
            errno = EINTR;
            return -1;
        }
        auto now = SteadyClock::now();
        if (now >= deadline) {
            timed_out = true;
            errno = ETIMEDOUT;
            return -1;
        }
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, slice_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        ssize_t n = recv(fd, buf, cap, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
        }
        return n;
    }
}

bool is_client_disconnected(int fd, bool detect_fin = false) {
    if (fd < 0) return true;
    // POLLOUT and SO_ERROR report a reset or broken pipe on the write side. They do not fire for a client
    // that half-closed with SHUT_WR, which is valid on a Connection: close socket.
    // With detect_fin (non-streaming keep-alive requests, where the client does not half-close before
    // the response), a read-side FIN seen by recv(MSG_PEEK) == 0 also counts: the client called close().
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = detect_fin ? static_cast<short>(POLLOUT | POLLIN) : static_cast<short>(POLLOUT);
    pfd.revents = 0;
    int pr = poll(&pfd, 1, 0);
    if (pr < 0) {
        return (errno != EINTR && errno != EAGAIN);
    }
    if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return true;
    }
    int so_err = 0;
    socklen_t err_len = sizeof(so_err);
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) == 0 && so_err != 0) {
        return true;
    }
    if (detect_fin && pr > 0 && (pfd.revents & POLLIN)) {
        char peek_byte = 0;
        ssize_t n = recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

bool send_all_timeout(int fd, const char* data, size_t len, int max_wait_ms) {
    size_t sent = 0;
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(max_wait_ms);
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_DONTWAIT);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;

        // The send buffer is full. Wait in slices of at most 250 ms so a shutdown request is seen promptly.
        if (g_shutdown_requested.load(std::memory_order_relaxed)) return false;
        auto now = SteadyClock::now();
        if (now >= deadline) return false;
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, slice_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
    }
    return true;
}

bool send_all(int fd, const char* data, size_t len) {
    return send_all_timeout(fd, data, len, 30000);
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

// Bounded asynchronous SSE socket writer. Enqueueing a delta under infer_mtx does not block on send().
// A stalled or slow client hits the 5 s write timeout or the 4 MiB queue cap, which marks the writer
// broken, so it cannot hold infer_mtx against other requests.
struct AsyncSseWriter {
    static constexpr size_t MAX_QUEUED_BYTES = 4ull * 1024ull * 1024ull;
    int fd = -1;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::string> queue;
    size_t queued_bytes = 0;
    bool closing = false;
    std::atomic<bool> broken{false};
    std::thread worker;

    void start(int client_fd) {
        if (worker.joinable() || client_fd < 0) return;
        fd = client_fd;
        worker = std::thread([this]() {
            while (true) {
                std::string chunk;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() {
                        return !queue.empty() || closing || broken.load(std::memory_order_relaxed);
                    });
                    if (broken.load(std::memory_order_relaxed)) break;
                    if (queue.empty()) {
                        if (closing) break;
                        continue;
                    }
                    chunk = std::move(queue.front());
                    queue.pop_front();
                    while (!queue.empty() && chunk.size() < 65536u) {
                        chunk += queue.front();
                        queue.pop_front();
                    }
                    queued_bytes = (queued_bytes >= chunk.size()) ? (queued_bytes - chunk.size()) : 0u;
                }
                if (!chunk.empty() && !send_all_timeout(fd, chunk.data(), chunk.size(), 5000)) {
                    broken.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    }

    bool enqueue(std::string data) {
        if (broken.load(std::memory_order_acquire)) return false;
        if (data.empty()) return true;
        if (!worker.joinable()) return false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (closing || queued_bytes + data.size() > MAX_QUEUED_BYTES) {
                broken.store(true, std::memory_order_release);
                cv.notify_one();
                return false;
            }
            queued_bytes += data.size();
            queue.push_back(std::move(data));
        }
        cv.notify_one();
        return true;
    }

    bool ok() const noexcept { return !broken.load(std::memory_order_acquire); }

    void finish() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            closing = true;
        }
        cv.notify_one();
        worker.join();
    }

    ~AsyncSseWriter() { finish(); }
};

void drain_and_halfclose_on_error(int fd) {
    if (fd < 0) return;
    // Send FIN and drain the request bytes already buffered. Closing with unread data makes macOS send
    // RST, which can discard the 400/413/431 error body before the client reads it.
    shutdown(fd, SHUT_WR);
    char sink[4096];
    size_t drained = 0;
    while (drained < 65536) {
        ssize_t n = recv(fd, sink, sizeof(sink), MSG_DONTWAIT);
        if (n <= 0) break;
        drained += static_cast<size_t>(n);
    }
}

std::string make_openai_error_json(const std::string& msg, const char* type = "invalid_request_error") {
    Json::Object inner;
    inner["message"] = msg;
    inner["type"] = type;
    inner["code"] = nullptr;
    Json::Object wrap;
    wrap["error"] = std::move(inner);
    return Json(std::move(wrap)).dump();
}

std::string make_anthropic_error_json(const std::string& msg, const char* type = "invalid_request_error") {
    Json::Object inner;
    inner["type"] = type;
    inner["message"] = msg;
    Json::Object wrap;
    wrap["type"] = "error";
    wrap["error"] = std::move(inner);
    return Json(std::move(wrap)).dump();
}

// Response header lines for an allowed origin; empty when the request needs none.
std::string cors_header_lines(const std::string& cors_origin) {
    if (cors_origin.empty()) return {};
    std::string out = "Access-Control-Allow-Origin: " + cors_origin + "\r\n";
    if (cors_origin != "*") out += "Vary: Origin\r\n";
    return out;
}

bool send_json_response(int fd, int status, const std::string& status_text, const std::string& body,
                        const std::string& cors_origin = {}, bool head_only = false, int timeout_ms = 30000) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n";
    oss << cors_header_lines(cors_origin);
    oss << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    if (!head_only) {
        oss << body;
    }
    std::string wire = oss.str();
    return send_all_timeout(fd, wire.data(), wire.size(), timeout_ms);
}

// Sends an error in the format of the API the request came in on.
void send_error_response(int fd, bool is_anthropic, int status, const char* status_text, const char* anth_type,
                         const std::string& msg, const std::string& cors) {
    if (is_anthropic) {
        send_json_response(fd, status, status_text, make_anthropic_error_json(msg, anth_type), cors);
    } else {
        const char* oai_type = (status >= 500) ? "server_error" : "invalid_request_error";
        send_json_response(fd, status, status_text, make_openai_error_json(msg, oai_type), cors);
    }
}

std::string trim_ows(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t')) --b;
    return std::string(sv.substr(a, b - a));
}

bool is_valid_http_token_char(unsigned char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool parse_strict_u64_dec(const std::string& s, size_t& out) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &ep, 10);
    if (errno == ERANGE || ep != s.c_str() + s.size()) return false;
    out = static_cast<size_t>(v);
    return true;
}

bool parse_strict_chunk_hex(std::string_view line, size_t& out) {
    // Reject whitespace before the chunk size and any CR, LF or control character in the line, chunk
    // extensions included (RFC 9112 §7.1.1). Accepting them allows request smuggling.
    if (line.empty() || line[0] == ' ' || line[0] == '\t') return false;
    for (unsigned char c : line) {
        if ((c < 0x20u && c != '\t') || c == 0x7Fu) return false;
    }
    // Strip an optional chunk extension ";...". Whitespace is allowed only right before the ';'.
    size_t semi = line.find(';');
    if (semi != std::string_view::npos) {
        line = line.substr(0, semi);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
    }
    if (line.empty()) return false;
    std::string s(line);
    for (unsigned char c : s) {
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    errno = 0;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &ep, 16);
    if (errno == ERANGE || ep != s.c_str() + s.size()) return false;
    out = static_cast<size_t>(v);
    return true;
}

// Request headers the server acts on, beyond message framing.
struct RequestHeaders {
    std::string origin;
    std::string host;
    std::string authorization;
    std::string x_api_key;
    std::string cors_request_headers;
};

// Parses an HTTP authority ("host[:port]" or "[ipv6][:port]") strictly, rejecting userinfo, path,
// query/fragment delimiters, whitespace/control chars, malformed IPv6 brackets, or invalid ports.
// On success, host_out is lowercased (an IPv6 literal keeps its brackets).
bool parse_authority_host(std::string_view authority, std::string& host_out) {
    host_out.clear();
    if (authority.empty()) return false;
    for (unsigned char c : authority) {
        if (c <= 0x20u || c == 0x7Fu || c == '@' || c == '/' || c == '?' || c == '#' || c == '\\') {
            return false;
        }
    }
    auto parse_port = [](std::string_view port_sv) -> bool {
        if (port_sv.empty() || port_sv.size() > 5) return false;
        unsigned int port = 0;
        for (unsigned char c : port_sv) {
            if (c < '0' || c > '9') return false;
            port = port * 10u + static_cast<unsigned int>(c - '0');
        }
        return port <= 65535u;
    };

    if (authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string_view::npos || rb < 2) return false;
        const std::string inner(authority.substr(1, rb - 1));
        in6_addr a6{};
        if (inet_pton(AF_INET6, inner.c_str(), &a6) != 1) return false;
        const std::string_view rest = authority.substr(rb + 1);
        if (!rest.empty()) {
            if (rest.front() != ':' || !parse_port(rest.substr(1))) return false;
        }
        host_out = to_lower_ascii(std::string(authority.substr(0, rb + 1)));
        return true;
    }

    if (authority.find('[') != std::string_view::npos || authority.find(']') != std::string_view::npos) {
        return false;
    }
    const size_t colon = authority.find(':');
    std::string_view host_sv = authority;
    if (colon != std::string_view::npos) {
        if (authority.find(':', colon + 1) != std::string_view::npos) return false;
        if (!parse_port(authority.substr(colon + 1))) return false;
        host_sv = authority.substr(0, colon);
    }
    if (host_sv.empty()) return false;
    for (unsigned char c : host_sv) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
        if (!ok) return false;
    }
    host_out = to_lower_ascii(std::string(host_sv));
    return true;
}

bool has_suffix(const std::string& s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

enum class HostKind { NAME, IP, LOOPBACK_IP };

HostKind classify_host(const std::string& host) {
    in_addr a4{};
    if (inet_pton(AF_INET, host.c_str(), &a4) == 1) {
        return ((ntohl(a4.s_addr) >> 24) == 127u) ? HostKind::LOOPBACK_IP : HostKind::IP;
    }
    in6_addr a6{};
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']' &&
        inet_pton(AF_INET6, host.substr(1, host.size() - 2).c_str(), &a6) == 1) {
        return IN6_IS_ADDR_LOOPBACK(&a6) ? HostKind::LOOPBACK_IP : HostKind::IP;
    }
    return HostKind::NAME;
}

// A page served from this machine: http(s)://localhost, *.localhost, 127.x.x.x or [::1], any port.
bool is_local_web_origin(std::string_view origin) {
    const size_t sep = origin.find("://");
    if (sep == std::string_view::npos) return false;
    const std::string_view scheme = origin.substr(0, sep);
    if (scheme != "http" && scheme != "https") return false;
    std::string host;
    if (!parse_authority_host(origin.substr(sep + 3), host)) return false;
    return host == "localhost" || has_suffix(host, ".localhost") || classify_host(host) == HostKind::LOOPBACK_IP;
}

// Value for Access-Control-Allow-Origin, or empty when the origin may not call the server.
std::string allowed_cors_origin(const ServerConfig& cfg, const std::string& origin) {
    if (cfg.cors_origin == "*") return "*";
    if (origin.empty()) return {};
    if (origin == cfg.cors_origin || is_local_web_origin(origin)) return origin;
    return {};
}

// Sanitizes Access-Control-Request-Headers to a comma-separated list of valid HTTP header token names.
std::string sanitize_cors_request_headers(const std::string& raw) {
    if (raw.empty()) return {};
    std::string out;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string_view part = (comma == std::string::npos)
            ? std::string_view(raw).substr(start)
            : std::string_view(raw).substr(start, comma - start);
        std::string tok = trim_ows(part);
        if (!tok.empty()) {
            bool ok = true;
            for (unsigned char c : tok) {
                if (!is_valid_http_token_char(c)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                if (!out.empty()) out += ", ";
                out += tok;
            }
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// DNS rebinding makes a browser send a foreign page's requests to 127.0.0.1 with that page's name in Host.
// A server bound to loopback therefore accepts only IP literals and names that cannot be registered publicly.
bool is_allowed_host_header(const ServerConfig& cfg, const std::string& host_header) {
    std::string bind_host;
    const std::string bind_raw = (!cfg.host.empty() && cfg.host.find(':') != std::string::npos && cfg.host.front() != '[')
        ? ("[" + cfg.host + "]") : cfg.host;
    if (!parse_authority_host(bind_raw, bind_host)) return true;
    if (bind_host != "localhost" && classify_host(bind_host) != HostKind::LOOPBACK_IP) return true;
    if (host_header.empty()) return true; // HTTP/1.1 missing Host is already rejected with 400 in read_http_headers.
    std::string host;
    if (!parse_authority_host(host_header, host)) return false;
    if (host == "localhost" || classify_host(host) != HostKind::NAME) return true;
    return has_suffix(host, ".localhost") || has_suffix(host, ".local") || has_suffix(host, ".internal");
}

bool constant_time_equal(std::string_view a, std::string_view b) {
    unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ (b.empty() ? 0 : b[i % b.size()]));
    }
    return diff == 0;
}

bool has_valid_api_key(const ServerConfig& cfg, const RequestHeaders& hdr) {
    if (cfg.api_key.empty()) return true;
    if (constant_time_equal(hdr.x_api_key, cfg.api_key)) return true;
    constexpr std::string_view bearer = "bearer ";
    if (hdr.authorization.size() <= bearer.size() ||
        to_lower_ascii(hdr.authorization.substr(0, bearer.size())) != bearer) {
        return false;
    }
    return constant_time_equal(trim_ows(std::string_view(hdr.authorization).substr(bearer.size())), cfg.api_key);
}

struct HttpBodyState {
    std::string initial_bytes;
    size_t content_len = 0;
    bool chunked = false;
    bool expect_100 = false;
    bool is_http11 = false;
    SteadyClock::time_point body_deadline{};
};

bool read_http_headers(int fd, std::string& method, std::string& path, RequestHeaders& req_hdr,
                       HttpBodyState& body_st, int& err_status, std::string& err_msg, bool& client_keep_alive) {
    req_hdr = RequestHeaders{};
    body_st = HttpBodyState{};
    err_status = 0;
    err_msg.clear();
    method.clear();
    path.clear();
    client_keep_alive = false;

    const auto hdr_deadline = SteadyClock::now() + std::chrono::seconds(15);
    body_st.body_deadline = SteadyClock::now() + std::chrono::seconds(120);
    bool timed_out = false;

    std::string buf;
    std::vector<char> tmp(65536);
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), hdr_deadline, timed_out);
        if (n <= 0) {
            if (timed_out) {
                err_status = 408;
                err_msg = "Request header timeout";
            }
            return false;
        }
        const size_t prev_len = buf.size();
        const size_t search_from = (prev_len >= 3) ? (prev_len - 3) : 0;
        buf.append(tmp.data(), static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n", search_from);
        if (hdr_end == std::string::npos) {
            // Still inside the request line or headers. Reject a bare LF (including "\n\n") or a CR not
            // followed by LF now, without waiting for \r\n\r\n, EOF or the 15 s header timeout.
            const size_t scan_start = (prev_len > 0) ? (prev_len - 1) : 0;
            for (size_t k = scan_start; k < buf.size(); ++k) {
                if (buf[k] == '\n' && (k == 0 || buf[k - 1] != '\r')) {
                    err_status = 400;
                    err_msg = "Bare LF in HTTP request header";
                    return false;
                }
                if (buf[k] == '\r' && k + 1 < buf.size() && buf[k + 1] != '\n') {
                    err_status = 400;
                    err_msg = "Bare CR in HTTP request header";
                    return false;
                }
            }
            if (buf.size() > MAX_HEADER_BYTES) {
                err_status = 431;
                err_msg = "Request header fields too large";
                return false;
            }
        }
    }
    if (hdr_end > MAX_HEADER_BYTES) {
        err_status = 431;
        err_msg = "Request header fields too large";
        return false;
    }

    std::string_view hdrs(buf.data(), hdr_end);
    size_t first_nl = hdrs.find("\r\n");
    std::string_view req_line = (first_nl == std::string_view::npos) ? hdrs : hdrs.substr(0, first_nl);
    if (req_line.find('\r') != std::string_view::npos || req_line.find('\n') != std::string_view::npos) {
        err_status = 400;
        err_msg = "Malformed HTTP request line";
        return false;
    }
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp1 == 0 || sp2 == std::string_view::npos || sp2 == sp1 + 1 ||
        req_line.find(' ', sp2 + 1) != std::string_view::npos) {
        err_status = 400;
        err_msg = "Malformed HTTP request line";
        return false;
    }
    std::string_view method_sv = req_line.substr(0, sp1);
    std::string_view path_sv   = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
    std::string_view ver_sv    = req_line.substr(sp2 + 1);
    for (unsigned char c : method_sv) {
        if (!is_valid_http_token_char(c)) {
            err_status = 400;
            err_msg = "Invalid HTTP method";
            return false;
        }
    }
    for (unsigned char c : path_sv) {
        if (c <= 0x20u || c == 0x7Fu) {
            err_status = 400;
            err_msg = "Invalid HTTP request target";
            return false;
        }
    }
    if (ver_sv != "HTTP/1.1" && ver_sv != "HTTP/1.0") {
        err_status = 400;
        err_msg = "Unsupported or invalid HTTP version";
        return false;
    }
    const bool is_http11 = (ver_sv == "HTTP/1.1");
    method.assign(method_sv.data(), method_sv.size());
    path.assign(path_sv.data(), path_sv.size());

    bool has_content_len = false;
    bool has_transfer_enc = false;
    bool has_host = false;
    bool has_origin = false;
    size_t content_len = 0;
    bool chunked = false;
    bool expect_100 = false;
    bool saw_conn_close = false;
    bool saw_conn_keep_alive = false;

    if (first_nl != std::string_view::npos) {
        size_t pos = first_nl + 2;
        while (pos < hdrs.size()) {
            size_t nl = hdrs.find("\r\n", pos);
            std::string_view line = (nl == std::string_view::npos)
                ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
            // Reject a bare CR or LF inside a header line; accepting one allows request smuggling.
            if (line.find('\r') != std::string_view::npos || line.find('\n') != std::string_view::npos) {
                err_status = 400;
                err_msg = "Bare CR or LF in HTTP header";
                return false;
            }
            size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0) {
                err_status = 400;
                err_msg = "Malformed HTTP header line";
                return false;
            }
            // Reject whitespace or other non-token characters in a header field name (RFC 9110 §5.1, §5.6.2).
            std::string_view raw_name = line.substr(0, colon);
            for (unsigned char c : raw_name) {
                if (!is_valid_http_token_char(c)) {
                    err_status = 400;
                    err_msg = "Invalid HTTP header name";
                    return false;
                }
            }
            std::string name = to_lower_ascii(std::string(raw_name));
            std::string val  = trim_ows(line.substr(colon + 1));
            for (unsigned char c : val) {
                if ((c < 0x20u && c != '\t') || c == 0x7Fu) {
                    err_status = 400;
                    err_msg = "Invalid control character in HTTP header value";
                    return false;
                }
            }
            if (name == "content-length") {
                size_t parsed_cl = 0;
                if (!parse_strict_u64_dec(val, parsed_cl)) {
                    err_status = 400;
                    err_msg = "Invalid Content-Length header";
                    return false;
                }
                if (has_content_len && parsed_cl != content_len) {
                    err_status = 400;
                    err_msg = "Conflicting Content-Length headers";
                    return false;
                }
                if (parsed_cl > MAX_BODY_BYTES) {
                    err_status = 413;
                    err_msg = "Request body too large";
                    return false;
                }
                has_content_len = true;
                content_len = parsed_cl;
            } else if (name == "transfer-encoding") {
                if (!is_http11) {
                    err_status = 400;
                    err_msg = "Transfer-Encoding is not permitted in HTTP/1.0";
                    return false;
                }
                if (has_transfer_enc || to_lower_ascii(val) != "chunked") {
                    err_status = 400;
                    err_msg = "Unsupported or invalid Transfer-Encoding header";
                    return false;
                }
                has_transfer_enc = true;
                chunked = true;
            } else if (name == "expect") {
                if (to_lower_ascii(val) == "100-continue") {
                    expect_100 = true;
                } else {
                    err_status = 417;
                    err_msg = "Unsupported Expect header";
                    return false;
                }
            } else if (name == "connection") {
                std::string lv = to_lower_ascii(val);
                size_t tok_start = 0;
                while (tok_start <= lv.size()) {
                    size_t comma = lv.find(',', tok_start);
                    std::string_view part = (comma == std::string::npos)
                        ? std::string_view(lv).substr(tok_start)
                        : std::string_view(lv).substr(tok_start, comma - tok_start);
                    std::string tok = trim_ows(part);
                    if (tok == "close") saw_conn_close = true;
                    else if (tok == "keep-alive") saw_conn_keep_alive = true;
                    if (comma == std::string::npos) break;
                    tok_start = comma + 1;
                }
            } else if (name == "origin") {
                if (has_origin) {
                    err_status = 400;
                    err_msg = "Duplicate Origin header";
                    return false;
                }
                has_origin = true;
                req_hdr.origin = val;
            } else if (name == "host") {
                if (has_host) {
                    err_status = 400;
                    err_msg = "Duplicate Host header";
                    return false;
                }
                has_host = true;
                req_hdr.host = val;
            } else if (name == "authorization") {
                req_hdr.authorization = val;
            } else if (name == "x-api-key") {
                req_hdr.x_api_key = val;
            } else if (name == "access-control-request-headers") {
                req_hdr.cors_request_headers = val;
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 2;
        }
        if (has_transfer_enc && has_content_len) {
            err_status = 400;
            err_msg = "Conflicting Transfer-Encoding and Content-Length headers";
            return false;
        }
    }
    if (is_http11 && (!has_host || req_hdr.host.empty())) {
        err_status = 400;
        err_msg = "Missing Host header in HTTP/1.1 request";
        return false;
    }
    if (has_host && !req_hdr.host.empty()) {
        std::string parsed_host;
        if (!parse_authority_host(req_hdr.host, parsed_host)) {
            err_status = 400;
            err_msg = "Invalid Host header";
            return false;
        }
    }
    client_keep_alive = is_http11 ? !saw_conn_close : (saw_conn_keep_alive && !saw_conn_close);

    const size_t body_start = hdr_end + 4;
    body_st.initial_bytes.assign(buf.data() + body_start, buf.size() - body_start);
    body_st.content_len = content_len;
    body_st.chunked = chunked;
    body_st.expect_100 = expect_100;
    body_st.is_http11 = is_http11;
    return true;
}

bool read_http_body(int fd, HttpBodyState& body_st, std::string& body, int& err_status, std::string& err_msg) {
    body.clear();
    err_status = 0;
    err_msg.clear();

    const size_t initial_body = body_st.initial_bytes.size();
    if (body_st.expect_100 && body_st.is_http11) {
        const bool need_more = body_st.chunked ? (initial_body == 0) : (initial_body < body_st.content_len);
        if (need_more && !send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }

    bool timed_out = false;
    std::vector<char> tmp(65536);

    if (body_st.chunked) {
        constexpr size_t MAX_CHUNK_FRAMING_BYTES = 2ull * 1024ull * 1024ull;
        std::string raw = std::move(body_st.initial_bytes);
        body_st.initial_bytes.clear();
        size_t pos = 0;
        size_t framing_bytes = 0;
        while (true) {
            size_t line_end = std::string::npos;
            while ((line_end = raw.find("\r\n", pos)) == std::string::npos) {
                if (raw.size() - pos > 4096) {
                    err_status = 400;
                    err_msg = "Malformed chunk header";
                    return false;
                }
                ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_st.body_deadline, timed_out);
                if (n <= 0) {
                    if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                    return false;
                }
                raw.append(tmp.data(), static_cast<size_t>(n));
            }
            if (line_end - pos > 4096) {
                err_status = 400;
                err_msg = "Malformed chunk header";
                return false;
            }
            framing_bytes += (line_end - pos) + 2;
            if (framing_bytes > MAX_CHUNK_FRAMING_BYTES) {
                err_status = 413;
                err_msg = "Chunked framing overhead too large";
                return false;
            }
            size_t chunk_sz = 0;
            if (!parse_strict_chunk_hex(std::string_view(raw.data() + pos, line_end - pos), chunk_sz)) {
                err_status = 400;
                err_msg = "Invalid chunk size";
                return false;
            }
            pos = line_end + 2;
            if (chunk_sz == 0) {
                // Read the optional trailer headers and the final CRLF, so no unread data turns the close into RST.
                size_t trailer_bytes = 0;
                while (true) {
                    size_t tl_end = std::string::npos;
                    while ((tl_end = raw.find("\r\n", pos)) == std::string::npos) {
                        if (trailer_bytes + (raw.size() - pos) > MAX_TRAILER_BYTES) {
                            err_status = 400;
                            err_msg = "Chunked trailer too large";
                            return false;
                        }
                        ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_st.body_deadline, timed_out);
                        if (n <= 0) {
                            if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                            return false;
                        }
                        raw.append(tmp.data(), static_cast<size_t>(n));
                    }
                    if (tl_end == pos) {
                        pos += 2; // final empty line "\r\n"
                        break;
                    }
                    // Validate the trailer field: a token name, a colon, and no control characters in the value.
                    std::string_view tline(raw.data() + pos, tl_end - pos);
                    size_t tcolon = tline.find(':');
                    if (tcolon == std::string_view::npos || tcolon == 0) {
                        err_status = 400;
                        err_msg = "Malformed chunked trailer header";
                        return false;
                    }
                    for (unsigned char c : tline.substr(0, tcolon)) {
                        if (!is_valid_http_token_char(c)) {
                            err_status = 400;
                            err_msg = "Invalid chunked trailer header name";
                            return false;
                        }
                    }
                    for (unsigned char c : tline.substr(tcolon + 1)) {
                        if ((c < 0x20u && c != '\t') || c == 0x7Fu) {
                            err_status = 400;
                            err_msg = "Invalid control character in chunked trailer";
                            return false;
                        }
                    }
                    trailer_bytes += (tl_end - pos) + 2;
                    if (trailer_bytes > MAX_TRAILER_BYTES) {
                        err_status = 400;
                        err_msg = "Chunked trailer too large";
                        return false;
                    }
                    pos = tl_end + 2;
                }
                return true;
            }
            if (chunk_sz > MAX_BODY_BYTES || body.size() > MAX_BODY_BYTES - chunk_sz) {
                err_status = 413;
                err_msg = "Chunked request body too large";
                return false;
            }
            // Append the chunk payload to `body` as it arrives, so `raw` does not hold a second copy of the body.
            const size_t avail_data = std::min(chunk_sz, raw.size() - pos);
            if (avail_data > 0) {
                body.append(raw, pos, avail_data);
                pos += avail_data;
            }
            size_t rem_data = chunk_sz - avail_data;
            if (rem_data > 0) {
                raw.clear();
                pos = 0;
                while (rem_data > 0) {
                    const size_t want = std::min(tmp.size(), rem_data);
                    ssize_t n = recv_some_interruptible(fd, tmp.data(), want, body_st.body_deadline, timed_out);
                    if (n <= 0) {
                        if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                        return false;
                    }
                    body.append(tmp.data(), static_cast<size_t>(n));
                    rem_data -= static_cast<size_t>(n);
                }
            }
            while (raw.size() - pos < 2) {
                ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_st.body_deadline, timed_out);
                if (n <= 0) {
                    if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                    return false;
                }
                raw.append(tmp.data(), static_cast<size_t>(n));
            }
            if (raw[pos] != '\r' || raw[pos + 1] != '\n') {
                err_status = 400;
                err_msg = "Missing CRLF after chunk payload";
                return false;
            }
            pos += 2;
            framing_bytes += 2;
            if (framing_bytes > MAX_CHUNK_FRAMING_BYTES) {
                err_status = 413;
                err_msg = "Chunked framing overhead too large";
                return false;
            }
            if (pos >= 65536) {
                raw.erase(0, pos);
                pos = 0;
            }
        }
    }

    if (body_st.content_len > MAX_BODY_BYTES) {
        err_status = 413;
        err_msg = "Request body too large";
        return false;
    }
    if (body_st.content_len > 0) {
        // Reserve at most 256 KiB before the bytes arrive, so a Content-Length header alone cannot claim 64 MiB.
        body.reserve(std::min<size_t>(body_st.content_len, 262144u));
        const size_t copy_n = std::min(initial_body, body_st.content_len);
        body.assign(body_st.initial_bytes.data(), copy_n);
    }
    body_st.initial_bytes.clear();
    body_st.initial_bytes.shrink_to_fit();
    while (body.size() < body_st.content_len) {
        const size_t want = std::min(tmp.size(), body_st.content_len - body.size());
        ssize_t n = recv_some_interruptible(fd, tmp.data(), want, body_st.body_deadline, timed_out);
        if (n <= 0) {
            if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
            return false;
        }
        body.append(tmp.data(), static_cast<size_t>(n));
    }
    if (body.size() > body_st.content_len) body.resize(body_st.content_len);
    return true;
}

bool is_eos(int tok, const std::vector<int>& eos_ids) {
    for (int e : eos_ids) if (tok == e) return true;
    return false;
}

// Tool parameter types: tool_name -> (param_name -> "string" | "nullable_string" | "any" | a JSON Schema type name)
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

std::string classify_schema_param_type(const Json& pv) {
    if (!pv.is_object()) return "any";
    if (pv.contains("type")) {
        const Json& jt = pv["type"];
        if (jt.is_string()) return jt.as_string();
        if (jt.is_array()) {
            bool has_str = false, has_null = false, has_other = false;
            for (const auto& el : jt.as_array()) {
                if (!el.is_string()) { has_other = true; continue; }
                const auto& ts = el.as_string();
                if (ts == "string") has_str = true;
                else if (ts == "null") has_null = true;
                else has_other = true;
            }
            if (!has_other) {
                if (has_str && has_null) return "nullable_string";
                if (has_str) return "string";
                if (has_null) return "null";
            }
            return "any";
        }
    }
    auto inspect_union = [&](const char* key, bool& found) -> std::string {
        if (!pv.contains(key) || !pv[key].is_array()) return "";
        found = true;
        bool has_str = false, has_null = false, has_other = false;
        for (const auto& sub : pv[key].as_array()) {
            std::string st = classify_schema_param_type(sub);
            if (st == "string") has_str = true;
            else if (st == "nullable_string") { has_str = true; has_null = true; }
            else if (st == "null") has_null = true;
            else has_other = true;
        }
        if (!has_other) {
            if (has_str && has_null) return "nullable_string";
            if (has_str) return "string";
            if (has_null) return "null";
        }
        return "any";
    };
    bool found_union = false;
    std::string u = inspect_union("anyOf", found_union);
    if (found_union) return u;
    u = inspect_union("oneOf", found_union);
    if (found_union) return u;
    if (pv.contains("allOf") || pv.contains("$ref")) return "any";
    if (pv.contains("enum") && pv["enum"].is_array()) {
        bool has_str = false, has_null = false, has_other = false;
        for (const auto& ev : pv["enum"].as_array()) {
            if (ev.is_string()) has_str = true;
            else if (ev.is_null()) has_null = true;
            else has_other = true;
        }
        if (!has_other) {
            if (has_str && has_null) return "nullable_string";
            if (has_str) return "string";
            if (has_null) return "null";
        }
        return "any";
    }
    if (pv.contains("const")) {
        if (pv["const"].is_string()) return "string";
        if (pv["const"].is_null()) return "null";
        return "any";
    }
    // A property with no type, anyOf, oneOf, $ref, enum or const: its value is parsed as JSON when it is valid JSON.
    return "any";
}

ToolSchemaMap extract_tool_schemas(const Json& req) {
    ToolSchemaMap out;
    if (!req.contains("tools") || !req["tools"].is_array()) return out;
    for (const auto& t : req["tools"].as_array()) {
        if (!t.is_object()) continue;
        const Json& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
        if (!fn.contains("name") || !fn["name"].is_string()) continue;
        std::string name = fn["name"].as_string();
        const Json& params = fn.contains("parameters") ? fn["parameters"]
                           : (fn.contains("input_schema") ? fn["input_schema"] : fn);
        if (params.is_object() && params.contains("properties") && params["properties"].is_object()) {
            for (const auto& [pk, pv] : params["properties"].as_object()) {
                out[name][pk] = classify_schema_param_type(pv);
            }
        }
    }
    return out;
}

// Finds the </parameter> that closes a value in [from, limit). The value may itself contain "</parameter>".
size_t find_parameter_close(const std::string& body, size_t from, size_t limit) {
    size_t first_hit = std::string::npos;
    size_t search = from;
    while (search < limit) {
        size_t pos = body.find("</parameter>", search);
        if (pos == std::string::npos || pos + 12 > limit) return first_hit;
        if (first_hit == std::string::npos) first_hit = pos;
        size_t after = pos + 12;
        while (after < limit && (body[after] == ' ' || body[after] == '\t' || body[after] == '\n' || body[after] == '\r')) {
            ++after;
        }
        if (after >= limit ||
            (after + 11 <= limit && body.compare(after, 11, "<parameter=") == 0) ||
            (after + 11 <= body.size() && body.compare(after, 11, "</function>") == 0)) {
            return pos;
        }
        search = pos + 12;
    }
    return first_hit;
}

// Parses a Qwen XML tool call block:
//   <function=NAME>\n<parameter=K1>\nV1\n</parameter>\n...</function>
// Also accepts the JSON form {"name": "...", "arguments": {...}}.
// Returns false for a truncated or unclosed <function> or <parameter> tag, so a partial call is not emitted.
bool parse_qwen_tool_call(const std::string& body, const ToolSchemaMap& schemas,
                          std::string& out_name, std::string& out_args_json) {
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_end = body.find('>', fn_pos + 10);
        if (fn_end == std::string::npos) return false;
        size_t fn_close = body.rfind("</function>");
        if (fn_close == std::string::npos || fn_close <= fn_end) return false;

        out_name = body.substr(fn_pos + 10, fn_end - (fn_pos + 10));
        while (!out_name.empty() && std::isspace(static_cast<unsigned char>(out_name.back()))) out_name.pop_back();
        while (!out_name.empty() && std::isspace(static_cast<unsigned char>(out_name.front()))) out_name.erase(out_name.begin());
        if (out_name.empty()) return false;

        Json::Object args_obj;
        auto sit = schemas.find(out_name);
        size_t p = fn_end + 1;
        while (p < fn_close) {
            size_t ps = body.find("<parameter=", p);
            if (ps == std::string::npos || ps >= fn_close) break;
            size_t pe = body.find('>', ps + 11);
            if (pe == std::string::npos || pe >= fn_close) return false;
            std::string pname = body.substr(ps + 11, pe - (ps + 11));
            while (!pname.empty() && std::isspace(static_cast<unsigned char>(pname.back()))) pname.pop_back();
            while (!pname.empty() && std::isspace(static_cast<unsigned char>(pname.front()))) pname.erase(pname.begin());
            if (pname.empty()) return false;

            size_t vend = find_parameter_close(body, pe + 1, fn_close);
            if (vend == std::string::npos || vend >= fn_close) return false;
            std::string raw_val = body.substr(pe + 1, vend - (pe + 1));
            if (!raw_val.empty() && raw_val.front() == '\r') raw_val.erase(raw_val.begin());
            if (!raw_val.empty() && raw_val.front() == '\n') raw_val.erase(raw_val.begin());
            if (!raw_val.empty() && raw_val.back() == '\n') raw_val.pop_back();
            if (!raw_val.empty() && raw_val.back() == '\r') raw_val.pop_back();

            std::string expected_type = "string";
            if (sit != schemas.end()) {
                auto pit = sit->second.find(pname);
                if (pit != sit->second.end()) expected_type = pit->second;
            }

            if (expected_type == "nullable_string") {
                if (raw_val == "null") args_obj[pname] = nullptr;
                else args_obj[pname] = raw_val;
            } else if (expected_type != "string") {
                try {
                    args_obj[pname] = parse_json(raw_val);
                } catch (...) {
                    args_obj[pname] = raw_val;
                }
            } else {
                args_obj[pname] = raw_val;
            }
            p = vend + 12;
        }
        out_args_json = Json(std::move(args_obj)).dump();
        return true;
    }

    // JSON form: {"name": "...", "arguments": {...}}; "args" is accepted in place of "arguments".
    try {
        Json j = parse_json(body);
        if (j.is_object() && j.contains("name") && j["name"].is_string() && !j["name"].as_string().empty()) {
            out_name = j["name"].as_string();
            const Json* arg_field = nullptr;
            if (j.contains("arguments")) arg_field = &j["arguments"];
            else if (j.contains("args")) arg_field = &j["args"];
            if (!arg_field || arg_field->is_null()) {
                out_args_json = "{}";
                return true;
            }
            if (arg_field->is_object()) {
                out_args_json = arg_field->dump();
                return true;
            }
            if (arg_field->is_string()) {
                const std::string& s = arg_field->as_string();
                if (s.empty()) {
                    out_args_json = "{}";
                    return true;
                }
                Json parsed_args = parse_json(s);
                if (!parsed_args.is_object()) return false;
                out_args_json = parsed_args.dump();
                return true;
            }
            return false;
        }
    } catch (...) {}
    return false;
}

// Length of the longest suffix of `s` that is a proper prefix of `tag`; streaming holds those bytes back.
size_t partial_tag_overlap(const std::string& s, std::string_view tag) {
    size_t tlen = tag.size();
    if (tlen <= 1 || s.empty()) return 0;
    size_t max_k = std::min(s.size(), tlen - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (s.compare(s.size() - k, k, tag.data(), k) == 0) return k;
    }
    return 0;
}

// Moves every complete RFC 3629 UTF-8 code point from `buf` to `out`. Invalid bytes become U+FFFD.
void drain_valid_utf8(std::string& buf, std::string& out, bool flush_all) {
    static constexpr const char kRepl[4] = "\xEF\xBF\xBD";
    const size_t n = buf.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(buf[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        unsigned char b1_lo = 0x80u, b1_hi = 0xBFu;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2;
        } else if (b0 == 0xE0u) {
            need = 3; b1_lo = 0xA0u; b1_hi = 0xBFu;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            need = 3;
        } else if (b0 == 0xEDu) {
            need = 3; b1_lo = 0x80u; b1_hi = 0x9Fu;
        } else if (b0 == 0xF0u) {
            need = 4; b1_lo = 0x90u; b1_hi = 0xBFu;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            need = 4;
        } else if (b0 == 0xF4u) {
            need = 4; b1_lo = 0x80u; b1_hi = 0x8Fu;
        } else {
            out.append(kRepl, 3);
            ++i;
            continue;
        }

        const size_t avail = std::min(need, n - i);
        size_t bad_at = 0;
        for (size_t k = 1; k < avail; ++k) {
            const unsigned char bk = static_cast<unsigned char>(buf[i + k]);
            const unsigned char lo = (k == 1) ? b1_lo : 0x80u;
            const unsigned char hi = (k == 1) ? b1_hi : 0xBFu;
            if (bk < lo || bk > hi) {
                bad_at = k;
                break;
            }
        }
        if (bad_at > 0) {
            out.append(kRepl, 3);
            i += bad_at;
            continue;
        }
        if (avail < need) {
            if (flush_all) {
                out.append(kRepl, 3);
                i = n;
            }
            break;
        }
        out.append(buf, i, need);
        i += need;
    }
    if (i == n) buf.clear();
    else if (i > 0) buf.erase(0, i);
}

std::string sanitize_utf8(const std::string& s) {
    std::string copy = s;
    std::string out;
    out.reserve(s.size());
    drain_valid_utf8(copy, out, true);
    return out;
}

struct ImageUrlKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    size_t len = 0;
    bool cacheable = false;
};

ImageUrlKey compute_image_url_key(const std::string& url) {
    ImageUrlKey k{};
    // Only data: URIs are cached: their content cannot change. A file path can point to new content later.
    if (url.rfind("data:", 0) != 0) return k;
    k.cacheable = true;
    k.len = url.size();
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(url.size());
    const unsigned char* p = reinterpret_cast<const unsigned char*>(url.data());
    const size_t n = url.size();
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h1 ^= w;
        h1 *= 1099511628211ull;
        h1 ^= (h1 >> 29);
        h2 ^= (w + 0x9E3779B97F4A7C15ull);
        h2 *= 0x94D049BB133111EBull;
        h2 ^= (h2 >> 31);
        i += 8;
    }
    while (i < n) {
        h1 ^= p[i];
        h1 *= 1099511628211ull;
        h2 ^= static_cast<uint64_t>(p[i]) + 0x517CC1B727220A95ull;
        h2 *= 0xBF58476D1CE4E5B9ull;
        ++i;
    }
    k.h1 = h1;
    k.h2 = h2;
    return k;
}

struct ServerState {
    struct ImageMetaEntry {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        size_t url_len = 0;
        uint64_t content_hash = 0;
        int num_tokens = 0;
        uint64_t lru_tick = 0;
    };
    struct ImageEmbedEntry {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        size_t url_len = 0;
        EncodedImage img;
        size_t est_bytes = 0;
        uint64_t lru_tick = 0;
    };

    Model& model;
    const Tokenizer& tok;
    const ServerConfig& cfg;
    std::string model_id;
    PrefixCacheManager disk_cache;
    std::mutex infer_mtx;
    std::mutex tok_cache_mtx;
    std::vector<Tokenizer::PrefixCacheEntry> tok_cache;
    uint64_t tok_cache_tick = 0;
    std::mutex img_cache_mtx;
    std::vector<ImageMetaEntry> img_meta_cache;
    std::vector<ImageEmbedEntry> img_embed_cache;
    size_t img_embed_cache_bytes = 0;
    uint64_t img_cache_tick = 0;
    std::vector<int> state_tokens;
    std::vector<uint64_t> state_image_hashes;
    std::atomic<int> active_conns{0};
    std::atomic<int> urgent_requests{0};
    std::atomic<int> cached_position{0};
    std::atomic<int64_t> last_req_end_ns{0};
    std::atomic<uint64_t> req_seq{0};
    uint64_t server_epoch = 0;

    ServerState(Model& m, const Tokenizer& t, const ServerConfig& c, std::string mid)
        : model(m), tok(t), cfg(c), model_id(std::move(mid)), disk_cache(c.cache_dir, c.cache_max_bytes) {
        int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        last_req_end_ns.store(now_ns, std::memory_order_relaxed);
        server_epoch = static_cast<uint64_t>(now_ns) & 0xFFFFFu;
    }

    bool lookup_image_meta(const ImageUrlKey& k, uint64_t& out_hash, int& out_num_tokens) {
        if (!k.cacheable) return false;
        std::lock_guard<std::mutex> lk(img_cache_mtx);
        for (auto& e : img_meta_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.lru_tick = ++img_cache_tick;
                out_hash = e.content_hash;
                out_num_tokens = e.num_tokens;
                return true;
            }
        }
        return false;
    }

    bool lookup_image_embed(const ImageUrlKey& k, EncodedImage& out_img) {
        if (!k.cacheable) return false;
        std::lock_guard<std::mutex> lk(img_cache_mtx);
        for (auto& e : img_embed_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.lru_tick = ++img_cache_tick;
                out_img = e.img;
                return true;
            }
        }
        return false;
    }

    void store_image_cache(const ImageUrlKey& k, const EncodedImage& img) {
        if (!k.cacheable) return;
        constexpr size_t kMaxMetaEntries = 256;
        constexpr size_t kMaxEmbedEntries = 4;
        constexpr size_t kMaxEmbedBytes = 64ull * 1024ull * 1024ull;
        const size_t est_bytes = img.embeddings_size() * sizeof(float);

        std::lock_guard<std::mutex> lk(img_cache_mtx);
        const uint64_t tick = ++img_cache_tick;

        // 1) Metadata entry (content hash, token count), always stored. Later turns can tokenize without encoding.
        bool found_meta = false;
        for (auto& e : img_meta_cache) {
            if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                e.content_hash = img.content_hash;
                e.num_tokens = img.num_tokens();
                e.lru_tick = tick;
                found_meta = true;
                break;
            }
        }
        if (!found_meta) {
            ImageMetaEntry me{k.h1, k.h2, k.len, img.content_hash, img.num_tokens(), tick};
            if (img_meta_cache.size() >= kMaxMetaEntries) {
                auto victim = std::min_element(img_meta_cache.begin(), img_meta_cache.end(),
                                               [](const ImageMetaEntry& a, const ImageMetaEntry& b) {
                                                   return a.lru_tick < b.lru_tick;
                                               });
                *victim = me;
            } else {
                img_meta_cache.push_back(me);
            }
        }

        // 2) Embedding cache, bounded to kMaxEmbedEntries entries and kMaxEmbedBytes in total.
        if (est_bytes > 0 && est_bytes <= kMaxEmbedBytes) {
            for (auto& e : img_embed_cache) {
                if (e.h1 == k.h1 && e.h2 == k.h2 && e.url_len == k.len) {
                    e.lru_tick = tick;
                    return;
                }
            }
            while (!img_embed_cache.empty() &&
                   (img_embed_cache.size() >= kMaxEmbedEntries ||
                    img_embed_cache_bytes + est_bytes > kMaxEmbedBytes)) {
                auto victim = std::min_element(img_embed_cache.begin(), img_embed_cache.end(),
                                               [](const ImageEmbedEntry& a, const ImageEmbedEntry& b) {
                                                   return a.lru_tick < b.lru_tick;
                                               });
                img_embed_cache_bytes = (img_embed_cache_bytes >= victim->est_bytes)
                    ? (img_embed_cache_bytes - victim->est_bytes) : 0;
                img_embed_cache.erase(victim);
            }
            img_embed_cache.push_back(ImageEmbedEntry{k.h1, k.h2, k.len, img, est_bytes, tick});
            img_embed_cache_bytes += est_bytes;
        }
    }
};

std::string normalize_effort_string(std::string s) {
    s = to_lower_ascii(trim_ows(s));
    if (s.empty() || s == "off") return "none";
    return s;
}

bool parse_effort_string(const std::string& raw, std::string& out, std::string& err_msg) {
    std::string s = to_lower_ascii(trim_ows(raw));
    if (s.empty() || s == "off" || s == "none") {
        out = "none";
        return true;
    }
    if (s == "minimal" || s == "low" || s == "medium" || s == "high" || s == "xhigh" || s == "max") {
        out = std::move(s);
        return true;
    }
    // Inkling2 accepts a continuous effort fraction in [0, 1].
    bool valid_dec = true;
    bool has_digit = false;
    bool has_dot = false;
    for (unsigned char c : s) {
        if (c >= '0' && c <= '9') {
            has_digit = true;
        } else if (c == '.' && !has_dot) {
            has_dot = true;
        } else {
            valid_dec = false;
            break;
        }
    }
    if (valid_dec && has_digit) {
        errno = 0;
        char* ep = nullptr;
        double v = std::strtod(s.c_str(), &ep);
        if (errno == 0 && ep == s.c_str() + s.size() && std::isfinite(v) && v >= 0.0 && v <= 1.0) {
            out = (v == 0.0) ? "none" : std::move(s);
            return true;
        }
    }
    err_msg = "Invalid reasoning effort '" + raw +
              "'; expected one of none, off, minimal, low, medium, high, xhigh, max, or a number in [0, 1]";
    return false;
}

std::vector<int> encode_chat_cached(
    ServerState& st,
    const std::vector<ChatMessage>& msgs,
    bool add_gen_prompt,
    const std::string& effort,
    const std::vector<std::string>& tools_json,
    size_t* out_sys_prefix_len,
    bool system_before_tools,
    std::vector<size_t>* out_cache_breakpoints,
    const std::vector<size_t>& tool_breakpoint_indices
) {
    std::lock_guard<std::mutex> lk(st.tok_cache_mtx);
    return st.tok.encode_chat_template_cached(
        msgs, add_gen_prompt, effort, tools_json,
        out_sys_prefix_len, system_before_tools,
        out_cache_breakpoints, tool_breakpoint_indices,
        st.tok_cache, st.tok_cache_tick);
}

struct PendingImageRef {
    size_t msg_idx = 0;
    size_t part_idx = 0;
    std::string url;
};

enum class ApiMode { OPENAI_CHAT, OPENAI_COMPLETION, ANTHROPIC_MESSAGES };

std::string extract_image_url_from_block(const Json& part) {
    if (!part.is_object()) return "";
    std::string ptype = (part.contains("type") && part["type"].is_string())
        ? part["type"].as_string() : "";
    if (ptype == "image_url" && part.contains("image_url")) {
        if (part["image_url"].is_string()) return part["image_url"].as_string();
        if (part["image_url"].is_object() &&
            part["image_url"].contains("url") &&
            part["image_url"]["url"].is_string()) {
            return part["image_url"]["url"].as_string();
        }
    } else if (ptype == "image") {
        if (part.contains("source") && part["source"].is_object()) {
            const auto& src = part["source"];
            if (src.contains("type") && src["type"].is_string() &&
                src["type"].as_string() == "base64" &&
                src.contains("data") && src["data"].is_string()) {
                std::string mt = (src.contains("media_type") && src["media_type"].is_string())
                    ? src["media_type"].as_string() : "image/png";
                return "data:" + mt + ";base64," + src["data"].as_string();
            }
            if (src.contains("url") && src["url"].is_string()) {
                return src["url"].as_string();
            }
        } else if (part.contains("data") && part["data"].is_string()) {
            std::string mt = (part.contains("mimeType") && part["mimeType"].is_string())
                ? part["mimeType"].as_string() : "image/png";
            return "data:" + mt + ";base64," + part["data"].as_string();
        } else if (part.contains("image_url") && part["image_url"].is_string()) {
            return part["image_url"].as_string();
        }
    }
    return "";
}

bool has_cache_control_field(const Json& obj) {
    return obj.is_object() && obj.contains("cache_control") && !obj["cache_control"].is_null();
}

// One tool of a request: its name, its serialized definition and whether it carries cache_control.
struct ParsedTool {
    std::string name;
    std::string json_str;
    bool cc = false;
};

// Appends the tools to tools_json and records the index of each tool that carries cache_control. When
// forced_tool_name names one of the tools, only that tool is kept.
void append_selected_tools(std::vector<ParsedTool>& parsed_tools, const std::string& forced_tool_name,
                           std::vector<std::string>& tools_json, std::vector<size_t>& tool_breakpoint_indices) {
    bool filter_forced = false;
    if (!forced_tool_name.empty()) {
        for (const auto& pt : parsed_tools) {
            if (pt.name == forced_tool_name) { filter_forced = true; break; }
        }
    }
    for (auto& pt : parsed_tools) {
        if (filter_forced && pt.name != forced_tool_name) continue;
        tools_json.push_back(std::move(pt.json_str));
        if (pt.cc) tool_breakpoint_indices.push_back(tools_json.size() - 1);
    }
}

// Parses an Anthropic /v1/messages request body (also count_tokens and prewarm) into ChatMessages and tools.
bool parse_anthropic_messages_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& suppress_tools,
    std::string& err_msg,
    bool allow_empty_messages = false
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = "none";
    suppress_tools = false;

    // Thinking / effort config
    bool thinking_explicitly_disabled = false;
    bool thinking_enabled_or_adaptive = false;
    if (req.contains("thinking") && req["thinking"].is_object()) {
        const auto& th = req["thinking"];
        std::string ttype = (th.contains("type") && th["type"].is_string())
            ? to_lower_ascii(trim_ows(th["type"].as_string())) : "";
        if (ttype == "disabled") {
            effort = "none";
            thinking_explicitly_disabled = true;
        } else if (ttype == "enabled") {
            effort = "medium";
            thinking_enabled_or_adaptive = true;
            if (th.contains("budget_tokens") && th["budget_tokens"].is_number()) {
                int64_t bt = th["budget_tokens"].as_int(4096);
                if (bt < 2048) effort = "low";
                else if (bt > 8192) effort = "high";
            }
        } else if (ttype == "adaptive") {
            effort = "medium";
            thinking_enabled_or_adaptive = true;
        }
    }
    if (!thinking_explicitly_disabled) {
        if (thinking_enabled_or_adaptive &&
            req.contains("output_config") && req["output_config"].is_object() &&
            req["output_config"].contains("effort") && req["output_config"]["effort"].is_string()) {
            std::string oc_eff;
            if (!parse_effort_string(req["output_config"]["effort"].as_string(), oc_eff, err_msg)) {
                return false;
            }
            if (oc_eff != "none") effort = std::move(oc_eff);
        } else if (req.contains("effort") && req["effort"].is_string()) {
            if (!parse_effort_string(req["effort"].as_string(), effort, err_msg)) {
                return false;
            }
        } else if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            if (!parse_effort_string(req["reasoning_effort"].as_string(), effort, err_msg)) {
                return false;
            }
        }
    }
    effort = normalize_effort_string(effort);

    // System prompt (string or array of content blocks with optional cache_control)
    if (req.contains("system") && !req["system"].is_null()) {
        const auto& sys = req["system"];
        if (sys.is_string()) {
            if (!sys.as_string().empty()) {
                ChatMessage sm;
                sm.role = "system";
                sm.content = sys.as_string();
                msgs.push_back(std::move(sm));
            }
        } else if (sys.is_array()) {
            for (const auto& blk : sys.as_array()) {
                if (blk.is_string()) {
                    if (!blk.as_string().empty()) {
                        ChatMessage sm;
                        sm.role = "system";
                        sm.content = blk.as_string();
                        msgs.push_back(std::move(sm));
                    }
                } else if (blk.is_object()) {
                    std::string btype = (blk.contains("type") && blk["type"].is_string())
                        ? blk["type"].as_string() : "text";
                    if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        ChatMessage sm;
                        sm.role = "system";
                        sm.content = blk["text"].as_string();
                        sm.cache_breakpoint = has_cache_control_field(blk);
                        msgs.push_back(std::move(sm));
                    }
                }
            }
        } else {
            err_msg = "system must be a string or array of content blocks";
            return false;
        }
    }

    // tool_choice object: type "none" drops the tools; type "tool" keeps only the named tool, if it is defined.
    std::string forced_tool_name;
    if (req.contains("tool_choice") && req["tool_choice"].is_object()) {
        const auto& tc = req["tool_choice"];
        std::string ttype = (tc.contains("type") && tc["type"].is_string()) ? tc["type"].as_string() : "";
        if (ttype == "none") {
            suppress_tools = true;
        } else if (ttype == "tool" && tc.contains("name") && tc["name"].is_string()) {
            forced_tool_name = tc["name"].as_string();
        }
    }

    // Tools. input_schema keeps its key order from the request; cache_control is left out of the serialized JSON.
    if (!suppress_tools && req.contains("tools") && req["tools"].is_array()) {
        std::vector<ParsedTool> parsed_tools;
        for (const auto& t : req["tools"].as_array()) {
            if (!t.is_object()) continue;
            bool t_cc = has_cache_control_field(t);
            if (t.contains("function") && t["function"].is_object()) {
                std::string tname = (t["function"].contains("name") && t["function"]["name"].is_string())
                    ? t["function"]["name"].as_string() : "";
                Json::Object cleaned;
                for (const auto& [k, v] : t.as_object()) {
                    if (k != "cache_control") cleaned[k] = v;
                }
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(cleaned)).dump(), t_cc});
            } else if (t.contains("name") && t["name"].is_string()) {
                std::string tname = t["name"].as_string();
                Json::Object fn;
                fn["name"] = tname;
                if (t.contains("description") && t["description"].is_string()) {
                    fn["description"] = t["description"].as_string();
                }
                if (t.contains("input_schema")) {
                    fn["parameters"] = t["input_schema"];
                } else if (t.contains("parameters")) {
                    fn["parameters"] = t["parameters"];
                } else {
                    fn["parameters"] = Json::Object{};
                }
                Json::Object wrapped;
                wrapped["type"] = "function";
                wrapped["function"] = std::move(fn);
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(wrapped)).dump(), t_cc});
            }
        }
        append_selected_tools(parsed_tools, forced_tool_name, tools_json, tool_breakpoint_indices);
    }

    // Messages
    if (!req.contains("messages") || req["messages"].is_null()) {
        if (allow_empty_messages && (!msgs.empty() || !tools_json.empty())) {
            return true;
        }
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (!req["messages"].is_array()) {
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (req["messages"].as_array().empty()) {
        if (allow_empty_messages && (!msgs.empty() || !tools_json.empty())) {
            return true;
        }
        err_msg = "messages must be a non-empty array";
        return false;
    }

    for (const auto& jm : req["messages"].as_array()) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            err_msg = "each message must be an object with string role";
            return false;
        }
        std::string role = jm["role"].as_string();
        if (role == "developer") role = "system";
        if (role != "user" && role != "assistant" && role != "system") {
            err_msg = "Unsupported message role: " + role;
            return false;
        }
        const bool msg_cc = has_cache_control_field(jm);

        if (!jm.contains("content") || jm["content"].is_null()) {
            ChatMessage cm;
            cm.role = role;
            cm.cache_breakpoint = msg_cc;
            msgs.push_back(std::move(cm));
            continue;
        }
        if (jm["content"].is_string()) {
            ChatMessage cm;
            cm.role = role;
            cm.content = jm["content"].as_string();
            cm.cache_breakpoint = msg_cc;
            msgs.push_back(std::move(cm));
            continue;
        }
        if (!jm["content"].is_array()) {
            err_msg = "message content must be a string or array of content blocks";
            return false;
        }

        if (role == "assistant") {
            ChatMessage cm;
            cm.role = "assistant";
            cm.cache_breakpoint = msg_cc;
            for (const auto& blk : jm["content"].as_array()) {
                if (blk.is_string()) {
                    cm.parts.push_back(ContentPart{false, blk.as_string(), 0, false});
                    continue;
                }
                if (!blk.is_object()) continue;
                const bool b_cc = has_cache_control_field(blk);
                if (b_cc) cm.cache_breakpoint = true;
                std::string btype = (blk.contains("type") && blk["type"].is_string())
                    ? blk["type"].as_string() : "";
                if (btype == "thinking") {
                    std::string th_txt;
                    if (blk.contains("thinking") && blk["thinking"].is_string()) {
                        th_txt = blk["thinking"].as_string();
                    } else if (blk.contains("text") && blk["text"].is_string()) {
                        th_txt = blk["text"].as_string();
                    }
                    if (!th_txt.empty()) {
                        if (!cm.reasoning_content.empty()) cm.reasoning_content += "\n\n";
                        cm.reasoning_content += th_txt;
                    }
                } else if (btype == "redacted_thinking") {
                    continue;
                } else if (btype == "tool_use") {
                    ToolCall tc;
                    if (blk.contains("id") && blk["id"].is_string()) tc.id = blk["id"].as_string();
                    if (blk.contains("name") && blk["name"].is_string()) tc.name = blk["name"].as_string();
                    if (blk.contains("input")) {
                        tc.arguments_json = blk["input"].is_string()
                            ? blk["input"].as_string() : blk["input"].dump();
                    } else {
                        tc.arguments_json = "{}";
                    }
                    cm.tool_calls.push_back(std::move(tc));
                } else if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                    cm.parts.push_back(ContentPart{false, blk["text"].as_string(), 0, b_cc});
                } else {
                    std::string img_url = extract_image_url_from_block(blk);
                    if (!img_url.empty()) {
                        size_t pidx = cm.parts.size();
                        cm.parts.push_back(ContentPart{true, {}, 0, b_cc});
                        pending_images.push_back(PendingImageRef{msgs.size(), pidx, std::move(img_url)});
                    }
                }
            }
            msgs.push_back(std::move(cm));
        } else {
            // User or mid-conversation system message. tool_result blocks become tool messages, in block order.
            ChatMessage user_cm;
            user_cm.role = role;
            std::vector<std::pair<size_t, std::string>> user_imgs;
            bool emitted_any = false;

            auto flush_user_cm = [&]() {
                if (user_cm.parts.empty()) return;
                const size_t u_idx = msgs.size();
                msgs.push_back(std::move(user_cm));
                for (auto& [pidx, url] : user_imgs) {
                    pending_images.push_back(PendingImageRef{u_idx, pidx, std::move(url)});
                }
                user_cm = ChatMessage{};
                user_cm.role = role;
                user_imgs.clear();
                emitted_any = true;
            };

            for (const auto& blk : jm["content"].as_array()) {
                if (blk.is_string()) {
                    user_cm.parts.push_back(ContentPart{false, blk.as_string(), 0, false});
                    continue;
                }
                if (!blk.is_object()) continue;
                const bool b_cc = has_cache_control_field(blk);
                std::string btype = (blk.contains("type") && blk["type"].is_string())
                    ? blk["type"].as_string() : "";
                if (btype == "tool_result") {
                    flush_user_cm();
                    emitted_any = true;
                    ChatMessage tm;
                    tm.role = "tool";
                    tm.cache_breakpoint = b_cc;
                    if (blk.contains("tool_use_id") && blk["tool_use_id"].is_string()) {
                        tm.tool_call_id = blk["tool_use_id"].as_string();
                    }
                    const bool is_err = blk.contains("is_error") && blk["is_error"].is_bool() && blk["is_error"].as_bool(false);
                    const size_t tm_idx = msgs.size();
                    if (blk.contains("content")) {
                        const auto& rc = blk["content"];
                        if (rc.is_string()) {
                            tm.content = rc.as_string();
                        } else if (rc.is_array()) {
                            if (is_err) {
                                tm.parts.push_back(ContentPart{false, "[Tool Error]\n", 0, false});
                            }
                            for (const auto& sub : rc.as_array()) {
                                if (sub.is_string()) {
                                    tm.parts.push_back(ContentPart{false, sub.as_string(), 0, false});
                                } else if (sub.is_object()) {
                                    const bool sub_cc = has_cache_control_field(sub);
                                    if (sub_cc) tm.cache_breakpoint = true;
                                    std::string img_url = extract_image_url_from_block(sub);
                                    if (!img_url.empty()) {
                                        size_t pidx = tm.parts.size();
                                        tm.parts.push_back(ContentPart{true, {}, 0, sub_cc});
                                        pending_images.push_back(PendingImageRef{tm_idx, pidx, std::move(img_url)});
                                    } else if (sub.contains("text") && sub["text"].is_string()) {
                                        if (!tm.parts.empty() && !tm.parts.back().is_image &&
                                            tm.parts.back().text != "[Tool Error]\n") {
                                            tm.parts.push_back(ContentPart{false, "\n", 0, false});
                                        }
                                        tm.parts.push_back(ContentPart{false, sub["text"].as_string(), 0, sub_cc});
                                    }
                                }
                            }
                        } else if (!rc.is_null()) {
                            tm.content = rc.dump();
                        }
                    }
                    if (is_err && tm.parts.empty()) {
                        tm.content = tm.content.empty() ? "[Tool Error]" : ("[Tool Error]\n" + tm.content);
                    }
                    msgs.push_back(std::move(tm));
                } else {
                    if (b_cc) user_cm.cache_breakpoint = true;
                    std::string img_url = extract_image_url_from_block(blk);
                    if (!img_url.empty()) {
                        size_t pidx = user_cm.parts.size();
                        user_cm.parts.push_back(ContentPart{true, {}, 0, b_cc});
                        user_imgs.emplace_back(pidx, std::move(img_url));
                    } else if (blk.contains("text") && blk["text"].is_string()) {
                        if (!user_cm.parts.empty() && !user_cm.parts.back().is_image) {
                            user_cm.parts.push_back(ContentPart{false, "\n", 0, false});
                        }
                        user_cm.parts.push_back(ContentPart{false, blk["text"].as_string(), 0, b_cc});
                    }
                }
            }
            if (!user_cm.parts.empty() || !emitted_any) {
                if (msg_cc) user_cm.cache_breakpoint = true;
                const size_t u_idx = msgs.size();
                msgs.push_back(std::move(user_cm));
                for (auto& [pidx, url] : user_imgs) {
                    pending_images.push_back(PendingImageRef{u_idx, pidx, std::move(url)});
                }
            } else if (msg_cc && !msgs.empty()) {
                msgs.back().cache_breakpoint = true;
            }
        }
    }
    if (pending_images.size() > MAX_IMAGES_PER_REQUEST) {
        err_msg = "Too many images in one request (" + std::to_string(pending_images.size()) + "; the limit is " +
                  std::to_string(MAX_IMAGES_PER_REQUEST) + ")";
        return false;
    }
    return true;
}

// Parses an OpenAI /v1/chat/completions request body (also /v1/prewarm) into ChatMessages and tools.
bool parse_openai_chat_payload(
    const Json& req,
    std::vector<ChatMessage>& msgs,
    std::vector<PendingImageRef>& pending_images,
    std::vector<std::string>& tools_json,
    std::vector<size_t>& tool_breakpoint_indices,
    std::string& effort,
    bool& system_before_tools,
    bool& suppress_tools,
    std::string& err_msg,
    bool allow_empty_messages = false,
    const std::string& default_effort = "none"
) {
    msgs.clear();
    pending_images.clear();
    tools_json.clear();
    tool_breakpoint_indices.clear();
    effort = normalize_effort_string(default_effort);
    system_before_tools = false;
    suppress_tools = false;
    if (req.contains("system_before_tools") && req["system_before_tools"].is_bool()) {
        system_before_tools = req["system_before_tools"].as_bool();
    }

    // Reasoning effort from reasoning_effort, reasoning.effort, enable_thinking and chat_template_kwargs.
    // Precedence is consistent top-level and inside chat_template_kwargs: effort string first, then
    // enable_thinking (false disables, true promotes "none" to "medium").
    if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
        if (!parse_effort_string(req["reasoning_effort"].as_string(), effort, err_msg)) {
            return false;
        }
    } else if (req.contains("reasoning") && req["reasoning"].is_object() &&
               req["reasoning"].contains("effort") && req["reasoning"]["effort"].is_string()) {
        if (!parse_effort_string(req["reasoning"]["effort"].as_string(), effort, err_msg)) {
            return false;
        }
    }
    if (req.contains("enable_thinking") && req["enable_thinking"].is_bool()) {
        bool et = req["enable_thinking"].as_bool();
        if (!et) effort = "none";
        else if (effort == "none") effort = "medium";
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
        const auto& ctk = req["chat_template_kwargs"];
        if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
            if (!parse_effort_string(ctk["reasoning_effort"].as_string(), effort, err_msg)) {
                return false;
            }
        }
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_bool()) {
            if (!ctk["enable_thinking"].as_bool()) effort = "none";
            else if (effort == "none") effort = "medium";
        }
    }
    effort = normalize_effort_string(effort);

    // tool_choice: "none" | "auto" | "required" | {"type": "function", "function": {"name": "..."}}
    std::string forced_tool_name;
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const Json& tc = req["tool_choice"];
        if (tc.is_string()) {
            if (to_lower_ascii(trim_ows(tc.as_string())) == "none") {
                suppress_tools = true;
            }
        } else if (tc.is_object()) {
            std::string ttype = (tc.contains("type") && tc["type"].is_string())
                ? to_lower_ascii(trim_ows(tc["type"].as_string())) : "";
            if (ttype == "none") {
                suppress_tools = true;
            } else if (ttype == "function" && tc.contains("function") && tc["function"].is_object() &&
                       tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                forced_tool_name = tc["function"]["name"].as_string();
            } else if (ttype == "tool" && tc.contains("name") && tc["name"].is_string()) {
                forced_tool_name = tc["name"].as_string();
            }
        }
    }

    // cache_control is left out of the serialized tool, so toggling it between turns does not change the prompt.
    if (!suppress_tools && req.contains("tools") && req["tools"].is_array()) {
        std::vector<ParsedTool> parsed_tools;
        for (const auto& t : req["tools"].as_array()) {
            if (!t.is_object()) continue;
            std::string tname;
            if (t.contains("function") && t["function"].is_object() &&
                t["function"].contains("name") && t["function"]["name"].is_string()) {
                tname = t["function"]["name"].as_string();
            } else if (t.contains("name") && t["name"].is_string()) {
                tname = t["name"].as_string();
            }
            bool t_cc = has_cache_control_field(t);
            if (t_cc) {
                Json::Object cleaned;
                for (const auto& [k, v] : t.as_object()) {
                    if (k != "cache_control") cleaned[k] = v;
                }
                parsed_tools.push_back(ParsedTool{std::move(tname), Json(std::move(cleaned)).dump(), true});
            } else {
                parsed_tools.push_back(ParsedTool{std::move(tname), t.dump(), false});
            }
        }
        append_selected_tools(parsed_tools, forced_tool_name, tools_json, tool_breakpoint_indices);
    }

    if (!req.contains("messages") || req["messages"].is_null()) {
        if (allow_empty_messages && !tools_json.empty()) return true;
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (!req["messages"].is_array()) {
        err_msg = "messages must be a non-empty array";
        return false;
    }
    if (req["messages"].as_array().empty()) {
        if (allow_empty_messages && !tools_json.empty()) return true;
        err_msg = "messages must be a non-empty array";
        return false;
    }
    for (const auto& jm : req["messages"].as_array()) {
        if (!jm.is_object() || !jm.contains("role") || !jm["role"].is_string()) {
            err_msg = "each message must be an object with string role";
            return false;
        }
        ChatMessage cm;
        cm.role = jm["role"].as_string();
        if (cm.role == "developer") cm.role = "system";
        if (cm.role != "system" && cm.role != "user" && cm.role != "assistant" && cm.role != "tool") {
            err_msg = "Unsupported message role: " + cm.role;
            return false;
        }
        if (has_cache_control_field(jm)) {
            cm.cache_breakpoint = true;
        }
        if (jm.contains("name") && jm["name"].is_string()) cm.name = jm["name"].as_string();
        if (jm.contains("tool_call_id") && jm["tool_call_id"].is_string()) cm.tool_call_id = jm["tool_call_id"].as_string();
        if (jm.contains("reasoning_content") && jm["reasoning_content"].is_string()) {
            cm.reasoning_content = jm["reasoning_content"].as_string();
        } else if (jm.contains("reasoning") && jm["reasoning"].is_string()) {
            cm.reasoning_content = jm["reasoning"].as_string();
        }
        if (jm.contains("content") && jm["content"].is_string()) {
            cm.content = jm["content"].as_string();
        } else if (jm.contains("content") && jm["content"].is_array()) {
            for (const auto& part : jm["content"].as_array()) {
                if (part.is_string()) {
                    cm.parts.push_back(ContentPart{false, part.as_string(), 0, false});
                } else if (part.is_object()) {
                    const bool p_cc = has_cache_control_field(part);
                    if (p_cc) {
                        cm.cache_breakpoint = true;
                    }
                    std::string img_url = extract_image_url_from_block(part);
                    if (!img_url.empty()) {
                        size_t pidx = cm.parts.size();
                        cm.parts.push_back(ContentPart{true, {}, 0, p_cc});
                        pending_images.push_back(PendingImageRef{msgs.size(), pidx, std::move(img_url)});
                    } else if (part.contains("text") && part["text"].is_string()) {
                        cm.parts.push_back(ContentPart{false, part["text"].as_string(), 0, p_cc});
                    }
                }
            }
        }
        if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
            for (const auto& jtc : jm["tool_calls"].as_array()) {
                if (!jtc.is_object()) continue;
                ToolCall tc;
                if (jtc.contains("id") && jtc["id"].is_string()) tc.id = jtc["id"].as_string();
                const Json& fn = (jtc.contains("function") && jtc["function"].is_object()) ? jtc["function"] : jtc;
                if (fn.contains("name") && fn["name"].is_string()) tc.name = fn["name"].as_string();
                if (fn.contains("arguments")) {
                    tc.arguments_json = fn["arguments"].is_string()
                        ? fn["arguments"].as_string()
                        : fn["arguments"].dump();
                }
                cm.tool_calls.push_back(std::move(tc));
            }
        }
        msgs.push_back(std::move(cm));
    }
    if (pending_images.size() > MAX_IMAGES_PER_REQUEST) {
        err_msg = "Too many images in one request (" + std::to_string(pending_images.size()) + "; the limit is " +
                  std::to_string(MAX_IMAGES_PER_REQUEST) + ")";
        return false;
    }
    return true;
}

struct PrefixRestoreResult {
    int start_idx = 0;
    size_t reused_images = 0;
    double restore_ms = 0.0;
    const char* src = "none";
    bool exact_live = false;
};

struct ResolvedImagesState {
    std::vector<ImageUrlKey> keys;
    std::vector<uint64_t> hashes;
    std::vector<bool> meta_known;
    std::vector<EncodedImage> encoded;
    std::vector<bool> has_encoded;
    bool all_meta_known = true;
};

// Looks up cached image metadata without holding infer_mtx. An image whose hash and token count are
// known does not have to be encoded again when its tokens are inside a reused prefix.
void pre_resolve_cached_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs
) {
    const size_t n = pending_images.size();
    rs.keys.resize(n);
    rs.hashes.assign(n, 0);
    rs.meta_known.assign(n, false);
    rs.encoded.resize(n);
    rs.has_encoded.assign(n, false);
    rs.all_meta_known = true;
    for (size_t i = 0; i < n; ++i) {
        rs.keys[i] = compute_image_url_key(pending_images[i].url);
        uint64_t ch = 0;
        int ntoks = 0;
        if (st.lookup_image_meta(rs.keys[i], ch, ntoks)) {
            rs.hashes[i] = ch;
            rs.meta_known[i] = true;
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = ntoks;
        } else {
            rs.all_meta_known = false;
        }
    }
}

// Encodes only the images whose metadata is not cached. The caller must hold infer_mtx when !rs.all_meta_known.
bool encode_missing_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    if (pending_images.empty() || rs.all_meta_known) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    const size_t max_tokens = static_cast<size_t>(st.model.info().max_seq_len);
    size_t new_tokens = 0;
    for (size_t i = 0; i < pending_images.size(); ++i) {
        if (rs.meta_known[i]) continue;
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            // Stop as soon as the images alone cannot fit, instead of encoding the rest first.
            new_tokens += static_cast<size_t>(enc_img.num_tokens());
            if (new_tokens > max_tokens) {
                err_msg = "Images need more than max_seq_len (" + std::to_string(max_tokens) + ") tokens";
                return false;
            }
            st.store_image_cache(rs.keys[i], enc_img);
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = enc_img.num_tokens();
            rs.hashes[i] = enc_img.content_hash;
            rs.meta_known[i] = true;
            rs.encoded[i] = std::move(enc_img);
            rs.has_encoded[i] = true;
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    rs.all_meta_known = true;
    return true;
}

// Builds EncodedImages only for images [reused_images, N). Images inside the reused prefix are not encoded.
bool materialize_uncached_images(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    ResolvedImagesState& rs,
    size_t reused_images,
    std::vector<EncodedImage>& new_images,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    new_images.clear();
    if (reused_images >= pending_images.size()) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    new_images.reserve(pending_images.size() - reused_images);
    for (size_t i = reused_images; i < pending_images.size(); ++i) {
        if (rs.has_encoded[i]) {
            new_images.push_back(std::move(rs.encoded[i]));
            rs.has_encoded[i] = false;
            continue;
        }
        EncodedImage cached_img;
        if (st.lookup_image_embed(rs.keys[i], cached_img)) {
            new_images.push_back(std::move(cached_img));
            continue;
        }
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            st.store_image_cache(rs.keys[i], enc_img);
            new_images.push_back(std::move(enc_img));
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    return true;
}

// Restores the longest matching prefix: the live model state first, then the RAM snapshots, then the disk cache.
// With `allow_exact_match` (/prewarm), a state that already covers the whole prompt is accepted too.
PrefixRestoreResult restore_prefix_state(
    ServerState& st,
    const std::vector<int>& prompt_ids,
    const std::vector<uint64_t>& req_image_hashes,
    bool allow_exact_match,
    bool& model_dirty
) {
    PrefixRestoreResult out{};
    const bool live_synced = !st.state_tokens.empty() &&
                             st.state_tokens.size() == static_cast<size_t>(st.model.position());

    if (allow_exact_match && live_synced &&
        st.state_tokens.size() == prompt_ids.size() &&
        std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
        req_image_hashes == st.state_image_hashes) {
        out.start_idx = static_cast<int>(prompt_ids.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        out.exact_live = true;
        return out;
    }

    auto live_img_spans_valid = [&](size_t prefix_len) -> bool {
        const int img_tok = st.model.image_token_id();
        if (img_tok < 0 || (req_image_hashes.empty() && st.state_image_hashes.empty())) return true;
        if (prefix_len > 0 && prefix_len < prompt_ids.size() &&
            prompt_ids[prefix_len - 1] == img_tok && prompt_ids[prefix_len] == img_tok) {
            return false; // the cut would split an <|image_pad|> span
        }
        size_t spans = 0;
        for (size_t k = 0; k < prefix_len; ++k) {
            if (prompt_ids[k] == img_tok && (k == 0 || prompt_ids[k - 1] != img_tok)) ++spans;
        }
        return spans == st.state_image_hashes.size();
    };

    const bool can_reuse = live_synced &&
                           prompt_ids.size() > st.state_tokens.size() &&
                           std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
                           req_image_hashes.size() >= st.state_image_hashes.size() &&
                           std::equal(st.state_image_hashes.begin(), st.state_image_hashes.end(),
                                      req_image_hashes.begin()) &&
                           live_img_spans_valid(st.state_tokens.size());

    model_dirty = true;
    if (can_reuse) {
        out.start_idx = static_cast<int>(st.state_tokens.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        return out;
    }

    // The restore calls match only states shorter than the probe. A -1 sentinel lets a full-length state match.
    std::vector<int> sentinel_probe;
    const std::vector<int>* probe_ids = &prompt_ids;
    if (allow_exact_match) {
        sentinel_probe = prompt_ids;
        sentinel_probe.push_back(-1);
        probe_ids = &sentinel_probe;
    }

    // 1) RAM snapshots, before the reset and the disk cache
    bool ram_hit = false;
    if (probe_ids->size() >= 2) {
        auto tr0 = std::chrono::steady_clock::now();
        std::vector<int> restored;
        std::vector<uint64_t> restored_imgs;
        int n_ram = st.model.restore_best_ram_snapshot(*probe_ids, restored,
                                                       req_image_hashes, &restored_imgs);
        const bool len_ok = allow_exact_match
            ? (static_cast<size_t>(n_ram) <= prompt_ids.size())
            : (static_cast<size_t>(n_ram) < prompt_ids.size());
        if (n_ram > 0 && len_ok &&
            restored.size() == static_cast<size_t>(n_ram) &&
            static_cast<int>(restored.size()) == st.model.position()) {
            out.restore_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tr0).count();
            st.state_tokens = std::move(restored);
            st.state_image_hashes = std::move(restored_imgs);
            out.reused_images = st.state_image_hashes.size();
            out.start_idx = n_ram;
            out.src = "ram";
            ram_hit = true;
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (st.disk_cache.enabled()) {
                st.disk_cache.touch_prefix(st.model, st.state_tokens, st.state_image_hashes);
            }
        }
    }

    // 2) Otherwise reset, then try the disk prefix cache if it is enabled
    if (!ram_hit) {
        st.model.reset();
        st.state_tokens.clear();
        st.state_image_hashes.clear();
        st.cached_position.store(0, std::memory_order_relaxed);
        if (st.disk_cache.enabled()) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> restored;
            std::vector<uint64_t> restored_imgs;
            int n_rest = st.disk_cache.try_restore(st.model, *probe_ids, restored,
                                                   req_image_hashes, &restored_imgs);
            const bool len_ok = allow_exact_match
                ? (static_cast<size_t>(n_rest) <= prompt_ids.size())
                : (static_cast<size_t>(n_rest) < prompt_ids.size());
            if (n_rest > 0 && len_ok &&
                restored.size() == static_cast<size_t>(n_rest) &&
                static_cast<int>(restored.size()) == st.model.position()) {
                out.restore_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
                st.state_tokens = std::move(restored);
                st.state_image_hashes = std::move(restored_imgs);
                out.reused_images = st.state_image_hashes.size();
                out.start_idx = n_rest;
                out.src = "disk";
                st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            } else if (n_rest > 0 || st.model.position() != 0) {
                st.model.reset();
                st.cached_position.store(0, std::memory_order_relaxed);
            }
        }
    }
    return out;
}

bool is_mid_image_cut(const std::vector<int>& prompt_ids, int img_tok, int pos) {
    return img_tok >= 0 && pos > 0 && pos < static_cast<int>(prompt_ids.size()) &&
           prompt_ids[static_cast<size_t>(pos - 1)] == img_tok &&
           prompt_ids[static_cast<size_t>(pos)] == img_tok;
}

size_t count_images_in_span(const std::vector<int>& prompt_ids,
                            const std::vector<uint64_t>& req_image_hashes,
                            int img_tok, int from, int to) {
    if (req_image_hashes.empty() || img_tok < 0) return 0;
    size_t cnt = 0;
    for (int k = from; k < to; ++k) {
        if (prompt_ids[static_cast<size_t>(k)] == img_tok &&
            (k == from || prompt_ids[static_cast<size_t>(k - 1)] != img_tok)) {
            ++cnt;
        }
    }
    return cnt;
}

const float* run_prefill_segment(Model& model, const int* toks, int n,
                                 std::vector<EncodedImage>& new_images,
                                 size_t img_off, size_t img_cnt,
                                 int* out_am, StepStats* stats) {
    if (img_cnt > 0 && img_off < new_images.size()) {
        size_t avail = std::min(img_cnt, new_images.size() - img_off);
        std::vector<EncodedImage> seg_imgs;
        seg_imgs.reserve(avail);
        for (size_t k = 0; k < avail; ++k) seg_imgs.push_back(std::move(new_images[img_off + k]));
        return model.forward_multimodal(toks, n, seg_imgs, out_am, stats);
    }
    return model.forward(toks, n, out_am, stats);
}

// Text of the exception being handled. Metal and CoreML can throw Objective-C exceptions, which are not std::exception.
std::string current_exception_message() {
    try {
        throw;
    } catch (const std::exception& ex) {
        return ex.what();
    } catch (...) {
        return "unknown error";
    }
}

// After a failure part-way through a request the model state no longer matches st.state_tokens: start from empty.
void reset_model_state(ServerState& st) {
    st.model.reset();
    st.model.clear_ram_snapshots();
    st.state_tokens.clear();
    st.state_image_hashes.clear();
    st.cached_position.store(0, std::memory_order_relaxed);
}

// Result of a prewarm. Filled in under infer_mtx; serialized and sent after infer_mtx is released.
struct PrewarmOutcome {
    bool is_error = false;
    int err_status = 500;
    const char* err_status_text = "Internal Server Error";
    const char* err_anth_type = "api_error";
    std::string err_msg;
    const char* status = "preempted";
    int prefilled = 0;
    int cached = 0;
    int position = 0;

    static PrewarmOutcome done(const char* status, int prefilled, int cached, int position) {
        PrewarmOutcome o;
        o.status = status;
        o.prefilled = prefilled;
        o.cached = cached;
        o.position = position;
        return o;
    }
    static PrewarmOutcome error(int status, const char* status_text, const char* anth_type, std::string msg) {
        PrewarmOutcome o;
        o.is_error = true;
        o.err_status = status;
        o.err_status_text = status_text;
        o.err_anth_type = anth_type;
        o.err_msg = std::move(msg);
        return o;
    }
    static PrewarmOutcome bad_request(std::string msg) {
        return error(400, "Bad Request", "invalid_request_error", std::move(msg));
    }
};

struct PrewarmCut {
    int pos = 0;
    int pin_priority = 1;
};

// RAM snapshot positions for a prewarm that resumes at start_idx, in ascending order: sys_prefix_len with
// pin_priority=2, cache breakpoints with 1. Cuts under 64 tokens apart are merged; at most 3 are kept, to limit
// slot use.
std::vector<PrewarmCut> plan_prewarm_cuts(size_t sys_prefix_len, const std::vector<size_t>& cache_breakpoints,
                                          size_t prompt_len, int start_idx) {
    std::vector<PrewarmCut> raw_cuts;
    if (sys_prefix_len >= 128 && sys_prefix_len < prompt_len &&
        static_cast<int>(sys_prefix_len) > start_idx) {
        raw_cuts.push_back(PrewarmCut{static_cast<int>(sys_prefix_len), 2});
    }
    for (size_t bp : cache_breakpoints) {
        if (bp >= 16 && bp < prompt_len && static_cast<int>(bp) > start_idx) {
            raw_cuts.push_back(PrewarmCut{static_cast<int>(bp), 1});
        }
    }
    std::sort(raw_cuts.begin(), raw_cuts.end(),
              [](const PrewarmCut& a, const PrewarmCut& b) { return a.pos < b.pos; });
    std::vector<PrewarmCut> cut_positions;
    for (const auto& c : raw_cuts) {
        if (!cut_positions.empty() && c.pos == cut_positions.back().pos) {
            cut_positions.back().pin_priority = std::max(cut_positions.back().pin_priority, c.pin_priority);
        } else if (!cut_positions.empty() && (c.pos - cut_positions.back().pos) < 64) {
            if (c.pin_priority > cut_positions.back().pin_priority) cut_positions.back() = c;
        } else {
            cut_positions.push_back(c);
        }
    }
    if (cut_positions.size() > 3) {
        std::vector<PrewarmCut> trimmed;
        trimmed.push_back(cut_positions.front());
        trimmed.push_back(cut_positions[cut_positions.size() - 2]);
        trimmed.push_back(cut_positions.back());
        cut_positions = std::move(trimmed);
    }
    return cut_positions;
}

// Handles POST /v1/messages/prewarm (Anthropic) and POST /v1/prewarm (OpenAI). Prefills the prompt in 256-token
// chunks and stops when an inference request is waiting, the client disconnects or shutdown begins.
// The prefix reached, whole or partial, stays as the live state and is saved as a RAM snapshot.
void handle_prewarm_request(ServerState& st, int fd, const std::string& body, bool is_anthropic,
                            bool client_keep_alive, const std::string& cors) {
    auto send_err = [&](int status, const char* status_text, const char* anth_type, const std::string& msg) {
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors);
    };

    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_err(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    if (!req.is_object()) {
        send_err(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    std::string effort = "none";
    bool system_before_tools = is_anthropic;
    bool suppress_tools = false;
    std::string parse_err;

    if (is_anthropic) {
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err, /*allow_empty_messages=*/true)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    } else {
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/true, st.cfg.default_effort)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    }

    // add_generation_prompt defaults to false, so the prewarmed state is a prefix both of the generation
    // request that follows and of a request with more messages appended.
    bool add_gen_prompt = false;
    if (req.contains("add_generation_prompt") && req["add_generation_prompt"].is_bool()) {
        add_gen_prompt = req["add_generation_prompt"].as_bool();
    }

    auto send_prewarm_ok = [&](const char* status, int prefilled_tokens, int cached_tokens, int position) {
        Json::Object resp;
        resp["status"] = status;
        resp["prefilled_tokens"] = static_cast<int64_t>(prefilled_tokens);
        resp["cached_tokens"] = static_cast<int64_t>(cached_tokens);
        resp["position"] = static_cast<int64_t>(position);
        send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors);
    };

    auto should_cancel = [&]() -> bool {
        return st.urgent_requests.load(std::memory_order_acquire) > 0 ||
               is_client_disconnected(fd, client_keep_alive) ||
               g_shutdown_requested.load(std::memory_order_relaxed);
    };

    // Return before taking infer_mtx if an inference request is already waiting or the client has gone.
    if (should_cancel()) {
        send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
        return;
    }

    // Resolve cached image metadata and tokenize outside infer_mtx, so both can overlap another request's GPU work.
    ResolvedImagesState img_state;
    pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);

    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    const bool pre_tokenized = pending_images.empty() || img_state.all_meta_known;
    if (pre_tokenized) {
        pre_prompt_ids = encode_chat_cached(
            st, msgs, add_gen_prompt, effort, tools_json, &pre_sys_prefix_len,
            system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
        if (pre_prompt_ids.empty()) {
            send_err(400, "Bad Request", "invalid_request_error", "empty prewarm prompt");
            return;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_err(400, "Bad Request", "invalid_request_error",
                     "Prompt length (" + std::to_string(pre_prompt_ids.size()) +
                     ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            return;
        }
        if (should_cancel()) {
            send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
            return;
        }
    }

    // Runs under infer_mtx. model_dirty is true while st.model and st.state_tokens may disagree.
    auto prewarm_locked = [&](bool& model_dirty) -> PrewarmOutcome {
        double vis_ms = 0.0;
        std::string img_err;
        bool img_cancelled = false;
        if (!encode_missing_image_meta(st, pending_images, msgs, img_state,
                                       vis_ms, img_err, should_cancel, &img_cancelled)) {
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, 0, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        size_t sys_prefix_len = pre_sys_prefix_len;
        std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
        std::vector<int> prompt_ids;
        if (pre_tokenized) {
            prompt_ids = std::move(pre_prompt_ids);
        } else {
            prompt_ids = encode_chat_cached(
                st, msgs, add_gen_prompt, effort, tools_json, &sys_prefix_len,
                system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
            if (prompt_ids.empty()) return PrewarmOutcome::bad_request("empty prewarm prompt");
            if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                return PrewarmOutcome::bad_request(
                    "Prompt length (" + std::to_string(prompt_ids.size()) +
                    ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            }
        }

        const auto& req_image_hashes = img_state.hashes;
        const bool live_synced = !st.state_tokens.empty() &&
                                 st.state_tokens.size() == static_cast<size_t>(st.model.position());

        // If prompt_ids equals the live state or is a prefix of it, keep the live state: a prewarm
        // that arrives late must not roll back a longer conversation.
        if (live_synced &&
            prompt_ids.size() <= st.state_tokens.size() &&
            std::equal(prompt_ids.begin(), prompt_ids.end(), st.state_tokens.begin()) &&
            req_image_hashes.size() <= st.state_image_hashes.size() &&
            std::equal(req_image_hashes.begin(), req_image_hashes.end(), st.state_image_hashes.begin())) {
            if (prompt_ids.size() == st.state_tokens.size() && st.state_tokens.size() >= 16) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            return PrewarmOutcome::done("prewarmed", 0, static_cast<int>(prompt_ids.size()), st.model.position());
        }

        // Save the live state as a RAM snapshot (pin_priority=1) before switching branches.
        if (live_synced && st.state_tokens.size() >= 32) {
            st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
        }

        auto t0 = std::chrono::steady_clock::now();
        PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                      /*allow_exact_match=*/true, model_dirty);
        const int start_idx = pr.start_idx;
        const size_t reused_images = pr.reused_images;
        const char* restore_src = pr.src;

        if (start_idx == static_cast<int>(prompt_ids.size())) {
            if (st.state_tokens.size() >= 16 &&
                static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            model_dirty = false;
            return PrewarmOutcome::done("prewarmed", 0, start_idx, start_idx);
        }

        std::vector<EncodedImage> new_images;
        if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                         new_images, vis_ms, img_err, should_cancel, &img_cancelled)) {
            // restore_prefix_state left st.model and state_tokens consistent at start_idx.
            model_dirty = false;
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, start_idx, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        const int img_tok = st.model.image_token_id();
        const std::vector<PrewarmCut> cut_positions =
            plan_prewarm_cuts(sys_prefix_len, cache_breakpoints, prompt_ids.size(), start_idx);

        // The model polls should_cancel during prefill; the loop checks it between chunks.
        st.model.set_prefill_cancel_check(should_cancel);

        constexpr int PREWARM_CHUNK_TOKS = 256;
        const int target_end = static_cast<int>(prompt_ids.size());
        int cur_pos = start_idx;
        size_t img_cursor = 0;
        size_t next_cut_idx = 0;
        bool preempted = false;

        while (cur_pos < target_end) {
            if (should_cancel()) {
                preempted = true;
                break;
            }
            while (next_cut_idx < cut_positions.size() && cut_positions[next_cut_idx].pos <= cur_pos) {
                ++next_cut_idx;
            }
            int seg_limit = (next_cut_idx < cut_positions.size()) ? cut_positions[next_cut_idx].pos : target_end;
            int chunk_end = std::min(seg_limit, cur_pos + PREWARM_CHUNK_TOKS);
            // Do not end a chunk inside a run of image tokens.
            if (img_tok >= 0 && chunk_end < target_end &&
                prompt_ids[static_cast<size_t>(chunk_end)] == img_tok &&
                prompt_ids[static_cast<size_t>(chunk_end - 1)] == img_tok) {
                while (chunk_end < target_end && prompt_ids[static_cast<size_t>(chunk_end)] == img_tok) {
                    ++chunk_end;
                }
            }

            StepStats seg_stats{};
            const size_t chunk_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, chunk_end);
            run_prefill_segment(st.model, prompt_ids.data() + cur_pos, chunk_end - cur_pos,
                                new_images, img_cursor, chunk_imgs, nullptr, &seg_stats);

            const int actual_pos = std::clamp(st.model.position(), cur_pos, chunk_end);
            if (st.model.was_prefill_cancelled() || actual_pos < chunk_end) {
                cur_pos = actual_pos;
                preempted = true;
                break;
            }
            cur_pos = chunk_end;
            img_cursor += chunk_imgs;

            if (next_cut_idx < cut_positions.size() && cur_pos == cut_positions[next_cut_idx].pos) {
                std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                const size_t n_hashes = std::min(req_image_hashes.size(),
                                                 reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, cur_pos));
                std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                if (cur_pos == st.model.position()) {
                    st.model.save_ram_snapshot(seg_toks, seg_hashes, cut_positions[next_cut_idx].pin_priority);
                }
                ++next_cut_idx;
            }
        }

        // Keep the prefix reached, whole or partial, as the live state and a RAM snapshot
        // (pin_priority=1). A cut inside an image span is not kept; the state is reset.
        const int final_pos = std::clamp(cur_pos, 0, target_end);
        int saved_pos = 0;
        int reported_cached = start_idx;
        if (is_mid_image_cut(prompt_ids, img_tok, final_pos)) {
            st.model.reset();
            st.state_tokens.clear();
            st.state_image_hashes.clear();
            st.cached_position.store(0, std::memory_order_relaxed);
            model_dirty = false;
            reported_cached = 0;
        } else {
            const size_t final_imgs = std::min(req_image_hashes.size(),
                                               reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, final_pos));
            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + final_pos);
            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + final_imgs);
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (final_pos >= 16 && final_pos == st.model.position()) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            model_dirty = false;
            saved_pos = final_pos;
        }

        const int prefilled = std::max(0, saved_pos - reported_cached);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[prewarm] %s prompt=%zu (cached=%d[%s], prefilled=%d, pos=%d, api=%s, %.1f ms)\n",
                     preempted ? "preempted" : "prewarmed",
                     prompt_ids.size(), reported_cached, restore_src, prefilled, saved_pos,
                     is_anthropic ? "anthropic" : "openai", ms);
        std::fflush(stderr);

        return PrewarmOutcome::done(preempted ? "preempted" : "prewarmed", prefilled, reported_cached, saved_pos);
    };

    PrewarmOutcome outcome;
    {
        std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
        struct PrewarmGuards {
            ServerState& st;
            ~PrewarmGuards() {
                st.model.set_prefill_cancel_check({});
                st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                         std::memory_order_relaxed);
            }
        } guards{st};

        // Check again once the lock is held, so a request that arrived in the meantime is not delayed.
        if (should_cancel()) {
            outcome = PrewarmOutcome::done("preempted", 0, 0, st.model.position());
        } else {
            bool model_dirty = false;
            try {
                outcome = prewarm_locked(model_dirty);
            } catch (...) {
                if (model_dirty) reset_model_state(st);
                outcome = PrewarmOutcome::error(500, "Internal Server Error", "api_error", current_exception_message());
            }
        }
    } // infer_lk is released here, before JSON serialization and the blocking send()

    if (outcome.is_error) {
        send_err(outcome.err_status, outcome.err_status_text, outcome.err_anth_type, outcome.err_msg);
    } else {
        send_prewarm_ok(outcome.status, outcome.prefilled, outcome.cached, outcome.position);
    }
}

// GET or HEAD /health
void handle_health(ServerState& st, int fd, const std::string& method, const std::string& cors) {
    if (method != "GET" && method != "HEAD") {
        send_json_response(fd, 405, "Method Not Allowed",
                           make_openai_error_json("method not allowed"), cors);
        return;
    }
    Json::Object obj;
    obj["status"] = "ok";
    obj["arch"] = st.model.info().arch;
    obj["model"] = st.model_id;
    obj["position"] = st.cached_position.load(std::memory_order_relaxed);
    send_json_response(fd, 200, "OK", Json(std::move(obj)).dump(), cors,
                       /*head_only=*/(method == "HEAD"));
}

// GET or HEAD /v1/models
void handle_models(ServerState& st, int fd, const std::string& method, const std::string& cors) {
    if (method != "GET" && method != "HEAD") {
        send_json_response(fd, 405, "Method Not Allowed",
                           make_openai_error_json("method not allowed"), cors);
        return;
    }
    Json::Object m;
    m["id"] = st.model_id;
    m["object"] = "model";
    m["owned_by"] = "mometal";
    Json::Array data;
    data.push_back(Json(std::move(m)));
    Json::Object resp;
    resp["object"] = "list";
    resp["data"] = std::move(data);
    send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                       /*head_only=*/(method == "HEAD"));
}

// POST /v1/messages/count_tokens. Does not take infer_mtx; images are sized from their dimensions, not encoded.
void handle_count_tokens(ServerState& st, int fd, std::string& body, const std::string& cors) {
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_json_response(fd, 400, "Bad Request",
                           make_anthropic_error_json(std::string("Invalid JSON: ") + ex.what()), cors);
        return;
    }
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        send_json_response(fd, 400, "Bad Request", make_anthropic_error_json("JSON body must be an object"), cors);
        return;
    }
    std::vector<ChatMessage> cnt_msgs;
    std::vector<PendingImageRef> cnt_imgs;
    std::vector<std::string> cnt_tools;
    std::vector<size_t> cnt_tool_bps;
    std::string cnt_effort;
    bool cnt_suppress_tools = false;
    std::string cnt_err;
    if (!parse_anthropic_messages_payload(req, cnt_msgs, cnt_imgs, cnt_tools, cnt_tool_bps, cnt_effort, cnt_suppress_tools, cnt_err)) {
        send_json_response(fd, 400, "Bad Request", make_anthropic_error_json(cnt_err), cors);
        return;
    }
    if (!cnt_imgs.empty()) {
        if (!st.model.has_vision()) {
            send_json_response(fd, 400, "Bad Request",
                               make_anthropic_error_json("Model does not support image inputs"), cors);
            return;
        }
        ResolvedImagesState cnt_img_state;
        pre_resolve_cached_image_meta(st, cnt_imgs, cnt_msgs, cnt_img_state);
        if (!cnt_img_state.all_meta_known) {
            // The token count comes from the image dimensions: no infer_mtx and no image encoding.
            for (size_t i = 0; i < cnt_imgs.size(); ++i) {
                if (cnt_img_state.meta_known[i]) continue;
                try {
                    int n_toks = st.model.count_image_tokens_url(cnt_imgs[i].url);
                    cnt_msgs[cnt_imgs[i].msg_idx].parts[cnt_imgs[i].part_idx].image_tokens = n_toks;
                } catch (const std::exception& ex) {
                    send_json_response(fd, 400, "Bad Request",
                                       make_anthropic_error_json(std::string("Image decode failed: ") + ex.what()), cors);
                    return;
                }
            }
        }
    }
    std::vector<size_t> cnt_bps;
    auto ids = encode_chat_cached(st, cnt_msgs, true, cnt_effort, cnt_tools, nullptr,
                                  /*system_before_tools=*/true, &cnt_bps, cnt_tool_bps);
    Json::Object resp;
    resp["input_tokens"] = static_cast<int64_t>(ids.size());
    send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors);
}

// One generation request: /v1/chat/completions, /v1/completions or /v1/messages.
// parse() runs before infer_mtx is taken, run_locked() holds it for prefill and decode, and send_response()
// serializes and sends the result after it is released. Each returns false when the request ends there.
struct GenerationRequest {
    ServerState& st;
    int& fd;
    const ApiMode api_mode;
    const bool is_chat;
    const bool is_anthropic;
    const bool client_keep_alive;
    const std::string& cors;

    GenerationRequest(ServerState& st_, int& fd_, ApiMode api_mode_, bool client_keep_alive_, const std::string& cors_)
        : st(st_), fd(fd_), api_mode(api_mode_), is_chat(api_mode_ != ApiMode::OPENAI_COMPLETION),
          is_anthropic(api_mode_ == ApiMode::ANTHROPIC_MESSAGES), client_keep_alive(client_keep_alive_), cors(cors_) {}

    bool parse(std::string& body);
    bool run_locked();
    bool send_response();

    void send_api_error(int status, const char* status_text, const char* anth_type, const std::string& msg) {
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors);
    }

    // Request options and prompt, set by parse().
    std::string resp_model_id;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 0;
    SamplerConfig sc;
    std::vector<std::string> stop_seqs;
    std::string effort = "none";
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    bool system_before_tools = false;
    bool suppress_tools = false;
    ToolSchemaMap tool_schemas;
    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<int> completion_prompt_ids;
    bool thinking_enabled = false;
    bool allow_tool_parsing = false;
    ResolvedImagesState img_state;
    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    bool pre_tokenized = false;
    // A non-streaming keep-alive client that closes its side has gone away.
    bool detect_fin = false;

    // Anthropic content blocks in output order, so a non-streaming response keeps thinking, text and tool_use order.
    struct AnthOutBlock {
        enum class Kind { THINKING, TEXT, TOOL_USE } kind;
        std::string text;
        ToolCall tool;
    };

    // Outputs filled in under infer_mtx; serialized and sent after infer_mtx is released.
    bool has_deferred_error = false;
    int deferred_err_status = 500;
    const char* deferred_err_status_text = "Internal Server Error";
    const char* deferred_err_anth_type = "api_error";
    std::string deferred_err_msg;
    bool headers_sent = false;
    bool conn_ok = true;
    bool completed_ok = false;
    bool want_disk_save = false;
    // The writer thread is joined after infer_mtx is released (run_locked has returned) and before the
    // connection guard in handle_connection closes fd.
    AsyncSseWriter sse_writer;

    size_t prompt_len_out = 0;
    int start_idx_out = 0;
    int max_cache_created_pos_out = 0;
    int gen_count_out = 0;
    std::string req_id_out;
    int64_t created_out = 0;
    std::string finish_reason_out = "length";
    bool hit_stop_out = false;
    std::string matched_stop_seq_out;
    std::string full_reasoning_out;
    std::string full_content_out;
    std::vector<ToolCall> emitted_tools_out;
    std::vector<AnthOutBlock> anth_blocks_out;
    std::string deferred_final_sse;

    // Anthropic SSE block state, shared by decode and the final framing done after the lock is released
    enum class AnthBlock { NONE, THINKING, TEXT };
    AnthBlock anth_open_out = AnthBlock::NONE;
    int anth_block_idx_out = 0;
};

// Parses and validates the request and tokenizes the prompt when no image needs encoding. Runs outside infer_mtx,
// so a malformed request gets its 400 without waiting.
bool GenerationRequest::parse(std::string& body) {
    // Parse and validate the request JSON outside infer_mtx, so a malformed request gets its 400 without waiting.
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_api_error(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return false;
    }
    // Free the raw request body once it is parsed: it can be up to 64 MiB and inference does not need it.
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        send_api_error(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return false;
    }

    resp_model_id = (is_anthropic && req.contains("model") && req["model"].is_string() && !req["model"].as_string().empty())
        ? req["model"].as_string() : st.model_id;
    stream = req["stream"].as_bool(false);
    if (req.contains("stream_options") && req["stream_options"].is_object() &&
        req["stream_options"].contains("include_usage")) {
        include_usage = req["stream_options"]["include_usage"].as_bool(false);
    }

    int64_t raw_max_tokens = 4096;
    if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
        raw_max_tokens = req["max_tokens"].as_int(4096);
    } else if (req.contains("max_completion_tokens") && req["max_completion_tokens"].is_number()) {
        raw_max_tokens = req["max_completion_tokens"].as_int(4096);
    }
    if (raw_max_tokens < 0) {
        send_api_error(400, "Bad Request", "invalid_request_error", "max_tokens must be >= 0");
        return false;
    }
    max_tokens = static_cast<int>(std::min<int64_t>(raw_max_tokens, std::numeric_limits<int>::max()));

    const double raw_temp = req["temperature"].as_double(0.7);
    const int64_t raw_top_k = req["top_k"].as_int(20);
    const double raw_top_p = req["top_p"].as_double(0.95);
    const double raw_pres = req["presence_penalty"].as_double(0.0);
    const double raw_rep  = req["repetition_penalty"].as_double(1.0);
    sc.temperature      = static_cast<float>(std::clamp(raw_temp, 0.0, 100.0));
    sc.top_k            = static_cast<int>(std::clamp<int64_t>(raw_top_k, 0, std::numeric_limits<int>::max()));
    sc.top_p            = static_cast<float>(std::clamp(raw_top_p, 0.0, 1.0));
    sc.presence_penalty = static_cast<float>(std::clamp(raw_pres, -100.0, 100.0));
    sc.repeat_penalty   = static_cast<float>(std::clamp(raw_rep, 0.01, 100.0));
    if (req.contains("seed") && req["seed"].is_number()) {
        sc.seed = static_cast<uint64_t>(req["seed"].as_int());
    } else {
        sc.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }

    // Stop sequences (`stop_sequences` for Anthropic, `stop` for OpenAI); at most 32 are kept.
    const char* stop_key = is_anthropic ? "stop_sequences" : "stop";
    if (req.contains(stop_key) && !req[stop_key].is_null()) {
        const Json& sv_root = req[stop_key];
        if (!is_anthropic && sv_root.is_string()) {
            const auto& s = sv_root.as_string();
            if (!s.empty()) stop_seqs.push_back(s);
        } else if (sv_root.is_array()) {
            for (const auto& sv : sv_root.as_array()) {
                if (!sv.is_string()) {
                    send_api_error(400, "Bad Request", "invalid_request_error",
                                   std::string(stop_key) + " array elements must be strings");
                    return false;
                }
                if (!sv.as_string().empty() && stop_seqs.size() < 32) {
                    stop_seqs.push_back(sv.as_string());
                }
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           is_anthropic ? "stop_sequences must be an array of strings"
                                        : "stop must be a string or array of strings");
            return false;
        }
    }

    system_before_tools = is_anthropic;
    tool_schemas = extract_tool_schemas(req);


    if (is_anthropic) {
        std::string parse_err;
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else if (is_chat) {
        std::string parse_err;
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/false, st.cfg.default_effort)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else {
        if (!req.contains("prompt")) {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt is required");
            return false;
        }
        const Json& jp = req["prompt"];
        if (jp.is_string()) {
            completion_prompt_ids = st.tok.encode(jp.as_string(), true);
        } else if (jp.is_array() && !jp.as_array().empty()) {
            const auto& arr = jp.as_array();
            if (arr[0].is_string()) {
                std::string joined;
                for (const auto& el : arr) {
                    if (!el.is_string()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    joined += el.as_string();
                }
                completion_prompt_ids = st.tok.encode(joined, true);
            } else if (arr[0].is_int()) {
                const int V = st.model.info().vocab_size;
                completion_prompt_ids.reserve(arr.size());
                for (const auto& el : arr) {
                    if (!el.is_int()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    int64_t tid = el.as_int();
                    if (tid < 0 || tid >= V) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt token ID out of range");
                        return false;
                    }
                    completion_prompt_ids.push_back(static_cast<int>(tid));
                }
            } else {
                send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a string or array");
                return false;
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a non-empty string or array");
            return false;
        }
        if (completion_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
    }
    effort = normalize_effort_string(effort);
    thinking_enabled = (effort != "none");
    allow_tool_parsing = is_chat && !tools_json.empty() && !suppress_tools;

    // Resolve cached image metadata outside infer_mtx. An image seen before keeps its hash and token count
    // and is not encoded again when its tokens are inside a reused prefix.
    if (is_chat && !pending_images.empty()) {
        pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);
    }

    // Tokenize outside infer_mtx when no image needs encoding. Tokenization then overlaps another request's
    // GPU work, and an empty or overlong prompt is rejected without waiting for the lock.
    pre_tokenized = (!is_chat || pending_images.empty() || img_state.all_meta_known);
    if (pre_tokenized) {
        if (is_chat) {
            pre_prompt_ids = encode_chat_cached(
                st, msgs, true, effort, tools_json, &pre_sys_prefix_len,
                system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
        } else {
            pre_prompt_ids = std::move(completion_prompt_ids);
        }
        if (pre_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           "Prompt length (" + std::to_string(pre_prompt_ids.size()) +
                           ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            return false;
        }
    }

    detect_fin = (!stream && client_keep_alive);
    return true;
}

// Prefill and decode under infer_mtx. Streams tokens as they are produced and leaves the final frames and the
// non-streaming response in the *_out members.
bool GenerationRequest::run_locked() {
    // Count this request as waiting before taking infer_mtx, so a running /prewarm stops and releases the lock.
    struct UrgentWaitGuard {
        std::atomic<int>& counter;
        bool active = true;
        explicit UrgentWaitGuard(std::atomic<int>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_acq_rel);
        }
        void release() {
            if (active) {
                counter.fetch_sub(1, std::memory_order_acq_rel);
                active = false;
            }
        }
        ~UrgentWaitGuard() { release(); }
    } urgent_guard(st.urgent_requests);

    // infer_mtx serializes all model, vision and state access across connections.
    std::unique_lock<std::mutex> infer_lk(st.infer_mtx);
    urgent_guard.release();
    struct ReqEndGuard {
        ServerState& st;
        ~ReqEndGuard() {
            st.model.set_prefill_cancel_check({});
            st.model.set_max_spec_tokens(0);
            st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                     std::memory_order_relaxed);
        }
    } req_end_guard{st};
    if (is_client_disconnected(fd, detect_fin)) {
        return false;
    }
    if (g_shutdown_requested.load(std::memory_order_relaxed)) {
        has_deferred_error = true;
        deferred_err_status = 503;
        deferred_err_status_text = "Service Unavailable";
        deferred_err_anth_type = "overloaded_error";
        deferred_err_msg = "Server shutting down";
        return true;
    }
    bool model_dirty = false;

    try {
        double vis_ms = 0.0;
        // Image encoding stops between images when the client goes away or the server shuts down.
        const auto images_cancelled = [&]() {
            return g_shutdown_requested.load(std::memory_order_relaxed) || is_client_disconnected(fd, detect_fin);
        };
        const auto defer_image_error = [&](std::string msg, bool cancelled) {
            has_deferred_error = true;
            deferred_err_status = cancelled ? 503 : 400;
            deferred_err_status_text = cancelled ? "Service Unavailable" : "Bad Request";
            deferred_err_anth_type = cancelled ? "api_error" : "invalid_request_error";
            deferred_err_msg = cancelled ? std::string("request cancelled") : std::move(msg);
        };
        {
            std::string img_err;
            bool cancelled = false;
            if (!encode_missing_image_meta(st, pending_images, msgs, img_state, vis_ms, img_err,
                                           images_cancelled, &cancelled)) {
                defer_image_error(std::move(img_err), cancelled);
            }
        }

        if (!has_deferred_error) {
            const size_t total_req_images = pending_images.size();
            size_t sys_prefix_len = pre_sys_prefix_len;
            std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
            std::vector<int> prompt_ids;
            if (pre_tokenized) {
                prompt_ids = std::move(pre_prompt_ids);
            } else {
                prompt_ids = encode_chat_cached(
                    st, msgs, true, effort, tools_json, &sys_prefix_len,
                    system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
                if (prompt_ids.empty()) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = "empty prompt";
                } else if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = "Prompt length (" + std::to_string(prompt_ids.size()) +
                                       ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")";
                }
            }

            if (!has_deferred_error) {
                const auto& req_image_hashes = img_state.hashes;
                PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                              /*allow_exact_match=*/false, model_dirty);
                const int start_idx = pr.start_idx;
                const size_t reused_images = pr.reused_images;
                const double restore_ms = pr.restore_ms;
                const char* restore_src = pr.src;

                // Only the images at index >= reused_images need an EncodedImage.
                std::vector<EncodedImage> new_images;
                {
                    std::string img_err;
                    bool cancelled = false;
                    if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                                     new_images, vis_ms, img_err, images_cancelled, &cancelled)) {
                        model_dirty = false;
                        defer_image_error(std::move(img_err), cancelled);
                    }
                }

                if (!has_deferred_error) {
                    Sampler sampler(sc);
                    for (int id : prompt_ids) sampler.observe(id);

                    auto t_req = std::chrono::steady_clock::now();
                    StepStats pf_stats{};
                    int argmax_tok = 0;
                    const float* logits = nullptr;

                    // Snapshot cut points inside the prefill:
                    // (a) the leading system+tools prefix (pin_priority=2, also saved to disk when long enough)
                    // (b) explicit cache_control breakpoints (pin_priority=2)
                    struct PrefillCut {
                        int pos = 0;
                        bool save_disk = false;
                        int pin_priority = 2;
                        bool explicit_cache_control = false;
                    };
                    std::vector<PrefillCut> cuts;
                    if (is_chat && sys_prefix_len >= 128 && sys_prefix_len < prompt_ids.size() &&
                        static_cast<int>(sys_prefix_len) > start_idx) {
                        bool save_sys_disk = st.disk_cache.enabled() &&
                                             static_cast<int>(sys_prefix_len) >= st.cfg.min_disk_cache_tokens;
                        cuts.push_back(PrefillCut{static_cast<int>(sys_prefix_len), save_sys_disk, 2, false});
                    }
                    for (size_t bp : cache_breakpoints) {
                        if (bp >= 16 && bp < prompt_ids.size() && static_cast<int>(bp) > start_idx) {
                            cuts.push_back(PrefillCut{static_cast<int>(bp), false, 2, true});
                        }
                    }
                    std::sort(cuts.begin(), cuts.end(), [](const PrefillCut& a, const PrefillCut& b) { return a.pos < b.pos; });
                    std::vector<PrefillCut> merged_cuts;
                    for (const auto& c : cuts) {
                        if (!merged_cuts.empty() && c.pos == merged_cuts.back().pos) {
                            merged_cuts.back().save_disk = merged_cuts.back().save_disk || c.save_disk;
                            merged_cuts.back().pin_priority = std::max(merged_cuts.back().pin_priority, c.pin_priority);
                            merged_cuts.back().explicit_cache_control =
                                merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                        } else if (!merged_cuts.empty() && (c.pos - merged_cuts.back().pos) < 64) {
                            const bool merge_cc = merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                            if (c.save_disk && !merged_cuts.back().save_disk) merged_cuts.back() = c;
                            merged_cuts.back().explicit_cache_control = merge_cc;
                        } else {
                            merged_cuts.push_back(c);
                        }
                    }
                    if (merged_cuts.size() > 4) {
                        // Keep the first cut and the last 3, which bounds the RAM snapshot slots one request takes.
                        std::vector<PrefillCut> trimmed;
                        trimmed.push_back(merged_cuts.front());
                        for (size_t k = merged_cuts.size() - 3; k < merged_cuts.size(); ++k) {
                            trimmed.push_back(merged_cuts[k]);
                        }
                        merged_cuts = std::move(trimmed);
                    }

                    const int img_tok = st.model.image_token_id();

                    auto salvage_prefill_prefix = [&](int done_pos) {
                        done_pos = std::clamp(done_pos, 0, static_cast<int>(prompt_ids.size()));
                        int salvaged_toks = 0;
                        // A cut inside an image span cannot be kept as state; the live state is reset instead.
                        if (is_mid_image_cut(prompt_ids, img_tok, done_pos)) {
                            st.model.reset();
                            st.state_tokens.clear();
                            st.state_image_hashes.clear();
                            st.cached_position.store(0, std::memory_order_relaxed);
                        } else {
                            const size_t done_imgs = std::min(req_image_hashes.size(),
                                                              reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, done_pos));
                            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + done_pos);
                            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + done_imgs);
                            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
                            if (done_pos >= 32 && done_pos == st.model.position()) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            salvaged_toks = done_pos;
                        }
                        model_dirty = false;
                        std::fprintf(stderr, "[req] prefill cancelled salvaged=%d tok (prompt=%zu, cached=%d[%s], api=%s)\n",
                                     salvaged_toks, prompt_ids.size(), start_idx, restore_src,
                                     is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    };

                    // Send the SSE headers before prefill starts; validation, tokenization and image encoding
                    // have already succeeded. The `: keep-alive` comments sent during a long prefill then fail
                    // with RST or EPIPE once the client has closed, while a client that only half-closed with
                    // SHUT_WR keeps its stream.
                    auto last_sse_send = SteadyClock::now();
                    bool prefill_aborted = false;
                    if (is_client_disconnected(fd, detect_fin) || g_shutdown_requested.load(std::memory_order_relaxed)) {
                        conn_ok = false;
                        salvage_prefill_prefix(start_idx);
                        prefill_aborted = true;
                    } else if (stream && !headers_sent) {
                        std::string sse_hdr =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream\r\n"
                            "Cache-Control: no-cache\r\n";
                        sse_hdr += cors_header_lines(cors);
                        sse_hdr += "Connection: close\r\n\r\n";
                        sse_writer.start(fd);
                        if (!sse_writer.enqueue(std::move(sse_hdr))) {
                            conn_ok = false;
                            salvage_prefill_prefix(start_idx);
                            prefill_aborted = true;
                        } else {
                            headers_sent = true;
                            last_sse_send = SteadyClock::now();
                        }
                    }

                    // The model polls this during prefill. It stops on shutdown or a lost client, and for a
                    // stream it sends a `: keep-alive` comment every 200 ms.
                    auto check_prefill_cancel = [&]() -> bool {
                        if (g_shutdown_requested.load(std::memory_order_relaxed)) return true;
                        if (is_client_disconnected(fd, detect_fin)) {
                            conn_ok = false;
                            return true;
                        }
                        if (stream && headers_sent) {
                            if (!sse_writer.ok()) {
                                conn_ok = false;
                                return true;
                            }
                            auto now = SteadyClock::now();
                            if (now - last_sse_send >= std::chrono::milliseconds(200)) {
                                if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                    conn_ok = false;
                                    return true;
                                }
                                last_sse_send = now;
                            }
                        }
                        return false;
                    };
                    st.model.set_prefill_cancel_check(check_prefill_cancel);

                    int cur_pos = start_idx;
                    int max_cache_created_pos = start_idx;
                    size_t img_cursor = 0;
                    if (!prefill_aborted) {
                        const size_t new_pf_toks = prompt_ids.size() - static_cast<size_t>(start_idx);
                        std::fprintf(stderr, "[req] prefill prompt=%zu (cached=%d[%s], new=%zu, tools=%zu, stream=%d, api=%s)...\n",
                                     prompt_ids.size(), start_idx, restore_src, new_pf_toks, tools_json.size(),
                                     stream ? 1 : 0, is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    }
                    for (const auto& cut : merged_cuts) {
                        if (prefill_aborted) break;
                        if (check_prefill_cancel()) {
                            salvage_prefill_prefix(cur_pos);
                            prefill_aborted = true;
                            break;
                        }
                        StepStats seg_stats{};
                        const size_t seg_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, cut.pos);
                        run_prefill_segment(st.model, prompt_ids.data() + cur_pos, cut.pos - cur_pos,
                                            new_images, img_cursor, seg_imgs, nullptr, &seg_stats);
                        pf_stats.gpu_ms += seg_stats.gpu_ms;
                        if (st.model.was_prefill_cancelled()) {
                            salvage_prefill_prefix(st.model.position());
                            prefill_aborted = true;
                            break;
                        }
                        img_cursor += seg_imgs;
                        cur_pos = cut.pos;

                        std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                        const size_t n_hashes = std::min(req_image_hashes.size(), reused_images + img_cursor);
                        std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                        bool cut_ram_saved = st.model.save_ram_snapshot(seg_toks, seg_hashes, cut.pin_priority);
                        bool cut_disk_saved = false;
                        if (cut.save_disk) {
                            cut_disk_saved = st.disk_cache.save(st.model, seg_toks, seg_hashes,
                                                                /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                        }
                        if (cut.explicit_cache_control && (cut_ram_saved || cut_disk_saved)) {
                            max_cache_created_pos = std::max(max_cache_created_pos, cur_pos);
                        }
                    }

                    if (!prefill_aborted && check_prefill_cancel()) {
                        salvage_prefill_prefix(cur_pos);
                        prefill_aborted = true;
                    }

                    bool saved_n_minus_1 = false;
                    if (!prefill_aborted) {
                        const int tail_len = static_cast<int>(prompt_ids.size()) - cur_pos;
                        const bool last_tok_is_img = (img_tok >= 0 && !prompt_ids.empty() && prompt_ids.back() == img_tok);
                        const size_t rem_imgs = (img_cursor < new_images.size()) ? (new_images.size() - img_cursor) : 0;
                        if (tail_len >= 256 && prompt_ids.size() >= 256 && !last_tok_is_img) {
                            // Split a long tail into [cur_pos, N-1) and the final token, and snapshot the state
                            // at N-1. restore_best_ram_snapshot() and disk_cache.try_restore() need a state
                            // shorter than the prompt, so a replay of the same prompt restores N-1 tokens and
                            // prefills one.
                            StepStats tail_stats{};
                            run_prefill_segment(
                                st.model,
                                prompt_ids.data() + cur_pos,
                                tail_len - 1,
                                new_images,
                                img_cursor, rem_imgs,
                                nullptr,
                                &tail_stats
                            );
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (st.model.was_prefill_cancelled() || check_prefill_cancel()) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            } else {
                                if (static_cast<int>(prompt_ids.size() - 1) == st.model.position()) {
                                    std::vector<int> pre_toks(prompt_ids.begin(), prompt_ids.end() - 1);
                                    (void)st.model.save_ram_snapshot(pre_toks, req_image_hashes, /*pin_priority=*/1);
                                    if (st.disk_cache.enabled() && tail_len >= st.cfg.min_disk_cache_tokens) {
                                        (void)st.disk_cache.save(st.model, pre_toks, req_image_hashes,
                                                                 /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                                    }
                                    saved_n_minus_1 = true;
                                }
                                StepStats last_stats{};
                                logits = run_prefill_segment(
                                    st.model,
                                    &prompt_ids.back(),
                                    1,
                                    new_images,
                                    new_images.size(), 0,
                                    sampler.is_greedy() ? &argmax_tok : nullptr,
                                    &last_stats
                                );
                                pf_stats.gpu_ms += last_stats.gpu_ms;
                                if (st.model.was_prefill_cancelled()) {
                                    salvage_prefill_prefix(st.model.position());
                                    prefill_aborted = true;
                                }
                            }
                        } else {
                            StepStats tail_stats{};
                            logits = run_prefill_segment(
                                st.model,
                                prompt_ids.data() + cur_pos,
                                tail_len,
                                new_images,
                                img_cursor, rem_imgs,
                                sampler.is_greedy() ? &argmax_tok : nullptr,
                                &tail_stats
                            );
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (st.model.was_prefill_cancelled()) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            }
                        }
                    }

                    if (!prefill_aborted) {
                        st.model.set_prefill_cancel_check({});
                        st.state_tokens = prompt_ids;
                        st.state_image_hashes = req_image_hashes;
                        st.cached_position.store(st.model.position(), std::memory_order_relaxed);

                        // (c) RAM snapshot after prefill and before generation (pin_priority=1): a follow-up whose
                        // assistant turn tokenizes differently from what was generated can roll back to here.
                        // Skipped when the N-1 snapshot was saved above, to save a slot.
                        if (!saved_n_minus_1 && st.state_tokens.size() >= 32 &&
                            static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                        }

                        // Clamp max_tokens to the context left, so decode cannot run past max_seq_len.
                        const int remaining_ctx = std::max(0, st.model.info().max_seq_len - st.model.position());
                        const int eff_max_tokens = std::min(max_tokens, remaining_ctx);

                        int next_tok = 0;
                        if (eff_max_tokens > 0) {
                            next_tok = sampler.is_greedy() ? argmax_tok : sampler.sample(logits, st.model.info().vocab_size);
                        }
                        auto t_first = std::chrono::steady_clock::now();
                        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_req).count() + restore_ms + vis_ms;

                        const uint64_t rseq = st.req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                        std::string req_id = (is_anthropic ? "msg_" : "chatcmpl-") +
                                             std::to_string(st.server_epoch) + "_" + std::to_string(rseq);
                        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();

                        conn_ok = true;
                        if (stream && !headers_sent) {
                            std::string sse_hdr =
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: text/event-stream\r\n"
                                "Cache-Control: no-cache\r\n";
                            sse_hdr += cors_header_lines(cors);
                            sse_hdr += "Connection: close\r\n\r\n";
                            sse_writer.start(fd);
                            if (!sse_writer.enqueue(std::move(sse_hdr))) {
                                conn_ok = false;
                            } else {
                                headers_sent = true;
                                last_sse_send = SteadyClock::now();
                            }
                        }

                        // Output state machine: reasoning, content, tool calls and stop sequences, streaming or not
                        enum class OutMode { THINKING, CONTENT, TOOL_CALL };
                        const bool is_inkling = (st.model.info().arch == "inkling2");
                        OutMode mode = (is_chat && thinking_enabled) ? OutMode::THINKING : OutMode::CONTENT;
                        std::string pending;
                        std::string tool_buf;
                        std::string utf8_reasoning_buf;
                        std::string utf8_content_buf;
                        std::string stop_buf;
                        std::string full_reasoning;
                        std::string full_content;
                        std::vector<ToolCall> emitted_tools;
                        std::vector<AnthOutBlock> anth_blocks;
                        bool strip_post_think_nl = false;
                        bool hit_stop = false;
                        std::string matched_stop_seq;
                        std::string finish_reason = "length";

                        // Anthropic SSE state: the open block and the next content_block index
                        AnthBlock anth_open = AnthBlock::NONE;
                        int anth_block_idx = 0;

                        // SSE output buffer. With defer_sse_flush set, the frames of one speculative batch are sent
                        // together. Text and thinking deltas are formatted into it without a Json::Object.
                        std::string sse_buf;
                        if (stream) sse_buf.reserve(4096);
                        bool defer_sse_flush = false;

                        std::string oai_prefix;
                        std::string oai_suffix;
                        if (stream && !is_anthropic) {
                            oai_prefix.reserve(64);
                            oai_prefix += "data: {\"choices\":[{\"";
                            oai_prefix += is_chat ? "delta\":" : "text\":";
                            oai_suffix.reserve(192);
                            oai_suffix += ",\"finish_reason\":null,\"index\":0}],\"created\":";
                            oai_suffix += std::to_string(created);
                            oai_suffix += ",\"id\":";
                            Json::escape_string_into(oai_suffix, req_id);
                            oai_suffix += ",\"model\":";
                            Json::escape_string_into(oai_suffix, st.model_id);
                            oai_suffix += ",\"object\":\"";
                            oai_suffix += is_chat ? "chat.completion.chunk" : "text_completion";
                            oai_suffix += "\"}\n\n";
                        }

                        auto flush_sse = [&]() -> bool {
                            if (!stream || sse_buf.empty()) return conn_ok;
                            if (!conn_ok) {
                                sse_buf.clear();
                                return false;
                            }
                            // Hand the frames to AsyncSseWriter; send() is not called while infer_mtx is held.
                            std::string payload;
                            payload.swap(sse_buf);
                            sse_buf.reserve(4096);
                            if (!sse_writer.enqueue(std::move(payload))) {
                                conn_ok = false;
                                return false;
                            }
                            last_sse_send = SteadyClock::now();
                            return true;
                        };

                        auto send_anth_event = [&](const char* event_name, Json::Object payload) -> bool {
                            if (!conn_ok) return false;
                            if (!stream) {
                                if (is_client_disconnected(fd, detect_fin)) {
                                    conn_ok = false;
                                    return false;
                                }
                                return true;
                            }
                            sse_buf += "event: ";
                            sse_buf += event_name;
                            sse_buf += "\ndata: ";
                            Json(std::move(payload)).dump_into(sse_buf);
                            sse_buf += "\n\n";
                            return defer_sse_flush ? true : flush_sse();
                        };

                        auto close_anth_block = [&]() {
                            if (!is_anthropic || !stream || !conn_ok || anth_open == AnthBlock::NONE) return;
                            if (anth_open == AnthBlock::THINKING) {
                                Json::Object sd;
                                sd["type"] = "signature_delta";
                                sd["signature"] = "mometal";
                                Json::Object ev;
                                ev["type"] = "content_block_delta";
                                ev["index"] = anth_block_idx;
                                ev["delta"] = std::move(sd);
                                send_anth_event("content_block_delta", std::move(ev));
                            }
                            Json::Object stop_ev;
                            stop_ev["type"] = "content_block_stop";
                            stop_ev["index"] = anth_block_idx;
                            send_anth_event("content_block_stop", std::move(stop_ev));
                            ++anth_block_idx;
                            anth_open = AnthBlock::NONE;
                        };

                        auto send_sse_delta = [&](Json::Object delta) -> bool {
                            if (!conn_ok) return false;
                            if (!stream) {
                                if (is_client_disconnected(fd, detect_fin)) {
                                    conn_ok = false;
                                    return false;
                                }
                                return true;
                            }
                            Json::Object ch;
                            ch["index"] = 0;
                            if (is_chat) ch["delta"] = std::move(delta);
                            else ch["text"] = delta.count("content") ? delta["content"].as_string() : "";
                            ch["finish_reason"] = nullptr;
                            Json::Array choices;
                            choices.push_back(Json(std::move(ch)));
                            Json::Object chunk;
                            chunk["id"] = req_id;
                            chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                            chunk["created"] = created;
                            chunk["model"] = st.model_id;
                            chunk["choices"] = std::move(choices);
                            sse_buf += "data: ";
                            Json(std::move(chunk)).dump_into(sse_buf);
                            sse_buf += "\n\n";
                            return defer_sse_flush ? true : flush_sse();
                        };

                        // Anthropic cache accounting: input + cache_creation + cache_read == prompt_ids.size()
                        const int64_t anth_cache_read = static_cast<int64_t>(start_idx);
                        const int64_t anth_cache_create = std::max<int64_t>(
                            0, static_cast<int64_t>(max_cache_created_pos) - static_cast<int64_t>(start_idx));
                        const int64_t anth_uncached_in = std::max<int64_t>(
                            0, static_cast<int64_t>(prompt_ids.size()) - anth_cache_read - anth_cache_create);

                        // Emit initial SSE framing
                        if (stream && conn_ok) {
                            if (is_anthropic) {
                                Json::Object u;
                                u["input_tokens"] = anth_uncached_in;
                                u["cache_creation_input_tokens"] = anth_cache_create;
                                u["cache_read_input_tokens"] = anth_cache_read;
                                u["output_tokens"] = static_cast<int64_t>(0);
                                Json::Object msg;
                                msg["id"] = req_id;
                                msg["type"] = "message";
                                msg["role"] = "assistant";
                                msg["model"] = resp_model_id;
                                msg["content"] = Json::Array{};
                                msg["stop_reason"] = nullptr;
                                msg["stop_sequence"] = nullptr;
                                msg["usage"] = std::move(u);
                                Json::Object start_ev;
                                start_ev["type"] = "message_start";
                                start_ev["message"] = std::move(msg);
                                send_anth_event("message_start", std::move(start_ev));
                            } else if (is_chat) {
                                Json::Object init_d;
                                init_d["role"] = "assistant";
                                send_sse_delta(std::move(init_d));
                            }
                        }

                        auto emit_reasoning_final = [&](const std::string& r) {
                            if (!conn_ok || r.empty()) return;
                            full_reasoning += r;
                            if (!stream) {
                                if (is_anthropic) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::THINKING) {
                                        anth_blocks.back().text += r;
                                    } else {
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::THINKING, r, {}});
                                    }
                                }
                                return;
                            }
                            if (is_anthropic) {
                                if (anth_open != AnthBlock::THINKING) {
                                    close_anth_block();
                                    Json::Object cb;
                                    cb["type"] = "thinking";
                                    cb["thinking"] = "";
                                    Json::Object ev;
                                    ev["type"] = "content_block_start";
                                    ev["index"] = anth_block_idx;
                                    ev["content_block"] = std::move(cb);
                                    send_anth_event("content_block_start", std::move(ev));
                                    anth_open = AnthBlock::THINKING;
                                }
                                if (!conn_ok) return;
                                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"thinking\":";
                                Json::escape_string_into(sse_buf, r);
                                sse_buf += ",\"type\":\"thinking_delta\"},\"index\":";
                                sse_buf += std::to_string(anth_block_idx);
                                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                if (!defer_sse_flush) flush_sse();
                                return;
                            }
                            sse_buf += oai_prefix;
                            if (is_chat) {
                                sse_buf += "{\"reasoning_content\":";
                                Json::escape_string_into(sse_buf, r);
                                sse_buf += '}';
                            } else {
                                sse_buf += "\"\"";
                            }
                            sse_buf += oai_suffix;
                            if (!defer_sse_flush) flush_sse();
                        };

                        // Stop sequences are not matched inside reasoning text.
                        auto emit_reasoning = [&](const std::string& s, bool flush_utf8 = false) {
                            if (!conn_ok || hit_stop) return;
                            if (!s.empty()) utf8_reasoning_buf += s;
                            std::string ready;
                            if (!utf8_reasoning_buf.empty()) {
                                ready.reserve(utf8_reasoning_buf.size());
                                drain_valid_utf8(utf8_reasoning_buf, ready, flush_utf8);
                            }
                            emit_reasoning_final(ready);
                        };

                        auto emit_content_final = [&](const std::string& s) {
                            if (!conn_ok || s.empty()) return;
                            full_content += s;
                            if (!stream) {
                                if (is_anthropic) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::TEXT) {
                                        anth_blocks.back().text += s;
                                    } else {
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TEXT, s, {}});
                                    }
                                }
                                return;
                            }
                            if (is_anthropic) {
                                if (anth_open != AnthBlock::TEXT) {
                                    close_anth_block();
                                    Json::Object cb;
                                    cb["type"] = "text";
                                    cb["text"] = "";
                                    Json::Object ev;
                                    ev["type"] = "content_block_start";
                                    ev["index"] = anth_block_idx;
                                    ev["content_block"] = std::move(cb);
                                    send_anth_event("content_block_start", std::move(ev));
                                    anth_open = AnthBlock::TEXT;
                                }
                                if (!conn_ok) return;
                                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"text\":";
                                Json::escape_string_into(sse_buf, s);
                                sse_buf += ",\"type\":\"text_delta\"},\"index\":";
                                sse_buf += std::to_string(anth_block_idx);
                                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                if (!defer_sse_flush) flush_sse();
                                return;
                            }
                            sse_buf += oai_prefix;
                            if (is_chat) {
                                sse_buf += "{\"content\":";
                                Json::escape_string_into(sse_buf, s);
                                sse_buf += '}';
                            } else {
                                Json::escape_string_into(sse_buf, s);
                            }
                            sse_buf += oai_suffix;
                            if (!defer_sse_flush) flush_sse();
                        };

                        auto emit_content = [&](std::string s, bool flush_utf8 = false) {
                            if (!conn_ok || hit_stop) return;
                            if (!s.empty()) {
                                if (strip_post_think_nl) {
                                    size_t p = 0;
                                    while (p < s.size() && (s[p] == '\n' || s[p] == '\r')) ++p;
                                    if (p < s.size()) {
                                        s.erase(0, p);
                                        strip_post_think_nl = false;
                                    } else {
                                        s.clear();
                                    }
                                }
                                utf8_content_buf += s;
                            }
                            std::string ready;
                            if (!utf8_content_buf.empty()) {
                                ready.reserve(utf8_content_buf.size());
                                drain_valid_utf8(utf8_content_buf, ready, flush_utf8);
                            }
                            if (stop_seqs.empty()) {
                                emit_content_final(ready);
                                return;
                            }

                            if (!ready.empty()) stop_buf += ready;
                            if (stop_buf.empty()) return;

                            size_t earliest = std::string::npos;
                            const std::string* matched = nullptr;
                            for (const auto& seq : stop_seqs) {
                                size_t p = stop_buf.find(seq);
                                if (p != std::string::npos && p < earliest) {
                                    earliest = p;
                                    matched = &seq;
                                }
                            }
                            if (earliest != std::string::npos) {
                                if (earliest > 0) emit_content_final(stop_buf.substr(0, earliest));
                                stop_buf.clear();
                                hit_stop = true;
                                if (matched) matched_stop_seq = *matched;
                                finish_reason = "stop";
                                return;
                            }
                            if (flush_utf8) {
                                emit_content_final(stop_buf);
                                stop_buf.clear();
                                return;
                            }
                            size_t hold = 0;
                            for (const auto& seq : stop_seqs) {
                                hold = std::max(hold, partial_tag_overlap(stop_buf, seq));
                            }
                            if (stop_buf.size() > hold) {
                                size_t emit_len = stop_buf.size() - hold;
                                emit_content_final(stop_buf.substr(0, emit_len));
                                stop_buf.erase(0, emit_len);
                            }
                        };

                        auto emit_tool_call = [&](const std::string& raw_name, const std::string& raw_args_json) {
                            if (!conn_ok) return;
                            std::string name = sanitize_utf8(raw_name);
                            std::string args_json = sanitize_utf8(raw_args_json);
                            int tc_idx = static_cast<int>(emitted_tools.size());
                            std::string tc_id = (is_anthropic ? "toolu_" : "call_") + std::to_string(st.server_epoch) + "_" +
                                                std::to_string(rseq) + "_" + std::to_string(tc_idx);
                            emitted_tools.push_back(ToolCall{tc_id, name, args_json});
                            if (!stream) {
                                if (is_anthropic) {
                                    anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TOOL_USE, {}, emitted_tools.back()});
                                }
                                return;
                            }
                            if (is_anthropic) {
                                close_anth_block();
                                Json::Object cb;
                                cb["type"] = "tool_use";
                                cb["id"] = tc_id;
                                cb["name"] = name;
                                cb["input"] = Json::Object{};
                                Json::Object start_ev;
                                start_ev["type"] = "content_block_start";
                                start_ev["index"] = anth_block_idx;
                                start_ev["content_block"] = std::move(cb);
                                send_anth_event("content_block_start", std::move(start_ev));

                                if (!args_json.empty()) {
                                    Json::Object d;
                                    d["type"] = "input_json_delta";
                                    d["partial_json"] = args_json;
                                    Json::Object delta_ev;
                                    delta_ev["type"] = "content_block_delta";
                                    delta_ev["index"] = anth_block_idx;
                                    delta_ev["delta"] = std::move(d);
                                    send_anth_event("content_block_delta", std::move(delta_ev));
                                }

                                Json::Object stop_ev;
                                stop_ev["type"] = "content_block_stop";
                                stop_ev["index"] = anth_block_idx;
                                send_anth_event("content_block_stop", std::move(stop_ev));
                                ++anth_block_idx;
                            } else {
                                Json::Object fn;
                                fn["name"] = name;
                                fn["arguments"] = args_json;
                                Json::Object tc;
                                tc["index"] = tc_idx;
                                tc["id"] = tc_id;
                                tc["type"] = "function";
                                tc["function"] = std::move(fn);
                                Json::Array arr;
                                arr.push_back(Json(std::move(tc)));
                                Json::Object d;
                                d["tool_calls"] = std::move(arr);
                                send_sse_delta(std::move(d));
                            }
                        };

                        auto pump_qwen_pending = [&](bool flush_all) {
                            while (!pending.empty() && conn_ok && !hit_stop) {
                                if (mode == OutMode::THINKING) {
                                    size_t pos = pending.find("</think>");
                                    if (pos != std::string::npos) {
                                        emit_reasoning(pending.substr(0, pos), true);
                                        if (hit_stop) break;
                                        pending.erase(0, pos + 8);
                                        mode = OutMode::CONTENT;
                                        strip_post_think_nl = true;
                                        continue;
                                    }
                                    size_t hold = flush_all ? 0 : partial_tag_overlap(pending, "</think>");
                                    if (pending.size() > hold) {
                                        emit_reasoning(pending.substr(0, pending.size() - hold), flush_all);
                                        pending.erase(0, pending.size() - hold);
                                    } else if (flush_all) {
                                        emit_reasoning("", true);
                                    }
                                    break;
                                } else if (mode == OutMode::CONTENT) {
                                    if (!allow_tool_parsing) {
                                        emit_content(std::move(pending), flush_all);
                                        pending.clear();
                                        break;
                                    }
                                    size_t pos = pending.find("<tool_call>");
                                    if (pos != std::string::npos) {
                                        emit_content(pending.substr(0, pos), true);
                                        if (hit_stop) break;
                                        pending.erase(0, pos + 11);
                                        tool_buf.clear();
                                        mode = OutMode::TOOL_CALL;
                                        continue;
                                    }
                                    size_t hold = flush_all ? 0 : partial_tag_overlap(pending, "<tool_call>");
                                    if (pending.size() > hold) {
                                        emit_content(pending.substr(0, pending.size() - hold), flush_all);
                                        pending.erase(0, pending.size() - hold);
                                    } else if (flush_all) {
                                        emit_content("", true);
                                    }
                                    break;
                                } else { // TOOL_CALL
                                    size_t pos = pending.find("</tool_call>");
                                    if (pos != std::string::npos) {
                                        tool_buf += pending.substr(0, pos);
                                        pending.erase(0, pos + 12);
                                        std::string fn_name, args_json;
                                        if (allow_tool_parsing && parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                            emit_tool_call(fn_name, args_json);
                                        } else {
                                            emit_content("<tool_call>" + tool_buf + "</tool_call>");
                                        }
                                        tool_buf.clear();
                                        mode = OutMode::CONTENT;
                                        continue;
                                    }
                                    size_t hold = flush_all ? 0 : partial_tag_overlap(pending, "</tool_call>");
                                    if (pending.size() > hold) {
                                        tool_buf += pending.substr(0, pending.size() - hold);
                                        pending.erase(0, pending.size() - hold);
                                    }
                                    break;
                                }
                            }
                            // An unclosed tool call can remain in tool_buf at the end, with `pending` empty.
                            if (flush_all && mode == OutMode::TOOL_CALL && !tool_buf.empty() && conn_ok && !hit_stop) {
                                std::string fn_name, args_json;
                                if (allow_tool_parsing && parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                    emit_tool_call(fn_name, args_json);
                                } else {
                                    emit_content("<tool_call>" + tool_buf, true);
                                }
                                tool_buf.clear();
                                mode = OutMode::CONTENT;
                            }
                        };

                        int gen_count = 0;
                        int mtp_acc = 0, mtp_dft = 0, pld_hits = 0;
                        auto t_dec0 = std::chrono::steady_clock::now();

                        auto emit_tok = [&](int tok_id, bool& was_emitted) -> bool {
                            was_emitted = false;
                            if (is_eos(tok_id, st.model.info().eos_token_ids)) {
                                finish_reason = "stop";
                                return false;
                            }
                            ++gen_count;
                            was_emitted = true;

                            if (is_inkling && is_chat) {
                                std::string raw_sp = st.tok.decode_token(tok_id, false);
                                if (raw_sp == "<|content_model_end_sampling|>") {
                                    --gen_count;
                                    was_emitted = false;
                                    finish_reason = "stop";
                                    return false;
                                }
                                if (raw_sp == "<|content_thinking|>") { emit_content("", true); mode = OutMode::THINKING; return conn_ok && !hit_stop && (gen_count < eff_max_tokens); }
                                if (raw_sp == "<|content_text|>") { emit_reasoning("", true); mode = OutMode::CONTENT; return conn_ok && !hit_stop && (gen_count < eff_max_tokens); }
                                if (raw_sp == "<|content_invoke_tool_json|>") {
                                    emit_reasoning("", true);
                                    emit_content("", true);
                                    tool_buf.clear();
                                    mode = allow_tool_parsing ? OutMode::TOOL_CALL : OutMode::CONTENT;
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|end_message|>") {
                                    if (mode == OutMode::TOOL_CALL && !tool_buf.empty()) {
                                        std::string fn_name, args_json;
                                        if (allow_tool_parsing && parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                            emit_tool_call(fn_name, args_json);
                                        } else {
                                            emit_content(tool_buf);
                                        }
                                        tool_buf.clear();
                                    }
                                    mode = OutMode::CONTENT;
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (st.tok.is_special(tok_id)) return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                std::string piece = st.tok.decode_token(tok_id, true);
                                if (mode == OutMode::THINKING) emit_reasoning(piece);
                                else if (mode == OutMode::TOOL_CALL) tool_buf += piece;
                                else emit_content(piece);
                                return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                            }

                            // Chat keeps added tokens (</think>, <tool_call>, ...): pump_qwen_pending parses them.
                            std::string piece = st.tok.decode_token(tok_id, !is_chat);
                            if (!piece.empty()) {
                                if (!is_chat) {
                                    emit_content(piece);
                                } else {
                                    if (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>") {
                                        return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                    }
                                    pending += piece;
                                    pump_qwen_pending(false);
                                }
                            }
                            return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                        };

                        bool first_emitted = false;
                        if (conn_ok && is_client_disconnected(fd, detect_fin)) {
                            conn_ok = false;
                        }
                        bool keep_going = (conn_ok && eff_max_tokens > 0) ? emit_tok(next_tok, first_emitted) : false;
                        std::vector<int> mtp_batch;
                        const int spec_max_batch = std::max(8, st.model.mtp_depth() + 1);
                        bool aborted_by_shutdown = false;
                        while (keep_going) {
                            if (g_shutdown_requested.load(std::memory_order_relaxed)) {
                                aborted_by_shutdown = true;
                                break;
                            }
                            if (is_client_disconnected(fd, detect_fin) || (stream && !sse_writer.ok())) {
                                conn_ok = false;
                                break;
                            }
                            // While output is held back, a keep-alive every second detects a dead client.
                            if (stream && (mode == OutMode::TOOL_CALL || !stop_buf.empty() || !pending.empty())) {
                                auto now = SteadyClock::now();
                                if (now - last_sse_send >= std::chrono::seconds(1)) {
                                    if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                        conn_ok = false;
                                        break;
                                    }
                                    last_sse_send = now;
                                }
                            }
                            if (st.model.position() >= st.model.info().max_seq_len) {
                                finish_reason = "length";
                                break;
                            }
                            sampler.observe(next_tok);
                            const int rem_toks = eff_max_tokens - gen_count;
                            // Limit a speculative step to the tokens left, so it does not advance model.position()
                            // past max_tokens and leave the model state out of step with state_tokens.
                            const bool allow_spec = is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2);
                            if (allow_spec && sampler.is_greedy() && st.model.has_mtp()) {
                                st.model.set_max_spec_tokens(rem_toks);
                                mtp_batch.clear();
                                StepStats ms{};
                                st.model.forward_mtp_greedy(next_tok, mtp_batch, &ms);
                                mtp_acc += ms.mtp_accepted;
                                mtp_dft += ms.mtp_drafted;
                                pld_hits += ms.pld_hits;
                                st.state_tokens.push_back(next_tok);
                                defer_sse_flush = stream;
                                for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                    int t = mtp_batch[j];
                                    if (j + 1 < mtp_batch.size()) sampler.observe(t);
                                    bool emitted_j = false;
                                    keep_going = emit_tok(t, emitted_j);
                                    if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                        st.state_tokens.push_back(t);
                                    }
                                    if (!keep_going) break;
                                }
                                defer_sse_flush = false;
                                if (!flush_sse()) keep_going = false;
                                if (mtp_batch.empty()) break;
                                next_tok = mtp_batch.back();
                            } else if (allow_spec && !sampler.is_greedy() && st.model.supports_mtp_sampled()) {
                                st.model.set_max_spec_tokens(rem_toks);
                                mtp_batch.clear();
                                StepStats ms{};
                                st.model.forward_mtp_sampled(next_tok, sampler, mtp_batch, &ms);
                                mtp_acc += ms.mtp_accepted;
                                mtp_dft += ms.mtp_drafted;
                                pld_hits += ms.pld_hits;
                                st.state_tokens.push_back(next_tok);
                                defer_sse_flush = stream;
                                for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                    bool emitted_j = false;
                                    keep_going = emit_tok(mtp_batch[j], emitted_j);
                                    if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                        st.state_tokens.push_back(mtp_batch[j]);
                                    }
                                    if (!keep_going) break;
                                }
                                defer_sse_flush = false;
                                if (!flush_sse()) keep_going = false;
                                if (mtp_batch.empty()) break;
                                next_tok = mtp_batch.back();
                            } else if (sampler.is_greedy()) {
                                st.state_tokens.push_back(next_tok);
                                next_tok = st.model.forward_greedy(next_tok);
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            } else {
                                st.state_tokens.push_back(next_tok);
                                const float* lg = st.model.forward(&next_tok, 1);
                                next_tok = sampler.sample(lg, st.model.info().vocab_size);
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            }
                        }
                        st.model.set_max_spec_tokens(0);

                        // If a speculative batch advanced model.position() past the emitted tokens (EOS, stop or
                        // max_tokens inside the batch), clear state_tokens so the state is not reused or saved.
                        if (static_cast<int>(st.state_tokens.size()) != st.model.position()) {
                            st.state_tokens.clear();
                            st.state_image_hashes.clear();
                        }
                        st.cached_position.store(static_cast<int>(st.state_tokens.size()), std::memory_order_relaxed);

                        // The final flush stays in sse_buf; it is sent after infer_mtx is released.
                        defer_sse_flush = stream;
                        if (!hit_stop) {
                            if (is_chat && !is_inkling) {
                                pump_qwen_pending(true);
                            } else if (is_chat && is_inkling && mode == OutMode::TOOL_CALL && !tool_buf.empty() && conn_ok) {
                                std::string fn_name, args_json;
                                if (allow_tool_parsing && parse_qwen_tool_call(tool_buf, tool_schemas, fn_name, args_json)) {
                                    emit_tool_call(fn_name, args_json);
                                } else {
                                    emit_content(tool_buf, true);
                                }
                                tool_buf.clear();
                                mode = OutMode::CONTENT;
                            }
                            emit_reasoning("", true);
                            emit_content("", true);
                        }
                        defer_sse_flush = false;

                        if (!emitted_tools.empty() && finish_reason == "stop") {
                            finish_reason = "tool_calls";
                        }

                        auto t_dec1 = std::chrono::steady_clock::now();
                        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
                        double dec_tps = (gen_count > 1 && dec_s > 0.0) ? ((gen_count - 1) / dec_s) : 0.0;
                        std::fprintf(stderr, "[req] prompt=%zu (cached=%d[%s], rest=%.1fms, vis=%.1fms, imgs=%zu) gen=%d tools=%zu ttft=%.1fms decode=%.1f tok/s",
                                     prompt_ids.size(), start_idx, restore_src, restore_ms, vis_ms, total_req_images,
                                     gen_count, emitted_tools.size(), ttft_ms, dec_tps);
                        if (mtp_dft > 0) {
                            std::fprintf(stderr, " spec=%d/%d(%.0f%%,pld=%d)", mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft, pld_hits);
                        }
                        std::fprintf(stderr, "\n");

                        // (d) RAM snapshot of the end-of-turn state (pin_priority=1), before infer_mtx is released
                        if (conn_ok && static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            if (st.state_tokens.size() >= 32) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            want_disk_save = st.disk_cache.enabled() &&
                                             static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens;
                        }

                        model_dirty = false;
                        if (aborted_by_shutdown) {
                            // A decode cut short by shutdown returns 503, not a truncated 200.
                            has_deferred_error = true;
                            deferred_err_status = 503;
                            deferred_err_status_text = "Service Unavailable";
                            deferred_err_anth_type = "overloaded_error";
                            deferred_err_msg = "Server shutting down";
                        } else {
                            completed_ok = true;
                            prompt_len_out = prompt_ids.size();
                            start_idx_out = start_idx;
                            max_cache_created_pos_out = max_cache_created_pos;
                            gen_count_out = gen_count;
                            req_id_out = std::move(req_id);
                            created_out = created;
                            finish_reason_out = std::move(finish_reason);
                            hit_stop_out = hit_stop;
                            matched_stop_seq_out = std::move(matched_stop_seq);
                            full_reasoning_out = std::move(full_reasoning);
                            full_content_out = std::move(full_content);
                            emitted_tools_out = std::move(emitted_tools);
                            anth_blocks_out = std::move(anth_blocks);
                            deferred_final_sse = std::move(sse_buf);
                            anth_open_out = anth_open;
                            anth_block_idx_out = anth_block_idx;
                        }
                    } else if (g_shutdown_requested.load(std::memory_order_relaxed) &&
                               !is_client_disconnected(fd, detect_fin)) {
                        has_deferred_error = true;
                        deferred_err_status = 503;
                        deferred_err_status_text = "Service Unavailable";
                        deferred_err_anth_type = "overloaded_error";
                        deferred_err_msg = "Server shutting down";
                    }
                }
            }
        }
    } catch (...) {
        if (model_dirty) reset_model_state(st);
        has_deferred_error = true;
        deferred_err_status = 500;
        deferred_err_status_text = "Internal Server Error";
        deferred_err_anth_type = "api_error";
        deferred_err_msg = current_exception_message();
    }
    return true;
}

// Sends the deferred error or the final response. Runs after infer_mtx is released.
bool GenerationRequest::send_response() {
    // Flush and join AsyncSseWriter outside infer_mtx, before final frames or errors are written to fd directly.
    if (stream && headers_sent) {
        if (!deferred_final_sse.empty() && sse_writer.ok()) {
            sse_writer.enqueue(std::move(deferred_final_sse));
        }
        deferred_final_sse.clear();
        sse_writer.finish();
        if (!sse_writer.ok()) conn_ok = false;
    } else {
        sse_writer.finish();
    }

    if (has_deferred_error) {
        if (headers_sent) {
            if (is_anthropic) {
                Json::Object err_obj;
                err_obj["type"] = deferred_err_anth_type;
                err_obj["message"] = deferred_err_msg;
                Json::Object evt;
                evt["type"] = "error";
                evt["error"] = std::move(err_obj);
                send_str(fd, "event: error\ndata: " + Json(std::move(evt)).dump() + "\n\n");
            } else {
                Json::Object err_obj;
                err_obj["message"] = deferred_err_msg;
                err_obj["type"] = "server_error";
                Json::Object evt;
                evt["error"] = std::move(err_obj);
                send_str(fd, "data: " + Json(std::move(evt)).dump() + "\n\n");
                send_str(fd, "data: [DONE]\n\n");
            }
        } else {
            send_api_error(deferred_err_status, deferred_err_status_text, deferred_err_anth_type, deferred_err_msg);
        }
        return false;
    }

    if (!completed_ok) {
        return false;
    }

    // The final response is serialized and sent outside infer_mtx.
    const int64_t anth_cache_read = static_cast<int64_t>(start_idx_out);
    const int64_t anth_cache_create = std::max<int64_t>(
        0, static_cast<int64_t>(max_cache_created_pos_out) - static_cast<int64_t>(start_idx_out));
    const int64_t anth_uncached_in = std::max<int64_t>(
        0, static_cast<int64_t>(prompt_len_out) - anth_cache_read - anth_cache_create);

    if (is_anthropic) {
        std::string anth_stop_reason = "end_turn";
        if (!emitted_tools_out.empty() && finish_reason_out != "length") {
            anth_stop_reason = "tool_use";
        } else if (hit_stop_out) {
            anth_stop_reason = "stop_sequence";
        } else if (finish_reason_out == "length") {
            anth_stop_reason = "max_tokens";
        }

        if (stream) {
            if (conn_ok) {
                if (anth_open_out != AnthBlock::NONE) {
                    if (anth_open_out == AnthBlock::THINKING) {
                        Json::Object sd;
                        sd["type"] = "signature_delta";
                        sd["signature"] = "mometal";
                        Json::Object ev;
                        ev["type"] = "content_block_delta";
                        ev["index"] = anth_block_idx_out;
                        ev["delta"] = std::move(sd);
                        deferred_final_sse += "event: content_block_delta\ndata: ";
                        Json(std::move(ev)).dump_into(deferred_final_sse);
                        deferred_final_sse += "\n\n";
                    }
                    Json::Object stop_ev;
                    stop_ev["type"] = "content_block_stop";
                    stop_ev["index"] = anth_block_idx_out;
                    deferred_final_sse += "event: content_block_stop\ndata: ";
                    Json(std::move(stop_ev)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                    ++anth_block_idx_out;
                    anth_open_out = AnthBlock::NONE;
                }
                Json::Object d;
                d["stop_reason"] = anth_stop_reason;
                if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                    d["stop_sequence"] = matched_stop_seq_out;
                } else {
                    d["stop_sequence"] = nullptr;
                }
                Json::Object u;
                u["output_tokens"] = static_cast<int64_t>(gen_count_out);
                Json::Object md;
                md["type"] = "message_delta";
                md["delta"] = std::move(d);
                md["usage"] = std::move(u);
                deferred_final_sse += "event: message_delta\ndata: ";
                Json(std::move(md)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                Json::Object ms;
                ms["type"] = "message_stop";
                deferred_final_sse += "event: message_stop\ndata: ";
                Json(std::move(ms)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Array content_blocks;
            for (const auto& blk : anth_blocks_out) {
                if (blk.kind == AnthOutBlock::Kind::THINKING) {
                    if (blk.text.empty()) continue;
                    Json::Object tb;
                    tb["type"] = "thinking";
                    tb["thinking"] = blk.text;
                    tb["signature"] = "mometal";
                    content_blocks.push_back(Json(std::move(tb)));
                } else if (blk.kind == AnthOutBlock::Kind::TEXT) {
                    if (blk.text.empty()) continue;
                    Json::Object tx;
                    tx["type"] = "text";
                    tx["text"] = blk.text;
                    content_blocks.push_back(Json(std::move(tx)));
                } else {
                    Json input_obj = Json(Json::Object{});
                    if (!blk.tool.arguments_json.empty()) {
                        try {
                            Json parsed = parse_json(blk.tool.arguments_json);
                            if (parsed.is_object()) input_obj = std::move(parsed);
                        } catch (...) {}
                    }
                    Json::Object tu;
                    tu["type"] = "tool_use";
                    tu["id"] = blk.tool.id;
                    tu["name"] = blk.tool.name;
                    tu["input"] = std::move(input_obj);
                    content_blocks.push_back(Json(std::move(tu)));
                }
            }
            Json::Object u;
            u["input_tokens"] = anth_uncached_in;
            u["cache_creation_input_tokens"] = anth_cache_create;
            u["cache_read_input_tokens"] = anth_cache_read;
            u["output_tokens"] = static_cast<int64_t>(gen_count_out);

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["type"] = "message";
            resp["role"] = "assistant";
            resp["model"] = resp_model_id;
            resp["content"] = std::move(content_blocks);
            resp["stop_reason"] = anth_stop_reason;
            if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                resp["stop_sequence"] = matched_stop_seq_out;
            } else {
                resp["stop_sequence"] = nullptr;
            }
            resp["usage"] = std::move(u);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors);
        } else {
            conn_ok = false;
        }
    } else {
        Json::Object usage;
        usage["prompt_tokens"] = static_cast<int64_t>(prompt_len_out);
        usage["completion_tokens"] = static_cast<int64_t>(gen_count_out);
        usage["total_tokens"] = static_cast<int64_t>(prompt_len_out + static_cast<size_t>(gen_count_out));
        if (is_chat || start_idx_out > 0) {
            Json::Object pd;
            pd["cached_tokens"] = static_cast<int64_t>(start_idx_out);
            usage["prompt_tokens_details"] = std::move(pd);
        }

        if (stream) {
            if (conn_ok) {
                Json::Object ch;
                ch["index"] = 0;
                if (is_chat) ch["delta"] = Json::Object{};
                else ch["text"] = "";
                ch["finish_reason"] = finish_reason_out;
                Json::Array choices;
                choices.push_back(Json(std::move(ch)));
                Json::Object end_chunk;
                end_chunk["id"] = req_id_out;
                end_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                end_chunk["created"] = created_out;
                end_chunk["model"] = st.model_id;
                end_chunk["choices"] = std::move(choices);
                deferred_final_sse += "data: ";
                Json(std::move(end_chunk)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                if (include_usage) {
                    Json::Object usage_chunk;
                    usage_chunk["id"] = req_id_out;
                    usage_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    usage_chunk["created"] = created_out;
                    usage_chunk["model"] = st.model_id;
                    usage_chunk["choices"] = Json::Array{};
                    usage_chunk["usage"] = std::move(usage);
                    deferred_final_sse += "data: ";
                    Json(std::move(usage_chunk)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                }
                deferred_final_sse += "data: [DONE]\n\n";
                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Object ch;
            ch["index"] = 0;
            ch["finish_reason"] = finish_reason_out;
            if (is_chat) {
                Json::Object msg;
                msg["role"] = "assistant";
                msg["content"] = (full_content_out.empty() && !emitted_tools_out.empty()) ? Json(nullptr) : Json(full_content_out);
                if (!full_reasoning_out.empty()) msg["reasoning_content"] = full_reasoning_out;
                if (!emitted_tools_out.empty()) {
                    Json::Array tcs;
                    for (const auto& tc : emitted_tools_out) {
                        Json::Object fn;
                        fn["name"] = tc.name;
                        fn["arguments"] = tc.arguments_json;
                        Json::Object jtc;
                        jtc["id"] = tc.id;
                        jtc["type"] = "function";
                        jtc["function"] = std::move(fn);
                        tcs.push_back(Json(std::move(jtc)));
                    }
                    msg["tool_calls"] = std::move(tcs);
                }
                ch["message"] = std::move(msg);
            } else {
                ch["text"] = full_content_out;
            }
            Json::Array choices;
            choices.push_back(Json(std::move(ch)));

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["object"] = is_chat ? "chat.completion" : "text_completion";
            resp["created"] = created_out;
            resp["model"] = st.model_id;
            resp["choices"] = std::move(choices);
            resp["usage"] = std::move(usage);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors);
        } else {
            conn_ok = false;
        }
    }
    return true;
}

void handle_connection(ServerState& st, int fd) {
    struct ConnGuard {
        ServerState& st;
        int& fd;
        ~ConnGuard() {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            st.active_conns.fetch_sub(1, std::memory_order_acq_rel);
        }
    } conn_guard{st, fd};

    std::string method, path, body, err_msg;
    int err_status = 0;
    bool client_keep_alive = false;
    RequestHeaders req_hdr;
    HttpBodyState body_st;
    auto send_read_err = [&](const std::string& cors_hdr = {}) {
        if (err_status != 0) {
            const char* stxt = (err_status == 413) ? "Payload Too Large"
                             : (err_status == 431) ? "Request Header Fields Too Large"
                             : (err_status == 417) ? "Expectation Failed"
                             : (err_status == 408) ? "Request Timeout"
                             : "Bad Request";
            send_json_response(fd, err_status, stxt, make_openai_error_json(err_msg), cors_hdr);
            drain_and_halfclose_on_error(fd);
        }
    };

    if (!read_http_headers(fd, method, path, req_hdr, body_st, err_status, err_msg, client_keep_alive)) {
        send_read_err();
        return;
    }

    // Refuse web pages and unauthenticated callers before reading any request body or sending 100 Continue.
    const std::string cors = allowed_cors_origin(st.cfg, req_hdr.origin);
    if (!is_allowed_host_header(st.cfg, req_hdr.host)) {
        send_json_response(fd, 403, "Forbidden", make_openai_error_json(
            "Host header '" + req_hdr.host + "' is not allowed while the server listens on a loopback address"));
        drain_and_halfclose_on_error(fd);
        return;
    }
    if (!req_hdr.origin.empty() && cors.empty()) {
        send_json_response(fd, 403, "Forbidden", make_openai_error_json(
            "Origin '" + req_hdr.origin + "' is not allowed; start the server with --cors-origin to allow it"));
        drain_and_halfclose_on_error(fd);
        return;
    }
    if (method != "OPTIONS" && !has_valid_api_key(st.cfg, req_hdr)) {
        send_json_response(fd, 401, "Unauthorized",
                           make_openai_error_json("missing or invalid API key", "authentication_error"), cors);
        drain_and_halfclose_on_error(fd);
        return;
    }

    // Strip optional ?query string from route path
    std::string route = path;
    size_t qm = route.find('?');
    if (qm != std::string::npos) route.resize(qm);

    if (method == "OPTIONS") {
        std::string resp = "HTTP/1.1 204 No Content\r\n";
        if (!cors.empty()) {
            // Allow the headers the client says it will send: SDKs add their own (x-stainless-*, anthropic-*).
            const std::string allow_hdrs = sanitize_cors_request_headers(req_hdr.cors_request_headers);
            resp += cors_header_lines(cors);
            resp += "Access-Control-Allow-Headers: " +
                    (allow_hdrs.empty() ? std::string("Content-Type, Authorization, X-API-Key")
                                        : allow_hdrs) + "\r\n";
            resp += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
            resp += "Access-Control-Max-Age: 600\r\n";
        }
        resp += "Connection: close\r\n\r\n";
        send_str(fd, resp);
        return;
    }

    if (route == "/health") {
        handle_health(st, fd, method, cors);
        return;
    }

    if (route == "/v1/models") {
        handle_models(st, fd, method, cors);
        return;
    }

    const bool is_count_tokens = (method == "POST" && route == "/v1/messages/count_tokens");
    const bool is_prewarm = (method == "POST" && (route == "/v1/messages/prewarm" || route == "/v1/prewarm"));
    const bool is_gen = (method == "POST" &&
                         (route == "/v1/chat/completions" || route == "/v1/completions" || route == "/v1/messages"));
    if (!is_count_tokens && !is_prewarm && !is_gen) {
        send_json_response(fd, 404, "Not Found", make_openai_error_json("not found", "invalid_request_error"), cors);
        drain_and_halfclose_on_error(fd);
        return;
    }

    if (!read_http_body(fd, body_st, body, err_status, err_msg)) {
        send_read_err(cors);
        return;
    }

    if (is_count_tokens) {
        handle_count_tokens(st, fd, body, cors);
        return;
    }

    // Prewarm endpoints (Anthropic and OpenAI request schemas)
    if (is_prewarm) {
        handle_prewarm_request(st, fd, body, route == "/v1/messages/prewarm", client_keep_alive, cors);
        return;
    }

    const ApiMode api_mode = (route == "/v1/messages") ? ApiMode::ANTHROPIC_MESSAGES
                           : ((route == "/v1/chat/completions") ? ApiMode::OPENAI_CHAT
                                                                : ApiMode::OPENAI_COMPLETION);
    GenerationRequest gen(st, fd, api_mode, client_keep_alive, cors);
    try {
        if (!gen.parse(body) || !gen.run_locked() || !gen.send_response()) return;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[mometal] GPU/inference fault on %s: %s (resetting model state)\n",
                     route.c_str(), ex.what());
        {
            std::lock_guard<std::mutex> lk(st.infer_mtx);
            try { st.model.reset(); } catch (...) {}
            st.state_tokens.clear();
            st.state_image_hashes.clear();
        }
        if (fd >= 0) {
            send_json_response(fd, 503, "Service Unavailable",
                               make_openai_error_json(std::string("GPU inference fault: ") + ex.what(), "server_error"),
                               cors);
            drain_and_halfclose_on_error(fd);
        }
        return;
    }

    // Close the client socket first: the disk checkpoint below is started from this thread, under infer_mtx.
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    if (gen.want_disk_save && gen.conn_ok &&
        st.urgent_requests.load(std::memory_order_acquire) == 0 &&
        !g_shutdown_requested.load(std::memory_order_relaxed)) {
        std::unique_lock<std::mutex> dlk(st.infer_mtx, std::try_to_lock);
        if (dlk.owns_lock() &&
            st.urgent_requests.load(std::memory_order_acquire) == 0 &&
            !g_shutdown_requested.load(std::memory_order_relaxed) &&
            static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens &&
            static_cast<int>(st.state_tokens.size()) == st.model.position()) {
            try {
                st.disk_cache.save(st.model, st.state_tokens, st.state_image_hashes,
                                   /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[mometal] disk cache save failed: %s\n", ex.what());
            } catch (...) {}
        }
    }
}

void validate_cors_origin_config(const std::string& cors_origin) {
    for (unsigned char c : cors_origin) {
        if (c == '\r' || c == '\n' || c == '\0') {
            throw std::runtime_error("cors_origin must not contain CR, LF, or NUL characters");
        }
    }
}

} // namespace

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg) {
    validate_cors_origin_config(cfg.cors_origin);
    if (cfg.port < 0 || cfg.port > 65535) {
        throw std::runtime_error("Invalid port: " + std::to_string(cfg.port));
    }
    signal(SIGPIPE, SIG_IGN);
    g_shutdown_requested.store(false, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART, so poll() returns on SIGINT/SIGTERM
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    std::string bind_host_str = cfg.host;
    if (bind_host_str.size() >= 2 && bind_host_str.front() == '[' && bind_host_str.back() == ']') {
        bind_host_str = bind_host_str.substr(1, bind_host_str.size() - 2);
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const std::string port_str = std::to_string(cfg.port);
    addrinfo* res = nullptr;
    int gai_rc = getaddrinfo(bind_host_str.empty() ? nullptr : bind_host_str.c_str(),
                             port_str.c_str(), &hints, &res);
    if (gai_rc != 0 || res == nullptr) {
        throw std::runtime_error("Invalid host '" + cfg.host + "': " + gai_strerror(gai_rc));
    }
    struct AddrInfoGuard {
        addrinfo* p = nullptr;
        ~AddrInfoGuard() { if (p != nullptr) freeaddrinfo(p); }
    } ai_guard{res};

    int srv = -1;
    int last_err = 0;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int s = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s < 0) {
            last_err = errno;
            continue;
        }
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (fcntl(s, F_SETFD, FD_CLOEXEC) != 0) {
            // Best effort
        }
        int fl = fcntl(s, F_GETFL, 0);
        if (fl >= 0) fcntl(s, F_SETFL, fl | O_NONBLOCK);
        if (bind(s, rp->ai_addr, rp->ai_addrlen) == 0) {
            srv = s;
            break;
        }
        last_err = errno;
        close(s);
    }
    if (srv < 0) {
        throw std::runtime_error("bind() failed on " + cfg.host + ":" + port_str +
                                 " (" + std::strerror(last_err) + ")");
    }
    struct SrvFdGuard {
        int& fd;
        ~SrvFdGuard() { if (fd >= 0) { close(fd); fd = -1; } }
    } srv_guard{srv};

    if (listen(srv, 64) < 0) {
        throw std::runtime_error("listen() failed (" + std::string(std::strerror(errno)) + ")");
    }

    // One token at startup, so the mmapped weights are paged in before the first request.
    {
        auto tw0 = std::chrono::steady_clock::now();
        const int warm_tok = (model.info().vocab_size > 100) ? 100 : 0;
        model.forward_greedy(warm_tok);
        model.reset();
        double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr, "[mometal] GPU warmup complete in %.1f ms\n", w_ms);
    }

    std::string model_id = cfg.model_id.empty() ? model.info().model_dir : cfg.model_id;
    const bool is_ipv6_lit = (bind_host_str.find(':') != std::string::npos);
    std::fprintf(stderr, "[mometal] Serving %s (%s) on http://%s%s%s:%d\n",
                 model_id.c_str(), model.info().arch.c_str(),
                 is_ipv6_lit ? "[" : "", bind_host_str.c_str(), is_ipv6_lit ? "]" : "", cfg.port);

    struct WorkerGate {
        std::mutex mtx;
        std::condition_variable cv;
        int live_threads = 0;
    };
    auto worker_gate = std::make_shared<WorkerGate>();
    auto st = std::make_shared<ServerState>(model, tok, cfg, model_id);
    if (st->disk_cache.enabled()) {
        std::fprintf(stderr, "[mometal] Disk prefix cache enabled: %s (min %d tokens)\n",
                     cfg.cache_dir.c_str(), cfg.min_disk_cache_tokens);
    }

    struct KeepWarmControl {
        std::mutex mtx;
        std::condition_variable cv;
        bool stop = false;
    };
    auto kw_ctrl = std::make_shared<KeepWarmControl>();
    std::thread keep_warm_thread;

    // Joins the keep-warm thread and waits for every detached worker before `model` and `tok` go out of scope,
    // also when an exception unwinds out of the accept loop.
    struct ServerShutdownGuard {
        int& srv_fd;
        std::shared_ptr<WorkerGate>& gate;
        std::shared_ptr<KeepWarmControl>& kw;
        std::thread& kw_thr;
        std::shared_ptr<ServerState>& state;
        Model& model_ref;
        bool completed = false;
        ~ServerShutdownGuard() {
            if (completed) return;
            g_shutdown_requested.store(true, std::memory_order_relaxed);
            if (srv_fd >= 0) { close(srv_fd); srv_fd = -1; }
            {
                std::lock_guard<std::mutex> lk(kw->mtx);
                kw->stop = true;
            }
            kw->cv.notify_all();
            if (kw_thr.joinable()) kw_thr.join();
            {
                std::unique_lock<std::mutex> lk(gate->mtx);
                gate->cv.wait(lk, [&]() { return gate->live_threads == 0; });
            }
            state.reset();
            try { model_ref.wait_pending_save(); } catch (...) {}
        }
    } shutdown_guard{srv, worker_gate, kw_ctrl, keep_warm_thread, st, model};

    // Keep-warm pings run on their own thread, so the accept loop does not wait on Metal or the ANE.
    if (cfg.enable_keep_warm) {
        keep_warm_thread = std::thread([st, kw_ctrl]() {
            int64_t last_keep_warm_ns = std::chrono::steady_clock::now().time_since_epoch().count();
            std::unique_lock<std::mutex> kw_lk(kw_ctrl->mtx);
            while (!kw_ctrl->stop && !g_shutdown_requested.load(std::memory_order_relaxed)) {
                const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t idle_ms = std::max<int64_t>(0, (now_ns - end_ns) / 1000000ll);
                // The thread wakes every 200 ms for 60 s after the last request ended, then every 1 s. keep_warm()
                // runs at most every 750 ms in those 60 s, then every 15 s, and not at all after 15 minutes idle.
                const int sleep_ms = (idle_ms < 60000ll) ? 200 : 1000;
                kw_ctrl->cv.wait_for(kw_lk, std::chrono::milliseconds(sleep_ms), [&]() {
                    return kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed);
                });
                if (kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed)) break;
                if (st->urgent_requests.load(std::memory_order_acquire) > 0) continue;

                const int64_t wake_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t wake_end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t wake_idle_ms = (wake_ns - wake_end_ns) / 1000000ll;
                if (wake_idle_ms >= 0 && wake_idle_ms < 900000ll) {
                    const int64_t kw_period_ms = (wake_idle_ms < 60000ll) ? 750ll : 15000ll;
                    const int64_t since_kw_ms = (wake_ns - last_keep_warm_ns) / 1000000ll;
                    if (since_kw_ms >= kw_period_ms && wake_idle_ms >= kw_period_ms) {
                        kw_lk.unlock();
                        {
                            std::unique_lock<std::mutex> lk(st->infer_mtx, std::try_to_lock);
                            if (lk.owns_lock() &&
                                !g_shutdown_requested.load(std::memory_order_relaxed) &&
                                st->urgent_requests.load(std::memory_order_acquire) == 0) {
                                last_keep_warm_ns = wake_ns;
                                try {
                                    st->model.keep_warm();
                                } catch (const std::exception& ex) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed: %s\n", ex.what());
                                } catch (...) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed with unknown error\n");
                                }
                            }
                        }
                        kw_lk.lock();
                    }
                }
            }
        });
    }

    while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
        pollfd pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, 250);
        if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
        if (pr <= 0) continue;

        sockaddr_storage cli{};
        socklen_t cli_len = sizeof(cli);
        int fd = accept(srv, reinterpret_cast<sockaddr*>(&cli), &cli_len);
        if (fd < 0) {
            // Out of file descriptors or buffers: poll() would report the socket ready again at once, so wait.
            if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            continue;
        }
        fcntl(fd, F_SETFD, FD_CLOEXEC);

        int nodelay = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif

        // Over the connection limit: reply 503 with a 200 ms send timeout, so the accept loop is not held up.
        if (st->active_conns.fetch_add(1, std::memory_order_acq_rel) >= MAX_ACTIVE_CONNS) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            send_json_response(fd, 503, "Service Unavailable",
                               make_openai_error_json("too many active connections", "server_error"),
                               {}, /*head_only=*/false, /*timeout_ms=*/200);
            close(fd);
            continue;
        }

        timeval rtv{15, 0};
        timeval stv{30, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

        {
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            ++worker_gate->live_threads;
        }
        try {
            std::thread([st, worker_gate, fd]() mutable {
                struct WorkerExitGuard {
                    std::shared_ptr<ServerState>& state;
                    std::shared_ptr<WorkerGate>& gate;
                    ~WorkerExitGuard() {
                        // Release ServerState before signaling exit, so run_http_server does not return
                        // while a detached thread still holds a reference to model, tok or disk_cache.
                        state.reset();
                        std::lock_guard<std::mutex> lk(gate->mtx);
                        if (--gate->live_threads == 0) {
                            gate->cv.notify_all();
                        }
                    }
                } exit_guard{st, worker_gate};

                try {
                    handle_connection(*st, fd);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[mometal] Unhandled connection exception: %s\n", ex.what());
                } catch (...) {
                    std::fprintf(stderr, "[mometal] Unhandled unknown connection exception\n");
                }
            }).detach();
        } catch (...) {
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            close(fd);
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            if (--worker_gate->live_threads == 0) {
                worker_gate->cv.notify_all();
            }
        }
    }

    close(srv);
    srv = -1;
    {
        std::lock_guard<std::mutex> lk(kw_ctrl->mtx);
        kw_ctrl->stop = true;
    }
    kw_ctrl->cv.notify_all();
    if (keep_warm_thread.joinable()) keep_warm_thread.join();
    int pending = st->active_conns.load(std::memory_order_acquire);
    std::fprintf(stderr, "\n[mometal] Shutting down gracefully (%d active connection(s))...\n", pending);
    {
        std::unique_lock<std::mutex> lk(worker_gate->mtx);
        worker_gate->cv.wait(lk, [&]() { return worker_gate->live_threads == 0; });
    }
    st.reset();
    model.wait_pending_save();
    shutdown_guard.completed = true;
    std::fprintf(stderr, "[mometal] Shutdown complete.\n");
}

void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg, int client_fd) {
    if (client_fd < 0) return;
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) close(fd); }
    } fd_guard{client_fd};
    validate_cors_origin_config(cfg.cors_origin);
#ifdef SO_NOSIGPIPE
    int nosig = 1;
    setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
    std::string model_id = cfg.model_id.empty() ? "mometal" : cfg.model_id;
    ServerState st(model, tok, cfg, model_id);
    st.active_conns.fetch_add(1, std::memory_order_acq_rel);
    fd_guard.fd = -1; // handle_connection's ConnGuard owns client_fd from here on
    handle_connection(st, client_fd);
    model.wait_pending_save();
}

} // namespace mi
