#pragma once

#include "model.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <string>

namespace mi {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8089;
    std::string model_id;
    std::string cache_dir;
    uint64_t cache_max_bytes = 6ull * 1024 * 1024 * 1024;
    int min_disk_cache_tokens = 1024;
    bool enable_keep_warm = true;
    // Extra web origin allowed to call the server, or "*" for any. Pages served from this machine are always allowed.
    std::string cors_origin;
    // When set, every request must carry it as "Authorization: Bearer KEY" or "x-api-key: KEY".
    std::string api_key;
    // Default reasoning effort for OpenAI requests that omit reasoning_effort / enable_thinking (default: "none").
    std::string default_effort = "none";
    // Concurrent requests with isolated model state (--max-batch, 1..4); 1 = one request at a time.
    int max_batch = 1;
    // Reported by GET /v1/engine/info.
    std::string version;
};

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg);

// Handle HTTP connection on `client_fd` (takes ownership and closes `client_fd`).
// Set `allow_keep_alive = true` to serve multiple sequential HTTP/1.1 requests over one socket.
void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg,
                                  int client_fd, bool allow_keep_alive = false);

} // namespace mi
