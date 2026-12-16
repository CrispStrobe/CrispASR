#pragma once

#include <mutex>
#include <string>
#include <vector>
#include "../cli/whisper_params.h"
#include "../cli/crispasr_backend.h"

// Starts a raw TCP WebSocket server for the vLLM Realtime API (/v1/realtime)
// bound to `host` (default "127.0.0.1"). When `api_keys` is non-empty,
// upgrade requests must present a matching key via Authorization: Bearer,
// X-API-Key, ?api_key=, or Sec-WebSocket-Protocol (openai-insecure-api-key.<key>).
int realtime_server_start(CrispasrBackend* backend, std::mutex& model_mutex, const whisper_params& base_params,
                          int port, const std::string& host = "127.0.0.1",
                          const std::vector<std::string>& api_keys = {});

// Stops the server and joins the listener thread
void realtime_server_stop();
