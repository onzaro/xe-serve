// GPU-free stand-in for the model: the real HTTP layer and the real tokenizer, with a scripted "generation".
// It answers every request with the same text, token by token, after a silent wait that plays the role of
// queueing + prefill. With --marker TEXT --reply-after FILE, a request whose prompt already contains TEXT gets
// the second file instead: an agent that sends the tool result back then receives a final answer, not the
// same tool call again. Used by tests/test_sse_stream_stub.py to check what the HTTP layer puts on the wire
// (SSE keep-alive comments, tool-call deltas) without a GPU and without touching a running server.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/stub_openai_server.cpp src/http_server.cpp src/tokenizer.cpp -pthread -o /tmp/stub_openai_server
//   /tmp/stub_openai_server --model <dir with tokenizer.json> --reply reply.txt --port 8099 --prefill-ms 3500 --token-ms 20
#include "http_server.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    std::string model_dir, reply_path, reply_after_path, marker, family = "qwen4_moe";
    int port = 8099, prefill_ms = 0, token_ms = 0, keep_alive = 15;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_dir = val();
        else if (a == "--reply") reply_path = val();
        else if (a == "--reply-after") reply_after_path = val();
        else if (a == "--marker") marker = val();
        else if (a == "--family") family = val();
        else if (a == "--port") port = std::atoi(val().c_str());
        else if (a == "--prefill-ms") prefill_ms = std::atoi(val().c_str());
        else if (a == "--token-ms") token_ms = std::atoi(val().c_str());
        else if (a == "--sse-keep-alive-interval") keep_alive = std::atoi(val().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model_dir.empty() || reply_path.empty()) {
        std::fprintf(stderr, "usage: stub_openai_server --model DIR --reply FILE [--port N] [--prefill-ms N] "
                             "[--token-ms N] [--sse-keep-alive-interval N] [--family NAME] "
                             "[--marker TEXT --reply-after FILE]\n");
        return 2;
    }

    Tokenizer tok;
    if (!tok.load(model_dir)) { std::fprintf(stderr, "cannot load tokenizer from %s\n", model_dir.c_str()); return 1; }
    // allow_special: <tool_call> and </tool_call> in the reply become the control tokens the model emits.
    auto load_ids = [&](const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(1); }
        std::stringstream ss;
        ss << in.rdbuf();
        return tok.encode(ss.str(), /*add_bos=*/false, /*allow_special=*/true);
    };
    const std::vector<int32_t> reply_ids = load_ids(reply_path);
    const std::vector<int32_t> reply_after_ids = reply_after_path.empty() ? reply_ids : load_ids(reply_after_path);

    HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = port;
    cfg.model_id = "stub";
    cfg.model_family = family;
    cfg.device_name = "stub (no GPU)";
    cfg.max_seq = 262144;
    cfg.max_concurrent = 4; // requests do not queue on the HTTP layer's single-GPU lock
    cfg.default_thinking = false;
    cfg.sse_keep_alive_interval = keep_alive;
    std::printf("[stub] %zu reply tokens, prefill %d ms, %d ms per token, keep-alive %d s, port %d\n",
                reply_ids.size(), prefill_ms, token_ms, keep_alive, port);
    std::fflush(stdout);

    return run_openai_http_server(cfg, tok, [&](const GenerateRequest& req, TokenCallback on_token) {
        GenerateStats st;
        st.prompt_tokens = (int)req.prompt_ids.size();
        // Silent phase: the batch scheduler polls abort_probe every 250 ms while a job is queued or prefilling.
        const auto t0 = std::chrono::steady_clock::now();
        const auto until = t0 + std::chrono::milliseconds(prefill_ms);
        while (std::chrono::steady_clock::now() < until) {
            auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
            std::this_thread::sleep_for(std::min(left, std::chrono::milliseconds(250)));
            if (req.abort_probe && req.abort_probe()) return st;
        }
        st.prefill_ms = (double)prefill_ms;
        st.finish_reason = "stop";
        const bool after = !marker.empty() && tok.decode(req.prompt_ids, /*skip_special=*/false).find(marker) != std::string::npos;
        for (int32_t tid : after ? reply_after_ids : reply_ids) {
            if (st.completion_tokens >= req.max_tokens) { st.finish_reason = "length"; break; }
            if (token_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_ms));
            ++st.completion_tokens;
            if (!on_token(tid)) break;
        }
        return st;
    });
}
