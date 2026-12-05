#!/usr/bin/env python3
"""What a streaming client sees on the wire, checked without a GPU.

Runs tests/stub_openai_server (real HTTP layer + real tokenizer, scripted tokens) and reads the raw SSE
lines with their arrival times: keep-alive comments while nothing is sent, tool calls as deltas.

    g++ -std=c++20 -O2 -Isrc tests/stub_openai_server.cpp src/http_server.cpp src/tokenizer.cpp -pthread -o /tmp/stub_openai_server
    python3 tests/test_sse_stream_stub.py /tmp/stub_openai_server <model dir with tokenizer.json> [port]
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

STUB = sys.argv[1]
MODEL_DIR = sys.argv[2]
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 8099
BASE = f"http://127.0.0.1:{PORT}"

WRITE_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write content to a file on disk",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "mode": {"type": "integer"},
            },
            "required": ["path", "content"],
        },
    },
}

FILE_TEXT = "".join(
    f'def step_{i}(board, snake):\n    """Move "{i}" \\ tab\there."""\n    return board[{i}] < len(snake)\n\n' for i in range(40)
)
XML_CALL = (
    "<tool_call>\n<function=write_file>\n<parameter=path>\nsnake.py\n</parameter>\n"
    "<parameter=content>\n" + FILE_TEXT + "\n</parameter>\n"
    "<parameter=mode>\n420\n</parameter>\n</function>\n</tool_call>"
)
XML_ARGS = {"path": "snake.py", "content": FILE_TEXT, "mode": 420}
# What the non-streaming response has always returned: compact JSON, keys sorted.
XML_ARGS_BUFFERED = json.dumps(XML_ARGS, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
JSON_CALL = (
    "<tool_call>\n" + json.dumps({"name": "write_file", "arguments": {"path": "snake.py", "content": FILE_TEXT}}) + "\n</tool_call>"
)
FORCED_TAIL = "<parameter=path>\nforced.py\n</parameter>\n</function>\n</tool_call>"


class Stub:
    """One stub server process answering every request with `reply`."""

    def __init__(self, reply, prefill_ms=0, token_ms=0, keep_alive=1):
        self.reply_file = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        self.reply_file.write(reply)
        self.reply_file.close()
        self.args = [
            STUB, "--model", MODEL_DIR, "--reply", self.reply_file.name, "--port", str(PORT),
            "--prefill-ms", str(prefill_ms), "--token-ms", str(token_ms), "--sse-keep-alive-interval", str(keep_alive),
        ]

    def __enter__(self):
        self.proc = subprocess.Popen(self.args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"stub exited with {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"{BASE}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("stub did not start")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        os.unlink(self.reply_file.name)


def post(payload, timeout=120):
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def chat(**extra):
    payload = {
        "model": "stub",
        "messages": [{"role": "user", "content": "Create snake.py"}],
        "tools": [WRITE_FILE_TOOL],
        "max_tokens": 100000,
    }
    payload.update(extra)
    return payload


class Stream:
    """Every non-empty SSE line of one streamed request, with its arrival time."""

    def __init__(self, payload):
        payload = dict(payload, stream=True)
        t0 = time.time()
        last = t0
        self.comments = []      # (seconds since start, text) of lines starting with ':'
        self.chunks = []        # (seconds since start, parsed data chunk)
        self.longest_silence = 0.0
        self.saw_done = False
        with post(payload) as resp:
            assert resp.status == 200, f"status {resp.status}"
            for raw in resp:
                line = raw.decode("utf-8").rstrip("\r\n")
                if not line:
                    continue
                now = time.time()
                self.longest_silence = max(self.longest_silence, now - last)
                last = now
                if line.startswith(":"):
                    self.comments.append((now - t0, line))
                elif line == "data: [DONE]":
                    self.saw_done = True
                else:
                    assert line.startswith("data: "), f"unexpected line {line!r}"
                    self.chunks.append((now - t0, json.loads(line[6:])))
        self.tool_deltas = []   # (seconds, one delta.tool_calls[] entry)
        self.finish_reason = None
        for t, ch in self.chunks:
            for choice in ch.get("choices", []):
                for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                    self.tool_deltas.append((t, tc))
                if choice.get("finish_reason"):
                    self.finish_reason = choice["finish_reason"]

    def joined_arguments(self, index=0):
        return "".join(tc.get("function", {}).get("arguments", "") for _, tc in self.tool_deltas if tc["index"] == index)


def t1_keep_alive_while_queued_or_prefilling():
    with Stub(XML_CALL, prefill_ms=3500, keep_alive=1):
        s = Stream(chat())
    first_delta = s.tool_deltas[0][0]
    early = [c for c in s.comments if c[0] < first_delta]
    assert len(early) >= 2, f"{len(early)} comment lines in the {first_delta:.1f} s before the first delta"
    assert all(text == ": keep-alive" for _, text in s.comments), f"comments {s.comments}"
    assert s.longest_silence < 1.6, f"longest silence {s.longest_silence:.2f} s with a 1 s interval"
    assert s.saw_done and s.finish_reason == "tool_calls"
    return f"{len(early)} keep-alive lines before the first delta at {first_delta:.1f} s, longest silence {s.longest_silence:.2f} s"


def t2_interval_zero_disables_keep_alive():
    with Stub(XML_CALL, prefill_ms=2500, keep_alive=0):
        s = Stream(chat())
    assert not s.comments, f"comments {s.comments}"
    assert s.longest_silence > 2.0, f"longest silence {s.longest_silence:.2f} s"
    assert s.saw_done
    return f"no comment line, longest silence {s.longest_silence:.2f} s"


def t3_tool_call_streams_as_deltas():
    with Stub(XML_CALL, token_ms=3, keep_alive=1):
        s = Stream(chat())
    assert len(s.tool_deltas) > 20, f"{len(s.tool_deltas)} tool_calls deltas"
    first = s.tool_deltas[0][1]
    assert first["index"] == 0 and first["type"] == "function" and first["id"].startswith("call_"), f"first delta {first}"
    assert first["function"]["name"] == "write_file", f"first delta {first}"
    for _, tc in s.tool_deltas[1:]:
        assert set(tc) == {"index", "function"} and set(tc["function"]) == {"arguments"}, f"later delta {tc}"
    args = s.joined_arguments()
    assert json.loads(args) == XML_ARGS, f"joined arguments {args[:200]!r}"
    assert s.finish_reason == "tool_calls" and s.saw_done
    assert not s.comments, f"keep-alive sent while tokens were flowing: {s.comments}"
    span = s.tool_deltas[-1][0] - s.tool_deltas[0][0]
    assert s.longest_silence < 1.0, f"longest silence {s.longest_silence:.2f} s"
    return f"{len(s.tool_deltas)} deltas over {span:.1f} s, longest silence {s.longest_silence:.2f} s, arguments rebuild exactly"


def t4_keep_alive_while_a_buffered_call_is_generated():
    with Stub(JSON_CALL, token_ms=3, keep_alive=1):
        s = Stream(chat())
    assert len(s.tool_deltas) == 1, f"{len(s.tool_deltas)} deltas for a Hermes JSON body"
    t_call, tc = s.tool_deltas[0]
    assert tc["function"]["name"] == "write_file" and tc["id"].startswith("call_")
    assert json.loads(tc["function"]["arguments"]) == {"path": "snake.py", "content": FILE_TEXT}
    assert t_call > 2.5, f"call arrived after {t_call:.1f} s: too short to need a keep-alive, lengthen the reply"
    assert len(s.comments) >= 2 and s.longest_silence < 1.6, f"{len(s.comments)} comments, longest silence {s.longest_silence:.2f} s"
    return f"call whole at {t_call:.1f} s, {len(s.comments)} keep-alive lines, longest silence {s.longest_silence:.2f} s"


def t5_non_streaming_response_unchanged():
    with Stub(XML_CALL, prefill_ms=2500, keep_alive=1):
        with post(chat()) as resp:
            raw = resp.read()
    assert raw.startswith(b"{"), f"a JSON response must start with its body, got {raw[:40]!r}"
    body = json.loads(raw)
    tcs = body["choices"][0]["message"]["tool_calls"]
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "write_file"
    assert tcs[0]["function"]["arguments"] == XML_ARGS_BUFFERED, f"arguments {tcs[0]['function']['arguments'][:200]!r}"
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    return "one JSON body, arguments byte-identical to the buffered form (sorted keys)"


def t6_forced_tool_choice_opens_the_call():
    with Stub(FORCED_TAIL, keep_alive=1):
        s = Stream(chat(tool_choice={"type": "function", "function": {"name": "write_file"}}))
    assert s.tool_deltas, "no tool_calls delta"
    first = s.tool_deltas[0][1]
    assert first.get("id", "").startswith("call_") and first["function"]["name"] == "write_file", f"first delta {first}"
    assert json.loads(s.joined_arguments()) == {"path": "forced.py"}, f"arguments {s.joined_arguments()!r}"
    assert s.finish_reason == "tool_calls"
    return f"{len(s.tool_deltas)} deltas, name from the prefill, arguments {s.joined_arguments()}"


def t7_call_cut_by_max_tokens_stays_unterminated():
    with Stub(XML_CALL, keep_alive=1):
        s = Stream(chat(max_tokens=60))
    args = s.joined_arguments()
    assert s.finish_reason == "length", f"finish_reason {s.finish_reason}"
    assert args.startswith('{"path":"snake.py","content":"def step_0'), f"arguments {args[:80]!r}"
    try:
        json.loads(args)
    except ValueError:
        return f"finish_reason length, {len(args)} bytes of arguments that are not valid JSON"
    raise AssertionError("a truncated call produced valid JSON arguments")


results = []
for name, fn in [
    ("T1_keep_alive_while_queued_or_prefilling", t1_keep_alive_while_queued_or_prefilling),
    ("T2_interval_zero_disables_keep_alive", t2_interval_zero_disables_keep_alive),
    ("T3_tool_call_streams_as_deltas", t3_tool_call_streams_as_deltas),
    ("T4_keep_alive_while_a_buffered_call_is_generated", t4_keep_alive_while_a_buffered_call_is_generated),
    ("T5_non_streaming_response_unchanged", t5_non_streaming_response_unchanged),
    ("T6_forced_tool_choice_opens_the_call", t6_forced_tool_choice_opens_the_call),
    ("T7_call_cut_by_max_tokens_stays_unterminated", t7_call_cut_by_max_tokens_stays_unterminated),
]:
    try:
        info = fn()
        print(f"PASS  {name}: {info}")
        results.append(True)
    except Exception as e:  # noqa: BLE001 - report every failure, keep going
        print(f"FAIL  {name}: {type(e).__name__}: {e}")
        results.append(False)

print(f"\nSUMMARY: {sum(results)}/{len(results)} PASS")
sys.exit(0 if all(results) else 1)
