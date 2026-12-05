// GPU-free checks for the tool-call stream parser (header-only code, no Level Zero).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_tool_stream_cpu.cpp -o /tmp/test_tool_stream_cpu && /tmp/test_tool_stream_cpu
//
// 1. Buffered mode (non-streaming responses): one complete call per <tool_call> block, as before.
// 2. Delta mode (streaming responses): the function name goes out as soon as <function=NAME> is read,
//    string parameters go out while they are generated, other parameters when they close.
// 3. Equivalence: the fragments of delta mode joined together are a JSON object with the same value as the
//    arguments buffered mode reports for the same pieces of text, for many ways of cutting the text.
#include "tool_call_parser.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
static void check_eq(const std::string& got, const std::string& want, const std::string& what) {
    bool ok = got == want;
    check(ok, what);
    if (!ok) std::printf("       got:  %s\n       want: %s\n", got.c_str(), want.c_str());
}

// Same JSON value -> same string (JsonVal keeps object keys sorted). "<invalid>" when not strict JSON.
static std::string canon(const std::string& json) {
    JsonVal v;
    if (!JsonParser::try_parse_strict(json, v)) return "<invalid>";
    return json_stringify(v);
}

static std::unordered_map<std::string, ToolParamSchema> test_schemas() {
    std::unordered_map<std::string, ToolParamSchema> s;
    s["write_file"].param_types = {{"path", "string"}, {"content", "string"}, {"mode", "integer"},
                                   {"overwrite", "boolean"}, {"meta", "object"}, {"tags", "array"}};
    s["list_files"].param_types = {};
    return s;
}

// Everything a parser run produced, with the text cut into `pieces`.
struct Run {
    std::string content;
    std::vector<ParsedToolCall> calls;
};
static Run run_buffered(const std::vector<std::string>& pieces) {
    auto schemas = test_schemas();
    ToolCallStreamParser p(schemas);
    Run r;
    auto take = [&](ToolParseOut o) {
        r.content += o.content;
        for (auto& c : o.calls) r.calls.push_back(c);
    };
    for (const auto& piece : pieces) take(p.push(piece));
    take(p.finish());
    return r;
}

static std::vector<std::string> cut2(const std::string& s, size_t at) {
    return {s.substr(0, at), s.substr(at)};
}
static std::vector<std::string> per_char(const std::string& s) {
    std::vector<std::string> out;
    for (char c : s) out.emplace_back(1, c);
    return out;
}

static const char* kWriteFile =
    "<tool_call>\n<function=write_file>\n<parameter=path>\nsnake.py\n</parameter>\n"
    "<parameter=content>\nimport curses\n\nprint(\"hi\")\n</parameter>\n"
    "<parameter=mode>\n420\n</parameter>\n</function>\n</tool_call>";

static void test_buffered_mode() {
    {
        Run r = run_buffered({kWriteFile});
        check(r.calls.size() == 1 && r.content.empty(), "buffered: one call, no content");
        if (r.calls.size() == 1) {
            check_eq(r.calls[0].name, "write_file", "buffered: function name");
            check_eq(r.calls[0].arguments_json,
                     "{\"content\":\"import curses\\n\\nprint(\\\"hi\\\")\",\"mode\":420,\"path\":\"snake.py\"}",
                     "buffered: arguments (typed, one outer newline trimmed)");
            check(r.calls[0].index == 0 && r.calls[0].id.rfind("call_", 0) == 0, "buffered: index 0 and call_ id");
        }
    }
    {
        Run r = run_buffered({"Sure.\n\n", kWriteFile, "\n",
                              "<tool_call>\n<function=list_files>\n</function>\n</tool_call>"});
        check_eq(r.content, "Sure.\n\n", "buffered: text before a call is content, whitespace between calls is not");
        check(r.calls.size() == 2 && r.calls[1].index == 1 && r.calls[1].name == "list_files" &&
                  r.calls[1].arguments_json == "{}",
              "buffered: second call gets index 1 and {} arguments");
    }
    {
        Run r = run_buffered({"<tool_call>\n{\"name\": \"list_files\", \"arguments\": {\"dir\": \"/tmp\"}}\n</tool_call>"});
        check(r.calls.size() == 1 && r.calls[0].name == "list_files" &&
                  r.calls[0].arguments_json == "{\"dir\":\"/tmp\"}",
              "buffered: Hermes JSON body");
    }
    {
        Run r = run_buffered({"<tool_call>not a call</tool_call>"});
        check(r.calls.empty() && r.content == "<tool_call>not a call</tool_call>",
              "buffered: unparseable body comes back as content");
    }
    {
        Run r = run_buffered({"<tool_call>\n<function=list_files>\n</function>"});
        check(r.calls.size() == 1 && r.calls[0].name == "list_files", "buffered: missing </tool_call> after </function> is accepted");
        Run t = run_buffered({"<tool_call>\n<function=write_file>\n<parameter=path>\nsn"});
        check(t.calls.empty() && t.content == "<tool_call>\n<function=write_file>\n<parameter=path>\nsn",
              "buffered: a call cut before </function> comes back as content");
    }
    {
        const std::string text = std::string("ok ") + kWriteFile + " done";
        Run whole = run_buffered({text});
        bool same = true;
        for (size_t at = 0; at <= text.size() && same; ++at) {
            Run r = run_buffered(cut2(text, at));
            same = r.content == whole.content && r.calls.size() == 1 &&
                   r.calls[0].arguments_json == whole.calls[0].arguments_json;
        }
        Run pc = run_buffered(per_char(text));
        same = same && pc.content == whole.content && pc.calls.size() == 1 &&
               pc.calls[0].arguments_json == whole.calls[0].arguments_json;
        check(same && whole.content == "ok  done", "buffered: same result for every cut position");
    }
    check_eq(canon("{\"b\":1,\"a\":\"x\"}"), "{\"a\":\"x\",\"b\":1}", "canon: sorts keys");
}

// ---- Delta mode (streaming responses) --------------------------------------------------------------------

struct DeltaCall {
    std::string id, name, args;
    int firsts = 0;
};
struct DeltaRun {
    std::string content;
    std::vector<ParsedToolCall> calls;  // completed calls
    std::vector<DeltaCall> streamed;    // by index, from the deltas alone (what a streaming client rebuilds)
    bool order_ok = true;               // every call opened by exactly one `first` delta before its fragments
};
struct DeltaSession {
    std::unordered_map<std::string, ToolParamSchema> schemas = test_schemas();
    ToolCallStreamParser p{schemas, /*stream_deltas=*/true};
    DeltaRun r;
    void take(const ToolParseOut& o) {
        r.content += o.content;
        for (const auto& c : o.calls) r.calls.push_back(c);
        for (const auto& d : o.deltas) {
            if (d.index < 0 || d.index > (int)r.streamed.size()) { r.order_ok = false; continue; }
            if (d.index == (int)r.streamed.size()) {
                if (!d.first) r.order_ok = false;
                r.streamed.emplace_back();
            } else if (d.first) {
                r.order_ok = false;
            }
            DeltaCall& c = r.streamed[(size_t)d.index];
            if (d.first) { c.id = d.id; c.name = d.name; ++c.firsts; }
            c.args += d.arguments;
        }
    }
    void push(const std::string& piece) { take(p.push(piece)); }
    void finish() { take(p.finish()); }
};
static DeltaRun run_deltas(const std::vector<std::string>& pieces) {
    DeltaSession s;
    for (const auto& piece : pieces) s.push(piece);
    s.finish();
    return s.r;
}
// A call rebuilt from the deltas, or a placeholder when that call never appeared.
static const DeltaCall& call_at(const DeltaRun& r, size_t i) {
    static const DeltaCall none{"<none>", "<none>", "<none>", 0};
    return i < r.streamed.size() ? r.streamed[i] : none;
}

static void test_delta_basics() {
    {
        DeltaSession s;
        s.push("<tool_call>\n<function=write_file>");
        check(s.r.streamed.size() == 1 && call_at(s.r, 0).name == "write_file" &&
                  call_at(s.r, 0).id.rfind("call_", 0) == 0 && call_at(s.r, 0).args.empty() && s.r.calls.empty(),
              "delta: the name goes out as soon as <function=NAME> is read");
        s.push("\n<parameter=path>\nsnake.py\n</parameter>\n<parameter=content>\nimport curses\nprint(1)\n");
        check_eq(call_at(s.r, 0).args,
                 "{\"path\":\"snake.py\",\"content\":\"import curses\\nprint(1)",
                 "delta: a string value streams before </parameter> (last newline held back)");
        s.push("x = \"a\\b\"\n</param");
        check_eq(call_at(s.r, 0).args,
                 "{\"path\":\"snake.py\",\"content\":\"import curses\\nprint(1)\\nx = \\\"a\\\\b\\\"",
                 "delta: fragments are JSON-escaped, a possible closing tag is held back");
        s.push("eter>\n<parameter=mode>\n42");
        check_eq(call_at(s.r, 0).args,
                 "{\"path\":\"snake.py\",\"content\":\"import curses\\nprint(1)\\nx = \\\"a\\\\b\\\"\"",
                 "delta: </parameter> closes the string; a non-string value waits for its end");
        s.push("0\n</parameter>\n</function>\n</tool_call>");
        s.finish();
        const std::string want =
            "{\"path\":\"snake.py\",\"content\":\"import curses\\nprint(1)\\nx = \\\"a\\\\b\\\"\",\"mode\":420}";
        check_eq(call_at(s.r, 0).args, want, "delta: full arguments, keys in generation order");
        check(s.r.calls.size() == 1 && s.r.calls[0].arguments_json == want && s.r.calls[0].name == "write_file" &&
                  s.r.calls[0].id == call_at(s.r, 0).id && s.r.calls[0].index == 0,
              "delta: the completed call reports the same id, name and arguments");
        check(s.r.order_ok && call_at(s.r, 0).firsts == 1 && s.r.content.empty(), "delta: one opening delta, no content");
    }
    {
        DeltaRun r = run_deltas({"<tool_call>\n<function=list_files>\n</function>\n</tool_call>"});
        check(r.streamed.size() == 1 && call_at(r, 0).args == "{}" && r.calls.size() == 1,
              "delta: a call without parameters gets {}");
    }
    {
        DeltaRun r = run_deltas({kWriteFile, "\n", "<tool_call>\n<function=list_files>\n</function>\n</tool_call>"});
        check(r.streamed.size() == 2 && r.calls.size() == 2 && r.order_ok && r.content.empty() &&
                  call_at(r, 1).name == "list_files" && call_at(r, 0).id != call_at(r, 1).id && r.calls[1].index == 1,
              "delta: two calls get index 0 and 1 and different ids");
    }
    {
        // tool_choice forcing a function pre-fills the parser with this text before the first token
        DeltaSession s;
        s.push("<tool_call>\n<function=write_file>\n");
        check(s.r.streamed.size() == 1 && call_at(s.r, 0).name == "write_file",
              "delta: the tool_choice prefill already yields the opening delta");
    }
    {
        DeltaSession s;
        s.push("<tool_call>\n{\"name\": \"list_files\", \"arguments\": {\"dir\": \"/tmp\"}}\n");
        bool silent = s.r.streamed.empty();
        s.push("</tool_call>");
        s.finish();
        check(silent && s.r.streamed.size() == 1 && call_at(s.r, 0).name == "list_files" &&
                  call_at(s.r, 0).args == "{\"dir\":\"/tmp\"}" && s.r.calls.size() == 1 && s.r.order_ok,
              "delta: a Hermes JSON body stays buffered and goes out whole");
    }
}

// Input that is not a well-formed call: what delta mode does is defined here, case by case.
static void test_delta_incomplete() {
    {
        DeltaRun r = run_deltas({"<tool_call>\n<function=write_file>\n<parameter=content>\nabc\ndef"});
        check(r.calls.empty() && r.content.empty() && r.streamed.size() == 1 &&
                  call_at(r, 0).args.rfind("{\"content\":\"abc", 0) == 0 && canon(call_at(r, 0).args) == "<invalid>",
              "delta: a string cut by the token limit stays unterminated (never a silently shortened value)");
    }
    {
        DeltaRun r = run_deltas({"<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"});
        check(r.calls.empty() && r.content.empty() && r.streamed.size() == 1 &&
                  call_at(r, 0).args == "{\"path\":\"a.py\"",
              "delta: a call cut before </function> stays open and is not counted as a call");
    }
    {
        DeltaRun r = run_deltas({"<tool_call>\n<function=write_file>\n<parameter=content>\nabc</tool_call> then text ",
                                 "<tool_call>\n<function=list_files>\n</function>\n</tool_call>"});
        check(r.streamed.size() == 2 && canon(call_at(r, 0).args) == "<invalid>" && r.content == " then text " &&
                  r.calls.size() == 1 && r.calls[0].name == "list_files" && r.calls[0].index == 1,
              "delta: </tool_call> inside an open string leaves it unterminated; parsing goes on after it");
    }
    {
        DeltaRun r = run_deltas({"<tool_call>\n<function=write_file>\n<parameter=mode>\n42</tool_call>"});
        check(r.calls.size() == 1 && r.streamed.size() == 1 && call_at(r, 0).args == "{}",
              "delta: </tool_call> inside a buffered value drops that value, as buffered mode does");
    }
    {
        // Buffered mode keeps the last value. A streamed key cannot be taken back, and JSON parsers disagree on
        // which duplicate wins (JsonParser here keeps the first, Python and JavaScript the last).
        DeltaRun r = run_deltas({"<tool_call>\n<function=write_file>\n<parameter=path>a</parameter><parameter=path>b</parameter>\n"
                                 "<parameter=mode>1</parameter><parameter=mode>2</parameter></function></tool_call>"});
        check_eq(call_at(r, 0).args, "{\"path\":\"a\",\"mode\":1}",
                 "delta: a repeated parameter keeps its first value, no duplicate key is sent");
    }
    {
        DeltaRun r = run_deltas({"<tool_call>\n<function=write_file>\n<parameter=content>\n"
                                 "<a></function></a>\n</parameter>\n</function>\n</tool_call>"});
        check(r.calls.size() == 1 && r.streamed.size() == 1 &&
                  call_at(r, 0).args == "{\"content\":\"<a></function></a>\"}",
              "delta: a literal </function> inside a string value is kept");
    }
}

// ---- Equivalence with buffered mode --------------------------------------------------------------------

static std::string call_with(const std::string& fn, const std::string& param, const std::string& value) {
    return "<tool_call>\n<function=" + fn + ">\n<parameter=" + param + ">" + value + "</parameter>\n</function>\n</tool_call>";
}

static std::vector<std::string> corpus() {
    std::vector<std::string> c;
    c.push_back(kWriteFile);
    c.push_back(std::string("Let me write it.\n\n") + kWriteFile + "\n" + kWriteFile + "\nDone.");
    for (const char* v : {"", "\n", "\r", "\r\n", "\n\r", "\n\n", "\nA\n", "A\n\n", "\n\nA", "A\r", "A\r\n", "\r\nA\r\n",
                          "\r\rA", "A\n\r", "  spaced  ", "\n  indented\n    more\n"})
        c.push_back(call_with("write_file", "content", v));
    c.push_back(call_with("write_file", "content", "He said \"hi\" \\ back\\\\slash\ttab \x01 ctrl \x1f end"));
    c.push_back(call_with("write_file", "content", "h\xC3\xA9llo \xE2\x86\x92 \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x8E\x89!"));
    c.push_back(call_with("write_file", "content",
                          "a < b </param x </parameterx <parameter=fake> <function=zz> </tool_cal <<</ </"));
    for (const char* v : {"\n420\n", "abc", " 7 ", "4.5", ""}) c.push_back(call_with("write_file", "mode", v));
    for (const char* v : {"true", "\nFalse\n", "yes"}) c.push_back(call_with("write_file", "overwrite", v));
    for (const char* v : {"{\"a\": [1, 2], \"b\": \"x\"}", "{broken", "[1]"}) c.push_back(call_with("write_file", "meta", v));
    for (const char* v : {"[\"x\", \"y\"]", "x,y"}) c.push_back(call_with("write_file", "tags", v));
    for (const char* v : {"42", "hello", "true", "None", "{\"k\":1}", "-3", "\n\n"}) {
        c.push_back(call_with("write_file", "extra", v));   // parameter missing from the schema
        c.push_back(call_with("unknown_fn", "anything", v)); // function missing from the tools
    }
    c.push_back("<tool_call><function=write_file><parameter=>x</parameter><parameter=path>p</parameter></function></tool_call>");
    c.push_back("<tool_call>\n<function=write_file>\n junk <parameter=path>p</parameter> more junk \n"
                "<parameter=mode>3</parameter> tail </function> trailing </tool_call>");
    c.push_back("<tool_call>\n<function= write_file >\n<parameter= path >\np\n</parameter>\n</function>\n</tool_call>");
    c.push_back("<tool_call>\n<function=write_file>\n<parameter=path>p</parameter>\n</tool_call>"); // no </function>
    c.push_back("<tool_call>\n<function=list_files>\n</function>\n</tool_call>");
    c.push_back("<tool_call><function=list_files></tool_call>");
    c.push_back("text only, no call at all < <tool_cal");
    c.push_back("<tool_call>\n{\"name\": \"list_files\", \"arguments\": {\"dir\": \"/tmp\"}}\n</tool_call> after");
    c.push_back("<tool_call>not a call</tool_call>");
    c.push_back("<tool_call><function=></function></tool_call>");
    c.push_back("<tool_call>\n<function=list_files>\n</function>"); // stream ends without </tool_call>
    return c;
}

static bool same_as_buffered(const DeltaRun& d, const Run& b, std::string& why) {
    if (!d.order_ok) { why = "delta order"; return false; }
    if (d.content != b.content) { why = "content '" + d.content + "' vs '" + b.content + "'"; return false; }
    if (d.calls.size() != b.calls.size() || d.streamed.size() != b.calls.size()) { why = "call count"; return false; }
    for (size_t i = 0; i < b.calls.size(); ++i) {
        if (d.streamed[i].name != b.calls[i].name) { why = "name"; return false; }
        if (d.streamed[i].firsts != 1 || d.streamed[i].id.empty()) { why = "opening delta"; return false; }
        if (d.calls[i].arguments_json != d.streamed[i].args) { why = "completed call != joined fragments"; return false; }
        if (canon(b.calls[i].arguments_json) == "<invalid>") { why = "buffered arguments invalid"; return false; }
        if (canon(d.streamed[i].args) != canon(b.calls[i].arguments_json)) {
            why = "arguments " + d.streamed[i].args + " vs " + b.calls[i].arguments_json;
            return false;
        }
    }
    return true;
}

static void test_equivalence() {
    uint32_t rng = 12345;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    int runs = 0, bad = 0;
    std::string first_bad;
    for (const std::string& text : corpus()) {
        std::vector<size_t> bounds; // cut only between whole UTF-8 characters, as the stream decoder does
        for (size_t i = 0; i <= text.size(); ++i)
            if (i == text.size() || ((unsigned char)text[i] & 0xC0) != 0x80) bounds.push_back(i);
        std::vector<std::vector<std::string>> splits;
        splits.push_back({text});
        for (size_t at : bounds) splits.push_back(cut2(text, at));
        {
            std::vector<std::string> pc;
            for (size_t k = 0; k + 1 < bounds.size(); ++k) pc.push_back(text.substr(bounds[k], bounds[k + 1] - bounds[k]));
            splits.push_back(pc);
        }
        for (int n = 0; n < 200; ++n) {
            std::vector<std::string> pieces;
            size_t k = 0;
            while (k + 1 < bounds.size()) {
                size_t step = 1 + next() % 9;
                size_t e = std::min(k + step, bounds.size() - 1);
                pieces.push_back(text.substr(bounds[k], bounds[e] - bounds[k]));
                k = e;
            }
            splits.push_back(pieces);
        }
        for (const auto& pieces : splits) {
            ++runs;
            std::string why;
            if (!same_as_buffered(run_deltas(pieces), run_buffered(pieces), why)) {
                if (++bad == 1) first_bad = why + "  | text: " + text + "  | pieces: " + std::to_string(pieces.size());
            }
        }
    }
    check(bad == 0, "equivalence: joined fragments == buffered arguments for " + std::to_string(runs) + " splits of " +
                        std::to_string(corpus().size()) + " texts");
    if (bad) std::printf("       %d bad; first: %s\n", bad, first_bad.c_str());
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    test_buffered_mode();
    test_delta_basics();
    test_delta_incomplete();
    test_equivalence();
    std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
