#pragma once
// Tool-call text parser for the OpenAI chat endpoint: Qwen4 XML (<function=..><parameter=..>) and
// Qwen3 / Hermes JSON bodies inside <tool_call>...</tool_call>. Header-only and GPU-free so it can be
// tested on CPU (tests/test_tool_stream_cpu.cpp).
#include "json_mini.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>
#include <unordered_map>
#include <vector>

inline std::string make_tool_call_id() {
    static std::atomic<uint64_t> counter{1};
    uint64_t n = counter.fetch_add(1);
    uint64_t ts = (uint64_t)std::time(nullptr);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "call_%llx%04llx", (unsigned long long)(ts & 0xFFFFFFFFULL), (unsigned long long)(n & 0xFFFFULL));
    return std::string(buf);
}

struct ToolParamSchema {
    std::unordered_map<std::string, std::string> param_types;
};

struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

// One streamed piece of a tool call (OpenAI `delta.tool_calls[]` entry). The delta with `first` set opens
// the call and carries its id and name; `arguments` is a fragment of the arguments JSON text.
struct ToolCallDelta {
    int index = 0;
    bool first = false;
    std::string id;
    std::string name;
    std::string arguments;
};

struct ToolParseOut {
    std::string content;
    std::vector<ParsedToolCall> calls;  // completed calls
    std::vector<ToolCallDelta> deltas;  // only when the parser was built with stream_deltas
};

inline std::string ascii_trim(const std::string& in) {
    size_t a = 0, b = in.size();
    while (a < b && (in[a] == ' ' || in[a] == '\t' || in[a] == '\r' || in[a] == '\n')) ++a;
    while (b > a && (in[b - 1] == ' ' || in[b - 1] == '\t' || in[b - 1] == '\r' || in[b - 1] == '\n')) --b;
    return in.substr(a, b - a);
}

inline bool is_all_ascii_ws(const std::string& in) {
    for (char c : in) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
    }
    return true;
}

inline std::string strip_one_outer_newline(const std::string& in) {
    size_t a = 0, b = in.size();
    if (a < b && in[a] == '\r') ++a;
    if (a < b && in[a] == '\n') ++a;
    if (b > a && in[b - 1] == '\n') --b;
    if (b > a && in[b - 1] == '\r') --b;
    return in.substr(a, b - a);
}

inline JsonVal coerce_tool_param_value(const std::string& raw, const std::string& declared_type) {
    JsonVal str_val;
    str_val.type = JsonVal::String;
    str_val.str = raw;

    if (declared_type == "string") return str_val;

    std::string trimmed = ascii_trim(raw);
    if (trimmed.empty()) return str_val;

    auto try_bool = [&](const std::string& t, JsonVal& out_b) -> bool {
        if (t == "true" || t == "True" || t == "TRUE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = true; return true;
        }
        if (t == "false" || t == "False" || t == "FALSE") {
            out_b = JsonVal{}; out_b.type = JsonVal::Bool; out_b.b = false; return true;
        }
        return false;
    };

    if (!declared_type.empty()) {
        JsonVal parsed;
        if (declared_type == "boolean" && try_bool(trimmed, parsed)) return parsed;
        if (declared_type == "null" && (trimmed == "null" || trimmed == "None")) {
            return JsonVal{};
        }
        if (JsonParser::try_parse_strict(trimmed, parsed)) {
            if ((declared_type == "integer" || declared_type == "number") && parsed.type == JsonVal::Number) return parsed;
            if (declared_type == "boolean" && parsed.type == JsonVal::Bool) return parsed;
            if (declared_type == "array" && parsed.type == JsonVal::Array) return parsed;
            if (declared_type == "object" && parsed.type == JsonVal::Object) return parsed;
            if (declared_type == "null" && parsed.type == JsonVal::Null) return parsed;
        }
        return str_val;
    }

    // Untyped parameter: parse clean JSON / Python booleans, null, objects, arrays, and numbers
    JsonVal bval;
    if (try_bool(trimmed, bval)) return bval;
    if (trimmed == "null" || trimmed == "None") return JsonVal{};
    char c0 = trimmed[0];
    if (c0 == '{' || c0 == '[' || c0 == '-' || (c0 >= '0' && c0 <= '9')) {
        JsonVal parsed;
        if (JsonParser::try_parse_strict(trimmed, parsed) && parsed.type != JsonVal::String) {
            return parsed;
        }
    }
    return str_val;
}

inline bool parse_tool_call_body(const std::string& body,
                          const std::unordered_map<std::string, ToolParamSchema>& schemas,
                          ParsedToolCall& out) {
    // Format 1: Qwen4 XML (<function=name><parameter=k>v</parameter></function>)
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_gt = body.find('>', fn_pos + 10);
        if (fn_gt == std::string::npos) return false;
        std::string fn_name = ascii_trim(body.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
        if (fn_name.empty()) return false;

        size_t fn_end = body.find("</function>", fn_gt + 1);
        std::string inner = (fn_end == std::string::npos)
                                ? body.substr(fn_gt + 1)
                                : body.substr(fn_gt + 1, fn_end - (fn_gt + 1));

        const ToolParamSchema* schema = nullptr;
        auto sit = schemas.find(fn_name);
        if (sit != schemas.end()) schema = &sit->second;

        JsonVal args_obj;
        args_obj.type = JsonVal::Object;
        size_t cur = 0;
        while (true) {
            size_t p_pos = inner.find("<parameter=", cur);
            if (p_pos == std::string::npos) break;
            size_t p_gt = inner.find('>', p_pos + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = ascii_trim(inner.substr(p_pos + 11, p_gt - (p_pos + 11)));
            size_t p_end = inner.find("</parameter>", p_gt + 1);
            if (p_end == std::string::npos) break;
            std::string raw_val = strip_one_outer_newline(inner.substr(p_gt + 1, p_end - (p_gt + 1)));
            std::string declared;
            if (schema) {
                auto pit = schema->param_types.find(pname);
                if (pit != schema->param_types.end()) declared = pit->second;
            }
            if (!pname.empty()) {
                args_obj.obj[pname] = coerce_tool_param_value(raw_val, declared);
            }
            cur = p_end + 12;
        }
        out.name = std::move(fn_name);
        out.arguments_json = json_stringify(args_obj);
        return true;
    }

    // Format 2: Qwen3 / Hermes JSON ({"name": "...", "arguments": {...}})
    std::string trimmed = ascii_trim(body);
    if (!trimmed.empty() && trimmed[0] == '{') {
        JsonVal jv;
        if (!JsonParser::try_parse_strict(trimmed, jv) || jv.type != JsonVal::Object) return false;
        if (!jv.has("name") || jv.at("name").type != JsonVal::String || jv.at("name").str.empty()) return false;
        out.name = jv.at("name").str;
        if (!jv.has("arguments") || jv.at("arguments").type == JsonVal::Null) {
            out.arguments_json = "{}";
        } else if (jv.at("arguments").type == JsonVal::Object) {
            out.arguments_json = json_stringify(jv.at("arguments"));
        } else if (jv.at("arguments").type == JsonVal::String) {
            std::string astr = ascii_trim(jv.at("arguments").str);
            JsonVal parsed_args;
            if (astr.empty()) {
                out.arguments_json = "{}";
            } else if (JsonParser::try_parse_strict(astr, parsed_args) && parsed_args.type == JsonVal::Object) {
                out.arguments_json = json_stringify(parsed_args);
            } else {
                out.arguments_json = jv.at("arguments").str;
            }
        } else {
            out.arguments_json = json_stringify(jv.at("arguments"));
        }
        return true;
    }
    return false;
}

// Splits generated text into content and tool calls.
//
// Buffered mode (default, non-streaming responses): a call is reported once, complete, when its
// </tool_call> arrives.
//
// Delta mode (stream_deltas, streaming responses): a Qwen4 XML call is reported while it is generated, so
// the client is not left without a byte for the whole call. The name goes out when <function=NAME> is read,
// a parameter declared "string" goes out JSON-escaped as its text arrives, any other parameter goes out when
// its </parameter> arrives (its value needs the whole text to be coerced). The fragments of one call joined
// together are its arguments JSON; for a well-formed call that is the same value buffered mode reports, with
// the keys in the order the model wrote them (a parameter written twice keeps its first value, where
// buffered mode keeps the last). Bodies that do not start with <function=NAME> (Hermes JSON,
// anything unparseable) are handled exactly as in buffered mode and go out whole.
//
// A string value is only ever closed by its </parameter>. If the call ends any other way while a string is
// open (token limit, </tool_call>), the arguments are left unterminated on purpose: the client gets invalid
// JSON instead of a silently shortened value.
class ToolCallStreamParser {
public:
    explicit ToolCallStreamParser(const std::unordered_map<std::string, ToolParamSchema>& schemas,
                                  bool stream_deltas = false)
        : schemas_(schemas), stream_deltas_(stream_deltas) {}

    ToolParseOut push(const std::string& text) {
        ToolParseOut out;
        if (text.empty()) return out;
        hold_ += text;

        while (true) {
            if (!in_call_) {
                size_t pos = hold_.find(kOpen);
                if (pos != std::string::npos) {
                    std::string pre = hold_.substr(0, pos);
                    if (!pre.empty() && !(next_index_ > 0 && is_all_ascii_ws(pre))) {
                        out.content += pre;
                    }
                    hold_.erase(0, pos + kOpen.size());
                    in_call_ = true;
                    state_ = stream_deltas_ ? State::Undecided : State::Buffered;
                    continue;
                }
                // If we already emitted a tool call and only whitespace has arrived since,
                // buffer it briefly so `</tool_call>\n<tool_call>` does not leak "\n" into content.
                if (next_index_ > 0 && is_all_ascii_ws(hold_)) {
                    break;
                }
                size_t keep = 0;
                for (size_t k = std::min(hold_.size(), kOpen.size() - 1); k > 0; --k) {
                    if (hold_.compare(hold_.size() - k, k, kOpen, 0, k) == 0) { keep = k; break; }
                }
                if (hold_.size() > keep) {
                    out.content += hold_.substr(0, hold_.size() - keep);
                    hold_.erase(0, hold_.size() - keep);
                }
                break;
            }
            if (state_ == State::Undecided && !decide(out)) break;
            if (state_ == State::Buffered) {
                size_t pos = hold_.find(kClose);
                if (pos == std::string::npos) break;
                std::string body = hold_.substr(0, pos);
                hold_.erase(0, pos + kClose.size());
                in_call_ = false;
                ParsedToolCall tc;
                if (parse_tool_call_body(body, schemas_, tc)) {
                    report_whole(std::move(tc), out);
                } else {
                    out.content += kOpen + body + kClose;
                }
                continue;
            }
            if (state_ != State::Undecided && !step(out)) break;
        }
        return out;
    }

    ToolParseOut finish() {
        ToolParseOut out;
        if (in_call_) {
            if (state_ == State::Undecided || state_ == State::Buffered) {
                ParsedToolCall tc;
                if (hold_.find("</function>") != std::string::npos && parse_tool_call_body(hold_, schemas_, tc)) {
                    report_whole(std::move(tc), out);
                } else {
                    out.content += kOpen + hold_;
                }
            } else if (state_ == State::AfterFunction) {
                out.calls.push_back(cur_);
            }
            // Any other state: the call was cut while its arguments were being streamed. It stays open.
            hold_.clear();
            in_call_ = false;
        } else if (!hold_.empty()) {
            if (!(next_index_ > 0 && is_all_ascii_ws(hold_))) {
                out.content += hold_;
            }
            hold_.clear();
        }
        return out;
    }

private:
    enum class State {
        Buffered,      // whole body is kept until </tool_call> (buffered mode, or a body delta mode does not stream)
        Undecided,     // delta mode: not enough text yet to tell whether the body starts with <function=NAME>
        Between,       // delta mode, name sent: before a <parameter=..>, </function> or </tool_call>
        StringValue,   // inside a "string" parameter: text is sent as it arrives
        HeldValue,     // inside any other parameter: text is kept until </parameter>
        SkippedValue,  // inside a parameter without a name or with a name already sent: ignored
        AfterFunction, // after </function>: only </tool_call> matters
    };

    static inline const std::string kOpen = "<tool_call>";
    static inline const std::string kClose = "</tool_call>";
    static inline const std::string kFunction = "<function=";
    static inline const std::string kFunctionEnd = "</function>";
    static inline const std::string kParam = "<parameter=";
    static inline const std::string kParamEnd = "</parameter>";

    // A complete call that was not streamed: one entry in calls and, in delta mode, one delta carrying it all.
    void report_whole(ParsedToolCall tc, ToolParseOut& out) {
        tc.index = next_index_++;
        tc.id = make_tool_call_id();
        if (stream_deltas_) {
            ToolCallDelta d;
            d.index = tc.index;
            d.first = true;
            d.id = tc.id;
            d.name = tc.name;
            d.arguments = tc.arguments_json;
            out.deltas.push_back(std::move(d));
        }
        out.calls.push_back(std::move(tc));
    }

    void send_args(const std::string& fragment, ToolParseOut& out) {
        if (fragment.empty()) return;
        cur_.arguments_json += fragment;
        if (!out.deltas.empty() && out.deltas.back().index == cur_.index) {
            out.deltas.back().arguments += fragment;
            return;
        }
        ToolCallDelta d;
        d.index = cur_.index;
        d.arguments = fragment;
        out.deltas.push_back(std::move(d));
    }

    // `"name":` preceded by what joins it to the arguments sent so far.
    std::string key_prefix() const {
        return (params_sent_ > 0 ? "," : "{") + json_escape(param_name_) + ":";
    }

    static std::string escaped_fragment(const std::string& text) {
        std::string quoted = json_escape(text);
        return quoted.substr(1, quoted.size() - 2);
    }

    void close_args(ToolParseOut& out) {
        if (args_closed_) return;
        send_args(params_sent_ > 0 ? "}" : "{}", out);
        args_closed_ = true;
    }

    void complete_call(ToolParseOut& out) {
        close_args(out);
        out.calls.push_back(cur_);
        in_call_ = false;
    }

    // Start of `tag` at or after the last '<', when the text ends inside what may still become that tag.
    static bool ends_in_partial(const std::string& s, size_t lt, const std::string& tag) {
        size_t n = s.size() - lt;
        return n < tag.size() && tag.compare(0, n, s, lt, n) == 0;
    }

    // Undecided -> Between (name sent) or Buffered. Returns false when more text is needed.
    bool decide(ToolParseOut& out) {
        size_t close = hold_.find(kClose);
        size_t end = close == std::string::npos ? hold_.size() : close;
        auto give_up = [&]() {
            if (close == std::string::npos) return false; // may still become <function=NAME>
            state_ = State::Buffered;
            return true;
        };
        size_t a = 0;
        while (a < end && (hold_[a] == ' ' || hold_[a] == '\t' || hold_[a] == '\r' || hold_[a] == '\n')) ++a;
        size_t n = std::min(end - a, kFunction.size());
        if (hold_.compare(a, n, kFunction, 0, n) != 0) {
            state_ = State::Buffered;
            return true;
        }
        if (n < kFunction.size()) return give_up();
        size_t gt = hold_.find('>', a + kFunction.size());
        if (gt == std::string::npos || gt >= end) return give_up();
        std::string name = ascii_trim(hold_.substr(a + kFunction.size(), gt - (a + kFunction.size())));
        if (name.empty() || name.find('<') != std::string::npos) {
            state_ = State::Buffered;
            return true;
        }
        cur_ = ParsedToolCall{};
        cur_.index = next_index_++;
        cur_.id = make_tool_call_id();
        cur_.name = std::move(name);
        auto sit = schemas_.find(cur_.name);
        cur_schema_ = sit != schemas_.end() ? &sit->second : nullptr;
        params_sent_ = 0;
        params_seen_.clear();
        args_closed_ = false;
        ToolCallDelta d;
        d.index = cur_.index;
        d.first = true;
        d.id = cur_.id;
        d.name = cur_.name;
        out.deltas.push_back(std::move(d));
        hold_.erase(0, gt + 1);
        state_ = State::Between;
        return true;
    }

    // One step of a streamed call. Returns false when more text is needed.
    bool step(ToolParseOut& out) {
        switch (state_) {
            case State::Between: {
                size_t p_param = hold_.find(kParam);
                size_t p_fn = hold_.find(kFunctionEnd);
                size_t p_close = hold_.find(kClose);
                size_t first = std::min(p_param, std::min(p_fn, p_close));
                if (first == std::string::npos) {
                    // Nothing between tags is kept, except a tail that may be the start of a tag.
                    size_t lt = hold_.rfind('<');
                    bool partial = lt != std::string::npos &&
                                   (ends_in_partial(hold_, lt, kParam) || ends_in_partial(hold_, lt, kFunctionEnd) ||
                                    ends_in_partial(hold_, lt, kClose));
                    hold_.erase(0, partial ? lt : hold_.size());
                    return false;
                }
                if (first == p_close) {
                    hold_.erase(0, p_close + kClose.size());
                    complete_call(out);
                    return true;
                }
                if (first == p_fn) {
                    hold_.erase(0, p_fn + kFunctionEnd.size());
                    close_args(out);
                    state_ = State::AfterFunction;
                    return true;
                }
                size_t name_at = p_param + kParam.size();
                size_t gt = hold_.find('>', name_at);
                size_t lt = hold_.find('<', name_at);
                if (lt != std::string::npos && (gt == std::string::npos || lt < gt)) {
                    hold_.erase(0, name_at); // another tag starts before '>': not a parameter tag
                    return true;
                }
                if (gt == std::string::npos) {
                    hold_.erase(0, p_param);
                    return false;
                }
                param_name_ = ascii_trim(hold_.substr(name_at, gt - name_at));
                hold_.erase(0, gt + 1);
                param_type_.clear();
                if (cur_schema_) {
                    auto pit = cur_schema_->param_types.find(param_name_);
                    if (pit != cur_schema_->param_types.end()) param_type_ = pit->second;
                }
                const bool repeated =
                    std::find(params_seen_.begin(), params_seen_.end(), param_name_) != params_seen_.end();
                if (param_name_.empty() || repeated) {
                    state_ = State::SkippedValue;
                } else if (param_type_ == "string") {
                    params_seen_.push_back(param_name_);
                    send_args(key_prefix() + "\"", out);
                    lead_ = 0;
                    state_ = State::StringValue;
                } else {
                    params_seen_.push_back(param_name_);
                    state_ = State::HeldValue;
                }
                return true;
            }
            case State::StringValue: {
                // Same trimming as strip_one_outer_newline: one leading "\r", "\n" or "\r\n" is dropped here,
                // one trailing newline is dropped below by never sending it before the value is known to go on.
                while (lead_ < 2 && !hold_.empty()) {
                    if (lead_ == 0 && hold_[0] == '\r') { hold_.erase(0, 1); lead_ = 1; continue; }
                    if (hold_[0] == '\n') hold_.erase(0, 1);
                    lead_ = 2;
                }
                if (lead_ < 2) return false;
                size_t p_end = hold_.find(kParamEnd);
                size_t p_close = hold_.find(kClose);
                if (p_close < p_end) {
                    // The call ends inside an open string: it stays unterminated and is not a completed call.
                    hold_.erase(0, p_close + kClose.size());
                    in_call_ = false;
                    return true;
                }
                size_t cut = p_end;
                if (p_end == std::string::npos) {
                    cut = hold_.size();
                    size_t lt = hold_.rfind('<');
                    if (lt != std::string::npos &&
                        (ends_in_partial(hold_, lt, kParamEnd) || ends_in_partial(hold_, lt, kClose))) {
                        cut = lt;
                    }
                }
                size_t send = cut;
                if (send > 0 && hold_[send - 1] == '\n') --send;
                if (send > 0 && hold_[send - 1] == '\r') --send;
                if (p_end == std::string::npos) {
                    send_args(escaped_fragment(hold_.substr(0, send)), out);
                    hold_.erase(0, send);
                    return false;
                }
                send_args(escaped_fragment(hold_.substr(0, send)) + "\"", out);
                hold_.erase(0, p_end + kParamEnd.size());
                ++params_sent_;
                state_ = State::Between;
                return true;
            }
            case State::HeldValue:
            case State::SkippedValue: {
                size_t p_end = hold_.find(kParamEnd);
                size_t p_close = hold_.find(kClose);
                if (p_close < p_end) {
                    // Unterminated parameter: dropped, the call keeps what came before (as buffered mode does).
                    hold_.erase(0, p_close + kClose.size());
                    complete_call(out);
                    return true;
                }
                if (p_end == std::string::npos) return false;
                if (state_ == State::HeldValue) {
                    std::string raw = strip_one_outer_newline(hold_.substr(0, p_end));
                    send_args(key_prefix() + json_stringify(coerce_tool_param_value(raw, param_type_)), out);
                    ++params_sent_;
                }
                hold_.erase(0, p_end + kParamEnd.size());
                state_ = State::Between;
                return true;
            }
            case State::AfterFunction: {
                size_t p_close = hold_.find(kClose);
                if (p_close == std::string::npos) {
                    size_t lt = hold_.rfind('<');
                    bool partial = lt != std::string::npos && ends_in_partial(hold_, lt, kClose);
                    hold_.erase(0, partial ? lt : hold_.size());
                    return false;
                }
                hold_.erase(0, p_close + kClose.size());
                complete_call(out);
                return true;
            }
            case State::Buffered:
            case State::Undecided:
                break;
        }
        return false;
    }

    const std::unordered_map<std::string, ToolParamSchema>& schemas_;
    bool stream_deltas_ = false;
    bool in_call_ = false;
    State state_ = State::Buffered;
    std::string hold_;
    int next_index_ = 0;

    // The call being streamed (delta mode, from Between on). arguments_json holds what was sent so far.
    ParsedToolCall cur_;
    const ToolParamSchema* cur_schema_ = nullptr;
    int params_sent_ = 0;
    std::vector<std::string> params_seen_; // a repeated name is skipped: a key already sent cannot be replaced
    bool args_closed_ = false;
    std::string param_name_;
    std::string param_type_;
    int lead_ = 0; // StringValue: 0 = nothing read, 1 = a leading "\r" dropped, 2 = leading newline settled
};
