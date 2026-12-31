#include "xcal/http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <system_error>

namespace xcal {

namespace {

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

std::string_view trim_ws(std::string_view sv) noexcept {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

void append_utf8_codepoint(std::string* out, uint32_t cp) {
    if (cp <= 0x7FU) {
        out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out->push_back(static_cast<char>(0xC0U | ((cp >> 6U) & 0x1FU)));
        out->push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out->push_back(static_cast<char>(0xE0U | ((cp >> 12U) & 0x0FU)));
        out->push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out->push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0x10FFFFU) {
        out->push_back(static_cast<char>(0xF0U | ((cp >> 18U) & 0x07U)));
        out->push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out->push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out->push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

bool parse_hex4(std::string_view sv, std::size_t pos, uint32_t* out) noexcept {
    if (pos + 4U > sv.size()) {
        return false;
    }
    uint32_t val = 0;
    for (std::size_t i = 0; i < 4U; ++i) {
        const char c = sv[pos + i];
        uint32_t d = 0;
        if (c >= '0' && c <= '9') {
            d = static_cast<uint32_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            d = static_cast<uint32_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            d = static_cast<uint32_t>(c - 'A' + 10);
        } else {
            return false;
        }
        val = (val << 4U) | d;
    }
    *out = val;
    return true;
}

class JsonParser {
public:
    JsonParser(std::string_view src, uint32_t max_depth) noexcept
        : src_(src), max_depth_(max_depth) {}

    bool parse_root(JsonValue* out, std::string* err_out) {
        skip_ws();
        if (!parse_value(out, 0U, err_out)) {
            return false;
        }
        skip_ws();
        if (pos_ != src_.size()) {
            return set_err(err_out, "Trailing data after JSON root value");
        }
        return true;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_string_raw(std::string* out, std::string* err_out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return set_err(err_out, "Expected '\"' at start of JSON string");
        }
        ++pos_;
        out->clear();

        while (pos_ < src_.size()) {
            // Bulk-scan contiguous unescaped run (critical for multi-MB 290K+ prompts!)
            const std::size_t run_start = pos_;
            while (pos_ < src_.size()) {
                const auto uc = static_cast<uint8_t>(src_[pos_]);
                if (uc == '"' || uc == '\\' || uc < 0x20U) {
                    break;
                }
                ++pos_;
            }
            if (pos_ > run_start) {
                out->append(src_.data() + run_start, pos_ - run_start);
            }
            if (pos_ >= src_.size()) {
                return set_err(err_out, "Unterminated JSON string");
            }
            const char c = src_[pos_];
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (static_cast<uint8_t>(c) < 0x20U) {
                return set_err(err_out, "Unescaped control character in JSON string");
            }
            // Escape sequence
            ++pos_;
            if (pos_ >= src_.size()) {
                return set_err(err_out, "Trailing backslash in JSON string");
            }
            const char esc = src_[pos_++];
            switch (esc) {
                case '"':
                    out->push_back('"');
                    break;
                case '\\':
                    out->push_back('\\');
                    break;
                case '/':
                    out->push_back('/');
                    break;
                case 'b':
                    out->push_back('\b');
                    break;
                case 'f':
                    out->push_back('\f');
                    break;
                case 'n':
                    out->push_back('\n');
                    break;
                case 'r':
                    out->push_back('\r');
                    break;
                case 't':
                    out->push_back('\t');
                    break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parse_hex4(src_, pos_, &u1)) {
                        return set_err(err_out, "Invalid \\uXXXX hex escape in JSON string");
                    }
                    pos_ += 4U;
                    uint32_t cp = u1;
                    if (u1 >= 0xD800U && u1 <= 0xDBFFU) {
                        if (pos_ + 6U <= src_.size() && src_[pos_] == '\\' &&
                            src_[pos_ + 1U] == 'u') {
                            uint32_t u2 = 0;
                            if (parse_hex4(src_, pos_ + 2U, &u2) && u2 >= 0xDC00U &&
                                u2 <= 0xDFFFU) {
                                pos_ += 6U;
                                cp = 0x10000U + (((u1 - 0xD800U) << 10U) | (u2 - 0xDC00U));
                            }
                        }
                    }
                    append_utf8_codepoint(out, cp);
                    break;
                }
                default:
                    return set_err(err_out, "Invalid escape character in JSON string");
            }
        }
        return set_err(err_out, "Unterminated JSON string");
    }

    bool parse_number(JsonValue* out, std::string* err_out) {
        const std::size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return set_err(err_out, "Invalid JSON number");
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        bool has_frac_or_exp = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return set_err(err_out, "Invalid fractional part in JSON number");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return set_err(err_out, "Invalid exponent in JSON number");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }

        const std::string num_str(src_.substr(start, pos_ - start));
        if (!has_frac_or_exp) {
            errno = 0;
            char* endp = nullptr;
            const long long iv = std::strtoll(num_str.c_str(), &endp, 10);
            if (errno == 0 && endp != nullptr && *endp == '\0') {
                *out = JsonValue::make_int(static_cast<int64_t>(iv));
                return true;
            }
        }
        errno = 0;
        char* endp = nullptr;
        const double dv = std::strtod(num_str.c_str(), &endp);
        if (errno == ERANGE || endp == nullptr || *endp != '\0' || !std::isfinite(dv)) {
            return set_err(err_out, "Out-of-range JSON number");
        }
        *out = JsonValue::make_number(dv);
        return true;
    }

    bool parse_value(JsonValue* out, uint32_t depth, std::string* err_out) {
        if (depth > max_depth_) {
            return set_err(err_out, "JSON nesting depth exceeded maximum limit");
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return set_err(err_out, "Unexpected end of JSON input");
        }
        const char c = src_[pos_];
        if (c == '"') {
            std::string s;
            if (!parse_string_raw(&s, err_out)) {
                return false;
            }
            *out = JsonValue::make_string(std::move(s));
            return true;
        }
        if (c == '{') {
            ++pos_;
            JsonValue obj = JsonValue::make_object();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                *out = std::move(obj);
                return true;
            }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string_raw(&key, err_out)) {
                    return false;
                }
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') {
                    return set_err(err_out, "Expected ':' after JSON object key");
                }
                ++pos_;
                JsonValue val;
                if (!parse_value(&val, depth + 1U, err_out)) {
                    return false;
                }
                obj.obj_keys.push_back(std::move(key));
                obj.obj_vals.push_back(std::move(val));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == '}') {
                    ++pos_;
                    *out = std::move(obj);
                    return true;
                }
                return set_err(err_out, "Expected ',' or '}' in JSON object");
            }
        }
        if (c == '[') {
            ++pos_;
            JsonValue arr = JsonValue::make_array();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                *out = std::move(arr);
                return true;
            }
            while (true) {
                JsonValue elem;
                if (!parse_value(&elem, depth + 1U, err_out)) {
                    return false;
                }
                arr.arr_val.push_back(std::move(elem));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == ']') {
                    ++pos_;
                    *out = std::move(arr);
                    return true;
                }
                return set_err(err_out, "Expected ',' or ']' in JSON array");
            }
        }
        if (c == 't' && src_.substr(pos_, 4U) == "true") {
            pos_ += 4U;
            *out = JsonValue::make_bool(true);
            return true;
        }
        if (c == 'f' && src_.substr(pos_, 5U) == "false") {
            pos_ += 5U;
            *out = JsonValue::make_bool(false);
            return true;
        }
        if (c == 'n' && src_.substr(pos_, 4U) == "null") {
            pos_ += 4U;
            *out = JsonValue::make_null();
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err_out);
        }
        return set_err(err_out, "Unexpected token in JSON input");
    }

    std::string_view src_;
    std::size_t pos_ = 0;
    uint32_t max_depth_ = 128;
};

void serialize_json_into(const JsonValue& v, std::string* out) {
    switch (v.kind) {
        case JsonValue::Kind::kNull:
            out->append("null");
            return;
        case JsonValue::Kind::kBool:
            out->append(v.bool_val ? "true" : "false");
            return;
        case JsonValue::Kind::kNumber: {
            char buf[64];
            if (v.is_int) {
                std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v.int_val));
            } else if (std::isfinite(v.num_val)) {
                std::snprintf(buf, sizeof(buf), "%.6g", v.num_val);
            } else {
                std::snprintf(buf, sizeof(buf), "null");
            }
            out->append(buf);
            return;
        }
        case JsonValue::Kind::kString:
            out->push_back('"');
            json_escape_append(out, v.str_val);
            out->push_back('"');
            return;
        case JsonValue::Kind::kArray:
            out->push_back('[');
            for (std::size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0U) out->push_back(',');
                serialize_json_into(v.arr_val[i], out);
            }
            out->push_back(']');
            return;
        case JsonValue::Kind::kObject:
            out->push_back('{');
            for (std::size_t i = 0; i < v.obj_keys.size(); ++i) {
                if (i > 0U) out->push_back(',');
                out->push_back('"');
                json_escape_append(out, v.obj_keys[i]);
                out->append("\":");
                serialize_json_into(v.obj_vals[i], out);
            }
            out->push_back('}');
            return;
    }
}

}  // namespace

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (kind != Kind::kObject) {
        return nullptr;
    }
    for (std::size_t i = 0; i < obj_keys.size(); ++i) {
        if (obj_keys[i] == key) {
            return &obj_vals[i];
        }
    }
    return nullptr;
}

JsonValue* JsonValue::find(std::string_view key) noexcept {
    if (kind != Kind::kObject) {
        return nullptr;
    }
    for (std::size_t i = 0; i < obj_keys.size(); ++i) {
        if (obj_keys[i] == key) {
            return &obj_vals[i];
        }
    }
    return nullptr;
}

void JsonValue::set(std::string key, JsonValue val) {
    kind = Kind::kObject;
    for (std::size_t i = 0; i < obj_keys.size(); ++i) {
        if (obj_keys[i] == key) {
            obj_vals[i] = std::move(val);
            return;
        }
    }
    obj_keys.push_back(std::move(key));
    obj_vals.push_back(std::move(val));
}

std::string JsonValue::get_string(std::string_view key, std::string_view def) const {
    const JsonValue* f = find(key);
    return (f != nullptr && f->is_string()) ? f->str_val : std::string(def);
}

bool JsonValue::get_bool(std::string_view key, bool def) const noexcept {
    const JsonValue* f = find(key);
    return (f != nullptr && f->is_bool()) ? f->bool_val : def;
}

namespace {

bool json_to_int64_strict(const JsonValue& v,
                          int64_t min_val,
                          int64_t max_val,
                          int64_t* out) noexcept {
    if (!v.is_number()) {
        return false;
    }
    int64_t iv = 0;
    if (v.is_int) {
        iv = v.int_val;
    } else {
        if (!std::isfinite(v.num_val) || std::trunc(v.num_val) != v.num_val) {
            return false;
        }
        // Strictly < 2^63 because double(INT64_MAX) rounds up to 2^63 (UB on cast to int64_t).
        if (v.num_val < -9223372036854775808.0 || v.num_val >= 9223372036854775808.0) {
            return false;
        }
        iv = static_cast<int64_t>(v.num_val);
    }
    if (iv < min_val || iv > max_val) {
        return false;
    }
    if (out != nullptr) {
        *out = iv;
    }
    return true;
}

bool json_to_int32_strict(const JsonValue& v,
                          int32_t min_val,
                          int32_t max_val,
                          int32_t* out) noexcept {
    int64_t iv = 0;
    if (!json_to_int64_strict(v, static_cast<int64_t>(min_val), static_cast<int64_t>(max_val), &iv)) {
        return false;
    }
    if (out != nullptr) {
        *out = static_cast<int32_t>(iv);
    }
    return true;
}

bool json_get_finite_number_strict(const JsonValue& obj,
                                   std::string_view key,
                                   double def,
                                   double* out,
                                   std::string* err_out,
                                   bool* out_present = nullptr) {
    const JsonValue* f = obj.find(key);
    if (f == nullptr || f->is_null()) {
        *out = def;
        if (out_present != nullptr) *out_present = false;
        return true;
    }
    if (!f->is_number() || !std::isfinite(f->num_val)) {
        return set_err(err_out, std::string("Invalid numeric parameter: ") + std::string(key));
    }
    *out = f->num_val;
    if (out_present != nullptr) *out_present = true;
    return true;
}

}  // namespace

int64_t JsonValue::get_int(std::string_view key, int64_t def) const noexcept {
    const JsonValue* f = find(key);
    if (f == nullptr || !f->is_number()) {
        return def;
    }
    int64_t iv = def;
    return json_to_int64_strict(*f,
                                std::numeric_limits<int64_t>::min(),
                                std::numeric_limits<int64_t>::max(),
                                &iv)
               ? iv
               : def;
}

double JsonValue::get_number(std::string_view key, double def) const noexcept {
    const JsonValue* f = find(key);
    return (f != nullptr && f->is_number()) ? f->num_val : def;
}

bool parse_json(std::string_view input,
                JsonValue* out,
                std::string* err_out,
                uint32_t max_depth) {
    if (out == nullptr) {
        return set_err(err_out, "Null out JsonValue");
    }
    JsonParser p(input, max_depth);
    return p.parse_root(out, err_out);
}

void json_escape_append(std::string* out, std::string_view raw) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::size_t i = 0;
    while (i < raw.size()) {
        const std::size_t run = i;
        while (i < raw.size()) {
            const auto uc = static_cast<uint8_t>(raw[i]);
            if (uc == '"' || uc == '\\' || uc < 0x20U) {
                break;
            }
            ++i;
        }
        if (i > run) {
            out->append(raw.data() + run, i - run);
        }
        if (i >= raw.size()) {
            break;
        }
        const auto uc = static_cast<uint8_t>(raw[i++]);
        switch (uc) {
            case '"':
                out->append("\\\"");
                break;
            case '\\':
                out->append("\\\\");
                break;
            case '\b':
                out->append("\\b");
                break;
            case '\f':
                out->append("\\f");
                break;
            case '\n':
                out->append("\\n");
                break;
            case '\r':
                out->append("\\r");
                break;
            case '\t':
                out->append("\\t");
                break;
            default: {
                char ubuf[6] = {'\\', 'u', '0', '0', kHex[(uc >> 4U) & 0xFU], kHex[uc & 0xFU]};
                out->append(ubuf, 6U);
                break;
            }
        }
    }
}

std::string serialize_json(const JsonValue& val) {
    std::string out;
    out.reserve(256);
    serialize_json_into(val, &out);
    return out;
}

// ============================================================================
// 2. Qwen4 `<tool_call>` Parser & Live `<think>` / `<tool_call>` Stream Machine
// ============================================================================

namespace {

std::size_t trailing_partial_prefix_len(
    std::string_view text, const std::vector<std::string_view>& delims) noexcept {
    std::size_t max_hold = 0;
    for (std::string_view d : delims) {
        if (d.size() < 2U || text.empty()) {
            continue;
        }
        const std::size_t limit = std::min<std::size_t>(text.size(), d.size() - 1U);
        for (std::size_t k = limit; k > max_hold; --k) {
            if (text.substr(text.size() - k) == d.substr(0, k)) {
                max_hold = k;
                break;
            }
        }
    }
    return max_hold;
}

std::string strip_single_edge_newline(std::string_view sv) {
    if (!sv.empty() && sv.front() == '\r') sv.remove_prefix(1);
    if (!sv.empty() && sv.front() == '\n') sv.remove_prefix(1);
    if (!sv.empty() && sv.back() == '\n') sv.remove_suffix(1);
    if (!sv.empty() && sv.back() == '\r') sv.remove_suffix(1);
    return std::string(sv);
}

}  // namespace

bool parse_qwen_tool_call_body(std::string_view body,
                               ParsedToolCall* out_call,
                               uint32_t call_idx,
                               uint64_t req_seq) {
    if (out_call == nullptr) {
        return false;
    }
    const std::string_view trimmed = trim_ws(body);
    if (trimmed.empty()) {
        return false;
    }

    char id_buf[64];
    if (req_seq > 0U) {
        static const uint32_t kProcEpochTag =
            static_cast<uint32_t>(std::time(nullptr)) ^
            (static_cast<uint32_t>(::getpid()) << 16U);
        std::snprintf(id_buf,
                      sizeof(id_buf),
                      "call_xcal_%08x_%llu_%u",
                      kProcEpochTag,
                      static_cast<unsigned long long>(req_seq),
                      call_idx);
    } else {
        std::snprintf(id_buf, sizeof(id_buf), "call_xcal_%u", call_idx);
    }

    // Format A: Qwen4 native XML:
    // <function=func_name>\n<parameter=p1>\nv1\n</parameter>\n</function>
    const std::size_t fn_pos = trimmed.find("<function=");
    if (fn_pos != std::string_view::npos) {
        const std::size_t fn_name_beg = fn_pos + 10U;
        const std::size_t fn_gt = trimmed.find('>', fn_name_beg);
        if (fn_gt == std::string_view::npos || fn_gt == fn_name_beg) {
            return false;
        }
        const std::string fn_name(trim_ws(trimmed.substr(fn_name_beg, fn_gt - fn_name_beg)));
        const std::size_t fn_end = trimmed.find("</function>", fn_gt + 1U);
        const std::string_view inner =
            (fn_end != std::string_view::npos)
                ? trimmed.substr(fn_gt + 1U, fn_end - (fn_gt + 1U))
                : trimmed.substr(fn_gt + 1U);

        JsonValue args_obj = JsonValue::make_object();
        std::size_t cur = 0;
        while (cur < inner.size()) {
            const std::size_t p_pos = inner.find("<parameter=", cur);
            if (p_pos == std::string_view::npos) {
                break;
            }
            const std::size_t p_name_beg = p_pos + 11U;
            const std::size_t p_gt = inner.find('>', p_name_beg);
            if (p_gt == std::string_view::npos) {
                break;
            }
            const std::string p_name(trim_ws(inner.substr(p_name_beg, p_gt - p_name_beg)));
            const std::size_t p_close = inner.find("</parameter>", p_gt + 1U);
            const std::string_view raw_val_sv =
                (p_close != std::string_view::npos)
                    ? inner.substr(p_gt + 1U, p_close - (p_gt + 1U))
                    : inner.substr(p_gt + 1U);
            const std::string val_str = strip_single_edge_newline(raw_val_sv);
            const std::string_view val_trimmed = trim_ws(val_str);

            // Preserve structured JSON literals (ints, floats, bools, arrays, objects) when valid;
            // keep arbitrary strings cleanly encoded as JSON strings.
            JsonValue parsed_lit;
            if (!val_trimmed.empty() && val_trimmed.front() != '"' &&
                (val_trimmed.front() == '{' || val_trimmed.front() == '[' ||
                 val_trimmed == "true" || val_trimmed == "false" || val_trimmed == "null" ||
                 val_trimmed.front() == '-' ||
                 (val_trimmed.front() >= '0' && val_trimmed.front() <= '9')) &&
                parse_json(val_trimmed, &parsed_lit, nullptr)) {
                args_obj.set(p_name, std::move(parsed_lit));
            } else {
                args_obj.set(p_name, JsonValue::make_string(val_str));
            }

            if (p_close == std::string_view::npos) {
                break;
            }
            cur = p_close + 12U;
        }

        out_call->id = id_buf;
        out_call->name = fn_name;
        out_call->arguments_json = serialize_json(args_obj);
        return !out_call->name.empty();
    }

    // Format B: JSON tool call: {"name": "func", "arguments": {...}}
    JsonValue jv;
    if (trimmed.front() == '{' && parse_json(trimmed, &jv, nullptr) && jv.is_object()) {
        const std::string fn_name = jv.get_string("name");
        if (fn_name.empty()) {
            return false;
        }
        std::string args_str = "{}";
        if (const JsonValue* a = jv.find("arguments")) {
            args_str = a->is_string() ? a->str_val : serialize_json(*a);
        } else if (const JsonValue* p = jv.find("parameters")) {
            args_str = p->is_string() ? p->str_val : serialize_json(*p);
        }
        out_call->id = jv.get_string("id", id_buf);
        out_call->name = fn_name;
        out_call->arguments_json = std::move(args_str);
        return true;
    }

    return false;
}

void ChatOutputStreamMachine::reset(bool initial_in_thinking,
                                    std::vector<std::string> stop_sequences,
                                    DeltaCallback on_delta,
                                    uint64_t req_seq) {
    static std::atomic<uint64_t> fallback_req_seq{0U};
    req_seq_ = (req_seq > 0U) ? req_seq : (fallback_req_seq.fetch_add(1U, std::memory_order_relaxed) + 1U);
    mode_ = initial_in_thinking ? Mode::kThinking : Mode::kContent;
    fresh_thinking_start_ = initial_in_thinking;
    stopped_by_seq_ = false;
    stopped_by_eog_ = false;
    client_aborted_ = false;
    stop_seqs_.clear();
    for (auto& s : stop_sequences) {
        if (!s.empty()) {
            stop_seqs_.push_back(std::move(s));
        }
    }
    on_delta_ = std::move(on_delta);
    buf_.clear();
    full_reasoning_.clear();
    full_content_.clear();
    tool_calls_.clear();
}

bool ChatOutputStreamMachine::emit_reasoning(std::string_view sv) {
    if (sv.empty()) {
        return true;
    }
    full_reasoning_.append(sv.data(), sv.size());
    if (on_delta_) {
        if (!on_delta_(sv, std::string_view{}, nullptr)) {
            client_aborted_ = true;
            return false;
        }
    }
    return true;
}

bool ChatOutputStreamMachine::emit_content(std::string_view sv) {
    if (sv.empty()) {
        return true;
    }
    full_content_.append(sv.data(), sv.size());
    if (on_delta_) {
        if (!on_delta_(std::string_view{}, sv, nullptr)) {
            client_aborted_ = true;
            return false;
        }
    }
    return true;
}

bool ChatOutputStreamMachine::emit_tool_call(const ParsedToolCall& tc) {
    tool_calls_.push_back(tc);
    if (on_delta_) {
        if (!on_delta_(std::string_view{}, std::string_view{}, &tool_calls_.back())) {
            client_aborted_ = true;
            return false;
        }
    }
    return true;
}

bool ChatOutputStreamMachine::push_text(std::string_view piece) {
    if (stopped_by_seq_ || stopped_by_eog_ || client_aborted_) {
        return false;
    }
    if (piece.empty()) {
        return true;
    }
    buf_.append(piece.data(), piece.size());
    return process_buffer(/*final_flush=*/false);
}

bool ChatOutputStreamMachine::push_token(int32_t token_id,
                                         const Tokenizer* tok,
                                         StreamingDetokenizer* detok,
                                         const std::vector<int32_t>& stop_token_ids) {
    if (stopped_by_seq_ || stopped_by_eog_ || client_aborted_) {
        return false;
    }
    for (int32_t st : stop_token_ids) {
        if (token_id == st) {
            stopped_by_eog_ = true;
            return false;
        }
    }
    if (tok != nullptr) {
        if (tok->is_eog_token(token_id)) {
            stopped_by_eog_ = true;
            return false;
        }
        if (token_id == tok->think_start_id()) {
            const std::string pre = (detok != nullptr) ? detok->flush() : std::string{};
            if (!pre.empty() && !push_text(pre)) return false;
            return push_text("<think>");
        }
        if (token_id == tok->think_end_id()) {
            const std::string pre = (detok != nullptr) ? detok->flush() : std::string{};
            if (!pre.empty() && !push_text(pre)) return false;
            return push_text("</think>");
        }
        if (token_id == tok->tool_call_start_id()) {
            const std::string pre = (detok != nullptr) ? detok->flush() : std::string{};
            if (!pre.empty() && !push_text(pre)) return false;
            return push_text("<tool_call>");
        }
        if (token_id == tok->tool_call_end_id()) {
            const std::string pre = (detok != nullptr) ? detok->flush() : std::string{};
            if (!pre.empty() && !push_text(pre)) return false;
            return push_text("</tool_call>");
        }
        if (detok != nullptr) {
            const std::string utf8 = detok->push(token_id);
            return utf8.empty() ? true : push_text(utf8);
        }
        return push_text(tok->token_raw_piece(token_id, /*include_special=*/false));
    }
    return true;
}

bool ChatOutputStreamMachine::finish() {
    if (client_aborted_) {
        return false;
    }
    return process_buffer(/*final_flush=*/true);
}

bool ChatOutputStreamMachine::process_buffer(bool final_flush) {
    while (true) {
        if (mode_ == Mode::kThinking) {
            if (fresh_thinking_start_) {
                constexpr std::string_view kThinkOpen = "<think>";
                if (buf_.size() >= kThinkOpen.size() &&
                    std::string_view(buf_).substr(0, kThinkOpen.size()) == kThinkOpen) {
                    buf_.erase(0, kThinkOpen.size());
                    fresh_thinking_start_ = false;
                } else if (!final_flush && buf_.size() < kThinkOpen.size() &&
                           kThinkOpen.substr(0, buf_.size()) == buf_) {
                    return true;
                } else {
                    fresh_thinking_start_ = false;
                }
            }

            constexpr std::string_view kThinkClose = "</think>";
            const std::size_t close_pos = buf_.find(kThinkClose);
            std::size_t stop_pos = std::string::npos;
            for (const auto& s : stop_seqs_) {
                const std::size_t p = buf_.find(s);
                if (p != std::string::npos && (stop_pos == std::string::npos || p < stop_pos)) {
                    stop_pos = p;
                }
            }

            if (stop_pos != std::string::npos &&
                (close_pos == std::string::npos || stop_pos < close_pos)) {
                const std::string chunk = buf_.substr(0, stop_pos);
                buf_.clear();
                (void)emit_reasoning(chunk);
                stopped_by_seq_ = true;
                return false;
            }
            if (close_pos != std::string::npos) {
                const std::string chunk = buf_.substr(0, close_pos);
                buf_.erase(0, close_pos + kThinkClose.size());
                if (!emit_reasoning(chunk)) {
                    return false;
                }
                mode_ = Mode::kPostThinkTrim;
                continue;
            }

            std::size_t hold = 0;
            if (!final_flush) {
                std::vector<std::string_view> delims = {kThinkClose};
                for (const auto& s : stop_seqs_) delims.emplace_back(s);
                hold = trailing_partial_prefix_len(buf_, delims);
            }
            const std::size_t emit_len = buf_.size() - hold;
            if (emit_len > 0U) {
                const std::string chunk = buf_.substr(0, emit_len);
                buf_.erase(0, emit_len);
                if (!emit_reasoning(chunk)) {
                    return false;
                }
            }
            break;
        }

        if (mode_ == Mode::kPostThinkTrim) {
            std::size_t skip = 0;
            while (skip < buf_.size() && (buf_[skip] == '\n' || buf_[skip] == '\r')) {
                ++skip;
            }
            if (skip > 0U) {
                buf_.erase(0, skip);
            }
            if (buf_.empty() && !final_flush) {
                break;
            }
            mode_ = Mode::kContent;
            continue;
        }

        if (mode_ == Mode::kContent) {
            constexpr std::string_view kToolOpen = "<tool_call>";
            constexpr std::string_view kThinkOpen = "<think>";

            const std::size_t tool_pos = buf_.find(kToolOpen);
            const std::size_t think_pos = buf_.find(kThinkOpen);
            std::size_t stop_pos = std::string::npos;
            for (const auto& s : stop_seqs_) {
                const std::size_t p = buf_.find(s);
                if (p != std::string::npos && (stop_pos == std::string::npos || p < stop_pos)) {
                    stop_pos = p;
                }
            }

            std::size_t earliest = std::string::npos;
            int which = 0;  // 1=stop, 2=tool, 3=think
            if (stop_pos != std::string::npos) {
                earliest = stop_pos;
                which = 1;
            }
            if (tool_pos != std::string::npos && (earliest == std::string::npos || tool_pos < earliest)) {
                earliest = tool_pos;
                which = 2;
            }
            if (think_pos != std::string::npos &&
                (earliest == std::string::npos || think_pos < earliest)) {
                earliest = think_pos;
                which = 3;
            }

            if (which == 1) {
                const std::string chunk = buf_.substr(0, earliest);
                buf_.clear();
                (void)emit_content(chunk);
                stopped_by_seq_ = true;
                return false;
            }
            if (which == 2) {
                const std::string chunk = buf_.substr(0, earliest);
                buf_.erase(0, earliest + kToolOpen.size());
                if (!emit_content(chunk)) {
                    return false;
                }
                mode_ = Mode::kToolCall;
                continue;
            }
            if (which == 3) {
                const std::string chunk = buf_.substr(0, earliest);
                buf_.erase(0, earliest + kThinkOpen.size());
                if (!emit_content(chunk)) {
                    return false;
                }
                mode_ = Mode::kThinking;
                fresh_thinking_start_ = false;
                continue;
            }

            std::size_t hold = 0;
            if (!final_flush) {
                std::vector<std::string_view> delims = {kToolOpen, kThinkOpen};
                for (const auto& s : stop_seqs_) delims.emplace_back(s);
                hold = trailing_partial_prefix_len(buf_, delims);
            }
            const std::size_t emit_len = buf_.size() - hold;
            if (emit_len > 0U) {
                const std::string chunk = buf_.substr(0, emit_len);
                buf_.erase(0, emit_len);
                if (!emit_content(chunk)) {
                    return false;
                }
            }
            break;
        }

        if (mode_ == Mode::kToolCall) {
            constexpr std::string_view kToolClose = "</tool_call>";
            const std::size_t close_pos = buf_.find(kToolClose);
            if (close_pos != std::string::npos) {
                const std::string inner = buf_.substr(0, close_pos);
                buf_.erase(0, close_pos + kToolClose.size());
                ParsedToolCall tc;
                if (parse_qwen_tool_call_body(
                        inner, &tc, static_cast<uint32_t>(tool_calls_.size()), req_seq_)) {
                    if (!emit_tool_call(tc)) {
                        return false;
                    }
                }
                mode_ = Mode::kPostThinkTrim;
                continue;
            }
            if (final_flush) {
                ParsedToolCall tc;
                if (parse_qwen_tool_call_body(
                        buf_, &tc, static_cast<uint32_t>(tool_calls_.size()), req_seq_)) {
                    (void)emit_tool_call(tc);
                }
                buf_.clear();
            }
            break;
        }
    }
    return true;
}

std::string format_generation_log_line(const GenerationTimings& tm) {
    char buf[320];
    if (tm.draft_n > 0U) {
        std::snprintf(
            buf,
            sizeof(buf),
            "prompt %u tokens = %u reused + %u read in %.0f ms (%.1f tok/s), "
            "%u generated in %.0f ms (%.1f tok/s), drafts accepted %u of %u",
            tm.prompt_tokens_total,
            tm.cache_n,
            tm.prompt_n,
            tm.prompt_ms,
            tm.prompt_per_second(),
            tm.predicted_n,
            tm.predicted_ms,
            tm.predicted_per_second(),
            tm.draft_n_accepted,
            tm.draft_n);
    } else {
        std::snprintf(
            buf,
            sizeof(buf),
            "prompt %u tokens = %u reused + %u read in %.0f ms (%.1f tok/s), "
            "%u generated in %.0f ms (%.1f tok/s)",
            tm.prompt_tokens_total,
            tm.cache_n,
            tm.prompt_n,
            tm.prompt_ms,
            tm.prompt_per_second(),
            tm.predicted_n,
            tm.predicted_ms,
            tm.predicted_per_second());
    }
    return std::string(buf);
}

// ============================================================================
// 3. POSIX HTTP/1.1 + SSE Server Implementation
// ============================================================================

namespace {

struct RawHttpRequest {
    std::string method;
    std::string path;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool keep_alive = true;

    std::string header(std::string_view lower_key) const {
        for (const auto& kv : headers) {
            if (kv.first == lower_key) {
                return kv.second;
            }
        }
        return {};
    }
};

bool send_all_nosig(int fd, const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    std::size_t sent = 0;
#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif
    while (sent < len) {
        const ssize_t n = ::send(fd, p + sent, len - sent, kSendFlags);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

class InFlightGuard {
public:
    explicit InFlightGuard(std::atomic<uint32_t>& counter) noexcept : counter_(counter) {
        counter_.fetch_add(1U, std::memory_order_acq_rel);
    }
    ~InFlightGuard() noexcept { release(); }

    void release() noexcept {
        if (active_) {
            active_ = false;
            counter_.fetch_sub(1U, std::memory_order_acq_rel);
        }
    }

    InFlightGuard(const InFlightGuard&) = delete;
    InFlightGuard& operator=(const InFlightGuard&) = delete;

private:
    std::atomic<uint32_t>& counter_;
    bool active_ = true;
};

bool send_json_response(int fd,
                        int status_code,
                        std::string_view status_text,
                        std::string_view json_body,
                        bool keep_alive,
                        bool no_store = false) noexcept {
    char hdr[512];
    const int hlen = std::snprintf(
        hdr,
        sizeof(hdr),
        "HTTP/1.1 %d %.*s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "%s"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: %s\r\n\r\n",
        status_code,
        static_cast<int>(status_text.size()),
        status_text.data(),
        no_store ? "Cache-Control: no-store\r\n" : "",
        json_body.size(),
        keep_alive ? "keep-alive" : "close");
    if (hlen <= 0 || !send_all_nosig(fd, hdr, static_cast<std::size_t>(hlen))) {
        return false;
    }
    return json_body.empty() || send_all_nosig(fd, json_body.data(), json_body.size());
}

bool send_openai_error(int fd,
                       int status_code,
                       std::string_view status_text,
                       std::string_view err_msg,
                       std::string_view err_type,
                       bool keep_alive) {
    std::string body = "{\"error\":{\"message\":\"";
    json_escape_append(&body, err_msg);
    body.append("\",\"type\":\"");
    json_escape_append(&body, err_type);
    body.append("\",\"code\":");
    body.append(std::to_string(status_code));
    body.append("}}");
    return send_json_response(fd, status_code, status_text, body, keep_alive);
}

enum class HttpReadStatus : uint8_t {
    kOk = 0,
    kEof = 1,
    kPayloadTooLarge = 2,
    kBadRequest = 3,
    kHeaderTooLarge = 4,
};

bool parse_strict_u64_dec(std::string_view sv, uint64_t* out) noexcept {
    if (sv.empty()) {
        return false;
    }
    uint64_t val = 0ULL;
    for (char c : sv) {
        if (c < '0' || c > '9') {
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (val > (UINT64_MAX - d) / 10ULL) {
            return false;
        }
        val = val * 10ULL + d;
    }
    *out = val;
    return true;
}

bool parse_strict_u64_hex(std::string_view sv, uint64_t* out) noexcept {
    if (sv.empty()) {
        return false;
    }
    uint64_t val = 0ULL;
    for (char c : sv) {
        uint64_t d = 0ULL;
        if (c >= '0' && c <= '9') {
            d = static_cast<uint64_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            d = 10ULL + static_cast<uint64_t>(c - 'a');
        } else if (c >= 'A' && c <= 'F') {
            d = 10ULL + static_cast<uint64_t>(c - 'A');
        } else {
            return false;
        }
        if (val > (UINT64_MAX >> 4U)) {
            return false;
        }
        val = (val << 4U) | d;
    }
    *out = val;
    return true;
}

ssize_t recv_interruptible(int fd,
                           void* buf,
                           std::size_t len,
                           const std::atomic<bool>* running,
                           bool has_deadline,
                           std::chrono::steady_clock::time_point deadline) {
    while (true) {
        if (running != nullptr && !running->load(std::memory_order_acquire)) {
            return 0;
        }
        int poll_ms = 200;
        if (has_deadline) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                return 0;
            }
            const auto rem =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            poll_ms = static_cast<int>(std::min<int64_t>(200, std::max<int64_t>(1, rem)));
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, poll_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) {
            continue;
        }
        if (running != nullptr && !running->load(std::memory_order_acquire)) {
            return 0;
        }
        const ssize_t n = ::recv(fd, buf, len, 0);
        if (n < 0 && errno == EINTR) continue;
        return n;
    }
}

HttpReadStatus read_http_request(int fd,
                                 std::string* conn_buf,
                                 std::size_t max_body_bytes,
                                 RawHttpRequest* out,
                                 const std::atomic<bool>* running,
                                 uint32_t timeout_sec) {
    constexpr std::size_t kMaxHeaderBytes = 65536;
    constexpr std::size_t kMaxChunkLineBytes = 1024;
    constexpr std::size_t kMaxTrailerBytes = 65536;
    char tmp[16384];
    const bool has_deadline = (timeout_sec > 0U);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);

    std::size_t hdr_end = std::string::npos;
    while ((hdr_end = conn_buf->find("\r\n\r\n")) == std::string::npos) {
        if (conn_buf->size() > kMaxHeaderBytes) {
            return HttpReadStatus::kHeaderTooLarge;
        }
        const ssize_t n =
            recv_interruptible(fd, tmp, sizeof(tmp), running, has_deadline, deadline);
        if (n <= 0) {
            return HttpReadStatus::kEof;
        }
        conn_buf->append(tmp, static_cast<std::size_t>(n));
    }
    if (hdr_end > kMaxHeaderBytes) {
        return HttpReadStatus::kHeaderTooLarge;
    }

    const std::string hdr_block = conn_buf->substr(0, hdr_end);
    conn_buf->erase(0, hdr_end + 4U);

    *out = RawHttpRequest{};
    const std::size_t first_eol = hdr_block.find("\r\n");
    const std::string_view req_line =
        (first_eol == std::string::npos) ? std::string_view(hdr_block)
                                         : std::string_view(hdr_block).substr(0, first_eol);
    const std::size_t sp1 = req_line.find(' ');
    const std::size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1U)
                                                            : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
        return HttpReadStatus::kBadRequest;
    }
    out->method = std::string(req_line.substr(0, sp1));
    std::string_view raw_target = req_line.substr(sp1 + 1U, sp2 - (sp1 + 1U));
    const std::size_t qpos = raw_target.find('?');
    out->path = std::string((qpos == std::string_view::npos) ? raw_target
                                                             : raw_target.substr(0, qpos));
    const std::string_view http_ver = trim_ws(req_line.substr(sp2 + 1U));
    out->keep_alive = (http_ver != "HTTP/1.0");

    if (first_eol != std::string::npos) {
        std::size_t cur = first_eol + 2U;
        while (cur < hdr_block.size()) {
            const std::size_t eol = hdr_block.find("\r\n", cur);
            const std::string_view line =
                (eol == std::string::npos)
                    ? std::string_view(hdr_block).substr(cur)
                    : std::string_view(hdr_block).substr(cur, eol - cur);
            const std::size_t colon = line.find(':');
            if (colon == std::string_view::npos) {
                return HttpReadStatus::kBadRequest;
            }
            std::string k = to_lower_ascii(trim_ws(line.substr(0, colon)));
            if (k.empty()) {
                return HttpReadStatus::kBadRequest;
            }
            std::string v(trim_ws(line.substr(colon + 1U)));
            out->headers.emplace_back(std::move(k), std::move(v));
            if (eol == std::string::npos) break;
            cur = eol + 2U;
        }
    }

    const std::string conn_hdr = to_lower_ascii(out->header("connection"));
    if (conn_hdr.find("close") != std::string::npos) {
        out->keep_alive = false;
    } else if (conn_hdr.find("keep-alive") != std::string::npos) {
        out->keep_alive = true;
    }

    // Strict RFC 9112 Transfer-Encoding / Content-Length validation
    bool has_te = false;
    bool te_chunked = false;
    bool has_cl = false;
    uint64_t parsed_cl = 0ULL;
    for (const auto& kv : out->headers) {
        if (kv.first == "transfer-encoding") {
            if (has_te) {
                return HttpReadStatus::kBadRequest;
            }
            has_te = true;
            const std::string te_val = to_lower_ascii(trim_ws(kv.second));
            if (te_val != "chunked") {
                return HttpReadStatus::kBadRequest;
            }
            te_chunked = true;
        } else if (kv.first == "content-length") {
            std::string_view rem_sv(kv.second);
            if (rem_sv.empty()) {
                return HttpReadStatus::kBadRequest;
            }
            while (true) {
                const std::size_t comma = rem_sv.find(',');
                const std::string_view part =
                    trim_ws((comma == std::string_view::npos) ? rem_sv : rem_sv.substr(0, comma));
                uint64_t v = 0ULL;
                if (!parse_strict_u64_dec(part, &v)) {
                    return HttpReadStatus::kBadRequest;
                }
                if (has_cl && v != parsed_cl) {
                    return HttpReadStatus::kBadRequest;
                }
                parsed_cl = v;
                has_cl = true;
                if (comma == std::string_view::npos) break;
                rem_sv.remove_prefix(comma + 1U);
            }
        }
    }
    if (has_te && has_cl) {
        return HttpReadStatus::kBadRequest;
    }
    if (has_cl && parsed_cl > max_body_bytes) {
        return HttpReadStatus::kPayloadTooLarge;
    }

    const std::string expect_hdr = to_lower_ascii(out->header("expect"));
    if (expect_hdr.find("100-continue") != std::string::npos) {
        static constexpr char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all_nosig(fd, kContinue, sizeof(kContinue) - 1U)) {
            return HttpReadStatus::kEof;
        }
    }

    if (te_chunked) {
        // Full HTTP/1.1 chunked request body decoder (required for ai_gateway.py httpx proxy!)
        while (true) {
            std::size_t crlf = std::string::npos;
            while ((crlf = conn_buf->find("\r\n")) == std::string::npos) {
                if (conn_buf->size() > kMaxChunkLineBytes) {
                    return HttpReadStatus::kBadRequest;
                }
                const ssize_t n =
                    recv_interruptible(fd, tmp, sizeof(tmp), running, has_deadline, deadline);
                if (n <= 0) return HttpReadStatus::kEof;
                conn_buf->append(tmp, static_cast<std::size_t>(n));
            }
            if (crlf > kMaxChunkLineBytes) {
                return HttpReadStatus::kBadRequest;
            }
            std::string size_line = conn_buf->substr(0, crlf);
            conn_buf->erase(0, crlf + 2U);
            const std::size_t semi = size_line.find(';');
            std::string_view hex_sv =
                (semi != std::string::npos) ? std::string_view(size_line).substr(0, semi)
                                            : std::string_view(size_line);
            while (!hex_sv.empty() && (hex_sv.back() == ' ' || hex_sv.back() == '\t')) {
                hex_sv.remove_suffix(1U);
            }
            uint64_t chunk_sz = 0ULL;
            if (!parse_strict_u64_hex(hex_sv, &chunk_sz)) {
                return HttpReadStatus::kBadRequest;
            }
            if (chunk_sz > max_body_bytes || out->body.size() > max_body_bytes - chunk_sz) {
                return HttpReadStatus::kPayloadTooLarge;
            }
            if (chunk_sz == 0ULL) {
                // Consume final CRLF (or bounded optional chunk trailers ending with empty line)
                while (true) {
                    if (conn_buf->size() >= 2U && (*conn_buf)[0] == '\r' &&
                        (*conn_buf)[1] == '\n') {
                        conn_buf->erase(0, 2U);
                        break;
                    }
                    const std::size_t tr_end = conn_buf->find("\r\n\r\n");
                    if (tr_end != std::string::npos) {
                        if (tr_end > kMaxTrailerBytes) {
                            return HttpReadStatus::kHeaderTooLarge;
                        }
                        conn_buf->erase(0, tr_end + 4U);
                        break;
                    }
                    if (conn_buf->size() > kMaxTrailerBytes + 4U) {
                        return HttpReadStatus::kHeaderTooLarge;
                    }
                    const ssize_t n =
                        recv_interruptible(fd, tmp, sizeof(tmp), running, has_deadline, deadline);
                    if (n <= 0) return HttpReadStatus::kEof;
                    conn_buf->append(tmp, static_cast<std::size_t>(n));
                }
                return HttpReadStatus::kOk;
            }

            const std::size_t need = static_cast<std::size_t>(chunk_sz) + 2U;
            while (conn_buf->size() < need) {
                const ssize_t n =
                    recv_interruptible(fd, tmp, sizeof(tmp), running, has_deadline, deadline);
                if (n <= 0) return HttpReadStatus::kEof;
                conn_buf->append(tmp, static_cast<std::size_t>(n));
            }
            if ((*conn_buf)[static_cast<std::size_t>(chunk_sz)] != '\r' ||
                (*conn_buf)[static_cast<std::size_t>(chunk_sz) + 1U] != '\n') {
                return HttpReadStatus::kBadRequest;
            }
            out->body.append(conn_buf->data(), static_cast<std::size_t>(chunk_sz));
            conn_buf->erase(0, need);
        }
    }

    if (has_cl) {
        if (parsed_cl > max_body_bytes) {
            return HttpReadStatus::kPayloadTooLarge;
        }
        const auto need = static_cast<std::size_t>(parsed_cl);
        out->body.reserve(need);
        if (!conn_buf->empty()) {
            const std::size_t take = std::min(need, conn_buf->size());
            out->body.append(conn_buf->data(), take);
            conn_buf->erase(0, take);
        }
        while (out->body.size() < need) {
            const std::size_t rem = need - out->body.size();
            const ssize_t n = recv_interruptible(
                fd, tmp, std::min<std::size_t>(sizeof(tmp), rem), running, has_deadline, deadline);
            if (n <= 0) {
                return HttpReadStatus::kEof;
            }
            out->body.append(tmp, static_cast<std::size_t>(n));
        }
    }

    return HttpReadStatus::kOk;
}

bool normalize_reasoning_options(const JsonValue& root,
                                 ChatTemplateOptions* opts,
                                 std::string* resolved_effort,
                                 std::string* err_out) {
    std::string raw_eff = to_lower_ascii(trim_ws(root.get_string("reasoning_effort")));
    std::optional<bool> enable_think;
    // M10.3 [P0-1]: Align with official Qwen4 template default (strip cross-turn historical
    // <think> before last_user_idx while preserving intra-turn tool-call reasoning).
    bool preserve_think = false;

    if (const JsonValue* et = root.find("enable_thinking"); et != nullptr && et->is_bool()) {
        enable_think = et->bool_val;
    }
    if (const JsonValue* pt = root.find("preserve_thinking"); pt != nullptr && pt->is_bool()) {
        preserve_think = pt->bool_val;
    }
    if (const JsonValue* ctk = root.find("chat_template_kwargs");
        ctk != nullptr && ctk->is_object()) {
        if (const JsonValue* et = ctk->find("enable_thinking"); et != nullptr && et->is_bool()) {
            enable_think = et->bool_val;
        }
        if (const JsonValue* pt = ctk->find("preserve_thinking"); pt != nullptr && pt->is_bool()) {
            preserve_think = pt->bool_val;
        }
        if (raw_eff.empty()) {
            raw_eff = to_lower_ascii(trim_ws(ctk->get_string("reasoning_effort")));
        }
    }

    std::string mapped;
    if (raw_eff.empty()) {
        mapped.clear();
    } else if (raw_eff == "none" || raw_eff == "off") {
        mapped = "off";
    } else if (raw_eff == "low") {
        mapped = "low";
    } else if (raw_eff == "medium" || raw_eff == "high") {
        mapped = "high";
    } else if (raw_eff == "xhigh") {
        mapped = "xhigh";
    } else {
        return set_err(err_out, "Unsupported reasoning_effort: " + raw_eff);
    }

    if (enable_think.has_value()) {
        if (!*enable_think) {
            mapped = "off";
        } else if (mapped == "off") {
            mapped = "high";
        }
    } else if (mapped == "off") {
        enable_think = false;
    }

    opts->enable_thinking = enable_think;
    opts->reasoning_effort = mapped;
    opts->preserve_thinking = preserve_think;
    *resolved_effort = mapped.empty() ? "high" : mapped;
    return true;
}

uint64_t fnv1a_64_bytes(const uint8_t* data, std::size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string_view detect_image_magic_mime(const uint8_t* data, std::size_t len) noexcept {
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (len >= 8U && data[0] == 0x89U && data[1] == 0x50U && data[2] == 0x4EU &&
        data[3] == 0x47U && data[4] == 0x0DU && data[5] == 0x0AU && data[6] == 0x1AU &&
        data[7] == 0x0AU) {
        return "image/png";
    }
    // JPEG: FF D8 FF
    if (len >= 3U && data[0] == 0xFFU && data[1] == 0xD8U && data[2] == 0xFFU) {
        return "image/jpeg";
    }
    // WebP: RIFF....WEBP
    if (len >= 12U && data[0] == 0x52U && data[1] == 0x49U && data[2] == 0x46U &&
        data[3] == 0x46U && data[8] == 0x57U && data[9] == 0x45U && data[10] == 0x42U &&
        data[11] == 0x50U) {
        return "image/webp";
    }
    return {};
}

int base64_char_value(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return static_cast<int>(c - 'A');
    if (c >= 'a' && c <= 'z') return static_cast<int>(c - 'a') + 26;
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0') + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool decode_base64_strict(std::string_view b64,
                          std::size_t max_decoded_bytes,
                          std::vector<uint8_t>* out,
                          int* http_status_out,
                          std::string* err_out) {
    out->clear();
    // Upper bound estimate before full decode to fail fast on oversized images.
    std::size_t non_ws = 0U;
    for (char ch : b64) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        ++non_ws;
    }
    if (non_ws == 0U) {
        if (http_status_out) *http_status_out = 400;
        return set_err(err_out, "Empty base64 image payload");
    }
    if ((non_ws % 4U) != 0U) {
        if (http_status_out) *http_status_out = 400;
        return set_err(err_out, "Invalid base64 image payload length");
    }
    const std::size_t max_possible = (non_ws / 4U) * 3U;
    if (max_possible > max_decoded_bytes + 2U) {
        if (http_status_out) *http_status_out = 413;
        return set_err(err_out, "Encoded image exceeds single-image 16 MiB limit");
    }

    out->reserve(std::min(max_possible, max_decoded_bytes));
    int quad[4] = {0, 0, 0, 0};
    int qlen = 0;
    bool seen_pad = false;

    for (char ch : b64) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            continue;
        }
        if (ch == '=') {
            if (qlen < 2) {
                if (http_status_out) *http_status_out = 400;
                return set_err(err_out, "Malformed base64 padding in image_url");
            }
            quad[qlen++] = -2;
            seen_pad = true;
        } else {
            if (seen_pad) {
                if (http_status_out) *http_status_out = 400;
                return set_err(err_out, "Unexpected data after base64 padding in image_url");
            }
            const int v = base64_char_value(static_cast<unsigned char>(ch));
            if (v < 0) {
                if (http_status_out) *http_status_out = 400;
                return set_err(err_out, "Invalid character in base64 image_url");
            }
            quad[qlen++] = v;
        }

        if (qlen == 4) {
            if (quad[2] == -2 && quad[3] != -2) {
                if (http_status_out) *http_status_out = 400;
                return set_err(err_out, "Malformed base64 padding in image_url");
            }
            const std::size_t emit_n = (quad[2] == -2) ? 1U : ((quad[3] == -2) ? 2U : 3U);
            if (out->size() + emit_n > max_decoded_bytes) {
                if (http_status_out) *http_status_out = 413;
                return set_err(err_out, "Decoded image exceeds single-image 16 MiB limit");
            }
            const uint32_t b0 = static_cast<uint32_t>(quad[0]);
            const uint32_t b1 = static_cast<uint32_t>(quad[1]);
            out->push_back(static_cast<uint8_t>((b0 << 2U) | (b1 >> 4U)));
            if (emit_n >= 2U) {
                const uint32_t b2 = static_cast<uint32_t>(quad[2]);
                out->push_back(static_cast<uint8_t>(((b1 & 0x0FU) << 4U) | (b2 >> 2U)));
                if (emit_n == 3U) {
                    const uint32_t b3 = static_cast<uint32_t>(quad[3]);
                    out->push_back(static_cast<uint8_t>(((b2 & 0x03U) << 6U) | b3));
                }
            }
            qlen = 0;
        }
    }

    if (qlen != 0 || out->empty()) {
        if (http_status_out) *http_status_out = 400;
        return set_err(err_out, "Truncated or empty base64 image_url payload");
    }
    return true;
}

bool parse_data_image_url(std::string_view raw_url,
                          ChatImageInput* out_img,
                          int* http_status_out,
                          std::string* err_out) {
    // Trim surrounding ASCII whitespace
    while (!raw_url.empty() &&
           (raw_url.front() == ' ' || raw_url.front() == '\t' ||
            raw_url.front() == '\r' || raw_url.front() == '\n')) {
        raw_url.remove_prefix(1U);
    }
    while (!raw_url.empty() &&
           (raw_url.back() == ' ' || raw_url.back() == '\t' ||
            raw_url.back() == '\r' || raw_url.back() == '\n')) {
        raw_url.remove_suffix(1U);
    }
    if (raw_url.empty()) {
        if (http_status_out) *http_status_out = 400;
        return set_err(err_out, "Empty image_url.url");
    }

    const std::size_t comma = raw_url.find(',');
    if (comma == std::string_view::npos || comma < 12U || comma > 128U) {
        if (http_status_out) *http_status_out = 400;
        return set_err(
            err_out,
            "Unsupported image_url scheme: only data:image/(png|jpeg|jpg|webp);base64,... is allowed");
    }

    std::string header(raw_url.substr(0, comma));
    for (char& ch : header) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    std::string norm_mime;
    if (header == "data:image/png;base64") {
        norm_mime = "image/png";
    } else if (header == "data:image/jpeg;base64" || header == "data:image/jpg;base64") {
        norm_mime = "image/jpeg";
    } else if (header == "data:image/webp;base64") {
        norm_mime = "image/webp";
    } else {
        if (http_status_out) *http_status_out = 400;
        return set_err(
            err_out,
            "Unsupported image_url scheme or MIME type: only data:image/(png|jpeg|jpg|webp);base64,... is allowed");
    }

    const std::string_view b64_payload = raw_url.substr(comma + 1U);
    std::vector<uint8_t> raw_bytes;
    if (!decode_base64_strict(b64_payload, kHttpMaxSingleImageBytes, &raw_bytes, http_status_out, err_out)) {
        return false;
    }
    const std::string_view detected_mime =
        detect_image_magic_mime(raw_bytes.data(), raw_bytes.size());
    if (detected_mime.empty()) {
        if (http_status_out) *http_status_out = 400;
        return set_err(err_out, "Decoded image_url bytes do not match PNG, JPEG, or WebP magic header");
    }
    if (detected_mime != norm_mime) {
        if (http_status_out) *http_status_out = 400;
        return set_err(err_out, "Decoded image_url magic header (" + std::string(detected_mime) +
                                    ") does not match declared MIME type (" + norm_mime + ")");
    }

    out_img->mime_type = std::move(norm_mime);
    out_img->content_hash = fnv1a_64_bytes(raw_bytes.data(), raw_bytes.size());
    out_img->bytes = std::move(raw_bytes);
    return true;
}

bool parse_chat_completion_request(const JsonValue& root,
                                   const std::string& default_model,
                                   const Tokenizer* tokenizer,
                                   uint64_t seq_id,
                                   ChatGenerationRequest* out,
                                   int* http_status_out,
                                   std::string* err_out) {
    if (http_status_out != nullptr) {
        *http_status_out = 400;
    }
    if (!root.is_object()) {
        return set_err(err_out, "Request body must be a JSON object");
    }
    const JsonValue* msgs_v = root.find("messages");
    if (msgs_v == nullptr || !msgs_v->is_array() || msgs_v->arr_val.empty()) {
        return set_err(err_out, "Missing or empty 'messages' array");
    }

    ChatGenerationRequest req{};
    char id_buf[64];
    std::snprintf(id_buf,
                  sizeof(id_buf),
                  "chatcmpl-xcal-%llu-%llu",
                  static_cast<unsigned long long>(std::time(nullptr)),
                  static_cast<unsigned long long>(seq_id));
    req.request_id = id_buf;
    req.model = root.get_string("model", default_model);
    if (req.model.empty()) {
        req.model = default_model;
    }

    for (const auto& mv : msgs_v->arr_val) {
        if (!mv.is_object()) {
            return set_err(err_out, "Each item in 'messages' must be a JSON object");
        }
        ChatMessage m{};
        m.role = mv.get_string("role");
        if (m.role.empty()) {
            return set_err(err_out, "Message missing 'role'");
        }
        if (const JsonValue* cv = mv.find("content")) {
            if (cv->is_string()) {
                m.content = cv->str_val;
            } else if (cv->is_array()) {
                bool msg_has_image = false;
                std::vector<ChatContentPart> parts;
                parts.reserve(cv->arr_val.size());
                for (const auto& part : cv->arr_val) {
                    if (part.is_string()) {
                        m.content.append(part.str_val);
                        ChatContentPart cp{};
                        cp.is_image = false;
                        cp.text = part.str_val;
                        parts.push_back(std::move(cp));
                        continue;
                    }
                    if (!part.is_object()) {
                        return set_err(err_out, "Each content array item must be a string or object");
                    }
                    const std::string ptype = part.get_string("type", "text");
                    if (ptype == "text") {
                        const std::string txt = part.get_string("text");
                        m.content.append(txt);
                        ChatContentPart cp{};
                        cp.is_image = false;
                        cp.text = txt;
                        parts.push_back(std::move(cp));
                    } else if (ptype == "image_url") {
                        if (m.role != "user" && m.role != "system" && m.role != "developer") {
                            return set_err(err_out, "image_url parts are only allowed in user/system messages");
                        }
                        if (req.images.size() >= kHttpMaxImagesPerRequest) {
                            return set_err(err_out, "Too many images in a single request (max 8)");
                        }
                        const JsonValue* iu = part.find("image_url");
                        std::string url_str;
                        if (iu == nullptr) {
                            return set_err(err_out, "Missing image_url field in image_url content part");
                        } else if (iu->is_string()) {
                            url_str = iu->str_val;
                        } else if (iu->is_object()) {
                            const JsonValue* uv = iu->find("url");
                            if (uv == nullptr || !uv->is_string()) {
                                return set_err(err_out, "Missing string image_url.url field");
                            }
                            url_str = uv->str_val;
                        } else {
                            return set_err(err_out, "image_url must be a string or object with url");
                        }

                        ChatImageInput img_in{};
                        if (!parse_data_image_url(url_str, &img_in, http_status_out, err_out)) {
                            return false;
                        }
                        const uint32_t img_idx = static_cast<uint32_t>(req.images.size());
                        req.images.push_back(std::move(img_in));
                        ChatContentPart cp{};
                        cp.is_image = true;
                        cp.image_index = img_idx;
                        parts.push_back(std::move(cp));
                        msg_has_image = true;
                    } else {
                        return set_err(err_out, "Unsupported content part type: " + ptype);
                    }
                }
                if (msg_has_image) {
                    m.content_parts = std::move(parts);
                }
            } else if (!cv->is_null()) {
                return set_err(err_out, "Message content must be a string, array, or null");
            }
        }
        m.reasoning_content = mv.get_string("reasoning_content");
        m.tool_call_id = mv.get_string("tool_call_id");

        if (const JsonValue* tcs = mv.find("tool_calls"); tcs != nullptr && tcs->is_array()) {
            for (const auto& tcv : tcs->arr_val) {
                if (!tcv.is_object()) continue;
                ToolCallSpec spec{};
                spec.id = tcv.get_string("id");
                if (const JsonValue* fn = tcv.find("function"); fn != nullptr && fn->is_object()) {
                    spec.name = fn->get_string("name");
                    if (const JsonValue* av = fn->find("arguments")) {
                        JsonValue parsed_args;
                        if (av->is_string() && parse_json(av->str_val, &parsed_args, nullptr) &&
                            parsed_args.is_object()) {
                            for (std::size_t k = 0; k < parsed_args.obj_keys.size(); ++k) {
                                ToolCallParam p{};
                                p.name = parsed_args.obj_keys[k];
                                p.is_json_literal = !parsed_args.obj_vals[k].is_string();
                                p.value = parsed_args.obj_vals[k].is_string()
                                              ? parsed_args.obj_vals[k].str_val
                                              : serialize_json(parsed_args.obj_vals[k]);
                                spec.arguments.push_back(std::move(p));
                            }
                        } else if (av->is_object()) {
                            for (std::size_t k = 0; k < av->obj_keys.size(); ++k) {
                                ToolCallParam p{};
                                p.name = av->obj_keys[k];
                                p.is_json_literal = !av->obj_vals[k].is_string();
                                p.value = av->obj_vals[k].is_string()
                                              ? av->obj_vals[k].str_val
                                              : serialize_json(av->obj_vals[k]);
                                spec.arguments.push_back(std::move(p));
                            }
                        }
                    }
                }
                if (!spec.name.empty()) {
                    m.tool_calls.push_back(std::move(spec));
                }
            }
        }
        req.messages.push_back(std::move(m));
    }

    if (const JsonValue* tools_v = root.find("tools"); tools_v != nullptr && tools_v->is_array()) {
        for (const auto& tv : tools_v->arr_val) {
            req.template_opts.tools_json.push_back(serialize_json(tv));
        }
    }

    if (!normalize_reasoning_options(
            root, &req.template_opts, &req.resolved_reasoning_effort, err_out)) {
        return false;
    }

    const int32_t vocab_limit =
        (tokenizer != nullptr && tokenizer->is_initialized() && tokenizer->vocab_size() > 0U)
            ? static_cast<int32_t>(tokenizer->vocab_size())
            : static_cast<int32_t>(kVocabSize);

    const JsonValue* max_tok_v = root.find("max_tokens");
    if (max_tok_v == nullptr || max_tok_v->is_null()) {
        max_tok_v = root.find("max_completion_tokens");
    }
    if (max_tok_v == nullptr || max_tok_v->is_null()) {
        max_tok_v = root.find("n_predict");
    }
    if (max_tok_v != nullptr && !max_tok_v->is_null()) {
        if (!json_to_int32_strict(*max_tok_v, 0, std::numeric_limits<int32_t>::max(), &req.max_tokens)) {
            return set_err(err_out, "Invalid max_tokens (must be a non-negative 32-bit integer)");
        }
    }

    bool has_temp = false;
    bool has_top_p = false;
    bool has_top_k = false;
    bool has_presence_penalty = false;
    if (!json_get_finite_number_strict(root, "temperature", 0.0, &req.temperature, err_out, &has_temp) ||
        !json_get_finite_number_strict(root, "top_p", 1.0, &req.top_p, err_out, &has_top_p) ||
        !json_get_finite_number_strict(root, "min_p", 0.0, &req.min_p, err_out) ||
        !json_get_finite_number_strict(root, "repeat_penalty", 1.0, &req.repeat_penalty, err_out) ||
        !json_get_finite_number_strict(root, "presence_penalty", 0.0, &req.presence_penalty, err_out, &has_presence_penalty) ||
        !json_get_finite_number_strict(root, "frequency_penalty", 0.0, &req.frequency_penalty, err_out)) {
        return false;
    }
    if (const JsonValue* tkv = root.find("top_k"); tkv != nullptr && !tkv->is_null()) {
        if (!json_to_int32_strict(*tkv, 0, std::numeric_limits<int32_t>::max(), &req.top_k)) {
            return set_err(err_out, "Invalid top_k (must be a non-negative 32-bit integer)");
        }
        has_top_k = true;
    }

    // M10.3 [P0-2]: In thinking mode, omitting `temperature` applies Qwen4 official
    // thinking sampling defaults (filling only fields omitted by the client) to prevent
    // pure-greedy self-reinforcing loops, while explicit `"temperature": 0` stays strictly greedy.
    if (!has_temp && !req.resolved_reasoning_effort.empty() &&
        req.resolved_reasoning_effort != "off") {
        req.temperature = 0.6;
        if (!has_top_p) req.top_p = 0.95;
        if (!has_top_k) req.top_k = 20;
        if (!has_presence_penalty) req.presence_penalty = 0.5;
    }
    if (const JsonValue* sv = root.find("seed"); sv != nullptr && !sv->is_null()) {
        int64_t seed_val = 0;
        if (!json_to_int64_strict(*sv,
                                  std::numeric_limits<int64_t>::min(),
                                  std::numeric_limits<int64_t>::max(),
                                  &seed_val)) {
            return set_err(err_out, "Invalid seed (must be a 64-bit integer)");
        }
        req.seed = seed_val;
    }

    if (const JsonValue* st = root.find("stop")) {
        if (st->is_string() && !st->str_val.empty()) {
            req.stop_sequences.push_back(st->str_val);
        } else if (st->is_array()) {
            for (const auto& item : st->arr_val) {
                if (item.is_string() && !item.str_val.empty()) {
                    req.stop_sequences.push_back(item.str_val);
                }
            }
        }
    }
    if (const JsonValue* stids = root.find("stop_token_ids");
        stids != nullptr && !stids->is_null()) {
        if (!stids->is_array()) {
            return set_err(err_out, "stop_token_ids must be an array of token IDs");
        }
        for (const auto& item : stids->arr_val) {
            int32_t tid = 0;
            if (!json_to_int32_strict(item, 0, vocab_limit - 1, &tid)) {
                return set_err(err_out, "Invalid or out-of-range token ID in stop_token_ids");
            }
            req.stop_token_ids.push_back(tid);
        }
    }

    req.stream = root.get_bool("stream", false);
    req.include_usage = true;
    if (const JsonValue* so = root.find("stream_options"); so != nullptr && so->is_object()) {
        req.include_usage = so->get_bool("include_usage", true);
    }

    if (tokenizer != nullptr && tokenizer->is_initialized()) {
        if (req.images.empty()) {
            if (!tokenizer->encode_chat(req.messages, &req.prompt_tokens, req.template_opts, err_out)) {
                return false;
            }
        } else {
            if (!tokenizer->encode_chat_multimodal(req.messages,
                                                   &req.multimodal_text_chunks,
                                                   &req.multimodal_image_order,
                                                   req.template_opts,
                                                   err_out)) {
                return false;
            }
        }
    }

    *out = std::move(req);
    return true;
}

void normalize_timings(GenerationTimings* tm, std::size_t fallback_prompt_tokens) noexcept {
    if (tm->prompt_tokens_total == 0U && tm->prompt_n == 0U && tm->cache_n == 0U) {
        tm->prompt_n = static_cast<uint32_t>(fallback_prompt_tokens);
        tm->prompt_tokens_total = tm->prompt_n;
    } else if (tm->prompt_tokens_total == 0U) {
        tm->prompt_tokens_total = tm->prompt_n + tm->cache_n;
    } else if (tm->prompt_n == 0U && tm->prompt_tokens_total >= tm->cache_n) {
        tm->prompt_n = tm->prompt_tokens_total - tm->cache_n;
    } else if (tm->prompt_n + tm->cache_n != tm->prompt_tokens_total) {
        tm->prompt_tokens_total = tm->prompt_n + tm->cache_n;
    }
}

void append_usage_and_timings_json(std::string* out, const GenerationTimings& tm) {
    char buf[640];
    const double pf_per_tok =
        (tm.prompt_n > 0U) ? (tm.prompt_ms / static_cast<double>(tm.prompt_n)) : 0.0;
    const double dec_per_tok =
        (tm.predicted_n > 0U) ? (tm.predicted_ms / static_cast<double>(tm.predicted_n)) : 0.0;
    std::snprintf(
        buf,
        sizeof(buf),
        "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
        "\"timings\":{\"cache_n\":%u,\"prompt_n\":%u,\"prompt_ms\":%.3f,"
        "\"prompt_per_token_ms\":%.4f,\"prompt_per_second\":%.2f,"
        "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_token_ms\":%.4f,"
        "\"predicted_per_second\":%.2f,\"draft_n\":%u,\"draft_n_accepted\":%u}",
        tm.prompt_tokens_total,
        tm.predicted_n,
        tm.prompt_tokens_total + tm.predicted_n,
        tm.cache_n,
        tm.cache_n,
        tm.prompt_n,
        tm.prompt_ms,
        pf_per_tok,
        tm.prompt_per_second(),
        tm.predicted_n,
        tm.predicted_ms,
        dec_per_tok,
        tm.predicted_per_second(),
        tm.draft_n,
        tm.draft_n_accepted);
    out->append(buf);
}

}  // namespace

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::start(const HttpServerConfig& cfg,
                       InferenceBackend* backend,
                       const Tokenizer* tokenizer,
                       bool initial_ready,
                       std::string* err_out) {
    stop();
    if (backend == nullptr) {
        return set_err(err_out, "HttpServer requires a non-null InferenceBackend");
    }

    (void)::signal(SIGPIPE, SIG_IGN);
    cfg_ = cfg;
    backend_ = backend;
    tokenizer_ = tokenizer;

    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return set_err(err_out, "socket(AF_INET, SOCK_STREAM) failed");
    }

    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return set_err(err_out, "Invalid IPv4 host address: " + cfg_.host);
    }

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const std::string msg = "bind(" + cfg_.host + ":" + std::to_string(cfg_.port) +
                                ") failed: " + std::strerror(errno);
        ::close(fd);
        return set_err(err_out, msg);
    }
    if (::listen(fd, 64) != 0) {
        ::close(fd);
        return set_err(err_out, "listen() failed");
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    } else {
        bound_port_ = cfg_.port;
    }

    listen_fd_.store(fd, std::memory_order_release);
    busy_.store(false, std::memory_order_release);
    in_flight_.store(0U, std::memory_order_release);
    ready_.store(initial_ready, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    try {
        accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    } catch (const std::system_error& e) {
        running_.store(false, std::memory_order_release);
        const int close_fd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
        if (close_fd >= 0) {
            ::close(close_fd);
        }
        bound_port_ = 0;
        return set_err(err_out, std::string("Failed to spawn accept thread: ") + e.what());
    }
    return true;
}

void HttpServer::reap_finished_workers() noexcept {
    std::vector<std::unique_ptr<ConnWorker>> done;
    {
        std::lock_guard<std::mutex> lk(conn_threads_mu_);
        auto it = conn_workers_.begin();
        while (it != conn_workers_.end()) {
            if ((*it)->finished.load(std::memory_order_acquire)) {
                done.push_back(std::move(*it));
                it = conn_workers_.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& w : done) {
        if (w->th.joinable()) {
            w->th.join();
        }
    }
}

void HttpServer::stop() noexcept {
    running_.store(false, std::memory_order_release);
    const int lfd = listen_fd_.load(std::memory_order_acquire);
    if (lfd >= 0) {
        (void)::shutdown(lfd, SHUT_RDWR);
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    const int close_lfd = listen_fd_.exchange(-1, std::memory_order_acq_rel);
    if (close_lfd >= 0) {
        ::close(close_lfd);
    }
    std::vector<std::unique_ptr<ConnWorker>> to_join;
    {
        std::lock_guard<std::mutex> lk(conn_threads_mu_);
        for (auto& w : conn_workers_) {
            if (w != nullptr && w->fd >= 0) {
                (void)::shutdown(w->fd, SHUT_RDWR);
            }
        }
        to_join.swap(conn_workers_);
    }
    for (auto& w : to_join) {
        if (w != nullptr && w->th.joinable()) {
            w->th.join();
        }
    }
    busy_.store(false, std::memory_order_release);
    in_flight_.store(0U, std::memory_order_release);
    bound_port_ = 0;
}

void HttpServer::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        const int lfd = listen_fd_.load(std::memory_order_acquire);
        if (lfd < 0) {
            break;
        }
        pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 100);
        if (pr <= 0) {
            reap_finished_workers();
            continue;
        }
        if (!running_.load(std::memory_order_acquire)) {
            break;
        }
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        const int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (!running_.load(std::memory_order_acquire)) break;
            continue;
        }

        int one = 1;
        (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        (void)::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        if (cfg_.socket_timeout_sec > 0U) {
            timeval tv{};
            tv.tv_sec = static_cast<long>(cfg_.socket_timeout_sec);
            tv.tv_usec = 0;
            (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        }

        reap_finished_workers();
        const std::size_t max_conns =
            std::max<std::size_t>(1U, static_cast<std::size_t>(cfg_.max_concurrent_connections));
        bool rejected = false;
        {
            std::lock_guard<std::mutex> lk(conn_threads_mu_);
            if (conn_workers_.size() >= max_conns) {
                rejected = true;
            } else {
                bool pushed = false;
                try {
                    if (conn_workers_.capacity() < max_conns) {
                        conn_workers_.reserve(max_conns);
                    }
                    auto w = std::make_unique<ConnWorker>();
                    w->fd = cfd;
                    ConnWorker* raw_w = w.get();
                    conn_workers_.push_back(std::move(w));
                    pushed = true;
                    raw_w->th = std::thread(&HttpServer::handle_connection_entry, this, raw_w);
                } catch (...) {
                    if (pushed) {
                        conn_workers_.pop_back();
                    }
                    rejected = true;
                }
            }
        }
        if (rejected) {
            timeval short_tv{};
            short_tv.tv_sec = 1;
            short_tv.tv_usec = 0;
            (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &short_tv, sizeof(short_tv));
            (void)send_openai_error(cfd,
                                    503,
                                    "Service Unavailable",
                                    "Server concurrent connection limit reached",
                                    "server_error",
                                    false);
            (void)::shutdown(cfd, SHUT_RDWR);
            ::close(cfd);
        }
    }
}

void HttpServer::handle_connection_entry(ConnWorker* worker) {
    const int client_fd = worker->fd;
    handle_connection(client_fd);
    {
        std::lock_guard<std::mutex> lk(conn_threads_mu_);
        worker->fd = -1;
    }
    ::close(client_fd);
    worker->finished.store(true, std::memory_order_release);
}

void HttpServer::handle_connection(int client_fd) {
    std::string conn_buf;
    conn_buf.reserve(8192);

    while (running_.load(std::memory_order_acquire)) {
        RawHttpRequest raw_req;
        const HttpReadStatus st =
            read_http_request(client_fd, &conn_buf, cfg_.max_body_bytes, &raw_req, &running_, cfg_.socket_timeout_sec);
        if (st == HttpReadStatus::kEof) {
            break;
        }
        if (st == HttpReadStatus::kPayloadTooLarge) {
            (void)send_openai_error(client_fd,
                                    413,
                                    "Payload Too Large",
                                    "Request body exceeds max_body_bytes limit",
                                    "invalid_request_error",
                                    false);
            break;
        }
        if (st == HttpReadStatus::kHeaderTooLarge) {
            (void)send_openai_error(client_fd,
                                    431,
                                    "Request Header Fields Too Large",
                                    "HTTP header or chunk trailer exceeds size limit",
                                    "invalid_request_error",
                                    false);
            break;
        }
        if (st != HttpReadStatus::kOk) {
            (void)send_openai_error(client_fd,
                                    400,
                                    "Bad Request",
                                    "Malformed HTTP/1.1 request",
                                    "invalid_request_error",
                                    false);
            break;
        }

        const bool keep_alive = raw_req.keep_alive;

        if (raw_req.method == "OPTIONS") {
            static constexpr char kCorsResp[] =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key\r\n"
                "Content-Length: 0\r\n"
                "Connection: keep-alive\r\n\r\n";
            if (!send_all_nosig(client_fd, kCorsResp, sizeof(kCorsResp) - 1U)) break;
            if (!keep_alive) break;
            continue;
        }

        // Optional API key verification (bypassed for /health)
        if (!cfg_.api_key.empty() && raw_req.path != "/health") {
            std::string tok;
            const std::string auth = raw_req.header("authorization");
            if (auth.size() > 7U && to_lower_ascii(std::string_view(auth).substr(0, 7U)) == "bearer ") {
                tok = std::string(trim_ws(std::string_view(auth).substr(7U)));
            } else {
                tok = raw_req.header("x-api-key");
                if (tok.empty()) tok = raw_req.header("api-key");
            }
            auto constant_time_eq = [](std::string_view a, std::string_view b) noexcept -> bool {
                const std::size_t max_len = std::max(a.size(), b.size());
                volatile std::size_t diff = a.size() ^ b.size();
                for (std::size_t i = 0; i < max_len; ++i) {
                    const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0U;
                    const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0U;
                    diff = static_cast<std::size_t>(diff) | static_cast<std::size_t>(ca ^ cb);
                }
                return diff == 0U;
            };
            if (!constant_time_eq(tok, cfg_.api_key)) {
                (void)send_openai_error(client_fd,
                                        401,
                                        "Unauthorized",
                                        "Invalid API key",
                                        "authentication_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }
        }

        if (raw_req.method == "GET" && raw_req.path == "/health") {
            if (is_ready()) {
                if (!send_json_response(client_fd, 200, "OK", "{\"status\":\"ok\"}", keep_alive)) {
                    break;
                }
            } else {
                if (!send_json_response(client_fd,
                                        503,
                                        "Service Unavailable",
                                        "{\"status\":\"loading\"}",
                                        keep_alive)) {
                    break;
                }
            }
            if (!keep_alive) break;
            continue;
        }

        if (raw_req.method == "GET" &&
            (raw_req.path == "/v1/status" || raw_req.path == "/status")) {
            const bool loaded = is_ready();
            const uint32_t inflight = in_flight();
            const bool processing = (inflight > 0U) || is_busy();
            std::string body;
            body.reserve(160U + cfg_.model_id.size() + cfg_.owned_by.size());
            body.append("{\"loaded\":");
            body.append(loaded ? "true" : "false");
            body.append(",\"model\":\"");
            json_escape_append(&body, cfg_.model_id);
            body.append("\",\"owned_by\":\"");
            json_escape_append(&body, cfg_.owned_by);
            body.append("\",\"activity\":{\"in_flight\":");
            body.append(std::to_string(inflight));
            body.append(",\"is_processing\":");
            body.append(processing ? "true" : "false");
            body.append("}}");
            if (!send_json_response(client_fd, 200, "OK", body, keep_alive, /*no_store=*/true)) {
                break;
            }
            if (!keep_alive) break;
            continue;
        }

        if (raw_req.method == "GET" &&
            (raw_req.path == "/v1/models" || raw_req.path == "/models")) {
            if (!is_ready()) {
                (void)send_openai_error(client_fd,
                                        503,
                                        "Service Unavailable",
                                        "Model is still loading",
                                        "unavailable_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"";
            json_escape_append(&body, cfg_.model_id);
            body.append("\",\"object\":\"model\",\"created\":1765584000,\"owned_by\":\"");
            json_escape_append(&body, cfg_.owned_by);
            body.append("\",\"status\":{\"value\":\"loaded\"}}]}");
            if (!send_json_response(client_fd, 200, "OK", body, keep_alive)) break;
            if (!keep_alive) break;
            continue;
        }

        if (raw_req.method == "GET" && raw_req.path == "/slots") {
            const std::string body =
                std::string("[{\"id\":0,\"is_processing\":") +
                (is_busy() ? "true" : "false") +
                ",\"n_ctx\":" + std::to_string(cfg_.n_ctx) + "}]";
            if (!send_json_response(client_fd, 200, "OK", body, keep_alive)) break;
            if (!keep_alive) break;
            continue;
        }

        if (raw_req.method == "GET" && raw_req.path == "/props") {
            std::string body = "{\"total_slots\":1,\"default_generation_settings\":{\"n_ctx\":";
            body.append(std::to_string(cfg_.n_ctx));
            body.append("},\"model_alias\":\"");
            json_escape_append(&body, cfg_.model_id);
            body.append("\"}");
            if (!send_json_response(client_fd, 200, "OK", body, keep_alive)) break;
            if (!keep_alive) break;
            continue;
        }

        if (raw_req.method == "POST" &&
            (raw_req.path == "/cache/flush" || raw_req.path == "/v1/cache/flush")) {
            std::lock_guard<std::mutex> infer_lk(infer_mu_);
            std::string info_json;
            std::string ferr;
            if (!backend_->flush_session_cache(&info_json, &ferr)) {
                (void)send_openai_error(
                    client_fd, 500, "Internal Server Error", ferr, "server_error", keep_alive);
            } else {
                (void)send_json_response(client_fd, 200, "OK", info_json, keep_alive);
            }
            if (!keep_alive) break;
            continue;
        }

        if (raw_req.method == "POST" &&
            (raw_req.path == "/v1/chat/completions" || raw_req.path == "/chat/completions")) {
            if (!is_ready()) {
                (void)send_openai_error(client_fd,
                                        503,
                                        "Service Unavailable",
                                        "Model is still loading",
                                        "unavailable_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }

            JsonValue root;
            std::string jerr;
            if (!parse_json(raw_req.body, &root, &jerr)) {
                (void)send_openai_error(client_fd,
                                        400,
                                        "Bad Request",
                                        "Invalid JSON: " + jerr,
                                        "invalid_request_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }

            const uint64_t seq = req_seq_.fetch_add(1U, std::memory_order_relaxed) + 1U;
            ChatGenerationRequest chat_req;
            int req_err_status = 400;
            if (!parse_chat_completion_request(
                    root, cfg_.model_id, tokenizer_, seq, &chat_req, &req_err_status, &jerr)) {
                const char* status_text =
                    (req_err_status == 413) ? "Payload Too Large" : "Bad Request";
                (void)send_openai_error(
                    client_fd, req_err_status, status_text, jerr, "invalid_request_error", keep_alive);
                if (!keep_alive) break;
                continue;
            }

            // Free multi-MB parsed DOM & raw body immediately before image validation & GPU inference!
            root = JsonValue{};
            raw_req.body.clear();
            raw_req.body.shrink_to_fit();

            // Pre-validate multimodal vision availability & image decoding BEFORE sending 200/SSE headers!
            if (!chat_req.images.empty()) {
                int val_status = 400;
                std::string val_err;
                if (!backend_->validate_multimodal_images(chat_req, &val_status, &val_err)) {
                    const char* status_text =
                        (val_status == 413) ? "Payload Too Large" : "Bad Request";
                    (void)send_openai_error(client_fd,
                                            val_status,
                                            status_text,
                                            val_err.empty() ? "Invalid multimodal image input" : val_err,
                                            "invalid_request_error",
                                            keep_alive);
                    if (!keep_alive) break;
                    continue;
                }
            }

            if (cfg_.n_ctx > 0U && chat_req.prompt_tokens.size() >= cfg_.n_ctx) {
                (void)send_openai_error(
                    client_fd,
                    400,
                    "Bad Request",
                    "Prompt token count (" + std::to_string(chat_req.prompt_tokens.size()) +
                        ") exceeds context limit (" + std::to_string(cfg_.n_ctx) + ")",
                    "invalid_request_error",
                    keep_alive);
                if (!keep_alive) break;
                continue;
            }

            InFlightGuard in_flight_guard(in_flight_);
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            const bool init_thinking = (chat_req.resolved_reasoning_effort != "off");

            if (chat_req.stream) {
                static constexpr char kSseHdr[] =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                if (!send_all_nosig(client_fd, kSseHdr, sizeof(kSseHdr) - 1U)) {
                    break;
                }

                auto send_sse_event = [&](std::string_view delta_inner_json,
                                          std::string_view finish_reason_json,
                                          const GenerationTimings* tm_opt) -> bool {
                    std::string ev = "data: {\"id\":\"";
                    json_escape_append(&ev, chat_req.request_id);
                    ev.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    ev.append(std::to_string(created_ts));
                    ev.append(",\"model\":\"");
                    json_escape_append(&ev, chat_req.model);
                    if (tm_opt != nullptr && delta_inner_json.empty() &&
                        finish_reason_json.empty()) {
                        ev.append("\",\"choices\":[],");
                        append_usage_and_timings_json(&ev, *tm_opt);
                        ev.append("}\n\n");
                    } else {
                        ev.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                        ev.append(delta_inner_json);
                        ev.append("},\"finish_reason\":");
                        ev.append(finish_reason_json.empty() ? "null" : finish_reason_json);
                        ev.append("}]}");
                        ev.append("\n\n");
                    }
                    return send_all_nosig(client_fd, ev.data(), ev.size());
                };

                if (!send_sse_event("\"role\":\"assistant\"", "", nullptr)) {
                    break;
                }

                uint32_t streamed_tc_idx = 0;
                ChatOutputStreamMachine machine;
                machine.reset(
                    init_thinking,
                    chat_req.stop_sequences,
                    [&](std::string_view r_delta,
                        std::string_view c_delta,
                        const ParsedToolCall* tc) -> bool {
                        if (!r_delta.empty()) {
                            std::string d = "\"reasoning_content\":\"";
                            json_escape_append(&d, r_delta);
                            d.push_back('"');
                            if (!send_sse_event(d, "", nullptr)) return false;
                        }
                        if (!c_delta.empty()) {
                            std::string d = "\"content\":\"";
                            json_escape_append(&d, c_delta);
                            d.push_back('"');
                            if (!send_sse_event(d, "", nullptr)) return false;
                        }
                        if (tc != nullptr) {
                            std::string d = "\"tool_calls\":[{\"index\":";
                            d.append(std::to_string(streamed_tc_idx++));
                            d.append(",\"id\":\"");
                            json_escape_append(&d, tc->id);
                            d.append("\",\"type\":\"function\",\"function\":{\"name\":\"");
                            json_escape_append(&d, tc->name);
                            d.append("\",\"arguments\":\"");
                            json_escape_append(&d, tc->arguments_json);
                            d.append("\"}}]");
                            if (!send_sse_event(d, "", nullptr)) return false;
                        }
                        return true;
                    },
                    seq);

                StreamingDetokenizer detok =
                    (tokenizer_ != nullptr)
                        ? tokenizer_->make_stream_decoder(/*skip_special_tokens=*/true)
                        : StreamingDetokenizer{};
                StreamEmitSink sink;
                sink.on_token_id = [&](int32_t tid) -> bool {
                    return machine.push_token(tid, tokenizer_, &detok, chat_req.stop_token_ids);
                };
                sink.on_text_piece = [&](std::string_view piece) -> bool {
                    return machine.push_text(piece);
                };

                GenerationTimings timings{};
                std::string gen_err;
                bool gen_ok = false;
                {
                    std::lock_guard<std::mutex> infer_lk(infer_mu_);
                    busy_.store(true, std::memory_order_release);
                    gen_ok = backend_->generate(chat_req, sink, &timings, &gen_err);
                    busy_.store(false, std::memory_order_release);
                }

                if (gen_ok) {
                    if (tokenizer_ != nullptr && detok.has_pending_bytes()) {
                        (void)machine.push_text(detok.flush());
                    }
                    (void)machine.finish();
                }

                if (!gen_ok) {
                    in_flight_guard.release();
                    if (!machine.client_aborted()) {
                        const std::string err_msg =
                            gen_err.empty() ? "Generation failed" : gen_err;
                        std::fprintf(stderr,
                                     "[xcal-server] ERROR stream generate failed "
                                     "(endpoint=/v1/chat/completions req=%s): %s\n",
                                     chat_req.request_id.c_str(),
                                     err_msg.c_str());
                        std::string err_ev = "data: {\"error\":{\"message\":\"";
                        json_escape_append(&err_ev, err_msg);
                        err_ev.append(
                            "\",\"type\":\"server_error\",\"code\":\"generation_failed\"}}\n\n");
                        (void)send_all_nosig(client_fd, err_ev.data(), err_ev.size());
                    }
                } else if (!machine.client_aborted()) {
                    normalize_timings(&timings, chat_req.prompt_tokens.size());
                    const char* fin = "\"stop\"";
                    if (!machine.tool_calls().empty()) {
                        fin = "\"tool_calls\"";
                    } else if (timings.hit_max_tokens && !machine.stopped_by_eog() &&
                               !machine.stopped_by_sequence()) {
                        fin = "\"length\"";
                    }
                    (void)send_sse_event("", fin, nullptr);
                    (void)send_sse_event("", "", &timings);
                    in_flight_guard.release();
                    static constexpr char kDone[] = "data: [DONE]\n\n";
                    (void)send_all_nosig(client_fd, kDone, sizeof(kDone) - 1U);
                    if (cfg_.log_requests_stderr) {
                        const std::string line = format_generation_log_line(timings);
                        std::fprintf(stderr, "[xcal-server] %s\n", line.c_str());
                    }
                }
                completed_reqs_.fetch_add(1U, std::memory_order_relaxed);
                (void)::shutdown(client_fd, SHUT_WR);
                break;  // SSE uses Connection: close for crisp framing across proxies
            }

            // Non-streaming (stream: false)
            ChatOutputStreamMachine machine;
            machine.reset(init_thinking, chat_req.stop_sequences, nullptr, seq);
            StreamingDetokenizer detok =
                (tokenizer_ != nullptr)
                    ? tokenizer_->make_stream_decoder(/*skip_special_tokens=*/true)
                    : StreamingDetokenizer{};
            StreamEmitSink sink;
            sink.on_token_id = [&](int32_t tid) -> bool {
                if (!running_.load(std::memory_order_acquire)) return false;
                return machine.push_token(tid, tokenizer_, &detok, chat_req.stop_token_ids);
            };
            sink.on_text_piece = [&](std::string_view piece) -> bool {
                if (!running_.load(std::memory_order_acquire)) return false;
                return machine.push_text(piece);
            };

            GenerationTimings timings{};
            std::string gen_err;
            bool gen_ok = false;
            {
                std::lock_guard<std::mutex> infer_lk(infer_mu_);
                busy_.store(true, std::memory_order_release);
                gen_ok = backend_->generate(chat_req, sink, &timings, &gen_err);
                busy_.store(false, std::memory_order_release);
            }
            if (!gen_ok) {
                in_flight_guard.release();
                (void)send_openai_error(client_fd,
                                        500,
                                        "Internal Server Error",
                                        gen_err.empty() ? "Generation failed" : gen_err,
                                        "server_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }

            if (tokenizer_ != nullptr && detok.has_pending_bytes()) {
                (void)machine.push_text(detok.flush());
            }
            (void)machine.finish();
            normalize_timings(&timings, chat_req.prompt_tokens.size());

            const char* fin = "stop";
            if (!machine.tool_calls().empty()) {
                fin = "tool_calls";
            } else if (timings.hit_max_tokens && !machine.stopped_by_eog() &&
                       !machine.stopped_by_sequence()) {
                fin = "length";
            }

            std::string resp;
            resp.reserve(machine.accumulated_reasoning().size() +
                         machine.accumulated_content().size() + 1024U);
            resp.append("{\"id\":\"");
            json_escape_append(&resp, chat_req.request_id);
            resp.append("\",\"object\":\"chat.completion\",\"created\":");
            resp.append(std::to_string(created_ts));
            resp.append(",\"model\":\"");
            json_escape_append(&resp, chat_req.model);
            resp.append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"");
            if (!machine.accumulated_reasoning().empty()) {
                resp.append(",\"reasoning_content\":\"");
                json_escape_append(&resp, machine.accumulated_reasoning());
                resp.push_back('"');
            }
            if (!machine.tool_calls().empty() && machine.accumulated_content().empty()) {
                resp.append(",\"content\":null");
            } else {
                resp.append(",\"content\":\"");
                json_escape_append(&resp, machine.accumulated_content());
                resp.push_back('"');
            }
            if (!machine.tool_calls().empty()) {
                resp.append(",\"tool_calls\":[");
                for (std::size_t i = 0; i < machine.tool_calls().size(); ++i) {
                    if (i > 0U) resp.push_back(',');
                    const auto& tc = machine.tool_calls()[i];
                    resp.append("{\"id\":\"");
                    json_escape_append(&resp, tc.id);
                    resp.append("\",\"type\":\"function\",\"function\":{\"name\":\"");
                    json_escape_append(&resp, tc.name);
                    resp.append("\",\"arguments\":\"");
                    json_escape_append(&resp, tc.arguments_json);
                    resp.append("\"}}");
                }
                resp.push_back(']');
            }
            resp.append("},\"finish_reason\":\"");
            resp.append(fin);
            resp.append("\"}],");
            append_usage_and_timings_json(&resp, timings);
            resp.push_back('}');

            if (cfg_.log_requests_stderr) {
                const std::string line = format_generation_log_line(timings);
                std::fprintf(stderr, "[xcal-server] %s\n", line.c_str());
            }
            completed_reqs_.fetch_add(1U, std::memory_order_relaxed);
            in_flight_guard.release();
            if (!send_json_response(client_fd, 200, "OK", resp, keep_alive)) break;
            if (!keep_alive) break;
            continue;
        }

        if (raw_req.method == "POST" &&
            (raw_req.path == "/v1/completions" || raw_req.path == "/completions")) {
            if (!is_ready()) {
                (void)send_openai_error(client_fd,
                                        503,
                                        "Service Unavailable",
                                        "Model is still loading",
                                        "unavailable_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }
            JsonValue root;
            std::string jerr;
            if (!parse_json(raw_req.body, &root, &jerr) || !root.is_object()) {
                (void)send_openai_error(client_fd,
                                        400,
                                        "Bad Request",
                                        "Invalid JSON: " + jerr,
                                        "invalid_request_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }

            const uint64_t rid = req_seq_.fetch_add(1U, std::memory_order_relaxed) + 1U;
            ChatGenerationRequest comp_req{};
            comp_req.request_id = "cmpl-xcal-" + std::to_string(rid);
            comp_req.model = root.get_string("model", cfg_.model_id);
            comp_req.stream = root.get_bool("stream", false);
            std::string param_err;
            const int32_t vocab_limit =
                (tokenizer_ != nullptr && tokenizer_->is_initialized() && tokenizer_->vocab_size() > 0U)
                    ? static_cast<int32_t>(tokenizer_->vocab_size())
                    : static_cast<int32_t>(kVocabSize);
            comp_req.max_tokens = 256;
            const JsonValue* mtv = root.find("max_tokens");
            if (mtv == nullptr || mtv->is_null()) mtv = root.find("max_completion_tokens");
            if (mtv == nullptr || mtv->is_null()) mtv = root.find("n_predict");
            if (mtv != nullptr && !mtv->is_null()) {
                if (!json_to_int32_strict(*mtv, 0, std::numeric_limits<int32_t>::max(), &comp_req.max_tokens)) {
                    param_err = "Invalid max_tokens (must be a non-negative 32-bit integer)";
                }
            }
            if (param_err.empty()) {
                (void)(json_get_finite_number_strict(root, "temperature", 0.0, &comp_req.temperature, &param_err) &&
                       json_get_finite_number_strict(root, "top_p", 1.0, &comp_req.top_p, &param_err) &&
                       json_get_finite_number_strict(root, "min_p", 0.0, &comp_req.min_p, &param_err) &&
                       json_get_finite_number_strict(root, "presence_penalty", 0.0, &comp_req.presence_penalty, &param_err) &&
                       json_get_finite_number_strict(root, "frequency_penalty", 0.0, &comp_req.frequency_penalty, &param_err) &&
                       json_get_finite_number_strict(root, "repeat_penalty", 1.0, &comp_req.repeat_penalty, &param_err));
            }
            if (param_err.empty()) {
                if (const JsonValue* tkv = root.find("top_k"); tkv != nullptr && !tkv->is_null()) {
                    if (!json_to_int32_strict(*tkv, 0, std::numeric_limits<int32_t>::max(), &comp_req.top_k)) {
                        param_err = "Invalid top_k (must be a non-negative 32-bit integer)";
                    }
                }
            }
            if (param_err.empty()) {
                if (const JsonValue* sd = root.find("seed"); sd != nullptr && !sd->is_null()) {
                    int64_t seed_val = 0;
                    if (!json_to_int64_strict(*sd,
                                              std::numeric_limits<int64_t>::min(),
                                              std::numeric_limits<int64_t>::max(),
                                              &seed_val)) {
                        param_err = "Invalid seed (must be a 64-bit integer)";
                    } else {
                        comp_req.seed = seed_val;
                    }
                }
            }
            if (const JsonValue* stp = root.find("stop"); stp != nullptr) {
                if (stp->is_string() && !stp->str_val.empty()) {
                    comp_req.stop_sequences.push_back(stp->str_val);
                } else if (stp->is_array()) {
                    for (const auto& item : stp->arr_val) {
                        if (item.is_string() && !item.str_val.empty()) {
                            comp_req.stop_sequences.push_back(item.str_val);
                        }
                    }
                }
            }
            if (param_err.empty()) {
                if (const JsonValue* stids = root.find("stop_token_ids");
                    stids != nullptr && !stids->is_null()) {
                    if (!stids->is_array()) {
                        param_err = "stop_token_ids must be an array of token IDs";
                    } else {
                        for (const auto& item : stids->arr_val) {
                            int32_t tid = 0;
                            if (!json_to_int32_strict(item, 0, vocab_limit - 1, &tid)) {
                                param_err = "Invalid or out-of-range token ID in stop_token_ids";
                                break;
                            }
                            comp_req.stop_token_ids.push_back(tid);
                        }
                    }
                }
            }
            if (const JsonValue* so = root.find("stream_options"); so != nullptr && so->is_object()) {
                comp_req.include_usage = so->get_bool("include_usage", true);
            }

            if (param_err.empty()) {
                if (const JsonValue* pv = root.find("prompt"); pv != nullptr) {
                    if (pv->is_string()) {
                        if (tokenizer_ != nullptr && tokenizer_->is_initialized()) {
                            comp_req.prompt_tokens = tokenizer_->encode(pv->str_val, false);
                        }
                    } else if (pv->is_array()) {
                        for (const auto& iv : pv->arr_val) {
                            int32_t tid = 0;
                            if (!json_to_int32_strict(iv, 0, vocab_limit - 1, &tid)) {
                                param_err = "Invalid or out-of-range token ID in prompt array";
                                break;
                            }
                            comp_req.prompt_tokens.push_back(tid);
                        }
                    } else if (!pv->is_null()) {
                        param_err = "prompt must be a string or an array of token IDs";
                    }
                }
            }
            if (!param_err.empty()) {
                root = JsonValue{};
                raw_req.body.clear();
                raw_req.body.shrink_to_fit();
                (void)send_openai_error(client_fd,
                                        400,
                                        "Bad Request",
                                        param_err,
                                        "invalid_request_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }
            root = JsonValue{};
            raw_req.body.clear();
            raw_req.body.shrink_to_fit();

            if (comp_req.prompt_tokens.empty()) {
                (void)send_openai_error(client_fd,
                                        400,
                                        "Bad Request",
                                        "Missing or empty prompt",
                                        "invalid_request_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }
            if (cfg_.n_ctx > 0U && comp_req.prompt_tokens.size() >= cfg_.n_ctx) {
                (void)send_openai_error(
                    client_fd,
                    400,
                    "Bad Request",
                    "Prompt token count (" + std::to_string(comp_req.prompt_tokens.size()) +
                        ") exceeds context limit (" + std::to_string(cfg_.n_ctx) + ")",
                    "invalid_request_error",
                    keep_alive);
                if (!keep_alive) break;
                continue;
            }

            InFlightGuard in_flight_guard(in_flight_);
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            auto is_stop_token_id = [&](int32_t tok) noexcept -> bool {
                for (int32_t sid : comp_req.stop_token_ids) {
                    if (tok == sid) return true;
                }
                return false;
            };
            std::size_t max_stop_len = 0U;
            for (const auto& sseq : comp_req.stop_sequences) {
                max_stop_len = std::max(max_stop_len, sseq.size());
            }

            if (comp_req.stream) {
                static constexpr char kSseHdr[] =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                if (!send_all_nosig(client_fd, kSseHdr, sizeof(kSseHdr) - 1U)) break;

                bool client_alive = true;
                bool stopped_eog = false;
                bool stopped_seq = false;
                std::string acc_text;

                auto send_comp_sse = [&](std::string_view text_delta,
                                         std::string_view finish_reason,
                                         const GenerationTimings* tm_opt) -> bool {
                    if (!client_alive) return false;
                    std::string ev = "data: {\"id\":\"";
                    json_escape_append(&ev, comp_req.request_id);
                    ev.append("\",\"object\":\"text_completion\",\"created\":");
                    ev.append(std::to_string(created_ts));
                    ev.append(",\"model\":\"");
                    json_escape_append(&ev, comp_req.model);
                    ev.append("\",\"choices\":[{\"index\":0,\"text\":\"");
                    json_escape_append(&ev, text_delta);
                    ev.append("\",\"finish_reason\":");
                    if (finish_reason.empty()) {
                        ev.append("null");
                    } else {
                        ev.push_back('"');
                        ev.append(finish_reason);
                        ev.push_back('"');
                    }
                    ev.append("}]");
                    if (tm_opt != nullptr) {
                        ev.push_back(',');
                        append_usage_and_timings_json(&ev, *tm_opt);
                    }
                    ev.append("}\n\n");
                    if (!send_all_nosig(client_fd, ev.data(), ev.size())) {
                        client_alive = false;
                        return false;
                    }
                    return true;
                };

                StreamingDetokenizer detok =
                    (tokenizer_ != nullptr && tokenizer_->is_initialized())
                        ? tokenizer_->make_stream_decoder(/*skip_special_tokens=*/true)
                        : StreamingDetokenizer{};
                StreamEmitSink sink{};
                sink.on_token_id = [&](int32_t tok) -> bool {
                    if (!client_alive || !running_.load(std::memory_order_acquire)) return false;
                    if (is_stop_token_id(tok) ||
                        (tokenizer_ != nullptr && tokenizer_->is_initialized() &&
                         tokenizer_->is_eog_token(tok))) {
                        stopped_eog = true;
                        return false;
                    }
                    const std::string piece =
                        (tokenizer_ != nullptr && tokenizer_->is_initialized())
                            ? detok.push(tok)
                            : std::string{};
                    if (!piece.empty()) {
                        acc_text.append(piece);
                        std::size_t earliest_pos = std::string::npos;
                        for (const auto& sseq : comp_req.stop_sequences) {
                            if (sseq.empty()) continue;
                            const std::size_t p = acc_text.find(sseq);
                            if (p != std::string::npos && p < earliest_pos) {
                                earliest_pos = p;
                            }
                        }
                        if (earliest_pos != std::string::npos) {
                            if (earliest_pos > 0U) {
                                (void)send_comp_sse(std::string_view(acc_text).substr(0, earliest_pos), "", nullptr);
                            }
                            acc_text.clear();
                            stopped_seq = true;
                            return false;
                        }
                        const std::size_t hold = (max_stop_len > 1U) ? (max_stop_len - 1U) : 0U;
                        if (acc_text.size() > hold) {
                            std::size_t emit_n = acc_text.size() - hold;
                            // Back up to a complete UTF-8 codepoint boundary so multi-byte characters
                            // (e.g. CJK / emoji) are never split mid-codepoint across SSE deltas.
                            while (emit_n > 0U &&
                                   (static_cast<unsigned char>(acc_text[emit_n]) & 0xC0U) == 0x80U) {
                                --emit_n;
                            }
                            if (emit_n > 0U) {
                                if (!send_comp_sse(std::string_view(acc_text).substr(0, emit_n), "", nullptr)) {
                                    return false;
                                }
                                acc_text.erase(0, emit_n);
                            }
                        }
                    }
                    return true;
                };

                GenerationTimings timings{};
                std::string gen_err;
                bool gen_ok = false;
                {
                    std::lock_guard<std::mutex> infer_lk(infer_mu_);
                    busy_.store(true, std::memory_order_release);
                    gen_ok = backend_->generate(comp_req, sink, &timings, &gen_err);
                    busy_.store(false, std::memory_order_release);
                }
                if (!gen_ok) {
                    in_flight_guard.release();
                    if (client_alive) {
                        const std::string err_msg =
                            gen_err.empty() ? "Generation failed" : gen_err;
                        std::fprintf(stderr,
                                     "[xcal-server] ERROR stream generate failed "
                                     "(endpoint=/v1/completions req=%s): %s\n",
                                     comp_req.request_id.c_str(),
                                     err_msg.c_str());
                        std::string err_ev = "data: {\"error\":{\"message\":\"";
                        json_escape_append(&err_ev, err_msg);
                        err_ev.append(
                            "\",\"type\":\"server_error\",\"code\":\"generation_failed\"}}\n\n");
                        (void)send_all_nosig(client_fd, err_ev.data(), err_ev.size());
                    }
                    completed_reqs_.fetch_add(1U, std::memory_order_relaxed);
                    (void)::shutdown(client_fd, SHUT_WR);
                } else if (client_alive) {
                    if (!stopped_seq) {
                        const std::string tail_utf8 = detok.flush();
                        if (!tail_utf8.empty()) {
                            acc_text.append(tail_utf8);
                        }
                        if (!acc_text.empty()) {
                            (void)send_comp_sse(acc_text, "", nullptr);
                            acc_text.clear();
                        }
                    }
                    normalize_timings(&timings, comp_req.prompt_tokens.size());
                    const char* fin = (timings.hit_max_tokens && !stopped_eog && !stopped_seq)
                                          ? "length"
                                          : "stop";
                    (void)send_comp_sse("", fin, &timings);
                    in_flight_guard.release();
                    const char done_msg[] = "data: [DONE]\n\n";
                    (void)send_all_nosig(client_fd, done_msg, sizeof(done_msg) - 1U);
                    completed_reqs_.fetch_add(1U, std::memory_order_relaxed);
                    (void)::shutdown(client_fd, SHUT_WR);
                }
                break;
            }

            std::string acc_text;
            bool stopped_eog = false;
            bool stopped_seq = false;
            StreamingDetokenizer detok =
                (tokenizer_ != nullptr && tokenizer_->is_initialized())
                    ? tokenizer_->make_stream_decoder(/*skip_special_tokens=*/true)
                    : StreamingDetokenizer{};
            StreamEmitSink sink{};
            sink.on_token_id = [&](int32_t tok) -> bool {
                if (!running_.load(std::memory_order_acquire)) return false;
                if (is_stop_token_id(tok) ||
                    (tokenizer_ != nullptr && tokenizer_->is_initialized() &&
                     tokenizer_->is_eog_token(tok))) {
                    stopped_eog = true;
                    return false;
                }
                const std::string piece =
                    (tokenizer_ != nullptr && tokenizer_->is_initialized())
                        ? detok.push(tok)
                        : std::string{};
                if (!piece.empty()) {
                    const std::size_t prev_sz = acc_text.size();
                    acc_text.append(piece);
                    const std::size_t scan_from =
                        (max_stop_len > 1U && prev_sz >= max_stop_len - 1U)
                            ? (prev_sz - (max_stop_len - 1U))
                            : 0U;
                    std::size_t earliest_pos = std::string::npos;
                    for (const auto& sseq : comp_req.stop_sequences) {
                        if (sseq.empty()) continue;
                        const std::size_t p = acc_text.find(sseq, scan_from);
                        if (p != std::string::npos && p < earliest_pos) {
                            earliest_pos = p;
                        }
                    }
                    if (earliest_pos != std::string::npos) {
                        acc_text.resize(earliest_pos);
                        stopped_seq = true;
                        return false;
                    }
                }
                return true;
            };

            GenerationTimings timings{};
            std::string gen_err;
            bool gen_ok = false;
            {
                std::lock_guard<std::mutex> infer_lk(infer_mu_);
                busy_.store(true, std::memory_order_release);
                gen_ok = backend_->generate(comp_req, sink, &timings, &gen_err);
                busy_.store(false, std::memory_order_release);
            }
            if (!gen_ok) {
                in_flight_guard.release();
                (void)send_openai_error(client_fd,
                                        500,
                                        "Internal Server Error",
                                        gen_err,
                                        "server_error",
                                        keep_alive);
                if (!keep_alive) break;
                continue;
            }
            if (!stopped_seq) {
                const std::string tail_utf8 = detok.flush();
                if (!tail_utf8.empty()) {
                    acc_text.append(tail_utf8);
                }
            }
            normalize_timings(&timings, comp_req.prompt_tokens.size());
            const char* fin = (timings.hit_max_tokens && !stopped_eog && !stopped_seq)
                                  ? "length"
                                  : "stop";
            std::string resp = "{\"id\":\"";
            json_escape_append(&resp, comp_req.request_id);
            resp.append("\",\"object\":\"text_completion\",\"created\":");
            resp.append(std::to_string(created_ts));
            resp.append(",\"model\":\"");
            json_escape_append(&resp, comp_req.model);
            resp.append("\",\"choices\":[{\"index\":0,\"text\":\"");
            json_escape_append(&resp, acc_text);
            resp.append("\",\"finish_reason\":\"");
            resp.append(fin);
            resp.append("\"}],");
            append_usage_and_timings_json(&resp, timings);
            resp.push_back('}');
            completed_reqs_.fetch_add(1U, std::memory_order_relaxed);
            in_flight_guard.release();
            if (!send_json_response(client_fd, 200, "OK", resp, keep_alive)) break;
            if (!keep_alive) break;
            continue;
        }

        (void)send_openai_error(client_fd,
                                404,
                                "Not Found",
                                "Unknown endpoint: " + raw_req.method + " " + raw_req.path,
                                "invalid_request_error",
                                keep_alive);
        if (!keep_alive) break;
    }
}

}  // namespace xcal
