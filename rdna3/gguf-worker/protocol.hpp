#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::gguf_worker {

struct Request {
    std::uint32_t max_new = 0;
    std::uint32_t seed = 0xffffffffu;
    std::uint32_t top_k = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    std::vector<std::int32_t> tokens;
};

inline bool unsigned_value(std::string_view word, std::uint32_t &out) {
    if (word.empty()) return false;
    const auto r = std::from_chars(word.data(), word.data() + word.size(), out);
    return r.ec == std::errc{} && r.ptr == word.data() + word.size();
}

inline bool float_value(std::string_view word, float &out) {
    if (word.empty()) return false;
    const auto r = std::from_chars(word.data(), word.data() + word.size(), out);
    return r.ec == std::errc{} && r.ptr == word.data() + word.size() && std::isfinite(out);
}

// The initial single-request path deliberately refuses features it cannot enforce.
inline bool parse_gen(const std::string &line, Request &out, std::string &error) {
    std::istringstream input(line);
    std::string command, count, word, ids;
    if (!(input >> command >> count) || command != "GEN") {
        error = "expected GEN <max_new> [options] <comma-separated-token-ids>";
        return false;
    }
    Request parsed;
    if (!unsigned_value(count, parsed.max_new) || parsed.max_new == 0) {
        error = "max_new must be a positive integer";
        return false;
    }
    std::set<std::string> seen;
    while (input >> word) {
        if (word.find('=') == std::string::npos) {
            if (!ids.empty()) { error = "multiple token lists"; return false; }
            ids = word;
            continue;
        }
        if (!ids.empty()) { error = "option after token list"; return false; }
        const auto at = word.find('=');
        const std::string key = word.substr(0, at);
        const std::string value = word.substr(at + 1);
        if (!seen.insert(key).second) { error = "duplicate option"; return false; }
        bool ok = false;
        if (key == "temperature") ok = float_value(value, parsed.temperature) && parsed.temperature > 0;
        else if (key == "top_p") ok = float_value(value, parsed.top_p) && parsed.top_p > 0 && parsed.top_p <= 1;
        else if (key == "min_p") ok = float_value(value, parsed.min_p) && parsed.min_p >= 0 && parsed.min_p <= 1;
        else if (key == "top_k") ok = unsigned_value(value, parsed.top_k) && parsed.top_k <= std::numeric_limits<std::int32_t>::max();
        else if (key == "seed") ok = unsigned_value(value, parsed.seed);
        if (!ok) { error = "unsupported or invalid option: " + key; return false; }
    }
    std::size_t begin = 0;
    while (begin < ids.size()) {
        const auto end = ids.find(',', begin);
        const auto part = std::string_view(ids).substr(begin, end == std::string::npos ? end : end - begin);
        std::uint32_t token = 0;
        if (!unsigned_value(part, token) || token > std::numeric_limits<std::int32_t>::max()) {
            error = "invalid token id";
            return false;
        }
        parsed.tokens.push_back(static_cast<std::int32_t>(token));
        if (end == std::string::npos) break;
        begin = end + 1;
        if (begin == ids.size()) {
            error = "empty token id";
            return false;
        }
    }
    if (parsed.tokens.empty()) {
        error = "empty prompt";
        return false;
    }
    out = std::move(parsed);
    return true;
}

} // namespace basalt::gguf_worker
