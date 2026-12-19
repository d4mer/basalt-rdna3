#pragma once

#include <charconv>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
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
    std::uint32_t reply = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    std::vector<std::int32_t> tokens;
};

class InputQueue {
public:
    struct Item {
        std::string line;
        std::shared_ptr<std::atomic_bool> cancel;
    };

    void push(const std::string &line) {
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) return;
        if (line == "STOP") {
            if (active_) active_->store(true);
            else if (!queue_.empty()) queue_.back().cancel->store(true);
            return;
        }
        if (line == "QUIT") {
            if (active_) active_->store(true);
            queue_.clear();
        }
        queue_.push_back({line, std::make_shared<std::atomic_bool>(false)});
        cv_.notify_one();
    }

    bool next(Item &out) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) return false;
        out = std::move(queue_.front());
        queue_.pop_front();
        active_ = out.cancel;
        return true;
    }

    void finish() {
        std::lock_guard<std::mutex> lock(mu_);
        active_.reset();
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        if (active_) active_->store(true);
        for (auto &item : queue_) item.cancel->store(true);
        cv_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::shared_ptr<std::atomic_bool> active_;
    bool closed_ = false;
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
        else if (key == "reply") ok = unsigned_value(value, parsed.reply) && parsed.reply > 0;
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
    if (parsed.reply > parsed.tokens.size()) { error = "reply boundary outside prompt"; return false; }
    out = std::move(parsed);
    return true;
}

} // namespace basalt::gguf_worker
