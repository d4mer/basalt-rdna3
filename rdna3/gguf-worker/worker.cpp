#include "protocol.hpp"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::gguf_worker;
using Clock = std::chrono::steady_clock;

static double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static bool process_tokens(llama_context *ctx, llama_batch_ext *batch, const std::int32_t *tokens,
                           std::size_t count, std::size_t offset, bool logits) {
    llama_batch_ext_clear(batch);
    for (std::size_t i = 0; i < count; ++i) {
        const auto index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = static_cast<llama_pos>(offset + i);
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &pos) ||
            !llama_batch_ext_set_output_logits(batch, index, logits && i + 1 == count)) return false;
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}

int main(int argc, char **argv) {
    std::string model;
    std::uint32_t context = 8192, gpu_layers = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--serve") continue;
        if (i + 1 >= argc) { std::cerr << "missing option value\n"; return 2; }
        const std::string value = argv[++i];
        if (flag == "--model") model = value;
        else if (flag == "--max-context" && unsigned_value(value, context) && context > 0) {}
        else if (flag == "--gpu-layers" && unsigned_value(value, gpu_layers) && gpu_layers <= 10000) {}
        else { std::cerr << "unknown or invalid option: " << flag << '\n'; return 2; }
    }
    if (model.empty()) { std::cerr << "--model is required\n"; return 2; }
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = static_cast<int>(gpu_layers);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(model.c_str(), params), llama_model_free);
    if (!m) { std::cerr << "model load failed\n"; return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(m.get(), cp), llama_free);
    if (!ctx) { std::cerr << "context allocation failed\n"; return 1; }
    const auto *vocab = llama_model_get_vocab(m.get());
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) { std::cerr << "batch allocation failed\n"; return 1; }
    context = llama_n_ctx(ctx.get());
    std::cout << "READY " << context << " stop" << std::endl;
    InputQueue input;
    std::thread reader([&input] {
        std::string line;
        while (std::getline(std::cin, line)) {
            input.push(line);
            if (line == "QUIT") break;
        }
        input.close();
    });
    InputQueue::Item item;
    while (input.next(item)) {
        struct Finish { InputQueue &input; ~Finish() { input.finish(); } } finish{input};
        if (item.line == "QUIT") break;
        Request req;
        std::string error;
        if (!parse_gen(item.line, req, error)) { std::cout << "ERR " << error << std::endl; continue; }
        if (req.tokens.size() + static_cast<std::uint64_t>(req.max_new) > context) {
            std::cout << "ERR context_overflow prompt=" << req.tokens.size() << " max_new=" << req.max_new
                      << " context=" << context << ": request exceeds context" << std::endl; continue;
        }
        if (std::any_of(req.tokens.begin(), req.tokens.end(), [vocab](auto t) { return t >= llama_vocab_n_tokens(vocab); })) {
            std::cout << "ERR token id outside model vocabulary" << std::endl; continue;
        }
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        const auto prefill_start = Clock::now();
        bool ok = true;
        for (std::size_t offset = 0; offset < req.tokens.size() && !item.cancel->load();) {
            const auto count = std::min<std::size_t>(512, req.tokens.size() - offset);
            ok = process_tokens(ctx.get(), batch.get(), req.tokens.data() + offset, count, offset,
                                offset + count == req.tokens.size());
            if (!ok) break;
            offset += count;
            const auto ms = milliseconds(prefill_start);
            std::cout << "PP " << offset << ' ' << req.tokens.size() << ' ' << ms << ' '
                      << (ms > 0 ? 1000.0 * offset / ms : 0) << std::endl;
        }
        if (!ok) { std::cout << "ERR prefill failed" << std::endl; continue; }
        const auto prompt_ms = milliseconds(prefill_start);
        if (item.cancel->load()) {
            std::cout << "DONE 0 " << req.tokens.size() << ' ' << prompt_ms << " 0 stop" << std::endl;
            continue;
        }
        const auto decode_start = Clock::now();
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
            llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
        if (!sampler) { std::cout << "ERR sampler allocation failed" << std::endl; continue; }
        if (req.temperature > 0) {
            if (req.top_k) llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(static_cast<int>(req.top_k)));
            if (req.top_p < 1) llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(req.top_p, 1));
            if (req.min_p > 0) llama_sampler_chain_add(sampler.get(), llama_sampler_init_min_p(req.min_p, 1));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(req.temperature));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(req.seed));
        } else {
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        }
        std::uint32_t generated = 0;
        bool stopped = false;
        for (; generated < req.max_new;) {
            if (item.cancel->load()) { stopped = true; break; }
            const llama_token token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (token < 0 || token >= llama_vocab_n_tokens(vocab)) { ok = false; break; }
            if (llama_vocab_is_eog(vocab, token)) {
                // The server identifies end-of-turn by token id before it renders output.
                std::cout << "T " << token << std::endl;
                ++generated;
                stopped = true;
                break;
            }
            std::cout << "T " << token << std::endl;
            ++generated;
            if (generated == req.max_new) break;
            if (!process_tokens(ctx.get(), batch.get(), &token, 1, req.tokens.size() + generated - 1, true)) {
                ok = false; break;
            }
        }
        if (!ok) { std::cout << "ERR decode failed" << std::endl; continue; }
        std::cout << "DONE " << generated << ' ' << req.tokens.size() << ' ' << prompt_ms << ' '
                  << milliseconds(decode_start) << ' ' << (stopped ? "stop" : "length") << std::endl;
    }
    reader.join();
    return 0;
}
