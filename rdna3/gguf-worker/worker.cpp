#include "protocol.hpp"
#include "spec.hpp"
#include "llama.h"
#include "common.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <list>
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
    std::string model, draft_model;
    std::uint32_t context = 8192, gpu_layers = 0, lookup = 0;
    std::uint32_t draft_gpu_layers = 10000, spec_n_max = 0, n_cpu_moe = 0, moe_cache_mib = 0;
    std::vector<int> cpu_moe_blks;  // explicit block numbers whose experts stay in host RAM
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--serve") continue;
        if (i + 1 >= argc) { std::cerr << "missing option value\n"; return 2; }
        const std::string value = argv[++i];
        if (flag == "--model") model = value;
        else if (flag == "--draft-model" && !value.empty() && value.compare(0, 2, "--") != 0) draft_model = value;
        else if (flag == "--draft-gpu-layers" && unsigned_value(value, draft_gpu_layers) && draft_gpu_layers <= 10000) {}
        else if (flag == "--spec-draft-n-max" && unsigned_value(value, spec_n_max) && spec_n_max >= 1 && spec_n_max <= 32) {}
        else if (flag == "--max-context" && unsigned_value(value, context) && context > 0) {}
        else if (flag == "--lookup-draft" && unsigned_value(value, lookup) && lookup <= 16) {}
        else if (flag == "--gpu-layers" && unsigned_value(value, gpu_layers) && gpu_layers <= 10000) {}
        else if (flag == "--n-cpu-moe" && unsigned_value(value, n_cpu_moe) && n_cpu_moe <= 256) {}
        else if (flag == "--moe-cache-mib" && unsigned_value(value, moe_cache_mib) && moe_cache_mib >= 128 && moe_cache_mib <= 65536) {}
        else if (flag == "--cpu-moe-blks") {
            std::size_t p = 0;
            while (p < value.size()) {
                const std::size_t c = value.find(',', p);
                const std::string tok = value.substr(p, c == std::string::npos ? std::string::npos : c - p);
                if (!tok.empty()) {
                    try { cpu_moe_blks.push_back(std::stoi(tok)); }
                    catch (...) { std::cerr << "bad --cpu-moe-blks value\n"; return 2; }
                }
                p = c == std::string::npos ? value.size() : c + 1;
            }
        }
        else { std::cerr << "unknown or invalid option: " << flag << '\n'; return 2; }
    }
    if (model.empty()) { std::cerr << "--model is required\n"; return 2; }
    if (!draft_model.empty() && lookup) {
        std::cerr << "--lookup-draft and --draft-model cannot be combined\n"; return 2;
    }
    if (!draft_model.empty() && !spec_n_max) spec_n_max = 8;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = static_cast<int>(gpu_layers);
    // MoE experts of the first N blocks stay in host RAM (the llama.cpp --n-cpu-moe mechanism)
    std::vector<llama_model_tensor_buft_override> buft_overrides;
    std::list<std::string> blk_regexes;  // keep the per-block patterns alive, as common.h does
    if (n_cpu_moe || !cpu_moe_blks.empty()) {
        if (n_cpu_moe) {
            llm_add_n_cpu_ffn_overrides(static_cast<int>(n_cpu_moe), LLM_FFN_EXPS_REGEX, buft_overrides);
        }
        for (const int blk : cpu_moe_blks) {
            blk_regexes.push_back(llm_ffn_block_regex(blk, LLM_FFN_EXPS_REGEX));
            buft_overrides.push_back({ blk_regexes.back().c_str(), ggml_backend_cpu_buffer_type() });
        }
        buft_overrides.push_back({ nullptr, nullptr });
        params.tensor_buft_overrides = buft_overrides.data();
    }
    // GPU LRU cache for the experts kept in host RAM (split among devices like the layers).
    // It is a context parameter in this llama fork (llama_context_params::moe_cache_size).
    std::size_t moe_cache_bytes = moe_cache_mib ? static_cast<std::size_t>(moe_cache_mib) * 1024 * 1024 : 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(model.c_str(), params), llama_model_free);
    if (!m) { std::cerr << "model load failed\n"; return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.moe_cache_size = moe_cache_bytes;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    if (!draft_model.empty()) {
        // Match the verified llama.cpp server configuration: a windowed SWA
        // cache, one rollback slot per speculative position and flash attention.
        cp.swa_full = false;
        cp.n_rs_seq = spec_n_max;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(m.get(), cp), llama_free);
    if (!ctx) { std::cerr << "context allocation failed\n"; return 1; }
    std::unique_ptr<basalt::Spec, void (*)(basalt::Spec *)> spec(nullptr, basalt::spec_free);
    if (!draft_model.empty()) {
        std::string spec_error;
        if (auto *raw = basalt::spec_init(m.get(), ctx.get(), model, draft_model, draft_gpu_layers, spec_n_max, spec_error)) {
            spec.reset(raw);
        } else {
            std::cerr << "speculative decoding unavailable: " << spec_error << '\n';
            return 1;
        }
    }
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
        if (spec && !basalt::spec_reset(spec.get(), req.tokens)) {
            std::cout << "ERR speculative reset failed" << std::endl;
            continue;
        }
        const auto prefill_start = Clock::now();
        bool ok = true;
        for (std::size_t offset = 0; offset < req.tokens.size() && !item.cancel->load();) {
            const auto count = std::min<std::size_t>(512, req.tokens.size() - offset);
            if (spec) {
                // Prefill rows also feed the draft context's features.
                auto *pb = basalt::spec_prefill_batch(spec.get(), req.tokens, offset, count,
                                                      offset + count == req.tokens.size());
                ok = pb && llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, pb) == 0;
                if (ok) ok = basalt::spec_process(spec.get());
            } else {
                ok = process_tokens(ctx.get(), batch.get(), req.tokens.data() + offset, count, offset,
                                    offset + count == req.tokens.size());
            }
            if (!ok) break;
            offset += count;
            const auto ms = milliseconds(prefill_start);
            std::cout << "PP " << offset << ' ' << req.tokens.size() << ' ' << ms << ' '
                      << (ms > 0 ? 1000.0 * offset / ms : 0) << std::endl;
        }
        if (!ok) { std::cout << "ERR prefill failed" << std::endl; continue; }
        if (spec && !basalt::spec_after_prefill(spec.get())) {
            std::cout << "ERR speculative prefill rewind failed" << std::endl;
            continue;
        }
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
        std::uint64_t proposed = 0, accepted = 0;
        std::uint32_t generated = 0;
        bool stopped = false;
        if (spec) {
            // The draft model proposes each step; the target sampler must agree
            // at every position before the draft token commits, mirroring
            // common_sampler_sample_and_accept_n.
            std::vector<llama_token> draft, ids, committed;
            while (generated < req.max_new) {
                if (item.cancel->load()) { stopped = true; break; }
                if (!basalt::spec_draft(spec.get(), req.max_new - generated - 1, draft)) { std::cerr << "spec step draft failed\n"; ok = false; break; }
                auto *vb = basalt::spec_verify_batch(spec.get(), draft);
                if (!vb) { std::cerr << "spec step batch failed\n"; ok = false; break; }
                const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, vb);
                if (rc != 0) { std::cerr << "spec verify llama_process rc=" << rc << " n=" << draft.size() + 1 << '\n'; ok = false; break; }
                if (!basalt::spec_process(spec.get())) { std::cerr << "spec step process failed\n"; ok = false; break; }
                ids.clear();
                std::size_t i = 0;
                for (; i < draft.size(); ++i) {
                    const llama_token t = llama_sampler_sample(sampler.get(), ctx.get(), static_cast<int>(i));
                    ids.push_back(t);
                    if (t != draft[i] || (llama_vocab_is_eog(vocab, t) && i + 1 < draft.size())) break;
                }
                if (i == draft.size()) {
                    ids.push_back(llama_sampler_sample(sampler.get(), ctx.get(), static_cast<int>(draft.size())));
                }
                if (ids.empty()) { ok = false; break; }
                proposed += draft.size();
                accepted += ids.size() - 1;
                committed.clear();
                if (!basalt::spec_commit(spec.get(), ids, committed)) { std::cerr << "spec step commit failed\n"; ok = false; break; }
                for (const llama_token t : committed) {
                    if (t < 0 || t >= llama_vocab_n_tokens(vocab)) { ok = false; break; }
                    std::cout << "T " << t << std::endl;
                    ++generated;
                    if (llama_vocab_is_eog(vocab, t)) { stopped = true; break; }
                    if (generated >= req.max_new) break;
                }
                if (!ok || stopped || generated >= req.max_new) break;
            }
        } else {
        // Candidates are checked using the target sampler at every position;
        // a mismatch discards the remaining candidate tokens.
        std::vector<llama_token> history(req.tokens.begin(), req.tokens.end());
        std::vector<llama_token> draft;
        std::size_t draft_index = 0;
        int logits_index = -1;
        for (; generated < req.max_new;) {
            if (item.cancel->load()) { stopped = true; break; }
            const llama_token token = llama_sampler_sample(sampler.get(), ctx.get(), logits_index);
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
            history.push_back(token);
            if (generated == req.max_new) break;
            if (draft_index < draft.size() && token == draft[draft_index]) {
                ++accepted;
                ++draft_index;
                ++logits_index;
                continue;
            }
            // Remove all speculative positions beyond the last verified token.
            const auto pos = static_cast<llama_pos>(history.size() - 1);
            if (!draft.empty() && !llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos, -1)) {
                ok = false; break;
            }
            draft.clear(); draft_index = 0; logits_index = -1;
            if (lookup && history.size() >= 4) {
                // Match a three-token suffix, preferring the most recent prior occurrence.
                const std::size_t end = history.size();
                for (std::size_t i = end - 3; i-- > 0;) {
                    if (i + 3 >= end || !std::equal(history.begin()+i, history.begin()+i+3, history.end()-3)) continue;
                    for (std::size_t j = i+3; j < end && draft.size() < lookup &&
                         history.size()+draft.size() < context && generated+draft.size()+1 < req.max_new; ++j)
                        draft.push_back(history[j]);
                    if (!draft.empty()) break;
                }
            }
            if (draft.empty()) {
                if (!process_tokens(ctx.get(), batch.get(), &token, 1, pos, true)) { ok = false; break; }
            } else {
                llama_batch_ext_clear(batch.get());
                std::vector<llama_token> work{token};
                work.insert(work.end(), draft.begin(), draft.end());
                for (std::size_t i = 0; i < work.size(); ++i) {
                    auto index = llama_batch_ext_add_token(batch.get(), 0, work[i]);
                    const llama_pos at = pos + static_cast<llama_pos>(i);
                    if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &at) ||
                        !llama_batch_ext_set_output_logits(batch.get(), index, true)) { ok = false; break; }
                }
                if (!ok || llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) { ok = false; break; }
                proposed += draft.size(); logits_index = 0;
            }
        }
        }
        if (spec) std::cerr << "spec proposed=" << proposed << " accepted=" << accepted << std::endl;
        else if (lookup) std::cerr << "lookup proposed=" << proposed << " accepted=" << accepted << std::endl;
        if (!ok) { std::cout << "ERR decode failed" << std::endl; continue; }
        std::cout << "DONE " << generated << ' ' << req.tokens.size() << ' ' << prompt_ms << ' '
                  << milliseconds(decode_start) << ' ' << (stopped ? "stop" : "length") << std::endl;
    }
    reader.join();
    return 0;
}
