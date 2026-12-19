// Test double for the DFlash speculative driver: it drafts fixed token ids so
// the fake sampler can exercise full, partial and end-of-turn acceptance.
#include "spec.hpp"

#include <algorithm>

namespace basalt {

struct Spec {
    llama_context *ctx;
    llama_batch_ext *batch;
    std::uint32_t n_max;
    llama_token id_last = 0;
};

Spec *spec_init(llama_model *, llama_context *ctx, const std::string &, const std::string &draft_model,
                std::uint32_t, std::uint32_t draft_n_max, std::string &error) {
    if (draft_model.empty()) { error = "empty draft model"; return nullptr; }
    if (draft_model.find("missing") != std::string::npos) { error = "draft model load failed"; return nullptr; }
    return new Spec{ctx, llama_batch_ext_init(ctx), draft_n_max, 0};
}

void spec_free(Spec *s) {
    if (s) { llama_batch_ext_free(s->batch); delete s; }
}

bool spec_reset(Spec *s, const std::vector<llama_token> &prompt) {
    if (prompt.empty()) return false;
    s->id_last = prompt.back();
    return true;
}

llama_batch_ext *spec_prefill_batch(Spec *s, const std::vector<llama_token> &prompt,
                                    std::size_t offset, std::size_t count, bool) {
    llama_batch_ext_clear(s->batch);
    for (std::size_t i = 0; i < count; ++i) llama_batch_ext_add_token(s->batch, 0, prompt[offset + i]);
    return s->batch;
}

bool spec_after_prefill(Spec *s) {
    return llama_memory_seq_rm(llama_get_memory(s->ctx), 0, 0, -1);
}

bool spec_draft(Spec *s, std::uint32_t budget, std::vector<llama_token> &out) {
    out.assign(std::min<std::uint32_t>(budget, s->n_max), 7);
    return true;
}

llama_batch_ext *spec_verify_batch(Spec *s, const std::vector<llama_token> &draft) {
    llama_batch_ext_clear(s->batch);
    llama_batch_ext_add_token(s->batch, 0, s->id_last);
    for (const auto t : draft) llama_batch_ext_add_token(s->batch, 0, t);
    return s->batch;
}

bool spec_process(Spec *) { return true; }

bool spec_commit(Spec *s, const std::vector<llama_token> &ids, std::vector<llama_token> &committed) {
    if (ids.empty()) return false;
    for (const auto t : ids) {
        s->id_last = t;
        committed.push_back(t);
        if (t == 2) break;  // fake end-of-turn id
    }
    return llama_memory_seq_rm(llama_get_memory(s->ctx), 0, 0, -1);
}

}  // namespace basalt
