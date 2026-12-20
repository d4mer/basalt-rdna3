#include "spec.hpp"

#include "common.h"
#include "speculative.h"

#include <algorithm>
#include <memory>

namespace basalt {

struct Spec {
    common_params params;
    common_speculative_init_result_ptr init;
    common_speculative_ptr spec;
    common_batch batch;
    llama_context *ctx_tgt = nullptr;
    llama_context *ctx_dft = nullptr;
    llama_tokens prompt;  // every committed target token except the one being replayed
    llama_pos n_past = 0;
    llama_token id_last = LLAMA_TOKEN_NULL;
};

Spec *spec_init(llama_model *model_tgt, llama_context *ctx_tgt, const std::string &model_path,
                const std::string &draft_model, std::uint32_t draft_gpu_layers,
                std::uint32_t draft_n_max, std::string &error) {
    std::unique_ptr<Spec> s(new Spec);
    s->ctx_tgt = ctx_tgt;
    s->params.model.path = model_path;
    // common_speculative_init_from_params builds the draft model and context
    // from the top-level model/context params of this structure.
    s->params.n_gpu_layers = static_cast<int>(draft_gpu_layers);
    s->params.speculative.draft.mparams.path = draft_model;
    s->params.speculative.draft.n_gpu_layers = static_cast<int>(draft_gpu_layers);
    s->params.speculative.draft.n_max = static_cast<int>(draft_n_max);
    const auto types = common_speculative_types_from_gguf(draft_model);
    const bool dflash = types.size() == 1 && (types[0] == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                                               types[0] == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                                               types[0] == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                                               types[0] == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR);
    const bool mtp = types.size() == 1 && types[0] == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    if (!dflash && !mtp) {
        error = "expected one DFlash-family or MTP draft model, got: " + common_speculative_type_name_str(types);
        return nullptr;
    }
    s->params.speculative.types = types;
    try {
        s->init = common_speculative_init_from_params(s->params, model_tgt, ctx_tgt);
    } catch (const std::exception &e) {
        error = std::string("draft context: ") + e.what();
        return nullptr;
    }
    s->ctx_dft = s->init->context();
    if (!s->ctx_dft) {
        error = "draft model or context allocation failed";
        return nullptr;
    }
    s->params.speculative.draft.ctx_tgt = ctx_tgt;
    s->params.speculative.draft.ctx_dft = s->ctx_dft;
    try {
        s->spec = common_speculative_ptr(common_speculative_init(s->params.speculative, 1));
    } catch (const std::exception &e) {
        error = std::string("speculative driver: ") + e.what();
        return nullptr;
    }
    if (!s->spec) {
        error = "speculative driver initialization failed";
        return nullptr;
    }
    s->batch = common_batch(ctx_tgt);
    return s.release();
}

void spec_free(Spec *spec) {
    delete spec;
}

bool spec_reset(Spec *s, const std::vector<llama_token> &prompt) {
    if (prompt.empty()) return false;
    s->prompt.assign(prompt.begin(), prompt.end() - 1);
    s->id_last = prompt.back();
    s->n_past = static_cast<llama_pos>(prompt.size()) - 1;
    // A fresh request: the caller cleared the target, clear the draft too so
    // its rows cannot collide with the new prompt's positions.
    llama_memory_clear(llama_get_memory(s->ctx_dft), false);
    return true;
}

llama_batch_ext *spec_prefill_batch(Spec *s, const std::vector<llama_token> &prompt,
                                    std::size_t offset, std::size_t count, bool last_logits) {
    s->batch.clear();
    for (std::size_t i = 0; i < count; ++i) {
        s->batch.add(prompt[offset + i], static_cast<llama_pos>(offset + i), 0, last_logits && i + 1 == count);
    }
    return s->batch.get();
}

bool spec_after_prefill(Spec *s) {
    // Prefill batches already fed the draft's prompt features; drop only the
    // replay token's rows from both caches to replay it. Contexts without
    // partial removal cannot speculate.
    llama_memory_seq_rm(llama_get_memory(s->ctx_dft), 0, s->n_past, -1);
    if (!llama_memory_seq_rm(llama_get_memory(s->ctx_tgt), 0, s->n_past, -1)) return false;
    common_speculative_begin(s->spec.get(), 0, s->prompt);
    return true;
}

bool spec_draft(Spec *s, std::uint32_t budget, std::vector<llama_token> &out) {
    out.clear();
    int n_max = std::min<int>(static_cast<int>(budget), s->params.speculative.draft.n_max);
    n_max = std::min(n_max, static_cast<int>(llama_n_ctx(s->ctx_tgt)) - s->n_past - 2);
    if (n_max <= 0) return true;  // single-token step
    common_speculative_draft_params dp;
    dp.drafting = true;
    dp.n_max = n_max;
    dp.pos0 = s->n_past;
    dp.id_last = s->id_last;
    dp.prompt = &s->prompt;
    dp.result = &out;
    common_speculative_get_draft_params(s->spec.get(), 0) = std::move(dp);
    common_speculative_draft(s->spec.get());
    // Block drafting (DFlash) fed the block into the draft context; drop it
    // like the llama.cpp server does - verification re-injects the rows.
    if (!out.empty()) llama_memory_seq_rm(llama_get_memory(s->ctx_dft), 0, s->n_past, -1);
    return true;
}

llama_batch_ext *spec_verify_batch(Spec *s, const std::vector<llama_token> &draft) {
    s->batch.clear();
    s->batch.add(s->id_last, s->n_past++, 0, true);
    for (std::size_t i = 0; i < draft.size(); ++i) {
        s->batch.add(draft[i], s->n_past + static_cast<llama_pos>(i), 0, true);
    }
    return s->batch.get();
}

bool spec_process(Spec *s) {
    return common_speculative_process(s->spec.get(), s->batch);
}

bool spec_commit(Spec *s, const std::vector<llama_token> &ids, std::vector<llama_token> &committed) {
    if (ids.empty() || ids.size() > 0xffffu) return false;
    const auto *vocab = llama_model_get_vocab(llama_get_model(s->ctx_tgt));
    common_speculative_accept(s->spec.get(), 0, static_cast<std::uint16_t>(ids.size() - 1));
    s->n_past += static_cast<llama_pos>(ids.size()) - 1;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        s->prompt.push_back(s->id_last);
        s->id_last = ids[i];
        committed.push_back(ids[i]);
        if (llama_vocab_is_eog(vocab, ids[i])) break;  // tokens after end-of-turn stay uncommitted
    }
    if (!llama_memory_seq_rm(llama_get_memory(s->ctx_tgt), 0, s->n_past, -1)) return false;
    if (!llama_memory_seq_rm(llama_get_memory(s->ctx_dft), 0, s->n_past, -1)) return false;
    return true;
}

}  // namespace basalt
