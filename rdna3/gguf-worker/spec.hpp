#pragma once
#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt {

// DFlash-family speculative drafter built on the llama.cpp common speculative
// decoding driver. The draft model type comes from common's GGUF detection and
// only single-model DFlash variants are supported. Single sequence (id 0).
struct Spec;

// draft_gpu_layers uses the same "layers to VRAM" semantics as --gpu-layers.
// draft_n_max must already be reflected in the target context's n_rs_seq.
// Returns nullptr and fills error on any failure.
Spec *spec_init(llama_model *model_tgt, llama_context *ctx_tgt, const std::string &model_path,
                const std::string &draft_model, std::uint32_t draft_gpu_layers,
                std::uint32_t draft_n_max, std::string &error);
void spec_free(Spec *spec);

// Call before prefilling the prompt into the target context; clears the draft cache.
bool spec_reset(Spec *spec, const std::vector<llama_token> &prompt);

// Render one prefill chunk as a target batch; process it on the target with
// llama_process, then feed it back through spec_process so the draft context
// learns the prompt features. Positions start at offset.
llama_batch_ext *spec_prefill_batch(Spec *spec, const std::vector<llama_token> &prompt,
                                    std::size_t offset, std::size_t count, bool last_logits);

// After the final prefill chunk: rewind both contexts to before the last
// prompt token (it replays as the first verification entry) and begin.
bool spec_after_prefill(Spec *spec);

// Draft up to budget tokens for the next verification batch. An empty draft
// is a legal single-token verification step.
bool spec_draft(Spec *spec, std::uint32_t budget, std::vector<llama_token> &out);

// Render the verification batch [id_last, draft...] with logits on every
// entry; feed the result to llama_process, then call spec_process.
llama_batch_ext *spec_verify_batch(Spec *spec, const std::vector<llama_token> &draft);

// Drive the draft model from the verification batch just processed.
bool spec_process(Spec *spec);

// Feed the target sampler decisions (common_sampler_sample_and_accept_n
// semantics) and trim both contexts to the accepted length. committed holds
// the tokens to emit, cut just past the first end-of-turn token.
bool spec_commit(Spec *spec, const std::vector<llama_token> &ids, std::vector<llama_token> &committed);

}  // namespace basalt
