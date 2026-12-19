#include "llama.h"
#include <chrono>
#include <thread>
#include <vector>

struct llama_vocab {};
struct llama_model { llama_vocab vocab; };
struct llama_context { int samples = 0; bool endless = false; bool first = true; };
struct llama_batch_ext { std::vector<llama_token> ids; };
struct FakeSampler { std::vector<llama_sampler *> children; };

static llama_sampler *new_sampler() { return new llama_sampler{nullptr, new FakeSampler}; }

extern "C" {
llama_model_params llama_model_default_params() { return {}; }
llama_context_params llama_context_default_params() { return {}; }
llama_sampler_chain_params llama_sampler_chain_default_params() { return {}; }
void llama_backend_init() {}
llama_model *llama_model_load_from_file(const char *, llama_model_params) { return new llama_model; }
void llama_model_free(llama_model *m) { delete m; }
llama_context *llama_init_from_model(llama_model *, llama_context_params) { return new llama_context; }
void llama_free(llama_context *c) { delete c; }
uint32_t llama_n_ctx(const llama_context *) { return 4096; }
llama_memory_t llama_get_memory(const llama_context *c) { return reinterpret_cast<llama_memory_t>(const_cast<llama_context *>(c)); }
bool llama_memory_seq_rm(llama_memory_t, llama_seq_id, llama_pos, llama_pos) { return true; }
void llama_memory_clear(llama_memory_t mem, bool) { *reinterpret_cast<llama_context *>(mem) = {}; }
const llama_vocab *llama_model_get_vocab(const llama_model *m) { return &m->vocab; }
int32_t llama_vocab_n_tokens(const llama_vocab *) { return 128; }
bool llama_vocab_is_eog(const llama_vocab *, llama_token t) { return t == 2; }
llama_batch_ext *llama_batch_ext_init(llama_context *) { return new llama_batch_ext; }
void llama_batch_ext_free(llama_batch_ext *b) { delete b; }
void llama_batch_ext_clear(llama_batch_ext *b) { b->ids.clear(); }
int32_t llama_batch_ext_add_token(llama_batch_ext *b, llama_seq_id, llama_token t) {
    b->ids.push_back(t); return static_cast<int32_t>(b->ids.size() - 1);
}
bool llama_batch_ext_set_pos(llama_batch_ext *, int32_t, const llama_pos *) { return true; }
bool llama_batch_ext_set_output_logits(llama_batch_ext *, int32_t, bool) { return true; }
int32_t llama_process(llama_context *c, llama_process_type, llama_batch_ext *b) {
    if (c->first && !b->ids.empty()) { c->endless = b->ids[0] == 9; c->first = false; }
    return 0;
}
llama_sampler *llama_sampler_chain_init(llama_sampler_chain_params) { return new_sampler(); }
void llama_sampler_chain_add(llama_sampler *s, llama_sampler *child) { static_cast<FakeSampler *>(s->ctx)->children.push_back(child); }
llama_sampler *llama_sampler_init_greedy() { return new_sampler(); }
llama_sampler *llama_sampler_init_top_k(int32_t) { return new_sampler(); }
llama_sampler *llama_sampler_init_top_p(float, size_t) { return new_sampler(); }
llama_sampler *llama_sampler_init_min_p(float, size_t) { return new_sampler(); }
llama_sampler *llama_sampler_init_temp(float) { return new_sampler(); }
llama_sampler *llama_sampler_init_dist(uint32_t) { return new_sampler(); }
void llama_sampler_free(llama_sampler *s) {
    if (s) { auto *fake = static_cast<FakeSampler *>(s->ctx); for (auto *child : fake->children) llama_sampler_free(child); delete fake; delete s; }
}
llama_token llama_sampler_sample(llama_sampler *, llama_context *c, int32_t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    return c->endless || c->samples++ == 0 ? 7 : 2;
}
}
