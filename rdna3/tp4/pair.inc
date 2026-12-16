#include "plan.hpp"
namespace strata::core {
struct Tp4Pair {
 Tp4Plan plan;
 Verifier *owner=nullptr,*peer=nullptr;
 Tp4Pair()=default; Tp4Pair(const Tp4Pair&)=delete; Tp4Pair& operator=(const Tp4Pair&)=delete;
 enum Phase {fresh, staged, completed, done, failed} phase=fresh;
 [[gnu::used]] bool stage(Verifier& a,int n,const int* r,const int32_t* t,const int64_t* p,std::string& err){
  if(phase!=fresh){err="TP4: invalid stage";return false;}
  phase=failed;
  auto b=a.tp_peer_;
  if(!b||b->tp_peer_!=&a||!a.tp_||!b->tp_||a.tpl_.rank!=0||b->tpl_.rank!=1||
     a.device_==b->device_||a.next_!=b||b->next_||a.tp_head_||!b->tp_head_||
     !plan.prepare(n,r,t,p,262144)){err="TP4: invalid pair or layout";return false;}
  for(auto x:{&a,b}){
   if(x->slots_.size()!=4||x->max_t_<n||x->released_.load()||x->b_running_.load()){
    err="TP4: rank unavailable";return false;}
   for(int i=0;i<n;i++)if(!x->slots_[r[i]]||p[i]>=x->slots_[r[i]]->max_cells){
    err="TP4: context overflow";return false;}
  }
  for(auto x:{&a,b}){
   const OnDevice guard(x->device_);
   if(x->pre_launch_ && !x->pre_launch_(x->cs_,err))return false;
#if __has_include("strata/core/geometry_selected.hpp")
   if(x->hs_avail_ && x->hs_mode_)x->tp_hs_mode(false);
#endif
   if(x->tp_head_row0_!=0||x->tp_head_half_!=nullptr){err="TP4 requires whole output head";return false;}
   if(!x->stage_batch(plan.row,n,0,plan.tok,plan.pos,err))return false;
  }
  owner=&a;peer=b;phase=staged;return true;
 }
 [[gnu::used]] bool execute(PoolMultiFn pool,void* user,int32_t* out,std::string& err){
  if(phase!=staged||!pool||!out||owner->tp_peer_!=peer){phase=failed;err="TP4: invalid launch";return false;}
  phase=failed;
  if(!owner->tp4_execute(pool,user,out,err)){
   for(auto x:{owner,peer}) (void)x->release_gpu_waits(5000);
   return false;
  }
  phase=completed;return true;
 }
 // Only after both windows complete and the head rank resolves grammar.
 // A failed commit invalidates the pair; never retry a partial update.
 [[gnu::used]] bool commit_completed(Verifier& a,const int* keep,unsigned grammar,std::string& err){
  bool valid=phase==completed&&plan.accepts(keep,grammar);
  phase=failed;
  if(!valid||owner!=&a||peer!=a.tp_peer_||peer->tp_peer_!=owner){err="TP4: invalid prefix";return false;}
  for(auto x:{&a,a.tp_peer_})
   if(!x->last_batch_||!plan.matches(x->last_t_,x->last_rows_,x->last_tokens_,x->last_pos_b_)){
    err="TP4: rank mismatch";return false;}
  if(!a.commit_slot_prefixes(keep,err))return false; // next_ forwards once
  phase=done;return true;
 }
};
}
namespace strata::core {
bool Verifier::tp4_execute(PoolMultiFn pool,void* user,int32_t* out,std::string& err){
    using namespace strata::kernels;
    Verifier* v[2]={this,tp_peer_};
    const int T=last_t_;
    const int64_t pos0=last_pos_b_[0];
    const auto& g=*g_;
    auto t0=Clock::now();
    for(auto x:v){
        if(!x->last_batch_||x->last_t_!=T||!x->h_ple_flag_||!x->ss_->ple.ready()||!x->ple_stage()){
            err="TP4: invalid PLE staging";return false;
        }
    }
    // the epoch (both graphs are idle here: the previous window was synced)
    if (tp_epoch_ > 0xF0000000u) {
        for (Verifier* x : v) {
            if (x->tpl_.flag_h != nullptr) *(volatile uint32_t*) x->tpl_.flag_h = 0;
            else if (x->tpl_.flag_dev >= 0) tp_flag_store(nullptr, x->tpl_.flag, x->tpl_.flag_dev, 0, nullptr);   // (the VRAM word, synchronous)
            *(volatile uint32_t*) x->h_ple_flag_ = 0;
        }
        tp_epoch_ = 0;
    }
    tp_epoch_ += 256;
    for (Verifier* x : v) {
        x->tp_epoch_ = tp_epoch_;
        *(volatile uint32_t*) x->h_tp_epoch_ = tp_epoch_;
#if defined(STRATA_TP_RACE_TEST)
        static const uint32_t race_delay = [] { const char* v = std::getenv("STRATA_TP_RACE_DELAY"); return v ? (uint32_t) std::atoi(v) : 0u; }();
        ((volatile uint32_t*) x->h_tp_epoch_)[1] = race_delay;
#endif
        if (x->trace_h_ != nullptr) std::memset(x->trace_h_, 0, x->trace_n_ * 8);
        if (x->ar_on() && x->h_plan_err_ != nullptr) *(volatile uint32_t*) x->h_plan_err_ = 0;
    }
    // stage_batch has gathered each rank's PLE page from the slot-specific history.
    for(Verifier* x:v) *(volatile uint32_t*)x->h_ple_flag_=tp_epoch_+1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    for (Verifier* x : v)
        if (x->adapt_gate_ != nullptr && x->adapt_gate_->active.load(std::memory_order_acquire) && x->ar_on() &&
            !x->adapt_gate_wait((int32_t) g.n_layers, err))
            return false;
    {   // (the two launches' host time: a graph of ~1,100 nodes costs the runtime per node; ms_launch reports it)
        const Clock::time_point tl = Clock::now();
        for (Verifier* x : v) {
            const OnDevice on(x->device_);
            const cudaError_t le = x->launch_window(x->exec_bm_.at(x->bkey(x->last_rows_,T,0)));
            x->trace_ev("LAUNCHED", -1, -1, (int64_t) le);
            if (le != cudaSuccess) {
                err = std::string("verify: launch: ") + cudaGetErrorString(le);
                // [claude] review M4: the card launched first spins on the rings: let it go (else ~Verifier waits forever)
                for (Verifier* y : v) if (y != x) (void) y->release_gpu_waits(5000);
                return false;
            }
            (void) x->window_query();
        }
        ms_launch += ms_since(tl);
    }
    // the card whose layers come first is served first (its layer 0 gathers the PLE rows for both)
    Verifier* first = tp_lb_ <= tp_peer_->tp_lb_ ? this : tp_peer_;
    Verifier* second = first == this ? tp_peer_ : this;
    // [claude] review M4: a failure while serving leaves both windows spinning: release both cards' waits
    if (!first->serve_rings(T, pool, user, false, nullptr, nullptr, err) ||
        !second->serve_rings(T, pool, user, false, nullptr, nullptr, err)) {
        for (Verifier* x : v) (void) x->release_gpu_waits(5000);
        return false;
    }
    progress_at("verify window: waiting for the GPUs to finish the window", (int64_t) T);
    for (Verifier* x : v) {
        const OnDevice on(x->device_);
        x->trace_ev("SYNC", -1, -1, 0);
        const cudaError_t se = x->window_sync();
        x->trace_ev("SYNCED", -1, -1, (int64_t) se);
        if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (x->ar_on() && x->h_plan_err_ != nullptr && *(volatile uint32_t*) x->h_plan_err_ != 0) {
            *(volatile uint32_t*) x->h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        x->commit_pending_ = false;
        if (x->copy_used_) {
            if(cudaStreamSynchronize(x->copy_)!=cudaSuccess){err="TP4 DMA failed";return false;}
            x->copy_used_ = false;
        }
        if (x->prof_on_) x->collect_profile();
#if __has_include("strata/core/geometry_selected.hpp")
        tp_xtrace_dump(x->device_, T);
#endif
        ++x->windows;
    }
    Verifier* h = tp_head_ ? this : tp_peer_;
    const OnDevice on_h(h->device_);

    if(!h->sample_rows(T,err))return false;
    for(int t=0;t<T;t++)out[t]=((volatile int32_t*)h->h_out_)[t];
    h->note_nonfinite(T,h->last_pos_b_);
    progress_beat();
    return true;
}
}
namespace strata::core {
// Owner must outlive the two verifiers; only destroy after their graphs have drained.
struct Tp4Bank {
    int dev[2]={-1,-1};
    SessionState slot[2][4]{};
    void* buf[2][4]{};
    bool initialized[2][4]{},resident[4]{},usable=false;
    Tp4Bank()=default;
    Tp4Bank(const Tp4Bank&)=delete;
    Tp4Bank& operator=(const Tp4Bank&)=delete;
    [[gnu::used]] ~Tp4Bank(){
        for(int r=0;r<2;r++)if(dev[r]>=0){
            OnDevice on(dev[r]);
            for(int b=0;b<4;b++)if(buf[r][b]){
                if(initialized[r][b])session_release(slot[r][b]);
                cudaFree(buf[r][b]);
            }
        }
    }
    [[gnu::used]] bool init(const ModelGeometry* tg,const int* devices,SessionState* primary,
                           int64_t k,Verifier* ranks,size_t reserve,std::string& err){
        if(!devices||!tg||!primary||!ranks||dev[0]>=0||devices[0]==devices[1]||devices[0]<0||devices[1]<0){
            err="TP4 invalid bank";return false;
        }
        for(int r=0;r<2;r++){
            dev[r]=devices[r]; OnDevice on(dev[r]);
            auto& main=primary[r];
            if(main.max_cells!=262144||!main.qsa_states||ranks[r].max_t()<8){
                err="TP4 needs full context and independent 8-row verifier";return false;
            }
            auto rope=&main.qsa_states[main.qsa_primary()];
            auto bytes=session_bytes(tg[r],main.max_cells,k,0,tg[r].n_layers,rope);
            size_t free_b=0,total=0;
            if(!bytes||cudaMemGetInfo(&free_b,&total)!=cudaSuccess||free_b<reserve||bytes>(free_b-reserve)/4){
                err="TP4 insufficient VRAM for four slot shards plus reserve";return false;
            }
            for(int b=0;b<4;b++){
                if(cudaMalloc(&buf[r][b],bytes)!=cudaSuccess||
                   !session_init(tg[r],main.max_cells,k,buf[r][b],slot[r][b],0,tg[r].n_layers,rope)){
                    err="TP4 shard allocation failed";return false;
                }
                initialized[r][b]=true;
                session_zero(slot[r][b],tg[r],nullptr,nullptr);
            }
            if(cudaDeviceSynchronize()!=cudaSuccess){err="TP4 shard zero failed";return false;}
        }
        for(int r=0;r<2;r++){
            std::vector<SessionState*> local;
            for(auto& q:slot[r])local.push_back(&q);
            if(!ranks[r].init_slots(local,err))return false;
            ranks[r].set_batch_graph_limit(8);
        }
        usable=true;return true;
    }
    [[gnu::used]] bool transfer(int b,const ModelGeometry& g,const ModelGeometry* tg,SessionState* const* split,
          const int64_t* lo,int64_t cells,bool into,std::string& err){
        if(!usable||b<0||b>=4||resident[b]==into||cells<0||cells>262144||!tg||!lo||!split||!split[0]||!split[1]){
            err="TP4 invalid transfer";return false;
        }
        usable=false;
        for(int r:dev){OnDevice on(r);if(cudaDeviceSynchronize()!=cudaSuccess){err="TP4 drain failed";return false;}}
        SessionState* dst[]={&slot[0][b],&slot[1][b]};
        if(!tp_state_move(g,tg,split,dev,2,lo,dst,dev,cells,into,err,0))return false;
        resident[b]=into;usable=true;return true;
    }
};
}
