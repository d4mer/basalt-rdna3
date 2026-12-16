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
