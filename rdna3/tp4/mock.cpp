#include <cassert>
#include <string>
#include <array>
#include <cstdint>
#include <atomic>
#include <cstdio>
namespace strata::core {
struct OnDevice {explicit OnDevice(int){}};
using PoolMultiFn=void(*)();
struct Slot {int max_cells=262144;};
struct Verifier {
 Verifier *tp_peer_=nullptr,*next_=nullptr;
 bool tp_=true,tp_head_=false,last_batch_=false;
 struct {int rank;} tpl_;
 int device_=0,max_t_=8,tp_head_row0_=0,cs_=0,last_t_=0;
 void *tp_head_half_=nullptr;
 bool (*pre_launch_)(int,std::string&)=nullptr;
 std::atomic<bool> released_{false},b_running_{false};
 Slot slot[4];std::array<Slot*,4> slots_={slot,slot+1,slot+2,slot+3};
 int last_rows_[8],last_tokens_[8];int64_t last_pos_b_[8];
 int commits=0; bool ready=true;
 bool stage_batch(const int*r,int n,int,const int*t,const int64_t*p,std::string&){
  last_t_=n;last_batch_=true;for(int i=0;i<n;i++){last_rows_[i]=r[i];last_tokens_[i]=t[i];last_pos_b_[i]=p[i];}return ready;}
 bool tp4_execute(PoolMultiFn,void*,int*,std::string&){return ready;}
 void release_gpu_waits(int){released_=true;}
 bool commit_slot_prefixes(const int*k,std::string&e){++commits;return !next_||next_->commit_slot_prefixes(k,e);}
};
}
#include "controller.inc"
using namespace strata::core;
int main(){
 for(int mode=0;mode<9;mode++){
 Verifier a,b;a.tpl_.rank=0;b.tpl_.rank=1;a.next_=a.tp_peer_=&b;b.tp_peer_=&a;b.tp_head_=true;b.device_=1;
 int r[]={3,3,1,1,2,2,0,0},t[]={1,2,3,4,5,6,7,8},k[]={1,2,1,2},out[8];int64_t p[]={262142,262143,30,31,100,101,0,1};
 std::string e;Tp4Pair x;
 if(mode==1)b.ready=false;
 if(mode==2)a.next_=nullptr;
 if(mode==3)b.slot[3].max_cells--;
 bool ok=x.stage(a,8,r,t,p,e);
 if(mode>=1&&mode<=3){assert(!ok);continue;}
 assert(ok);
 if(mode==4){assert(!x.commit_completed(a,k,0,e));continue;}
 if(mode==5)a.ready=false;
 ok=x.execute(+[]{},nullptr,out,e);
 if(mode==5){assert(!ok&&a.released_&&b.released_);continue;}
 assert(ok);
 if(mode==6)b.last_tokens_[2]++;
 if(mode==7)b.last_pos_b_[4]++;
 ok=x.commit_completed(a,k,mode==8?8:1,e);
 assert(ok==(mode==0));assert(!x.commit_completed(a,k,0,e));
 assert(a.commits==(mode==0)&&b.commits==(mode==0));
 }
 puts("9 peer tests passed");
}
