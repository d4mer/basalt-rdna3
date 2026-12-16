from pathlib import Path
src=Path('../../grammar-lab/generate.cpp').read_text()
i=src.index('int A = 0;',src.index('HIP split MTP rotating'))
layout=src[i:src.index('if (S == 0)',i)]
j=src.index('std::vector<int> keep(bs.size()',i)
accept=src[j:src.index('if (!(batch_mtp ?',j)]
code=Path('mock.cpp').read_text().split('int main()')[0]+'''
#include <algorithm>
#include <vector>
#include "strata/core/serve_stop_bound.hpp"
struct BSlot{bool active=false,draft_ready=true,stop=false;int x=1,draft[1]={3};int64_t p=0,produced=0,max_new=20;SlotHold hold{};};
struct Gate{int mask; bool active(int b){return mask>>b&1;}bool pick(int,Verifier&,int,int&){return true;}};
bool test(int mask,int gm,int limit,int mode){
 std::array<BSlot,4> bs;size_t next_slot=0;std::string err;Gate gate{gm};
 struct {int64_t max_context=262144;std::vector<int> eos_ids={7};} o;
 int seen=0;
 for(int b=0;b<4;b++){
  auto& v=bs[b];v.active=mask>>b&1;v.p=mode==4?262142:30000*b;v.stop=mode==2;v.max_new=mode==3?1:20;
  if(mode==1)v.draft[0]=7;
 }
 for(int z=0;z<4;z++){
  Verifier ver,other;ver.tpl_.rank=0;other.tpl_.rank=1;ver.next_=ver.tp_peer_=&other;other.tp_peer_=&ver;other.tp_head_=true;other.device_=1;
  bool batch_mtp=true;int row_limit=limit,S=0,rows[8],first[8],active[8],tok[8],outb[8]={};int64_t pos[8];
'''+layout+'''
  assert(S<=limit&&A>0&&S==2*A);
  Tp4Pair ctrl;assert(ctrl.stage(ver,S,rows,tok,pos,err));
  assert(ctrl.execute(+[]{},nullptr,outb,err));
  for(int t=0;t<S;t+=2)outb[t]=mode==5?42:tok[t+1];
'''+accept+'''
  for(int a=0;a<A;a++){int b=active[a];seen|=1<<b;assert(keep[b]==((mode||gate.active(b))?1:2));}
  assert(ctrl.commit_completed(ver,keep.data(),gm,err));
  assert(ver.commits==1&&other.commits==1);
 }
 return seen==mask;
}
int main(){int n=0;for(int limit:{4,6})for(int mask=1;mask<16;mask++)for(int gm=0;gm<16;gm++)for(int m=0;m<6;m++){assert(test(mask,gm,limit,m));++n;}printf("%d rotation cases passed\\n",n);}
'''
Path('scheduler.cpp').write_text(code)
