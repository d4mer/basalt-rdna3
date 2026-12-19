#include <algorithm>
#include <cassert>
#include <vector>
#include <cstdint>
#include <random>
#include <cstdio>
// Opt-in Linux HIP hybrid: pack only profile-ranked GPU misses first.
// No change to membership, quantization, or the source tensors.
static uint64_t hip_hot_layout(std::vector<uint64_t>& offsets,
        const std::vector<std::pair<int32_t,int32_t>>& rank,
        int64_t ne, const std::vector<uint64_t>& sizes, uint64_t total,
        uint64_t absent, uint64_t limit, const std::vector<uint64_t>& misses) {
    if (misses.size()!=offsets.size() || !limit || ne <= 0 || sizes.empty() || offsets.size() / ne != sizes.size()
        || offsets.size() % ne) return 0;
    std::vector<uint64_t> dst(offsets.size(), absent);
    uint64_t used = 0;
    auto put = [&](size_t i) {
        if (offsets[i] == absent || dst[i] != absent) return true;
        const uint64_t n = sizes[i / ne];
        if (!n || n > total - used) return false;
        dst[i] = used;
        used += n;
        return true;
    };
    for (auto [l,e] : rank) {
        if (l < 0 || (size_t)l >= sizes.size() || e < 0 || e >= ne) return 0;
        size_t i = (size_t)l * ne + e;
        if (misses[i]!=absent && sizes[l] <= limit - used && !put(i)) return 0;
    }
    // Profiles can be truncated. Fill spare room with other GPU misses,
    // interleaving layers rather than exhausting the first card's half.
    for (int64_t e=0; e<ne && used<limit; ++e)
        for (size_t l=0; l<sizes.size(); ++l) {
            const size_t i=l*ne+e;
            if (misses[i]!=absent && sizes[l]<=limit-used && !put(i)) return 0;
        }
    const uint64_t hot = used;
    if (!hot) return 0;
    for (size_t i=0; i<offsets.size(); ++i) if (!put(i)) return 0;
    if (used != total) return 0;
    offsets.swap(dst);
    return hot;
}
int main(){
 std::mt19937 g(42);
 for(int k=0;k<10000;k++){
  std::vector<uint64_t> sz={64,96,112,128},off(128,UINT64_MAX);
  std::vector<std::pair<int32_t,int32_t>> r;
  uint64_t n=0;
  for(int i=0;i<128;i++){if(g()%3){off[i]=n;n+=sz[i/32];}r.emplace_back(i/32,i%32);}
  std::shuffle(r.begin(),r.end(),g);r.push_back(r.front());
  auto orig=off;auto misses=off;for(auto& x:misses) if(g()%2)x=UINT64_MAX;auto limit=g()%14000;
  auto h=hip_hot_layout(off,r,32,sz,n,UINT64_MAX,limit,misses);
  assert(h<=limit);uint64_t used=0;
  for(int j=0;j<128;j++){auto [l,e]=r[j];auto i=l*32+e;
   if(misses[i]!=UINT64_MAX && sz[l]<=limit-used){assert(off[i]==used);used+=sz[l];}}
  assert(used==h);
  std::vector<int> seen(n/16);
  for(int i=0;i<128;i++){
   assert((off[i]==UINT64_MAX)==(orig[i]==UINT64_MAX));
   if(off[i]==UINT64_MAX)continue;
   if(off[i]<h)assert(misses[i]!=UINT64_MAX);
   auto end=off[i]+sz[i/32];assert(end<=n && (off[i]>=h || end<=h));
   for(auto j=off[i];j<end;j+=16)assert(++seen.at(j/16)==1);
  }
  assert(std::count(seen.begin(),seen.end(),1)==int(n/16));
  r.insert(r.begin(),{-1,0});auto tmp=off;
  assert(!hip_hot_layout(tmp,r,32,sz,n,UINT64_MAX,1000,misses)&&tmp==off);
 }
 std::vector<uint64_t> o={0,64,128,192}, m={UINT64_MAX,64,UINT64_MAX,192};
 assert(hip_hot_layout(o,{{0,0}},2,{64,64},256,UINT64_MAX,256,m)==128);
 assert(o[1]<128 && o[3]<128 && o[0]>=128 && o[2]>=128);
 puts("10000 layouts and truncated profile passed");
}
