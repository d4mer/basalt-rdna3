#include <algorithm>
#include <cassert>
#include <vector>
#include <cstdint>
#include <random>
#include <cstdio>
// Opt-in Linux HIP hybrid: pack profile-ranked resident experts first.
// No change to membership, quantization, or the source tensors.
static uint64_t hip_hot_layout(std::vector<uint64_t>& offsets,
        const std::vector<std::pair<int32_t,int32_t>>& rank,
        int64_t ne, const std::vector<uint64_t>& sizes, uint64_t total,
        uint64_t absent, uint64_t limit) {
    if (!limit || ne <= 0 || sizes.empty() || offsets.size() / ne != sizes.size()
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
        if (sizes[l] <= limit - used && !put(i)) return 0;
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
  auto orig=off;auto limit=g()%14000;
  auto h=hip_hot_layout(off,r,32,sz,n,UINT64_MAX,limit);
  assert(h<=limit);uint64_t used=0;
  for(int j=0;j<128;j++){auto [l,e]=r[j];auto i=l*32+e;
   if(orig[i]!=UINT64_MAX && sz[l]<=limit-used){assert(off[i]==used);used+=sz[l];}}
  assert(used==h);
  std::vector<int> seen(n/16);
  for(int i=0;i<128;i++){
   assert((off[i]==UINT64_MAX)==(orig[i]==UINT64_MAX));
   if(off[i]==UINT64_MAX)continue;
   auto end=off[i]+sz[i/32];assert(end<=n && (off[i]>=h || end<=h));
   for(auto j=off[i];j<end;j+=16)assert(++seen.at(j/16)==1);
  }
  assert(std::count(seen.begin(),seen.end(),1)==int(n/16));
  r.insert(r.begin(),{-1,0});auto tmp=off;
  assert(!hip_hot_layout(tmp,r,32,sz,n,UINT64_MAX,1000)&&tmp==off);
 }
 puts("10000 layouts passed");
}
