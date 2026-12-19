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
int main(int argc,char** argv){
 assert(argc==2);FILE* f=fopen(argv[1],"rb"); assert(f);fseek(f,24,SEEK_SET);
 std::vector<std::pair<int32_t,int32_t>> r;
 std::vector<int> seen(24576);
 for(int j=0;j<24576;j++){uint16_t a[2];assert(fread(a,2,2,f)==2);assert(a[0]<48&&a[1]<512);assert(++seen[a[0]*512+a[1]]==1);r.emplace_back(a[0],a[1]);}fclose(f);
 for(int shift:{0,100,500}){
 std::vector<uint64_t> o(24576),m(24576,0),sz(48,3ull<<20);
 int gpu[2]={4753,3891};
 for(auto [l,e]:r)if(gpu[l/24]>0){gpu[l/24]--;m[l*512+e]=UINT64_MAX;}
 for(int j=0;j<24576;j++)o[j]=sz[0]*j;
 std::rotate(r.begin(),r.begin()+shift,r.end());
 auto h=hip_hot_layout(o,r,512,sz,sz[0]*24576,UINT64_MAX,8ull<<30,m);
 int n=0;for(int j=0;j<24576;j++)if(o[j]<h){assert(m[j]!=UINT64_MAX);n++;}
 assert(n==2730);printf("shift %d: %d pinned, 0 GPU hits\n",shift,n);}
}
