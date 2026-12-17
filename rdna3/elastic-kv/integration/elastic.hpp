#pragma once
#include "bank.hpp"
#include <vector>
#include <algorithm>
#include <cstdlib>
namespace ek {
struct Item {int slot;Bank* bank;};
inline std::vector<Item> banks;
inline thread_local int owner=-1;
struct Scope{Scope(int b){owner=b;} ~Scope(){owner=-1;}};
inline unsigned char* alloc(){
 auto a=new Bank;
 if(!a->ensure(32768)){delete a;return nullptr;}
 banks.push_back({owner,a});
 std::fprintf(stderr,"EK init slot=%d banks=%zu\n",owner,banks.size());
 return a->p;
}
inline bool reserve(int b,long long used,long long extra){
 if(used<0||used>262144||extra<0)return false;
 int cells=std::min(262144LL,used+std::min(extra,262144LL)+512);
 int count=0;bool shrink=false;
 for(auto [s,a]:banks)if(s==b){++count;shrink|=a->held>4*((cells+32767)/32768);}
 if(count!=12){std::fprintf(stderr,"EK unexpected banks=%d\n",count);return false;}
 int orig;if(hipGetDevice(&orig)!=hipSuccess)return false;
 if(shrink){
   for(int g=0;g<2;g++)if(hipSetDevice(g)!=hipSuccess||hipDeviceSynchronize()!=hipSuccess){(void)hipSetDevice(orig);return false;}
   if(hipSetDevice(orig)!=hipSuccess)return false;
 }
 try{
   for(auto [s,a]:banks)if(s==b&&!a->ensure(cells))return false;
   if(shrink)for(auto [s,a]:banks)if(s==b)a->trim(cells);
 }catch(...){return false;}
 int mib=0;for(auto [s,a]:banks)mib+=a->held/4*33;
 std::fprintf(stderr,"EK slot=%d need=%d banks=%d total=%dMiB\n",b,cells,count,mib);
 return true;
}
inline size_t bound(const void* ptr,size_t n){
 for(auto [s,a]:banks){
   uintptr_t x=(uintptr_t)ptr-(uintptr_t)a->p;
   if(x>=Bank::total)continue;
   size_t w=x<256*Bank::M?16*Bank::M:Bank::M/2;
   size_t idx=(x/w)%8;
   if(idx>=size_t(a->held/4))return 0;
   return std::min(n,w-x%w);
 }
 return n;
}
template<class F> inline hipError_t split(void*d,const void*s,size_t n,F copy){
 auto p=(unsigned char*)d;auto q=(const unsigned char*)s;
 while(n){
   size_t z=bound(p,bound(q,n));if(!z)return hipErrorInvalidValue;
   auto r=copy(p,q,z);if(r!=hipSuccess)return r;
   p+=z;q+=z;n-=z;
 }
 return hipSuccess;
}
}
