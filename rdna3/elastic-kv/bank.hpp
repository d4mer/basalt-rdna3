#pragma once
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <stdexcept>
#include <cstdio>
// Single scheduler owner. Resize only after all users have fenced.
// One Flash-Next QSA layer, 262144 cells, 512 bytes each K/V, group 64.
struct Bank {
 static constexpr size_t M=1<<20, total=264*M;
 unsigned char *p;
 int held=0;
 static constexpr size_t width(int i){return i<2?16*M:M/2;}
 unsigned char* at(int i,int j){return p+(i<2?128*M*i:256*M+4*M*(i-2))+width(i)*j;}
 Bank():p((unsigned char*)mmap(nullptr,total,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0)){
   if(p==MAP_FAILED)throw std::bad_alloc();
 }
 Bank(const Bank&)=delete;
 Bank& operator=(const Bank&)=delete;
 void trim(int cells){
   if(cells<0||cells>262144)throw std::out_of_range("KV");
   int target=4*((cells+32767)/32768);
   while(held>target){
     int k=held-1;auto q=at(k%4,k/4);auto n=width(k%4);
     if(hipHostUnregister(q)!=hipSuccess)throw std::runtime_error("unregister");
     held--;
     if(mprotect(q,n,PROT_NONE)||madvise(q,n,MADV_DONTNEED))throw std::runtime_error("release");
   }
 }
 bool ensure(int cells,int fail=-1){
   if(cells<0||cells>262144)return false;
   int old=held,target=4*((cells+32767)/32768);
   while(held<target){
     auto q=at(held%4,held/4);auto n=width(held%4);
     if(mprotect(q,n,PROT_READ|PROT_WRITE)||held==fail||
        hipHostRegister(q,n,hipHostRegisterMapped|hipHostRegisterPortable)!=hipSuccess){
       if(mprotect(q,n,PROT_NONE)||madvise(q,n,MADV_DONTNEED))throw std::runtime_error("rollback");
       trim(old/4*32768);return false;
     }
     ++held;void*d=nullptr;
     if(hipHostGetDevicePointer(&d,q,0)!=hipSuccess||d!=q){trim(old/4*32768);return false;}
   }
   return true;
 }
 ~Bank(){trim(0);munmap(p,total);}
};
inline hipError_t copy_region(Bank& dst,Bank& src,int plane,size_t offset,size_t bytes,hipStream_t stream){
 if(plane<0||plane>3)return hipErrorInvalidValue;
 const auto w=Bank::width(plane),limit=w*((dst.held<src.held?dst.held:src.held)/4);
 if(offset>limit||bytes>limit-offset)return hipErrorInvalidValue;
 while(bytes){
   auto n=w-offset%w;if(n>bytes)n=bytes;
   auto e=hipMemcpyAsync(dst.at(plane,0)+offset,src.at(plane,0)+offset,n,hipMemcpyDefault,stream);
   if(e!=hipSuccess)return e;
   offset+=n;bytes-=n;
 }
 return hipSuccess;
}
