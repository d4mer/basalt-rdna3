#include "bank.hpp"
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
void report(){std::ifstream f("/proc/self/status");std::string l;while(getline(f,l))if(l.starts_with("VmLck")||l.starts_with("VmRSS"))std::cout<<l<<" ";std::cout<<std::endl;}
#define C(x) assert((x)==hipSuccess)
__global__ void stamp(unsigned char*p,int n,int v){int i=blockDim.x*blockIdx.x+threadIdx.x;if(i<n)p[i]=v;}
int main(){
 Bank a,b;
 assert(!a.ensure(262145));
 for(int step=1;step<=8;++step){
 int t=step*32768;
 C(hipSetDevice(step%2));
 assert(!a.ensure(t,step*4-1)&&a.held==4*(step-1));
 assert(a.ensure(t)&&b.ensure(t));
 for(int i=0;i<4;i++){
 auto w=a.width(i);auto p=a.at(i,step-1);
 stamp<<<w/256,256>>>(p,w,10*i+step);
 C(hipDeviceSynchronize());
 C(hipSetDevice((step+1)%2));
 C(copy_region(b,a,i,0,step*w,nullptr));
 C(hipDeviceSynchronize());
 for(int j=0;j<step;++j){
 auto q=b.at(i,j);
 for(size_t k=0;k<w;k++)assert(q[k]==10*i+j+1);
 }
 }
 report();
 }
 a.trim(32768);b.trim(32768);report();
 assert(a.ensure(65536));
 for(int i=0;i<4;i++){assert(*a.at(i,0)==10*i+1);assert(*a.at(i,1)==0);}
 puts("PASS");
}
