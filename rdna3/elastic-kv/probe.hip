#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#define C(x) do{auto e=(x);if(e){printf("%s: %s\n",#x,hipGetErrorString(e));return 1;}}while(0)
__global__ void touch(int *p,int n){p[n-1]+=2;p[n]+=3;}
int main(){
constexpr int b=1<<20,n=b/4;
auto p=(int*)mmap(nullptr,b*2,3,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
for(int i=0;i<2;i++){
C(hipHostRegister(p+n*i,b,hipHostRegisterMapped|hipHostRegisterPortable));
for(int g=0;g<2;g++){C(hipSetDevice(g));void*d;C(hipHostGetDevicePointer(&d,p+n*i,0));printf("gpu%d chunk%d identity=%d\n",g,i,d==p+n*i);if(d!=p+n*i)return 2;}}
for(int g=0;g<2;g++){C(hipSetDevice(g));touch<<<1,1>>>(p,n);C(hipDeviceSynchronize());printf("%d %d\n",p[n-1],p[n]);}
C(hipHostUnregister(p+n));C(hipHostRegister(p+n,b,hipHostRegisterMapped|hipHostRegisterPortable));touch<<<1,1>>>(p,n);C(hipDeviceSynchronize());printf("%d %d\n",p[n-1],p[n]);return p[n]!=9;}
