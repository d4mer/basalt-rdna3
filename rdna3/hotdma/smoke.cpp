#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define OK(x) do { auto rc=(x);if(rc!=hipSuccess){fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(rc));return 1;} }while(0)
int main(){
 constexpr size_t n=64u<<20;
 void *h,*alias,*d; if(posix_memalign(&h,4096,n))return 1;
 auto out=malloc(n);if(!out)return 1;
 for(size_t j=0;j<n;j++)((unsigned char*)h)[j]=j*31+(j>>16);
 OK(hipSetDevice(0));OK(hipHostRegister(h,n,hipHostRegisterPortable|hipHostRegisterMapped));
 OK(hipHostGetDevicePointer(&alias,h,0));
 for(int i=0;i<2;++i){
  OK(hipSetDevice(i));hipStream_t s;OK(hipStreamCreate(&s));OK(hipMalloc(&d,n));
  memset(out,0,n);OK(hipMemcpyAsync(d,h,n,hipMemcpyHostToDevice,s));OK(hipStreamSynchronize(s));
  OK(hipMemcpy(out,d,n,hipMemcpyDeviceToHost));if(memcmp(out,h,n))return 2;
  OK(hipFree(d));OK(hipStreamDestroy(s));printf("GPU%d 64 MiB verified\n",i);
 }
 OK(hipSetDevice(0));OK(hipHostUnregister(h));free(out);free(h);
}
