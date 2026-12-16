#include "plan.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
int main(){
 int order[]={0,1,2,3},cases=0;
 int32_t t[8]={1,2,3,4,5,6,7,8};
 int64_t p[8];int r[8];
 strata::core::Tp4Plan a;
 do{
 for(int slots=1;slots<=4;slots++)for(int width=1;width<=2;width++){
 int n=slots*width;
 for(int i=0;i<n;i++){r[i]=order[i/width];p[i]=r[i]*87380+i%width;}
 assert(a.prepare(n,r,t,p,262144));
 assert(a.matches(n,r,t,p));t[0]++;assert(!a.matches(n,r,t,p));t[0]--;
 for(int m=0;m<16;m++)for(unsigned g=0;g<16;g++){
 int k[4]={};bool ok=true;
 for(int j=0;j<slots;j++){int b=order[j];k[b]=1+((m>>b)&1);if(k[b]==2&&(width==1||(g>>b&1)))ok=false;}
 assert(a.accepts(k,g)==ok);cases++;
 }
 }
 }while(std::next_permutation(order,order+4));
 p[0]=262144;assert(!a.prepare(8,r,t,p,262144));
 p[0]=0;p[1]=2;assert(!a.prepare(8,r,t,p,262144));
 assert(!a.prepare(9,r,t,p,262144));
 puts("PASS");printf("%d cases\n",cases);
}
