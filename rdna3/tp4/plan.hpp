#pragma once
#include "strata/core/batch_rows.hpp"
namespace strata::core {
struct Tp4Plan {
 int n=0, row[8]{}, count[4]{};
 int32_t tok[8]{};
 int64_t pos[8]{};
 bool prepare(int size,const int* r,const int32_t* t,const int64_t* p,int64_t cap){
  *this={};
  if(!r||!t||!p||size<1||size>8)return false;
  for(int i=0;i<size;i++)if(p[i]<0||p[i]>=cap)return false;
  if(batch_rows_error(r,size,p,4,8,0,false,0))return false;
  for(int i=0;i<size;i++){
   if(++count[r[i]]>2)return false;
   row[i]=r[i];tok[i]=t[i];pos[i]=p[i];
  }
  n=size;return true;
 }
 bool matches(int s,const int* r,const int32_t* t,const int64_t* p)const{
  if(!n||s!=n)return false;
  for(int i=0;i<n;i++)if(row[i]!=r[i]||tok[i]!=t[i]||pos[i]!=p[i])return false;
  return true;
 }
 bool accepts(const int* k,unsigned constrained)const{
  if(!n||!k)return false;
  for(int b=0;b<4;b++)if(k[b]<(count[b]>0)||k[b]>count[b]||((constrained>>b&1)&&k[b]>1))return false;
  return true;
 }
};
}
