import os,pathlib,mmap,random,time
P=pathlib.Path
pack=next(P('../ple8').glob('.hip-*/pack/native_experts.txt'))
source=P.home()/'models/freetoken/Qwen3.8-Flash-Next-UD-Q4_K_XL'
r=random.Random(23)
f=open('view/experts.bin','rb')
m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
m.madvise(mmap.MADV_RANDOM)
count=0
for l,line in enumerate(pack.read_text().splitlines()[1:]):
 x=line.split();idx,gu,d,base,blob,*roles=map(int,x[:8]);assert idx==l
 sizes=[640*2560//256*{12:144,13:176}[gu]]*2+[640*2560//32*{7:24,8:34}[d]]
 assert sum(sizes)==blob
 names=x[8].split(',')
 if len(names)==1:names*=3
 for e in [0,r.randrange(1,511),511]:
  at=base+e*blob
  for name,k,o in zip(names,sizes,roles):
   with open(source/name,'rb') as orig:
    for j in [0,r.randrange(0,k-4096),k-4096]:
     expected=os.pread(orig.fileno(),4096,o+k*e+j)
     assert len(expected)==4096 and m[at+j:at+j+4096]==expected,(l,e,name,j)
     count+=1
   at+=k
assert len(m)==77017907200+3993600 and not any(m[-3993600:])
m.madvise(mmap.MADV_DONTNEED)
os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
start=time.monotonic();n=128<<20
m.madvise(mmap.MADV_SEQUENTIAL)
v=sum(m[i] for i in range(0,n,4096));elapsed=time.monotonic()-start
m.madvise(mmap.MADV_DONTNEED)
os.posix_fadvise(f.fileno(),0,n,os.POSIX_FADV_DONTNEED)
assert v==sum(m[i] for i in range(0,n,4096))
print(count,'4KiB samples matched, padding OK, reread OK, sequential MiB/s',round(128/elapsed,1))
