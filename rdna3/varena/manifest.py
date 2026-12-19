from pathlib import Path
import struct,sys,hashlib
pack=Path('../ple8/Qwen-PLE8.basalt').resolve()
with pack.open('rb') as f:
 magic,ver,num,size=struct.unpack('<8sIIQ40x',f.read(64))
 assert magic==b'BASALTMF' and ver==2 and size==pack.stat().st_size
 sec={}
 for i in range(num):
  name,off,n,sha=struct.unpack('<64sQQ32s16x',f.read(128))
  assert off+n<=size
  sec[name.rstrip(b'\0').decode()]=(off,n,sha)
 o,n,h=sec['pack/native_experts.txt'];f.seek(o);data=f.read(n);assert hashlib.sha256(data).digest()==h
lines=data.decode().splitlines()[1:]
assert len(lines)==48
at=0
with open('parts','x') as out:
 for l,line in enumerate(lines):
  x=line.split()
  layer,gu,d,base,blob,*roles=map(int,x[:8])
  assert layer==l and base==at
  w={12:921600,13:1126400}[gu];v={7:1228800,8:1740800}[d]
  assert w+w+v==blob
  files=x[8].split(',')
  if len(files)==1:files*=3
  assert len(files)==3
  for e in range(512):
   for name,o,k in zip(files,roles,[w,w,v]):
    j=int(name.split('-of-')[0][-5:])-1
    assert j in (1,2)
    a,n,_=sec[f'hip/gguf/{j}']
    assert o>=0 and o+512*k<=n
    print(at,a+o+e*k,k,file=out);at+=k
assert at==77017907200
print(at,'bytes mapped')
