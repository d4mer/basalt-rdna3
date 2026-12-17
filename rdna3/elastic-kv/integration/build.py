from pathlib import Path
import subprocess as sp
w=Path.cwd()
base=w.parent
cmds=sp.check_output(['ninja','-t','commands','basalt-rdna3'],cwd='../build-mmq',text=True).splitlines()
def sub(a,b):
 global x
 assert x.count(a)==1,(a,x.count(a))
 x=x.replace(a,b)
objs=[]
for f in ['layer','conversation_snapshot','generate']:
 path='src/'+('program' if f=='generate' else 'core')+'/'+f+'.cpp'
 orig=base/'runtime'/path
 x=(orig if f!='generate' else base/'grammar-lab/generate.cpp').read_text()
 if f=='layer':
  sub('if ((h = kv_host_alloc(bytes)) == nullptr ||\n            cudaHostGetDevicePointer','''if (ek::owner>=0) {
            if(!st.kv_int8||st.kv_hybrid||st.kv_q4||p.mode!=1||hrows*s.head_dim!=128ULL*1024*1024||strata::kernels::KV_Q8_GROUP!=64) return 0;
            d=ek::alloc(); if(!d)return 0;
        } else if ((h = kv_host_alloc(bytes)) == nullptr ||
            cudaHostGetDevicePointer''')
  sub('        g_kv_host_bytes += bytes;\n        Cursor hc{d};\n        if','        if(ek::owner<0)g_kv_host_bytes += bytes;\n        Cursor hc{d};\n        if')
 elif f=='generate':
  sub('auto u = std::make_unique<strata::core::SessionState>();','ek::Scope scope(b); auto u = std::make_unique<strata::core::SessionState>();')
  sub('if (slot_copy_direct) {\n                if (!direct_slot_copy(true','''if(!ek::reserve(b,upto,admit_max_new)){e="elastic host KV reserve failed";return false;}
            if (slot_copy_direct) {
                if (!direct_slot_copy(true''')
 else:
  for a,b in [('dst, src, n, false, side','false, side'),('dst[i], src[i], sizes[i], queued','queued')]:
   sub('conversation_detail::copy_nonblocking('+a+')','ek::split('+a.rsplit(', '+b,1)[0]+', [&](void* p,const void* q,size_t z){return conversation_detail::copy_nonblocking(p,q,z,'+b+');})')
 out=w/orig.name
 out.write_text('#include "elastic.hpp"\n'+x)
 obj='CMakeFiles/'+('strata' if f=='generate' else 'strata_engine')+'.dir/'+path+'.o'
 c=next(c for c in cmds if ' -c '+str(orig) in c)
 o=str(w/(f+'.o'))
 c=c.replace(str(orig),str(out)).replace(obj,o).replace(' -c ',' -I'+str(orig.parent)+' -c ')
 if not Path(o).exists() or Path(o).stat().st_mtime<max(Path(k).stat().st_mtime for k in ['build.py','elastic.hpp','bank.hpp']):
  print(f,flush=True);sp.run(c,cwd='../build-mmq',shell=True,check=True)
 objs.append(o)
c=cmds[-1].replace(obj,' '.join(objs)).replace('CMakeFiles/strata.dir/link.d',str(w/'link.d')).replace('-o basalt-rdna3 ','-o '+str(w/'basalt-json')+' ')
sp.run(c,cwd='../build-mmq',shell=True,check=True)
