exec(open('build.py').read().split('def sub')[0])
src=base/'runtime/src/core'
x=(src/'conversation_snapshot_test.cpp').read_text().split('    void fill(')[0]
x=x.replace('st.n_pages = 24','st.n_pages = 65536').replace('alloc(st.idx_pooled,sizes[4]);','')
x=x[:x.index('                alloc(st.host.k_q,sizes[0]')] + '''
                auto p=ek::alloc();assert(p);
                st.host.k_q=(int8_t*)p; st.host.v_q=(int8_t*)(p+(128<<20));
                st.host.k_scale=(uint16_t*)(p+(256<<20));st.host.v_scale=(uint16_t*)(p+(260<<20));
''' +x[x.index('            }\n            sources[0]=mode?st.host.k_q:'):]
x+='''
};
}
int main(int argc,char**argv){
 cuda_check(cudaSetDevice(atoi(argv[1])));
 ek::Scope sc(0);
 Fixture a(kKvInt8,1),b(kKvInt8,1);
 std::string err;
 for(int n:{32768,32769,65537,190697,262144,8192}){
   ConversationKv image;
   for(auto [s,h]:ek::banks){h->trim(n);assert(h->ensure(n));}
   auto check=[&](bool ok){if(!ok){fprintf(stderr,"%s\\n",err.c_str());exit(1);}};
   auto bytes=[&](int i){return size_t((n+3)/4*4)*(i<2?512:16);};
   for(int i=0;i<4;i++)for(size_t k=0;k<bytes(i);k++)((uint8_t*)a.sources[i])[k]=i+k+k/257;
   check(conversation_kv_save(image,a.state,a.g,n,false,err));
   check(conversation_kv_copy(a.state,b.state,a.g,n,false,err,true));
   cuda_check(cudaDeviceSynchronize());
   for(int i=0;i<4;i++){assert(!memcmp(a.sources[i],b.sources[i],bytes(i)));memset(b.sources[i],0,bytes(i));}
   check(conversation_kv_restore(image,b.state,b.g,n,false,err));
   cuda_check(cudaDeviceSynchronize());
   for(int i=0;i<4;i++)assert(!memcmp(a.sources[i],b.sources[i],bytes(i)));
   printf("PASS %d\\n",n);fflush(stdout);
 }
}
'''
(w/'check.cpp').write_text('#include "elastic.hpp"\n#include <cassert>\n'+x)
obj='CMakeFiles/strata_engine.dir/src/core/conversation_snapshot.cpp.o'
c=next(c for c in cmds if ' -c '+str(src/'conversation_snapshot.cpp') in c)
c=c.replace(str(src/'conversation_snapshot.cpp'),str(w/'check.cpp')).replace(obj,str(w/'check.o')).replace(' -c ',' -UNDEBUG -I'+str(src)+' -c ')
sp.run(c,cwd='../build-mmq',shell=True,check=True)
c=cmds[-1].replace('CMakeFiles/strata.dir/src/program/generate.cpp.o',str(w/'check.o')+' '+str(w/'conversation_snapshot.o')).replace('CMakeFiles/strata.dir/link.d',str(w/'check.d')).replace('-o basalt-rdna3 ','-o '+str(w/'check')+' ')
sp.run(c,cwd='../build-mmq',shell=True,check=True)
