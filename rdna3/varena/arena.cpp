#define FUSE_USE_VERSION 31
#include <fuse3/fuse.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>
struct Part {uint64_t at,src,n;};
static std::vector<Part> parts;
static int fd;
static constexpr uint64_t end_data=77017907200ULL, total=end_data+3993600;
static int attr(const char *p,struct stat *st,fuse_file_info*) {
    *st={}; st->st_uid=getuid();st->st_gid=getgid();st->st_nlink=1;
    if(!strcmp(p,"/")){st->st_mode=S_IFDIR|0500;st->st_nlink=2;return 0;}
    if(strcmp(p,"/experts.bin"))return -ENOENT;
    st->st_mode=S_IFREG|0400;st->st_size=total;return 0;
}
static int dir(const char*,void *buf,fuse_fill_dir_t fill,off_t,fuse_file_info*,fuse_readdir_flags){
    for(auto p:{".","..","experts.bin"})fill(buf,p,nullptr,0,(fuse_fill_dir_flags)0);
    return 0;
}
static int open_file(const char* p,fuse_file_info* fi){
    if(strcmp(p,"/experts.bin"))return -ENOENT;
    if((fi->flags&O_ACCMODE)!=O_RDONLY)return -EROFS;
    fi->keep_cache=1;return 0;
}
static int read_file(const char*,char* buf,size_t len,off_t pos,fuse_file_info*){
    if(pos<0)return -EINVAL;
    uint64_t off=pos;
    if(off>=total)return 0;
    len=std::min<uint64_t>(len,total-off);
    if(len>(1U<<20))return -EIO;
    auto it=std::upper_bound(parts.begin(),parts.end(),off,[](uint64_t k,const Part& p){return k<p.at;});
    if(it==parts.begin())return -EIO;
    --it;
    alignas(4096) static thread_local unsigned char tmp[(1<<20)+8192];
    size_t done=0;
    while(done<len && off<end_data){
        if(it==parts.end() || off<it->at || off-it->at>=it->n)return -EIO;
        auto src=it->src+(off-it->at);
        size_t n=std::min<uint64_t>(len-done,it->n-(off-it->at));
        size_t skip=src%4096, count=(n+skip+4095)&~size_t(4095);
        ssize_t got;
        do got=pread(fd,tmp,count,src-skip); while(got<0 && errno==EINTR);
        if(got<0 || size_t(got)<skip+n)return -EIO;
        memcpy(buf+done,tmp+skip,n);
        off+=n;done+=n;++it;
    }
    if(done<len)memset(buf+done,0,len-done);
    return int(len);
}
int main(int argc,char** argv){
    if(argc!=4)return 1;
    fd=open(argv[1],O_RDONLY|O_DIRECT|O_CLOEXEC);
    if(fd<0){perror("pack");return 2;}
    struct stat s{};if(fstat(fd,&s)||!S_ISREG(s.st_mode))return 3;
    std::ifstream manifest(argv[2]);
    Part b{};uint64_t at=0;
    while(manifest>>b.at>>b.src>>b.n){
        if(b.at!=at||!b.n||b.n>end_data-at||b.src>uint64_t(s.st_size)||b.n>uint64_t(s.st_size)-b.src)return 4;
        parts.push_back(b);at+=b.n;
    }
    if(at!=end_data||parts.size()!=48*512*3)return 5;
    fuse_operations ops{};ops.getattr=attr;ops.open=open_file;ops.read=read_file;ops.readdir=dir;
    char fg[]="-f", opt[]="-o", flags[]="ro,nodev,nosuid,noexec,default_permissions";
    char* args[]={argv[0],fg,opt,flags,argv[3],nullptr};
    return fuse_main(5,args,&ops,nullptr);
}
