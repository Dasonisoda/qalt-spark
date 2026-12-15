// Read-only I/O replay. No Q2 tensors or neural computations in this test.
#include "../src/index.hpp"
namespace tc {using Byte=unsigned char;}
#include "../src/async_disk.hpp"
#include <chrono>
#include <iostream>
using namespace tc;
int wmain(int argc,wchar_t** argv){
    try {
        require(argc==4,"need 2 stripes and workload");
        auto p=std::unique_ptr<Byte,decltype(&_aligned_free)>((Byte*)_aligned_malloc(6*2*8*1024*1024,4096),_aligned_free);
        require(p!=nullptr,"aligned allocation failed");
        memset(p.get(),0,6*2*8*1024*1024);
        const uint64_t bytes=57488179200;
        AsyncDisk files[2];
        for(int i=0;i<2;i++)files[i].open(argv[1+i],bytes);
        std::ifstream in(std::filesystem::path(argv[3]),std::ios::binary);
        in.exceptions(std::ios::failbit|std::ios::badbit);
        using Clock=std::chrono::steady_clock;
        int tokens;in>>tokens;
        require(tokens>0&&tokens<=512,"bad token count");
        uint64_t total=0;
        double ms=0;
        for(int j=0;j<tokens*40;j++){
            DWORD span;int m;in>>span>>m;
            require(m>=0&&m<=6&&span>0&&span<=8*1024*1024&&span%4096==0,"bad layer");
            uint64_t offsets[6];
            for(int i=0;i<m;i++){
                uint64_t o;in>>o;
                // The test bank is smaller than Q2. Fold addresses at an aligned boundary.
                offsets[i]=o%(bytes-span+4096);
            }
            auto t=Clock::now();
            for(int i=0;i<m;i++)for(int a=0;a<2;a++)
                files[a].start(i,offsets[i],span,p.get()+(i*2+a)*span);
            for(int i=0;i<m;i++)for(auto& f:files)f.wait(i,span);
            ms+=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
            total+=2*m*uint64_t(span);
        }
        std::cout<<"positions="<<tokens<<" bytes="<<total<<" IO_ms_per_pos="<<ms/tokens<<" GB/s="<<total/ms/1e6<<"\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}