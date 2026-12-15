#pragma once
#include <windows.h>
namespace tc {
// One 4 KiB-aligned read per drive for each absent expert. Temporary buffers
// live until all pending I/O has completed, even on a CUDA or disk error.
template<int lanes>
struct OverlappedFile {
    uint64_t requestedBytes=0;
    HANDLE file=INVALID_HANDLE_VALUE;
    OVERLAPPED requests[lanes]{};
    bool pending[lanes]{};
    struct Read {int lane;uint64_t offset;DWORD bytes;Byte* dst;};
    Read queue[lanes]{};
    int issued=0,total=0,active=0;
    static constexpr int depth=3;
    void pump(){
        while(issued<total&&active<depth){
            auto r=queue[issued++];
            start(r.lane,r.offset,r.bytes,r.dst);
            ++active;
        }
    }
    // Track the queue and in-flight lanes separately. Refill each drive
    // independently as soon as its half completes.
    void enqueue(int lane,uint64_t offset,DWORD bytes,Byte* dst){
        require(total<lanes,"too many reads");
        queue[total++]={lane,offset,bytes,dst};
        pump();
    }
    ~OverlappedFile(){
        for(int i=0;i<lanes;i++){
            if(pending[i]){DWORD n;GetOverlappedResult(file,&requests[i],&n,TRUE);}
            if(requests[i].hEvent)CloseHandle(requests[i].hEvent);
        }
        if(file!=INVALID_HANDLE_VALUE)CloseHandle(file);
    }
    void open(const wchar_t* path,uint64_t bytes){
        file=CreateFileW(path,GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,nullptr);
        LARGE_INTEGER len{};
        require(file!=INVALID_HANDLE_VALUE&&GetFileSizeEx(file,&len)&&uint64_t(len.QuadPart)==bytes,"invalid stripe file");
        for(auto& r:requests){
            r.hEvent=CreateEventW(nullptr,TRUE,FALSE,nullptr);
            require(r.hEvent!=nullptr,"I/O event creation failed");
        }
    }
    void start(int e,uint64_t offset,DWORD bytes,Byte* dst){
        auto& r=requests[e];
        require(!pending[e],"busy I/O lane");
        auto h=r.hEvent;r={};r.hEvent=h;ResetEvent(h);
        r.Offset=DWORD(offset);r.OffsetHigh=DWORD(offset>>32);
        if(!ReadFile(file,dst,bytes,nullptr,&r)&&GetLastError()!=ERROR_IO_PENDING)
            throw std::runtime_error("cannot start NVMe read: "+std::to_string(GetLastError()));
        requestedBytes+=bytes;
        pending[e]=true;
    }
    void wait(int e,DWORD bytes,bool allowTail=false){
        DWORD got=0;
        require(pending[e]&&GetOverlappedResult(file,&requests[e],&got,TRUE)&&(allowTail?got>=bytes:got==bytes),"incomplete NVMe read");
        pending[e]=false;
        if(!total)return; // standalone read-only SSD replay
        --active;
        if(!active&&issued==total)issued=total=0;
        else pump();
    }
};
using AsyncDisk=OverlappedFile<U>;
}
