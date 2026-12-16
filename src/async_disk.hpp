#pragma once
#include "platform.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#ifndef _WIN32
#include <cerrno>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#endif

namespace tc {
// One submitting thread owns pending[] and the stripe queue. Workers only
// consume submitted requests and publish completions. Finish all submitted
// reads before the caller's pinned buffers can be released.
// Depth is the stripe queue depth and the POSIX worker limit. Small random
// reads need far more workers than 4 MiB stripes to keep an NVMe drive busy.
template<int lanes,int Depth=3>
struct OverlappedFile {
    static constexpr int depth=Depth;
    int workerCount=depth; // set before open()
    uint64_t requestedBytes=0;
    bool pending[lanes]{};
#ifdef _WIN32
    using ByteCount=DWORD;
#else
    using ByteCount=uint32_t;
#endif
    struct Read {int lane;uint64_t offset;ByteCount bytes;Byte* dst;};
    Read queue[lanes]{};
    int issued=0,total=0,active=0;
    struct Completion {int drive,lane;};

    OverlappedFile()=default;
    OverlappedFile(const OverlappedFile&)=delete;
    OverlappedFile& operator=(const OverlappedFile&)=delete;

    void pump(){
        while(issued<total&&active<depth){
            auto r=queue[issued++];
            start(r.lane,r.offset,r.bytes,r.dst);
            ++active;
        }
    }
    // Refill each drive independently. Standalone GGUF/Engram start()
    // calls may submit more than depth lanes before the first wait().
    void enqueue(int lane,uint64_t offset,ByteCount bytes,Byte* dst){
        require(total<lanes,"too many reads");
        queue[total++]={lane,offset,bytes,dst};
        pump();
    }

#ifdef _WIN32
    HANDLE file=INVALID_HANDLE_VALUE;
    OVERLAPPED requests[lanes]{};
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
    bool completed(int e)const{return HasOverlappedIoCompleted(&requests[e]);}
#else
    int file=-1;
    uint64_t fileBytes=0;
    std::thread workers[depth];
    std::mutex submitMutex;
    std::condition_variable submitted;
    Read jobs[lanes]{};
    int head=0,queued=0;
    bool stopping=false;

    // One wait set per lane type lets a stripe wait across independently
    // refilled files. The predicate and publication use the same mutex.
    inline static std::mutex completionMutex;
    inline static std::condition_variable completedReads;
    struct Result {uint32_t bytes=0;int error=0;bool done=false;};
    Result results[lanes]{};

    ~OverlappedFile(){
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            stopping=true;
        }
        submitted.notify_all();
        for(auto& w:workers)if(w.joinable())w.join();
        if(file>=0)::close(file);
    }
    void open(const wchar_t* path,uint64_t bytes){
        require(file<0,"file already open");
        const auto name=qalt_os::wstr_to_utf8(path);
        int fd=-1;
#ifdef O_DIRECT
        fd=::open(name.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);
#endif
        if(fd<0)fd=::open(name.c_str(),O_RDONLY|O_CLOEXEC);
        require(fd>=0,"cannot open NVMe file");
        struct stat st{};
        if(::fstat(fd,&st)!=0||!S_ISREG(st.st_mode)||uint64_t(st.st_size)!=bytes){
            ::close(fd);
            throw std::runtime_error("invalid stripe file");
        }
        file=fd;
        fileBytes=bytes;
        require(workerCount>=1&&workerCount<=depth,"invalid I/O worker count");
        for(int i=0;i<workerCount;i++)workers[i]=std::thread([this]{run();});
    }
    Result readAt(const Read& r)const{
        Result result{};
#ifdef O_DIRECT
        bool retried=false;
#endif
        // Keep the submitted length aligned on the first read, even when
        // the last sector extends past EOF.
        while(result.bytes<r.bytes&&r.offset<fileBytes&&result.bytes<fileBytes-r.offset){
            auto n=::pread(file,r.dst+result.bytes,r.bytes-result.bytes,off_t(r.offset+result.bytes));
            if(n>0){result.bytes+=uint32_t(n);continue;}
            if(n==0)break;
            if(errno==EINTR)continue;
#ifdef O_DIRECT
            // Some filesystems accept O_DIRECT at open but reject an
            // individual buffer. Drop the flag on the same open inode.
            if(!retried&&(errno==EINVAL||errno==EOPNOTSUPP)){
                retried=true;
                int flags=::fcntl(file,F_GETFL);
                if(flags>=0&&::fcntl(file,F_SETFL,flags&~O_DIRECT)==0)continue;
            }
#endif
            result.error=errno;
            break;
        }
        result.done=true;
        return result;
    }
    void run(){
        for(;;){
            Read r;
            {
                std::unique_lock<std::mutex> lock(submitMutex);
                submitted.wait(lock,[&]{return queued||stopping;});
                if(!queued)return;
                r=jobs[head];
                head=(head+1)%lanes;
                --queued;
            }
            auto result=readAt(r);
            {
                std::lock_guard<std::mutex> lock(completionMutex);
                results[r.lane]=result;
            }
            completedReads.notify_all();
        }
    }
    bool completed(int e)const{
        std::lock_guard<std::mutex> lock(completionMutex);
        return results[e].done;
    }
#endif
    void start(int e,uint64_t offset,ByteCount bytes,Byte* dst){
        require(e>=0&&e<lanes&&!pending[e],"invalid or busy I/O lane");
#ifdef _WIN32
        auto& r=requests[e];
        auto h=r.hEvent;r={};r.hEvent=h;ResetEvent(h);
        r.Offset=DWORD(offset);r.OffsetHigh=DWORD(offset>>32);
        if(!ReadFile(file,dst,bytes,nullptr,&r)&&GetLastError()!=ERROR_IO_PENDING)
            throw std::runtime_error("cannot start NVMe read: "+std::to_string(GetLastError()));
#else
        require(file>=0,"missing NVMe file");
        {
            std::lock_guard<std::mutex> lock(submitMutex);
            jobs[(head+queued)%lanes]={e,offset,bytes,dst};
            ++queued;
        }
        submitted.notify_one();
#endif
        requestedBytes+=bytes;
        pending[e]=true;
    }
    static Completion wait_any(OverlappedFile* files,int count,int limit){
        require(files&&count>0&&limit>0&&limit<=lanes,"invalid stripe wait");
#ifdef _WIN32
        HANDLE events[MAXIMUM_WAIT_OBJECTS];
        Completion ids[MAXIMUM_WAIT_OBJECTS];
        DWORD n=0;
        for(int e=0;e<limit;e++)for(int k=0;k<count;k++)if(files[k].pending[e]){
            require(n<MAXIMUM_WAIT_OBJECTS,"too many pending reads");
            ids[n]={k,e};
            events[n++]=files[k].requests[e].hEvent;
        }
        require(n>0,"no pending stripe reads");
        auto i=WaitForMultipleObjects(n,events,FALSE,INFINITE)-WAIT_OBJECT_0;
        require(i<n,"stripe wait failed");
        return ids[i];
#else
        std::unique_lock<std::mutex> lock(completionMutex);
        for(;;){
            bool any=false;
            for(int e=0;e<limit;e++)for(int k=0;k<count;k++)if(files[k].pending[e]){
                any=true;
                if(files[k].results[e].done)return {k,e};
            }
            require(any,"no pending stripe reads");
            completedReads.wait(lock);
        }
#endif
    }
    void wait(int e,ByteCount bytes,bool allowTail=false){
        require(e>=0&&e<lanes&&pending[e],"missing NVMe read");
#ifdef _WIN32
        DWORD got=0;
        auto error=GetOverlappedResult(file,&requests[e],&got,TRUE)?0:GetLastError();
#else
        std::unique_lock<std::mutex> lock(completionMutex);
        completedReads.wait(lock,[&]{return results[e].done;});
        const auto result=results[e];
        results[e]={};
        lock.unlock();
        const auto got=result.bytes;
        const auto error=result.error;
#endif
        pending[e]=false;
        const bool ok=!error&&(allowTail?got>=bytes:got==bytes);
        if(total){
            if(!ok)total=issued; // discard unsubmitted work after a failed read
            --active;
            if(!active&&issued==total)issued=total=0;
            else pump();
        }
        if(error)throw std::runtime_error("failed NVMe read: "+std::to_string(error));
        require(ok,"incomplete NVMe read");
    }
};
using AsyncDisk=OverlappedFile<U>;
}
