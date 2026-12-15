#pragma once
#include "platform.hpp"
#include <limits>
// Called only after the normal winner barrier. No unverified draft rows.
struct HiddenWriter {
    struct Logit {int32_t id;float score;};
    struct Record {
        int32_t input,target;
        __half hidden[D];
        Logit top[8];
    };
    static_assert(sizeof(Record)==10312);
    struct MultiRecord {
        int32_t input,target;
        __half features[3*D];
        Logit top[16];
    };
    static_assert(sizeof(MultiRecord)==30856);
    bool multi=qalt_os::env_has("TC_MULTI_TAP");
    std::vector<float> values=std::vector<float>(3*D+V);
#ifdef _WIN32
    HANDLE file;
    explicit HiddenWriter(const wchar_t* path){
        file=CreateFileW(path,GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
        require(file!=INVALID_HANDLE_VALUE,"cannot create new hidden dump");
    }
    ~HiddenWriter(){CloseHandle(file);}
#else
    int file;
    explicit HiddenWriter(const wchar_t* path){
        file=::open(qalt_os::wstr_to_utf8(path).c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        require(file>=0,"cannot create new hidden dump");
    }
    ~HiddenWriter(){::close(file);}
#endif
    void append(const State* row,int input,int target,const float* taps=nullptr){
        check(cudaMemcpy(values.data(),row->x,D*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(values.data()+D,row->head,V*4,cudaMemcpyDeviceToHost));
        if(multi){
            MultiRecord r{};
            check(cudaMemcpy(values.data()+D+V,taps?taps:row->taps,2*D*4,cudaMemcpyDeviceToHost));
            // Prompt control tokens can produce residuals above FP16 range.
            // Each tap is independently RMS-normalized by the draft. Scale
            // only oversized rows by a power of two before conversion.
            for(int j=0;j<2;j++){
                auto x=values.data()+D+V+j*D;
                float peak=0;
                for(int i=0;i<D;i++){
                    if(!std::isfinite(x[i]))throw std::runtime_error("nonfinite residual tap");
                    peak=std::max(peak,std::abs(x[i]));
                }
                float scale=1;
                while(peak*scale>65504.f)scale*=.5f;
                for(int i=0;i<D;i++)r.features[j*D+i]=__float2half_rn(x[i]*scale);
            }
            for(int i=0;i<D;i++)r.features[2*D+i]=__float2half_rn(values[i]);
            write(r,input,target);
        }else{
            Record r{};
            for(int i=0;i<D;++i)r.hidden[i]=__float2half_rn(values[i]);
            write(r,input,target);
        }
    }
    template<class R> void write(R& r,int input,int target){
        r.input=input;r.target=target;
        for(auto& pair:r.top)pair.score=-std::numeric_limits<float>::infinity();
        for(int i=0;i<V;++i){
            float score=values[D+i];
            int j=int(sizeof(r.top)/sizeof(Logit))-1;
            if(score<=r.top[j].score)continue;
            while(j>0&&score>r.top[j-1].score){r.top[j]=r.top[j-1];--j;}
            r.top[j]={i,score};
        }
        require(r.top[0].id==target,"hidden dump winner mismatch");
#ifdef _WIN32
        DWORD written=0;
        require(WriteFile(file,&r,sizeof r,&written,nullptr)&&written==sizeof r,"hidden dump write failed");
#else
        for(size_t written=0;written<sizeof r;){
            auto n=::write(file,reinterpret_cast<const char*>(&r)+written,sizeof r-written);
            if(n<0&&errno==EINTR)continue;
            require(n>0,"hidden dump write failed");
            written+=size_t(n);
        }
#endif
    }
};
