#pragma once
#include <memory>
// Decode-only Qwen co-compute. One job per selected (row, expert).
struct QwenCpuMoe {
    struct Job {
        const unsigned char *gate,*up,*down;
        const float* x;
        int row;
        float weight;
    };
    struct Pool;
    std::unique_ptr<Pool> pool;
    QwenCpuMoe();
    ~QwenCpuMoe();
    void compute(const Job* jobs,int n,int gateType,int downType,float* sum,int rows);
};
struct HostWorker {
    struct Pool;
    struct Job {
        const unsigned char *gate,*up,*down;
        const float* x;
        float* output;
    };
    std::unique_ptr<Pool> pool;
    using Activation=void(*)(void*,float*,int);
    HostWorker(Activation activate,void* context,float* staging,bool integer=false);
    ~HostWorker();
    void begin(const Job* jobs,int n,int gateType,int downType);
    void join();
    static bool vnni();
    static void rows(int type,const unsigned char* p,const float* x,int width,float* y,int count,bool integer=false);
};
