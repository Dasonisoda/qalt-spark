#pragma once
#include "qalt_core.h"
inline bool genericArch(const char* arch){
    for(auto name:{"generic_gguf","llama","qwen2","qwen3","qwen3moe","qwen4moe","qwen35"})
        if(std::strcmp(arch,name)==0)return true;
    return false;
}
struct ArchRunner {
    std::string model,quant;
    ModelSpec spec;
    QaltStats stats{};
    ArchRunner(const char* m,const char* q,ModelSpec s):model(m),quant(q),spec(s){
        spec.model_name=model.c_str();spec.quant_name=quant.c_str();
        spec.total_experts=spec.n_layer*spec.n_expert;
    }
    virtual ~ArchRunner()=default;
    virtual QaltStats snapshot()const{return stats;}
    virtual int prepare_prefix(const int*,int)=0;
    virtual int prefill(const int*,int,float*,TwinResult*,uint64_t*)=0;
    virtual int step(int,TwinResult*)=0;
    virtual int eval(const int*,int,float*)=0;
    virtual int finish_turn()=0;
    virtual int reset()=0;
    virtual int set_policy(int,int,int)=0;
    virtual size_t kv_size()=0;
    virtual int kv_export(void*,size_t)=0;
    virtual int kv_import(const void*,size_t)=0;
};

