#pragma once
#include "twin.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const char *arch_name,*model_name,*quant_name;
    int n_layer,n_embd,n_expert,n_expert_used,expert_ffn_dim,shared_ffn_dim,vocab_size,max_ctx,total_experts;
} ModelSpec;
typedef struct {
    const char *name;
    uint64_t offset,size;
    int file,kind,dims[3];
} QaltTensor;
typedef struct {
    const wchar_t *paths[2];
    uint64_t sizes[2];
    const QaltTensor *tensors;
    int count,pad;
    uint64_t multipliers[3];
    uint32_t offsets[16],moduli[16];
} QaltIndex;
// Only generic_gguf borrows this extended directory. Keep the legacy ABI intact.
typedef struct {
    QaltIndex base;
    int files;
    const wchar_t **paths;
    const uint64_t *sizes;
    int layers,width,heads,kv,dim,rot,ffn,experts,top,shared,vocab,renorm,cache,hybrid,adjacent;
    float eps,theta;
} QaltGenericIndex;
typedef struct {uint64_t gpu_bytes,host_bytes,gpu_experts,host_experts,disk_bytes,kv_bytes,tokens;} QaltStats;
typedef struct ArchRunner ArchRunner;
// Session ownership and serialization belong to the caller. Index borrowed only during open.
TWIN_API ArchRunner* qalt_open(const char* arch,const char* model,const char* quant,
    const char* weights,const char* pack,const QaltIndex* index,int ctx,int gpu_mib,int ram_mib);
TWIN_API const ModelSpec* qalt_spec(ArchRunner*);
TWIN_API int qalt_stats(ArchRunner*,QaltStats*);
TWIN_API int qalt_prepare_prefix(ArchRunner*,const int*,int);
TWIN_API int qalt_prefill(ArchRunner*,const int*,int,float*,TwinResult*,uint64_t*);
// DeepSeek segment ending at a prompt or snapshot boundary. Returns rows
// skipped in layers 21..39, -2 on cancellation. Callback must not re-enter.
TWIN_API int qalt_prefill_ced(ArchRunner*,const int*,int,float*,int (*progress)(int));
// Generic GGUF also supports predict=1 for a device-side greedy choice.
TWIN_API int qalt_step(ArchRunner*,int,int,TwinResult*);
TWIN_API int qalt_eval(ArchRunner*,const int*,int,float*);
// Verify 1..8 tokens and commit the consumed prefix before any other eval.
// Draft logits follow the Qwen draft vocab or the DeepSeek EAGLE shortlist.
typedef struct {
    const int* ids;
    const int* counts;
    int count;
    uint32_t new_draft_mask;
    double presence;
    double frequency;
    double repetition;
} QaltPenalties;
TWIN_API int qalt_draft(ArchRunner*,int token,int depth,float* logits,float* confidence);
TWIN_API int qalt_verify(ArchRunner*,const int*,int,float* logits,int* choices);
// Device-assisted verification, optional logit penalties, and sampling (greedy when
// temp==0, softmax + top_p + point-mass speculative rejection when temp>0). Returns
// emitted count (1..n), -2 if unsupported by this runner (without poisoning), or -1 on error.
TWIN_API int qalt_verify_sample(ArchRunner*,const int*,int,double temp,double top_p,
    const double* u_rand,const QaltPenalties* penalties,int* emitted,int* matched,int* u_consumed);
TWIN_API int qalt_accept(ArchRunner*,int consumed);
TWIN_API int qalt_draft_status(ArchRunner*,uint64_t* hits,uint64_t* routes);
TWIN_API int qalt_deepseek_ram_hits(ArchRunner*,uint64_t* hits);
TWIN_API int qalt_finish_turn(ArchRunner*);
TWIN_API int qalt_reset(ArchRunner*);
TWIN_API int qalt_set_policy(ArchRunner*,int,int,int);
TWIN_API size_t qalt_kv_export_size(ArchRunner*);
TWIN_API int qalt_kv_export(ArchRunner*,void*,size_t);
TWIN_API int qalt_kv_import(ArchRunner*,const void*,size_t);
TWIN_API void qalt_close(ArchRunner*);
#ifdef __cplusplus
}
#endif
