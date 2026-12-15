#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef _WIN32
#ifdef TWIN_BUILD
#define TWIN_API __declspec(dllexport)
#else
#define TWIN_API __declspec(dllimport)
#endif
#else
#define TWIN_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Twin Twin;
typedef struct Decoder Decoder;
// One text conversation. A failed step invalidates the conversation.
// Each call consumes one ID and writes 40 layer reports. Returns -1 on error,
// -2 for prefill without logits or the greedy ID otherwise.
TWIN_API Decoder* decoder_open(const char* weights,const char* pack,unsigned vram_mib,const char* trace_dir);
// Context is 1..65536. Legacy decoder_open uses 65536.
TWIN_API Decoder* decoder_open_ctx(const char* weights,const char* pack,unsigned vram_mib,const char* trace_dir,int max_ctx);
// Full raw prompt IDs. Returns skipped inputs (always leaves last for logits).
// Feed the suffix via step/window. Commit the last sampled ID before finishing
// if it belongs to the next prompt. Finish saves a checkpoint. -1 on error.
TWIN_API int decoder_prepare_prefix(Decoder*,const int* ids,int n);
TWIN_API int decoder_finish_turn(Decoder*);
// Teacher forcing only. Score an anchor under a proposed window, commit
// just that anchor and return the complete pre-softmax vocabulary.
TWIN_API int decoder_eval(Decoder*,const int* ids,int n,float* logits);
TWIN_API int decoder_reset(Decoder*);
// Target-only committed prefix. Size returns 0 on failure. Transfers return
// 0 on success, -1 on error. Caller owns the host bytes, never device pointers.
TWIN_API size_t decoder_kv_export_size(Decoder*);
TWIN_API int decoder_kv_export(Decoder*,void* buf,size_t cap);
TWIN_API int decoder_kv_import(Decoder*,const void* buf,size_t len);
TWIN_API void* decoder_host_alloc(size_t bytes);
TWIN_API void decoder_host_free(void*);
// preset: 0 exact, 1 balanced, 2 fast. budget: -2 full, -1 zero SSD,
// 0 VRAM only, 16 VRAM + 16 RAM experts. TC requires startup allocation.
TWIN_API int decoder_set_policy(Decoder*,int preset,int budget,int tc_prefill);
// Maximum safe batch width, independent of context.
TWIN_API int decoder_capacity(const Decoder*);
// Arrays have room for count entries. Optional second pass returns 4..7.
TWIN_API int decoder_self(Decoder*,int last,int n,int layers,float cutoff,int* ids,float* probs,int* hits);
TWIN_API int decoder_draft(Decoder*,int last,int count,int* ids,float* conf,uint64_t* bytes);
TWIN_API int decoder_eagle(Decoder*,int last,int count,float cutoff,int* ids,float* conf);
TWIN_API void decoder_close(Decoder*);
typedef struct {
    int32_t id[6];
    float weight[6];
    uint32_t vram_hits, ram_hits, reads, evictions;
    uint64_t disk_bytes, upload_bytes;
    double wall_ms;
} TwinResult;
// Consume the complete uncached suffix, saving a prefix checkpoint. Returns
// greedy ID or -1. Optional logits[V], reports[n*40], stats[3] (as for window).
TWIN_API int decoder_prefill(Decoder*,const int* ids,int n,float* logits,TwinResult* reports,uint64_t* stats);
TWIN_API int decoder_step(Decoder*,int token,int predict,TwinResult* layers);
// Window consumes up to eight input IDs. Predict mode commits only the
// accepted prefix plus the anchor. Supply n output IDs, n*40 reports and three counters.
TWIN_API int decoder_window(Decoder*,const int* ids,int n,int predict,int* output,TwinResult* reports,uint64_t* stats);
TWIN_API const char* twin_error(void); // thread-local, valid until next call

#ifdef __cplusplus
}
#endif
