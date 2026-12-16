// Standalone CUDA bitwise parity & CUDA-event microbenchmark for DeepSeek 1214
// decoder attention (original 4-kernel decodeAttention vs TC_SPARK_ATTN=1).
//
// Build on DGX Spark (GB10):
//   nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/decode_attention.cu -o /tmp/decode_attention
// Run parity + microbenchmark:
//   /tmp/decode_attention
// Verify env-gated production dispatch as well:
//   TC_SPARK_ATTN=1 /tmp/decode_attention

#include <math_constants.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "compute.cuh"
#include "platform.hpp"

namespace tc {
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Arena {
    Byte* ptr = nullptr;
    bool host;
    Arena(size_t size, bool cpu = false) : host(cpu) {
        if (cpu) check(cudaMallocHost(&ptr, size));
        else check(cudaMalloc(&ptr, size));
    }
    ~Arena() {
        if (ptr) {
            if (host) cudaFreeHost(ptr);
            else cudaFree(ptr);
        }
    }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
};
struct alignas(16) Work {
    float x[D];
    unsigned tickets;
};
} // namespace tc

#include "attention.cuh"
#include "attention_reference.cuh"

namespace {
using namespace tc;

constexpr int TEST_CTX = 16384;
constexpr int MAX_ROWS = 4;

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Valid finite E4M3 byte (never 0x7f / 0xff NaN).
__device__ __forceinline__ uint8_t finiteFP8(uint32_t h) {
    uint8_t mag = uint8_t(h % 127u);
    uint8_t sign = uint8_t((h >> 7) & 0x80u);
    return sign | mag;
}

__device__ __forceinline__ uint8_t posScaleFP8(uint32_t h) {
    // Positive non-zero finite E4M3 scale in moderate exponent range.
    return uint8_t(16u + (h % 80u));
}

__global__ void seedStatesAndSink(State* states, float* sink, int numRows, uint32_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        uint32_t h = hash32(seed ^ uint32_t(idx * 2654435761u));
        sink[idx] = -2.0f + float(int(h & 255u) - 128) * 0.03125f;
    }
    int totalQ = numRows * 64 * HD;
    for (int i = idx; i < totalQ; i += gridDim.x * blockDim.x) {
        int r = i / (64 * HD);
        int rem = i % (64 * HD);
        uint32_t h = hash32(seed ^ uint32_t(i * 1597334677u));
        float v = float(int(h & 1023u) - 512) * 0.00390625f;
        states[r].q[rem] = v;
    }
}

__global__ void seedRing(Timeline* kv, uint32_t seed) {
    int l = blockIdx.y;
    int slot = blockIdx.x;
    int i = threadIdx.x;
    FP8Row& row = kv->ring[l][slot];
    uint32_t h = hash32(seed ^ uint32_t(((l * RING_CAP + slot) * HD + i) * 747796405u));
    row.x[i] = finiteFP8(h);
    if ((i & 31) == 0) {
        uint32_t hs = hash32(seed ^ uint32_t(((l * RING_CAP + slot) * 16 + (i >> 5)) * 2891336453u));
        row.scale[i >> 5] = 0.0078125f * float(1 + (hs & 31u));
    }
}

__global__ void seedLongBank(NVRow* bank, int count, uint32_t seed) {
    int r = blockIdx.x;
    int i = threadIdx.x; // 0..255
    if (r >= count) return;
    NVRow& row = bank[r];
    uint32_t h = hash32(seed ^ uint32_t((r * 256 + i) * 2246822519u));
    row.x[i] = uint8_t(h & 0xffu);
    if (i < HD / 16) {
        uint32_t hs = hash32(seed ^ uint32_t((r * 32 + i) * 3266489917u));
        row.scale[i] = posScaleFP8(hs);
    }
}

// Tie-heavy / extreme-value pattern to stress fmaxf ties, expf underflow, and FMA order.
__global__ void seedTieCase(State* state, Timeline* kv, float* sink, int l, int src, int pos) {
    int i = threadIdx.x;
    if (blockIdx.x == 0 && i < 64) {
        // Exact ties with scores and large positive/negative sinks.
        sink[i] = (i % 4 == 0) ? 0.0f : (i % 4 == 1) ? 12.5f : (i % 4 == 2) ? -12.5f : -0.0f;
    }
    if (blockIdx.x < 64) {
        int h = blockIdx.x;
        float val = (h % 3 == 0) ? 0.25f : (h % 3 == 1) ? -0.25f : ((i & 1) ? 0.5f : -0.5f);
        state->q[h * HD + i] = val;
    }
    if (blockIdx.x < RING_CAP) {
        FP8Row& row = kv->ring[l][blockIdx.x];
        // Repeating pattern across slots so multiple KV rows yield identical dot products.
        row.x[i] = (blockIdx.x % 5 == 0) ? 0x38u : (blockIdx.x % 5 == 1) ? 0xb8u : 0x00u;
        if ((i & 31) == 0) row.scale[i >> 5] = (blockIdx.x % 2 == 0) ? 0.125f : 0.25f;
    }
    if (blockIdx.x < 1024 && i < HD / 2) {
        NVRow& row = kv->banks.longkv[src][blockIdx.x];
        row.x[i] = (blockIdx.x % 3 == 0) ? 0x22u : (blockIdx.x % 3 == 1) ? 0xaau : 0x00u;
        if (i < HD / 16) row.scale[i] = (blockIdx.x % 2 == 0) ? 0x38u : 0x30u;
    }
    (void)pos;
}

inline void runOriginalDecodeAttention(State* t, Timeline* kv, int pos, int l, int src, int n, int nc,
                                       const float* sink, AttentionScratch* a, cudaStream_t stream, int rows = 1) {
    if (rows > 1) {
        int last = pos + rows;
        int width = std::min(W, last) + (l < 2 ? 0 : std::min(TOP, last / (l < 20 ? 2 : 1)));
        unpackKV<<<dim3(width, 1, rows), HD, 0, stream>>>(a, kv, pos, l, src, n);
        scoreKV<<<dim3((width + 3) / 4, 64, rows), 128, 0, stream>>>(t, a, width, pos, l);
        softmaxKV<<<dim3(64, 1, rows), 256, 0, stream>>>(a, width, sink, pos, l);
        attend<<<dim3(HD / 128, 64, rows), 128, 0, stream>>>(t, a, width, pos, l);
        return;
    }
    int count = n + std::min(nc, 512);
    unpackKV<<<count, HD, 0, stream>>>(a, kv, pos, l, src, n);
    scoreKV<<<dim3((count + 3) / 4, 64), 128, 0, stream>>>(t, a, count);
    softmaxKV<<<64, 256, 0, stream>>>(a, count, sink);
    attend<<<dim3(HD / 128, 64), 128, 0, stream>>>(t, a, count);
}

void fillSelected(Timeline* kv, int pos, int nc, int rows) {
    for (int r = 0; r < rows; ++r) {
        int p = pos + r;
        int avail = nc;
        if (rows > 1) avail = std::max(nc, p + 1);
        if (avail <= TOP) continue;
        std::vector<int> sel(TOP);
        // Spread sorted unique indices across [0, avail), stressing non-contiguous gathers.
        for (int i = 0; i < TOP; ++i) {
            sel[i] = int((int64_t(i) * (avail - 1)) / (TOP - 1));
        }
        for (int i = 1; i < TOP; ++i) {
            if (sel[i] <= sel[i - 1]) sel[i] = sel[i - 1] + 1;
        }
        check(cudaMemcpy(kv->selected[p % CHUNK], sel.data(), TOP * sizeof(int), cudaMemcpyHostToDevice));
    }
}

void verifyBitwise(const char* name, const std::vector<float>& ref, const std::vector<float>& got, int rows) {
    const int nElem = rows * 64 * HD;
    if (std::memcmp(ref.data(), got.data(), size_t(nElem) * sizeof(float)) == 0) return;
    for (int i = 0; i < nElem; ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &got[i], 4);
        if (a != b) {
            int row = i / (64 * HD);
            int rem = i % (64 * HD);
            int h = rem / HD;
            int d = rem % HD;
            std::fprintf(stderr,
                         "FAIL %s: mismatch at row=%d h=%d d=%d ref=%.9g (0x%08x) got=%.9g (0x%08x)\n",
                         name, row, h, d, ref[i], a, got[i], b);
            std::exit(1);
        }
    }
}

void copyOut(const State* d, int rows, std::vector<float>& host) {
    host.resize(size_t(rows) * 64 * HD);
    for (int r = 0; r < rows; ++r) {
        check(cudaMemcpy(host.data() + size_t(r) * 64 * HD, d[r].o, 64 * HD * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

struct TestCase {
    const char* label;
    int pos, l, src, n, nc, rows;
    bool checkScalarRef;
};

void runParityCase(const TestCase& tcCase, State* d, Timeline* kv, const float* sink,
                   AttentionScratch* a, cudaStream_t stream) {
    int ncEff = tcCase.l < 2 ? 0 : (tcCase.pos + tcCase.rows) / (tcCase.l < 20 ? 2 : 1);
    if (tcCase.l < L && ncEff > TOP) {
        for (int r = 0; r < tcCase.rows; ++r) {
            int p = tcCase.pos + r;
            int avail = (p + 1) / (tcCase.l < 20 ? 2 : 1);
            if (avail > TOP) fillSelected(kv, p, avail, 1);
        }
    }

    std::vector<float> origOut, sparkOut, prodOut, refOut;

    // 1. Original 4-kernel decodeAttention
    for (int r = 0; r < tcCase.rows; ++r) check(cudaMemsetAsync(d[r].o, 0x5a, sizeof(d[r].o), stream));
    check(cudaMemsetAsync(a, 0xff, size_t(tcCase.rows) * sizeof(AttentionScratch), stream));
    runOriginalDecodeAttention(d, kv, tcCase.pos, tcCase.l, tcCase.src, tcCase.n, tcCase.nc, sink, a, stream, tcCase.rows);
    check(cudaStreamSynchronize(stream));
    copyOut(d, tcCase.rows, origOut);

    // 2. Optimized TC_SPARK_ATTN=1 decodeAttentionSpark (poison scratch with 0xff NaN first!)
    for (int r = 0; r < tcCase.rows; ++r) check(cudaMemsetAsync(d[r].o, 0xa5, sizeof(d[r].o), stream));
    check(cudaMemsetAsync(a, 0xff, size_t(tcCase.rows) * sizeof(AttentionScratch), stream));
    decodeAttentionSpark(d, kv, tcCase.pos, tcCase.l, tcCase.src, tcCase.n, tcCase.nc, sink, a, stream, tcCase.rows);
    check(cudaStreamSynchronize(stream));
    copyOut(d, tcCase.rows, sparkOut);
    verifyBitwise(tcCase.label, origOut, sparkOut, tcCase.rows);

    // 3. Production decodeAttention entrypoint (respects current TC_SPARK_ATTN env)
    for (int r = 0; r < tcCase.rows; ++r) check(cudaMemsetAsync(d[r].o, 0x3c, sizeof(d[r].o), stream));
    check(cudaMemsetAsync(a, 0xff, size_t(tcCase.rows) * sizeof(AttentionScratch), stream));
    decodeAttention(d, kv, tcCase.pos, tcCase.l, tcCase.src, tcCase.n, tcCase.nc, sink, a, stream, tcCase.rows);
    check(cudaStreamSynchronize(stream));
    copyOut(d, tcCase.rows, prodOut);
    verifyBitwise(tcCase.label, origOut, prodOut, tcCase.rows);

    // 4. Scalar attendReference oracle (l==20, src==3, single-token)
    if (tcCase.checkScalarRef && tcCase.rows == 1) {
        check(cudaMemsetAsync(d[0].o, 0xc3, sizeof(d[0].o), stream));
        attendReference<<<64, 256, 0, stream>>>(
            d, kv, tcCase.pos, tcCase.l, tcCase.src, tcCase.n, std::min(tcCase.nc, TOP),
            sink, kv->selected[tcCase.pos % CHUNK]);
        check(cudaStreamSynchronize(stream));
        copyOut(d, 1, refOut);
        verifyBitwise(tcCase.label, refOut, sparkOut, 1);
    }

    int count = tcCase.rows > 1
        ? (std::min(W, tcCase.pos + tcCase.rows) +
           (tcCase.l < 2 ? 0 : std::min(TOP, (tcCase.pos + tcCase.rows) / (tcCase.l < 20 ? 2 : 1))))
        : (tcCase.n + std::min(tcCase.nc, TOP));
    std::printf("  PASS %-28s pos=%5d l=%2d rows=%d count=%3d (bitwise exact)\n",
                tcCase.label, tcCase.pos, tcCase.l, tcCase.rows, count);
}

template <class Fn>
float timeUs(Fn&& fn, int warmup, int iters, cudaStream_t stream) {
    for (int i = 0; i < warmup; ++i) fn();
    check(cudaStreamSynchronize(stream));
    cudaEvent_t evStart, evStop;
    check(cudaEventCreate(&evStart));
    check(cudaEventCreate(&evStop));
    check(cudaEventRecord(evStart, stream));
    for (int i = 0; i < iters; ++i) fn();
    check(cudaEventRecord(evStop, stream));
    check(cudaEventSynchronize(evStop));
    float ms = 0.f;
    check(cudaEventElapsedTime(&ms, evStart, evStop));
    check(cudaEventDestroy(evStart));
    check(cudaEventDestroy(evStop));
    return (ms * 1000.f) / float(iters);
}

} // namespace

int main(int argc, char** argv) {
    int iters = 60;
    bool runBench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) runBench = false;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
    }

    int dev = 0;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&dev));
    check(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU %d: %s (sm_%d%d, %d SMs) | TC_SPARK_ATTN=%s\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                qalt_os::env_str("TC_SPARK_ATTN") == "1" ? "1" : "0");

    cudaStream_t stream{};
    check(cudaStreamCreate(&stream));

    KVStore store(TEST_CTX);
    Timeline* kv = store.kv;
    Arena statesBuf(MAX_ROWS * sizeof(State));
    Arena scratchBuf(MAX_ROWS * sizeof(AttentionScratch));
    Arena sinkBuf(64 * sizeof(float));
    auto* d = reinterpret_cast<State*>(statesBuf.ptr);
    auto* a = reinterpret_cast<AttentionScratch*>(scratchBuf.ptr);
    auto* sink = reinterpret_cast<float*>(sinkBuf.ptr);

    seedStatesAndSink<<<128, 256, 0, stream>>>(d, sink, MAX_ROWS, 0x12345678u);
    seedRing<<<dim3(RING_CAP, L + 3), HD, 0, stream>>>(kv, 0x9e3779b9u);
    for (int src = 0; src < 4; ++src) {
        int bankN = (src == 3) ? TEST_CTX : TEST_CTX / 2;
        seedLongBank<<<bankN, HD / 2, 0, stream>>>(store.banks.longkv[src], bankN, 0xa5a50000u + uint32_t(src));
    }
    check(cudaStreamSynchronize(stream));

    std::printf("\n=== Bitwise Parity Suite ===\n");
    const TestCase cases[] = {
        // Short / non-aligned single-token cases
        {"local_pos0_c1",        0,     0, 0, 1,   0,     1, false},
        {"local_pos31_c32",      31,    1, 0, 32,  0,     1, false},
        {"local_pos63_c64",      63,    1, 0, 64,  0,     1, false},
        {"local_pos127_c128",    127,   0, 0, 128, 0,     1, false},
        {"local_wrap_pos200",    200,   0, 0, 128, 0,     1, false},
        // Ratio=2 (layers 2..19), unaligned & selection boundaries
        {"r2_pos63_c96",         63,    2, 0, 64,  32,    1, false},
        {"r2_unaligned_c193",    129,   8, 1, 128, 65,    1, false},
        {"r2_bound_nosel_c640",  1023, 14, 2, 128, 512,   1, false},
        {"r2_bound_sel_c640",    1025, 19, 2, 128, 513,   1, false},
        // Ratio=1 (layers 20..39), scalar reference oracle + selection boundaries
        {"r1_pos0_c2",           0,    20, 3, 1,   1,     1, true},
        {"r1_pos63_c128",        63,   20, 3, 64,  64,    1, true},
        {"r1_pos128_c257",       128,  20, 3, 128, 129,   1, true},
        {"r1_bound_nosel_c640",  511,  20, 3, 128, 512,   1, true},
        {"r1_bound_sel_c640",    512,  20, 3, 128, 513,   1, true},
        {"r1_long_pos4095_c640", 4095, 20, 3, 128, 4096,  1, true},
        {"r1_long_pos8193_c640", 8193, 39, 3, 128, 8194,  1, false},
        // DSpark draft layer (l >= L, n > W)
        {"dspark_short_c15",     10,   L,     0, 15,  0,  1, false},
        {"dspark_full_c133",     200,  L + 1, 0, 133, 0,  1, false},
        // Multi-row speculative verification (rows = 4)
        {"verify_r1_cross512",   510,  20, 3, 128, 511,   4, false},
        {"verify_r2_cross1024",  1022, 14, 2, 128, 511,   4, false},
        {"verify_r1_long4095",   4095, 20, 3, 128, 4096,  4, false},
    };
    for (const auto& c : cases) runParityCase(c, d, kv, sink, a, stream);

    // Explicit tie-break / extreme-value parity test
    {
        seedTieCase<<<1024, HD, 0, stream>>>(d, kv, sink, 20, 3, 600);
        check(cudaStreamSynchronize(stream));
        TestCase tieCase{"tie_extreme_pos600_c640", 600, 20, 3, 128, 601, 1, true};
        runParityCase(tieCase, d, kv, sink, a, stream);
        // Re-seed normal random data for benchmarking
        seedStatesAndSink<<<128, 256, 0, stream>>>(d, sink, MAX_ROWS, 0x12345678u);
        seedRing<<<dim3(RING_CAP, L + 3), HD, 0, stream>>>(kv, 0x9e3779b9u);
        seedLongBank<<<TEST_CTX, HD / 2, 0, stream>>>(store.banks.longkv[3], TEST_CTX, 0xa5a50003u);
        check(cudaStreamSynchronize(stream));
    }

    if (!runBench) {
        check(cudaStreamDestroy(stream));
        return 0;
    }

    std::printf("\n=== CUDA-Event Microbenchmark (warmup=10, iters=%d) ===\n", iters);
    std::printf("%-26s %6s %4s | %9s %9s | %7s | %9s -> %9s\n",
                "Case", "count", "rows", "orig(us)", "spark(us)", "speedup", "40L_orig", "40L_spark");
    const TestCase benchCases[] = {
        {"short_local_c64",        63,   0,  0, 64,  0,    1, false},
        {"short_local_c128",       200,  0,  0, 128, 0,    1, false},
        {"dspark_c133",            200,  L,  0, 133, 0,    1, false},
        {"mid_r2_c256",            255,  8,  1, 128, 128,  1, false},
        {"long_r2_sel_c640",       4095, 14, 2, 128, 2048, 1, false},
        {"long_r1_sel_c640",       4095, 20, 3, 128, 4096, 1, false},
        {"verify_r1_sel_c640x4",   4095, 20, 3, 128, 4096, 4, false},
    };
    for (const auto& c : benchCases) {
        if (c.l < L && c.nc > TOP) {
            for (int r = 0; r < c.rows; ++r) fillSelected(kv, c.pos + r, std::max(c.nc, TOP + 1), 1);
        }
        float origUs = timeUs([&] {
            runOriginalDecodeAttention(d, kv, c.pos, c.l, c.src, c.n, c.nc, sink, a, stream, c.rows);
        }, 10, iters, stream);
        float sparkUs = timeUs([&] {
            decodeAttentionSpark(d, kv, c.pos, c.l, c.src, c.n, c.nc, sink, a, stream, c.rows);
        }, 10, iters, stream);
        int count = c.rows > 1
            ? (std::min(W, c.pos + c.rows) + (c.l < 2 ? 0 : std::min(TOP, (c.pos + c.rows) / (c.l < 20 ? 2 : 1))))
            : (c.n + std::min(c.nc, TOP));
        std::printf("%-26s %6d %4d | %9.2f %9.2f | %6.2fx | %7.3fms -> %7.3fms\n",
                    c.label, count, c.rows, origUs, sparkUs, origUs / sparkUs,
                    origUs * 40.f / 1000.f, sparkUs * 40.f / 1000.f);
    }

    // Per-stage breakdown for single-token count=640 (l=20, pos=4095)
    {
        const int pos = 4095, l = 20, src = 3, n = 128, nc = 4096, count = 640;
        fillSelected(kv, pos, nc, 1);
        float tUnpack = timeUs([&] { unpackKV<<<count, HD, 0, stream>>>(a, kv, pos, l, src, n); }, 10, iters, stream);
        float tScore = timeUs([&] { scoreKV<<<dim3((count + 3) / 4, 64), 128, 0, stream>>>(d, a, count); }, 10, iters, stream);
        float tSoft = timeUs([&] { softmaxKV<<<64, 256, 0, stream>>>(a, count, sink); }, 10, iters, stream);
        float tAtt = timeUs([&] { attend<<<dim3(HD / 128, 64), 128, 0, stream>>>(d, a, count); }, 10, iters, stream);

        int blocks = std::max(1, std::min(sparkAttnSMs(), (count + 3) / 4));
        float sUnpackScore = timeUs([&] {
            unpackScoreKV<false><<<blocks, 512, 0, stream>>>(d, a, kv, pos, l, src, n, count);
        }, 10, iters, stream);
        float sSoft = timeUs([&] { softmaxKVFast<false><<<64, 256, 0, stream>>>(a, count, sink); }, 10, iters, stream);
        float sAtt = timeUs([&] { attendTiled<false><<<dim3(HD / 16, 64 / 16), 64, 0, stream>>>(d, a, count); }, 10, iters, stream);

        std::printf("\n=== Stage Breakdown (single-token count=640, pos=4095, l=20) ===\n");
        std::printf("  Original : unpackKV=%.2fus  scoreKV=%.2fus  softmaxKV=%.2fus  attend=%.2fus  (sum=%.2fus)\n",
                    tUnpack, tScore, tSoft, tAtt, tUnpack + tScore + tSoft + tAtt);
        std::printf("  Spark    : unpackScoreKV=%.2fus  softmaxKVFast=%.2fus  attendTiled=%.2fus  (sum=%.2fus)\n",
                    sUnpackScore, sSoft, sAtt, sUnpackScore + sSoft + sAtt);
    }

    check(cudaStreamDestroy(stream));
    std::printf("\nALL CHECKS PASSED.\n");
    return 0;
}
