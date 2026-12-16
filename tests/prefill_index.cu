// Standalone synthetic CUDA parity & microbenchmark test for prefill indexer
// adaptive tiling (TC_SPARK_INDEX=1) and tiled key-reuse scoring (TC_SPARK_INDEX_TILE=1).
//
// Build on DGX Spark / GB10 (or any CUDA GPU with appropriate -arch):
//   nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/prefill_index.cu -lcublas -o /tmp/prefill_index
// Run parity suite:
//   /tmp/prefill_index
// Run parity suite + kernel microbenchmark:
//   /tmp/prefill_index --bench

#include <math_constants.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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
constexpr size_t MiB = 1ull << 20;
struct Item {
    const Byte* p[3]{};
    int size = 0;
    uint16_t pos[B]{};
    Byte slot[B]{};
    void add(int at, int e) { pos[size] = uint16_t(at); slot[size] = Byte(e); ++size; }
};
struct Group { Item items[U]; };
struct Q81 { int q[8]; __half2 ds; };
static_assert(sizeof(Q81) == 36);
struct alignas(16) Work {
    Q81 qx[D / 32], qh[(K + 1) * H / 32];
    float in[D], norm[D], x[D], bias[N], score[N], hidden[7 * H], parts[7 * D], sum[D];
    Route route;
    unsigned tickets;
};
#include "mmq.cuh"
} // namespace tc

#include "attention.cuh"

namespace tc {
struct Residual { float h[4 * D]; Mix mix; };
struct PrefillTimes {
    enum Stage { Embed, Dense, Attn, Shared, Expert, Wait, Head, Count };
    size_t next = 0;
    void startGemm(cudaStream_t) {}
    void stopGemm(cudaStream_t) {}
    void mark(cudaStream_t, Stage) {}
};
} // namespace tc

#include "tensor_prefill.cuh"

namespace {
using namespace tc;

inline uint32_t floatBits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

// Independent CPU reference mirroring scoresTC's exact FMA and sum32 tree order.
float cpuScoreReference(const float indexQ[32][128], const float indexWeights[32], const float key[128]) {
    float score = 0.f;
    for (int h = 0; h < 32; h++) {
        float laneDot[32];
        for (int lane = 0; lane < 32; lane++) {
            float dot = 0.f;
            for (int j = 0; j < 4; j++)
                dot = std::fmaf(key[lane + j * 32], indexQ[h][lane + j * 32], dot);
            laneDot[lane] = dot;
        }
        for (int d = 16; d > 0; d >>= 1) {
            for (int lane = 0; lane < d; lane++)
                laneDot[lane] = laneDot[lane] + laneDot[lane + d];
        }
        float dot = laneDot[0];
        float clipped = dot > 0.f ? dot : 0.f;
        // Match fmaxf(0.f, dot) including -0.f -> +0.f
        if (std::isnan(dot)) clipped = 0.f;
        score = std::fmaf(clipped, indexWeights[h] / 64.f, score);
    }
    return score;
}

void testTilingPlanner() {
    constexpr size_t spaceBytes = TensorPrefill::spaceBytes;
    constexpr size_t spaceFloats = spaceBytes / sizeof(float);
    constexpr int legacyStep = int(spaceBytes / (sizeof(float) * (size_t(CTX) + size_t(CTX / BLOCK_KEYS))));
    static_assert(legacyStep == 72);

    const int layers[] = {2, 8, 14, 20, 24, 28, 32, 36};
    const int posList[] = {0, 256, 511, 512, 1023, 1024, 2048, 4096, 15360, 16384, 30720,
                           63488, 129024, 163840, 260096, 522240, 1046528};
    const int nList[] = {1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 73, 128, 512, 1024, 2048};

    int cases = 0;
    for (int l : layers) {
        int ratio = l < 20 ? 2 : 1;
        for (int pos : posList) {
            for (int n : nList) {
                if (pos + n > CTX) continue;
                if ((pos + n) / ratio <= TOP) continue;
                ++cases;
                IndexTilePlan plan = planIndexTile(pos, n, ratio, l, spaceBytes);
                require(plan.start >= 0 && plan.start < n, "bad plan.start");
                require(plan.step >= 1 && plan.step <= CHUNK, "bad plan.step");
                for (int j = 0; j < plan.start; j++)
                    require((pos + j + 1) / ratio <= TOP, "skipped active query");
                require((pos + plan.start + 1) / ratio > TOP, "plan.start not active");

                int covered = 0;
                for (int i = plan.start; i < n; i += plan.step) {
                    int z = std::min(n - i, plan.step);
                    int count = (pos + i + z) / ratio;
                    require(count > TOP, "inactive tile emitted");
                    bool useBlocks = l == 20 && count > KEEP_BLOCKS * BLOCK_KEYS;
                    int blockStride = (count + BLOCK_KEYS - 1) / BLOCK_KEYS;
                    size_t scoresFloats = size_t(z) * size_t(count);
                    if (useBlocks) {
                        size_t alignedEnd = (scoresFloats + 31) & ~size_t(31);
                        if (alignedEnd + size_t(z) * size_t(blockStride) <= spaceFloats)
                            scoresFloats = alignedEnd;
                    }
                    size_t total = scoresFloats + (useBlocks ? size_t(z) * size_t(blockStride) : 0);
                    require(total <= spaceFloats, "planned tile exceeds spaceBytes");
                    covered += z;
                }
                require(covered == n - plan.start, "incomplete coverage");
            }
        }
    }

    std::printf("[PASS] planIndexTile verified across %d (layer, pos, n) configs\n", cases);
    const int ctxPoints[] = {4096, 16384, 32768, 65536, 131072, 168960, 1048576};
    for (int endPos : ctxPoints) {
        int pos = std::max(0, endPos - CHUNK);
        int n = std::min(CHUNK, endPos);
        auto p2 = planIndexTile(pos, n, 2, 2, spaceBytes);
        auto p20 = planIndexTile(pos, n, 1, 20, spaceBytes);
        auto p24 = planIndexTile(pos, n, 1, 24, spaceBytes);
        auto launches = [&](IndexTilePlan p) {
            return (n - p.start + p.step - 1) / p.step;
        };
        std::printf("  ctx=%7d (n=%4d): l=2 step=%4d (%2d launches), l=20 step=%4d (%2d launches), l=24 step=%4d (%2d launches) [legacy=29]\n",
                    endPos, n, p2.step, launches(p2), p20.step, launches(p20), p24.step, launches(p24));
    }
}

void fillSyntheticData(std::vector<IndexKey>& keys, std::vector<PrefillRow>& rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::uniform_int_distribution<int> edgeDist(0, 63);

    auto draw = [&]() -> float {
        int r = edgeDist(rng);
        if (r == 0) return 0.f;
        if (r == 1) return -0.f;
        if (r == 2) return 1e-6f;
        if (r == 3) return -1e-6f;
        if (r == 4) return 128.f;
        if (r == 5) return -128.f;
        return dist(rng);
    };

    for (auto& k : keys) {
        for (int j = 0; j < 128; j++) k.x[j] = draw();
    }
    for (auto& row : rows) {
        for (int h = 0; h < 32; h++) {
            for (int j = 0; j < 128; j++) row.indexQ[h][j] = draw();
            row.indexWeights[h] = draw();
        }
    }
}

struct ParityCase {
    const char* name;
    int l;
    int src;
    int ratio;
    int pos;
    int z;
    int forcedQM; // 0 = launchScoresTiled auto, 1/2/4 = direct scoresTiledTC<QM>
};

void runScoreParitySuite(cudaStream_t s) {
    constexpr int maxKeys = 24576;
    constexpr int maxZ = 512;
    std::vector<IndexKey> hKeys(maxKeys);
    std::vector<PrefillRow> hRows(maxZ);
    fillSyntheticData(hKeys, hRows, 0xC0FFEE42u);

    Arena dKeys(size_t(maxKeys) * sizeof(IndexKey));
    Arena dRows(size_t(maxZ) * sizeof(PrefillRow));
    Arena dHeader(sizeof(Timeline));
    check(cudaMemcpy(dKeys.ptr, hKeys.data(), size_t(maxKeys) * sizeof(IndexKey), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dRows.ptr, hRows.data(), size_t(maxZ) * sizeof(PrefillRow), cudaMemcpyHostToDevice));
    check(cudaMemset(dHeader.ptr, 0, sizeof(Timeline)));

    Banks hBanks{};
    for (int b = 0; b < 4; b++) hBanks.indexKeys[b] = reinterpret_cast<IndexKey*>(dKeys.ptr);
    auto* dKv = reinterpret_cast<Timeline*>(dHeader.ptr);
    check(cudaMemcpy(&dKv->banks, &hBanks, sizeof(hBanks), cudaMemcpyHostToDevice));
    auto* dT = reinterpret_cast<PrefillRow*>(dRows.ptr);

    constexpr size_t scoreCap = size_t(maxZ) * size_t(maxKeys);
    Arena dRef(scoreCap * sizeof(float));
    Arena dOpt(scoreCap * sizeof(float));
    std::vector<float> hRef(scoreCap), hOpt(scoreCap);

    const uint32_t sentinelBits = 0x7FC01234u;
    std::vector<uint32_t> sentinelBuf(scoreCap, sentinelBits);

    const ParityCase cases[] = {
        {"ratio2_straddle_TOP_auto",   2, 0, 2,   900, 256, 0},
        {"ratio2_l8_odd_count_auto",   8, 1, 2,  4000,  64, 0},
        {"ratio2_l14_small_z5_qm1",   14, 2, 2,  2100,   5, 1},
        {"ratio1_l20_odd_z13_qm1",    20, 3, 1,   570,  13, 1},
        {"ratio1_l20_odd_z19_qm2",    20, 3, 1,  1020,  19, 2},
        {"ratio1_l20_odd_z37_qm4",    20, 3, 1,  2090,  37, 4},
        {"ratio1_l20_odd_z97_auto",   20, 3, 1, 16300,  97, 0},
        {"ratio1_l20_straddle_16k",   20, 3, 1, 16000, 512, 0},
        {"ratio1_l20_over_16k_odd",   20, 3, 1, 20000,  73, 0},
    };

    for (const auto& tcCase : cases) {
        int count = (tcCase.pos + tcCase.z) / tcCase.ratio;
        require(count <= maxKeys && tcCase.z <= maxZ, "test case exceeds fixture");
        size_t elems = size_t(tcCase.z) * size_t(count);

        check(cudaMemcpyAsync(dRef.ptr, sentinelBuf.data(), elems * sizeof(float), cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(dOpt.ptr, sentinelBuf.data(), elems * sizeof(float), cudaMemcpyHostToDevice, s));

        auto* refPtr = reinterpret_cast<float*>(dRef.ptr);
        auto* optPtr = reinterpret_cast<float*>(dOpt.ptr);
        scoresTC<<<dim3((count + 3) / 4, tcCase.z), 128, 0, s>>>(
            dT, dKv, tcCase.src, tcCase.pos, tcCase.ratio, tcCase.l, refPtr, count);

        int keyTiles = (count + 63) / 64;
        if (tcCase.forcedQM == 1)
            scoresTiledTC<1><<<dim3(keyTiles, (tcCase.z + 7) / 8), 256, 0, s>>>(
                dT, dKv, tcCase.src, tcCase.pos, tcCase.ratio, tcCase.z, optPtr, count);
        else if (tcCase.forcedQM == 2)
            scoresTiledTC<2><<<dim3(keyTiles, (tcCase.z + 15) / 16), 256, 0, s>>>(
                dT, dKv, tcCase.src, tcCase.pos, tcCase.ratio, tcCase.z, optPtr, count);
        else if (tcCase.forcedQM == 4)
            scoresTiledTC<4><<<dim3(keyTiles, (tcCase.z + 31) / 32), 256, 0, s>>>(
                dT, dKv, tcCase.src, tcCase.pos, tcCase.ratio, tcCase.z, optPtr, count);
        else
            launchScoresTiled(dT, dKv, tcCase.src, tcCase.pos, tcCase.ratio, tcCase.z, count, optPtr, count, s);

        check(cudaGetLastError());
        check(cudaMemcpyAsync(hRef.data(), refPtr, elems * sizeof(float), cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(hOpt.data(), optPtr, elems * sizeof(float), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));

        size_t activeChecked = 0, sentinelChecked = 0;
        for (int q = 0; q < tcCase.z; q++) {
            int qCount = (tcCase.pos + q + 1) / tcCase.ratio;
            bool active = qCount > TOP;
            for (int r = 0; r < count; r++) {
                size_t idx = size_t(q) * size_t(count) + size_t(r);
                uint32_t rb = floatBits(hRef[idx]);
                uint32_t ob = floatBits(hOpt[idx]);
                if (rb != ob) {
                    std::fprintf(stderr,
                        "[FAIL] %s q=%d r=%d (qCount=%d): ref=%.9g (0x%08x) != opt=%.9g (0x%08x)\n",
                        tcCase.name, q, r, qCount, hRef[idx], rb, hOpt[idx], ob);
                    throw std::runtime_error("bitwise score mismatch");
                }
                if (active && r < qCount) ++activeChecked;
                else {
                    require(ob == sentinelBits, "unexpected write outside active causal range");
                    ++sentinelChecked;
                }
            }
        }

        // Spot-check active entries against independent CPU oracle.
        int cpuChecks = 0;
        for (int q = 0; q < tcCase.z; q += std::max(1, tcCase.z / 5)) {
            int qCount = (tcCase.pos + q + 1) / tcCase.ratio;
            if (qCount <= TOP) continue;
            for (int r : {0, 1, 31, 32, 63, 64, qCount / 2, qCount - 1}) {
                if (r < 0 || r >= qCount) continue;
                float cpu = cpuScoreReference(hRows[q].indexQ, hRows[q].indexWeights, hKeys[r].x);
                uint32_t cb = floatBits(cpu);
                uint32_t ob = floatBits(hOpt[size_t(q) * size_t(count) + size_t(r)]);
                if (cb != ob) {
                    std::fprintf(stderr,
                        "[FAIL] CPU oracle mismatch %s q=%d r=%d: cpu=%.9g (0x%08x) != gpu=%.9g (0x%08x)\n",
                        tcCase.name, q, r, cpu, cb, hOpt[size_t(q) * size_t(count) + size_t(r)], ob);
                    throw std::runtime_error("CPU oracle mismatch");
                }
                ++cpuChecks;
            }
        }
        std::printf("[PASS] %-28s count=%5d z=%3d active=%8zu sentinel=%7zu cpu_spot=%d (bitwise exact)\n",
                    tcCase.name, count, tcCase.z, activeChecked, sentinelChecked, cpuChecks);
    }
}

void runPipelineParitySuite(cudaStream_t s) {
    // End-to-end parity of legacy idxStep=72 + CTX/8 block pitch + scoresTC vs
    // adaptive planIndexTile + tight block pitch + launchScoresTiled, including
    // l=20 candidate generation and l=24 masked selection.
    constexpr int maxKeys = 24576;
    constexpr int n = 300;
    constexpr int pos = 16250; // straddles KEEP_BLOCKS*BLOCK_KEYS = 16384!

    std::vector<IndexKey> hKeys(maxKeys);
    std::vector<PrefillRow> hRows(n);
    fillSyntheticData(hKeys, hRows, 0x13579BDFu);

    Arena dKeys(size_t(maxKeys) * sizeof(IndexKey));
    Arena dRows(size_t(n) * sizeof(PrefillRow));
    Arena dSpace(TensorPrefill::spaceBytes);
    Arena dKvRefBuf(sizeof(Timeline));
    Arena dKvOptBuf(sizeof(Timeline));

    check(cudaMemcpy(dKeys.ptr, hKeys.data(), size_t(maxKeys) * sizeof(IndexKey), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dRows.ptr, hRows.data(), size_t(n) * sizeof(PrefillRow), cudaMemcpyHostToDevice));
    check(cudaMemset(dKvRefBuf.ptr, 0, sizeof(Timeline)));
    check(cudaMemset(dKvOptBuf.ptr, 0, sizeof(Timeline)));

    Banks hBanks{};
    for (int b = 0; b < 4; b++) hBanks.indexKeys[b] = reinterpret_cast<IndexKey*>(dKeys.ptr);
    auto* kvRef = reinterpret_cast<Timeline*>(dKvRefBuf.ptr);
    auto* kvOpt = reinterpret_cast<Timeline*>(dKvOptBuf.ptr);
    check(cudaMemcpy(&kvRef->banks, &hBanks, sizeof(hBanks), cudaMemcpyHostToDevice));
    check(cudaMemcpy(&kvOpt->banks, &hBanks, sizeof(hBanks), cudaMemcpyHostToDevice));
    auto* dT = reinterpret_cast<PrefillRow*>(dRows.ptr);

    auto runStage = [&](Timeline* kv, int l, int src, int ratio, bool adaptive, bool tiled) {
        constexpr int idxStep = int(TensorPrefill::spaceBytes /
            (sizeof(float) * (size_t(CTX) + size_t(CTX / BLOCK_KEYS))));
        IndexTilePlan plan = adaptive ? planIndexTile(pos, n, ratio, l, TensorPrefill::spaceBytes)
                                      : IndexTilePlan{0, idxStep};
        for (int i = plan.start; i < n; i += plan.step) {
            int z = std::min(n - i, plan.step);
            int count = (pos + i + z) / ratio;
            if (count <= TOP) continue;
            auto* scores = reinterpret_cast<float*>(dSpace.ptr);
            bool useBlocks = l == 20 && count > KEEP_BLOCKS * BLOCK_KEYS;
            int blockStride = adaptive ? (count + BLOCK_KEYS - 1) / BLOCK_KEYS : (CTX / BLOCK_KEYS);
            size_t scoresFloats = adaptive ? size_t(z) * size_t(count) : size_t(idxStep) * size_t(CTX);
            if (adaptive && useBlocks) {
                size_t alignedEnd = (scoresFloats + 31) & ~size_t(31);
                if (alignedEnd + size_t(z) * size_t(blockStride) <= TensorPrefill::spaceBytes / sizeof(float))
                    scoresFloats = alignedEnd;
            }
            require(scoresFloats + (useBlocks ? size_t(z) * size_t(blockStride) : 0) <=
                        TensorPrefill::spaceBytes / sizeof(float),
                    "scratch overflow");
            auto* blocks = scores + scoresFloats;
            bool fullScoring = l <= 20 || count <= KEEP_BLOCKS * BLOCK_KEYS;
            if (tiled && fullScoring && z >= 4)
                launchScoresTiled(dT + i, kv, src, pos + i, ratio, z, count, scores, count, s);
            else
                scoresTC<<<dim3((count + 3) / 4, z), 128, 0, s>>>(dT + i, kv, src, pos + i, ratio, l, scores, count);
            if (useBlocks) {
                blocksTC<<<dim3((count + 2047) / 2048, z), 256, 0, s>>>(scores, blocks, count, pos + i, blockStride);
                indexSelect<<<z, 512, 0, s>>>(blocks, 0, nullptr, kv->candidates[0], blockStride, pos + i, 1, kv);
            }
            indexSelect<<<z, 512, 0, s>>>(scores, 0, nullptr, nullptr, count, pos + i, ratio, kv);
        }
        check(cudaGetLastError());
    };

    auto compareSelected = [&](const char* tag) {
        std::vector<int> selRef(n * TOP), selOpt(n * TOP);
        for (int j = 0; j < n; j++) {
            int slot = (pos + j) % CHUNK;
            check(cudaMemcpyAsync(selRef.data() + j * TOP, kvRef->selected[slot], TOP * sizeof(int), cudaMemcpyDeviceToHost, s));
            check(cudaMemcpyAsync(selOpt.data() + j * TOP, kvOpt->selected[slot], TOP * sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        check(cudaStreamSynchronize(s));
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < TOP; k++) {
                if (selRef[j * TOP + k] != selOpt[j * TOP + k]) {
                    std::fprintf(stderr, "[FAIL] %s selected mismatch at q=%d rank=%d: ref=%d opt=%d\n",
                                 tag, j, k, selRef[j * TOP + k], selOpt[j * TOP + k]);
                    throw std::runtime_error("selected parity failure");
                }
            }
        }
    };

    // 1. Layer 2 (ratio=2, full scoring)
    runStage(kvRef, 2, 0, 2, false, false);
    runStage(kvOpt, 2, 0, 2, true, true);
    compareSelected("layer2_ratio2");

    // 2. Layer 20 (ratio=1, full scoring + tight block pitch candidates straddling 16384)
    runStage(kvRef, 20, 3, 1, false, false);
    runStage(kvOpt, 20, 3, 1, true, true);
    compareSelected("layer20_ratio1_blocks");

    // Verify kv->candidates exact parity for all active queries > 16384
    int maxBlocks = (pos + n + BLOCK_KEYS - 1) / BLOCK_KEYS;
    std::vector<Byte> candRef(maxBlocks), candOpt(maxBlocks);
    for (int j = 0; j < n; j++) {
        int qCount = pos + j + 1;
        if (qCount <= KEEP_BLOCKS * BLOCK_KEYS) continue;
        int nb = (qCount + BLOCK_KEYS - 1) / BLOCK_KEYS;
        int slot = (pos + j) % CHUNK;
        check(cudaMemcpyAsync(candRef.data(), kvRef->candidates[slot], nb, cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(candOpt.data(), kvOpt->candidates[slot], nb, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        if (std::memcmp(candRef.data(), candOpt.data(), nb) != 0) {
            std::fprintf(stderr, "[FAIL] layer20 candidates mismatch at q=%d (qCount=%d)\n", j, qCount);
            throw std::runtime_error("candidates parity failure");
        }
    }

    // 3. Layer 24 (ratio=1, masked scoring using layer 20 candidates; verifies masked fallback)
    runStage(kvRef, 24, 3, 1, false, false);
    runStage(kvOpt, 24, 3, 1, true, true);
    compareSelected("layer24_masked");

    std::printf("[PASS] End-to-end pipeline parity (l=2, l=20+blocks/candidates, l=24 masked) exact\n");
}

// Decode shares the same stable radix selector. Compare selected key IDs
// before and after compacting the 2,048 winning blocks, including partial tails.
__global__ void testKeys(IndexKey* keys,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*128)return;
    unsigned u=unsigned(i)*2654435761u;
    u^=u>>15;
    keys[i/128].x[i%128]=float(int(u%23)-11)*.125f;
}
void testDecodeIndex(cudaStream_t s,bool bench) {
    Arena table(size_t(CTX)*sizeof(IndexKey)), header(sizeof(Timeline)), state(sizeof(State));
    auto kv=reinterpret_cast<Timeline*>(header.ptr);
    auto d=reinterpret_cast<State*>(state.ptr);
    auto keys=reinterpret_cast<IndexKey*>(table.ptr);
    Banks bank{};
    for(auto& p:bank.indexKeys)p=keys;
    check(cudaMemcpy(&kv->banks,&bank,sizeof(bank),cudaMemcpyHostToDevice));
    testKeys<<<CTX/2,256,0,s>>>(keys,CTX);
    check(cudaMemsetAsync(d,0,sizeof(State),s));
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    for(bool tied:{true,false}){
        if(!tied){
            check(cudaMemcpyAsync(d->indexQ,keys,sizeof(d->indexQ),cudaMemcpyDeviceToDevice,s));
            check(cudaMemcpyAsync(d->indexWeights,keys+32,sizeof(d->indexWeights),cudaMemcpyDeviceToDevice,s));
        }
        for(int n:{16384,16385,16391,16392,32769,184118,CTX}){
            int pos=n-1;
            auto run=[&](int l,bool fast){
                selectRows(d,kv,l,3,pos,n,s,fast?d->selectedBlocks:nullptr);
            };
            int ids[2][2][TOP];
            for(int f=0;f<2;f++)for(int i=0;i<2;i++){
                run(20+4*i,f);
                check(cudaMemcpyAsync(ids[f][i],kv->selected[pos%CHUNK],TOP*sizeof(int),cudaMemcpyDeviceToHost,s));
            }
            check(cudaStreamSynchronize(s));
            require(!std::memcmp(ids[0],ids[1],sizeof(ids[0])),"compact index changed selected rows");
            if(bench&&!tied&&n>=32769){
                for(int f=0;f<2;f++){
                    check(cudaEventRecord(a,s));
                    for(int i=0;i<8;i++)for(int l=20;l<=36;l+=4)run(l,f);
                    check(cudaEventRecord(b,s));check(cudaEventSynchronize(b));
                    float ms;
                    check(cudaEventElapsedTime(&ms,a,b));
                    std::printf("decode index keys=%d compact=%d layers 20..36 %.3f ms\n",n,f,ms/8);
                }
            }
        }
    }
    check(cudaEventDestroy(a));check(cudaEventDestroy(b));
    std::puts("[PASS] compact decode index 16K through 1M, ties and partial blocks");
}

void runBenchmark(cudaStream_t s) {
    constexpr int maxKeys = 165888;
    constexpr int benchZ = 512;
    std::vector<IndexKey> hKeys(maxKeys);
    std::vector<PrefillRow> hRows(benchZ);
    fillSyntheticData(hKeys, hRows, 0xBEEF1234u);

    Arena dKeys(size_t(maxKeys) * sizeof(IndexKey));
    Arena dRows(size_t(benchZ) * sizeof(PrefillRow));
    Arena dHeader(sizeof(Timeline));
    Arena dSpace(TensorPrefill::spaceBytes);
    check(cudaMemcpy(dKeys.ptr, hKeys.data(), size_t(maxKeys) * sizeof(IndexKey), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dRows.ptr, hRows.data(), size_t(benchZ) * sizeof(PrefillRow), cudaMemcpyHostToDevice));
    check(cudaMemset(dHeader.ptr, 0, sizeof(Timeline)));

    Banks hBanks{};
    for (int b = 0; b < 4; b++) hBanks.indexKeys[b] = reinterpret_cast<IndexKey*>(dKeys.ptr);
    auto* dKv = reinterpret_cast<Timeline*>(dHeader.ptr);
    check(cudaMemcpy(&dKv->banks, &hBanks, sizeof(hBanks), cudaMemcpyHostToDevice));
    auto* dT = reinterpret_cast<PrefillRow*>(dRows.ptr);
    auto* dScores = reinterpret_cast<float*>(dSpace.ptr);

    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));

    struct BenchCase { const char* label; int pos; int z; int ratio; int l; };
    const BenchCase cases[] = {
        {"4k_l20",    3584, 512, 1, 20},
        {"32k_l20",  32256, 512, 1, 20},
        {"64k_l20",  65024, 512, 1, 20},
        {"165k_l2", 165376, 512, 2,  2},
        {"165k_l20",165376, 416, 1, 20},
    };

    std::printf("\n[BENCH] scoresTC vs scoresTiledTC (single tile, 5 warmup + 20 iters):\n");
    for (const auto& c : cases) {
        int count = (c.pos + c.z) / c.ratio;
        int src = c.l < 8 ? 0 : c.l < 14 ? 1 : c.l < 20 ? 2 : 3;
        auto runRef = [&]() {
            scoresTC<<<dim3((count + 3) / 4, c.z), 128, 0, s>>>(dT, dKv, src, c.pos, c.ratio, c.l, dScores, count);
        };
        auto runOpt = [&]() {
            launchScoresTiled(dT, dKv, src, c.pos, c.ratio, c.z, count, dScores, count, s);
        };
        for (int i = 0; i < 5; i++) { runRef(); runOpt(); }
        check(cudaStreamSynchronize(s));

        constexpr int iters = 20;
        check(cudaEventRecord(a, s));
        for (int i = 0; i < iters; i++) runRef();
        check(cudaEventRecord(b, s));
        check(cudaEventSynchronize(b));
        float refMs = 0.f;
        check(cudaEventElapsedTime(&refMs, a, b));
        refMs /= iters;

        check(cudaEventRecord(a, s));
        for (int i = 0; i < iters; i++) runOpt();
        check(cudaEventRecord(b, s));
        check(cudaEventSynchronize(b));
        float optMs = 0.f;
        check(cudaEventElapsedTime(&optMs, a, b));
        optMs /= iters;

        std::printf("  %-10s count=%6d z=%3d: scoresTC=%7.3f ms, scoresTiledTC=%7.3f ms (%.2fx)\n",
                    c.label, count, c.z, refMs, optMs, refMs / std::max(optMs, 1e-6f));
    }

    cudaEventDestroy(a);
    cudaEventDestroy(b);
}
} // namespace

int main(int argc, char** argv) try {
    bool doBench = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    }

    int count = 0;
    check(cudaGetDeviceCount(&count));
    require(count > 0, "no visible CUDA device");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU 0: %s (sm_%d%d, SMs=%d)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    testTilingPlanner();

    cudaStream_t s{};
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    runScoreParitySuite(s);
    runPipelineParitySuite(s);
    testDecodeIndex(s,doBench);
    if (doBench) runBenchmark(s);
    check(cudaStreamDestroy(s));

    std::puts("ALL PREFILL INDEX TESTS PASSED");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
