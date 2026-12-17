// Standalone GPU bitwise parity & sanitizer test for Target 3 device MoE dispatch kernels.
// Build: nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_dispatch.cu -o build/spark_dispatch
#include "twin.h"
#include <math_constants.h>
#include "compute.cuh"
#include "platform.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace tc {
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
    operator cudaStream_t() const { return s; }
};
struct Event {
    cudaEvent_t e{};
    Event() { check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(e); }
    void mark(cudaStream_t s) { check(cudaEventRecord(e, s)); }
    void await() { check(cudaEventSynchronize(e)); }
};
struct Arena {
    Byte* ptr = nullptr;
    bool host = false;
    Arena(size_t size, bool cpu = false) : host(cpu) {
        if (cpu) check(cudaMallocHost(&ptr, size));
        else check(cudaMalloc(&ptr, size));
    }
    ~Arena() {
        if (host) cudaFreeHost(ptr);
        else cudaFree(ptr);
    }
};
struct Item {
    const Byte* p[3]{};
    int size = 0;
    uint16_t pos[B]{};
    Byte slot[B]{};
    void add(int at, int e) {
        pos[size] = uint16_t(at);
        slot[size] = Byte(e);
        ++size;
    }
};
struct Group { Item items[U]; };
struct Q81 { int q[8]; __half2 ds; };
struct alignas(16) Work {
    Q81 qx[D / 32], qh[(K + 1) * H / 32];
    float in[D], norm[D], x[D], bias[N], score[N], hidden[7 * H], parts[7 * D], sum[D];
    Route route;
    unsigned tickets;
};
__global__ void combineSelected(const float* parts, Route r, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float y = parts[K * D + i];
    for (int e = 0; e < K; e++) if (r.w[e] > 0) y = fmaf(parts[e * D + i], r.w[e], y);
    out[i] = y;
}
#include "mmq.cuh"
struct GraphSegment {
    template<class F> void run(cudaStream_t, bool, F&& fn) { fn(); }
};
template<class T> __global__ void routeWindow(const T*, Work*, const float*, Route*, const Byte* = nullptr);
template<int M, class T> __global__ void routeBatch(const T*, Work*, int);
__global__ void rankBatch(Work*, const float*, Route*);
} // namespace tc

#include "attention.cuh"
#include "spark_dispatch.cuh"

using namespace tc;

static void cpuPolicySelect(const int16_t* loc, const int16_t* hostLoc, const SparkPolicy& pol,
                            Route* routes, int count) {
    bool selected[N]{};
    for (int j = 0; j < count; ++j) {
        auto& r = routes[j];
        int rank[K]{};
        for (int i = 0; i < K; ++i) {
            int a = i;
            while (a && r.w[rank[a - 1]] < r.w[i]) {
                rank[a] = rank[a - 1];
                --a;
            }
            rank[a] = i;
        }
        float mass = 0.f;
        int cold = 0;
        for (int i = 0; i < K; ++i) {
            int e = rank[i], id = r.id[e];
            bool hot = loc[id] >= 0, host = hostLoc[id] >= 0;
            if (i < pol.floor || e == 0 || hot || (mass < 1.5f * (host ? pol.ram : pol.tau) && (host || cold < pol.cap))) {
                selected[id] = true;
                mass += r.w[e];
                cold += !hot && !host;
            }
        }
    }
    for (int j = 0; j < count; ++j) {
        auto& r = routes[j];
        float sum = 0.f;
        bool dropped = false;
        for (int i = 0; i < K; ++i) {
            if (selected[r.id[i]]) sum += r.w[i];
            else {
                r.w[i] = 0.f;
                dropped = true;
            }
        }
        require(sum > 0.f, "empty cpu route");
        if (dropped) for (float& w : r.w) w *= 1.5f / sum;
    }
}

static void initQ5Matrix(std::vector<Byte>& buf, size_t offset, int rows, int cols, std::mt19937_64& rng) {
    size_t blocks = size_t(rows) * (cols / 256);
    for (size_t b = 0; b < blocks; ++b) {
        Byte* p = buf.data() + offset + b * 176;
        uint16_t d = __half_as_ushort(__float2half(0.02f));
        uint16_t m = __half_as_ushort(__float2half(0.01f));
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &m, 2);
        for (int j = 4; j < 176; ++j) p[j] = Byte(rng() & 0xff);
    }
}

static void initIq2xxsMatrix(std::vector<Byte>& buf, size_t offset, int rows, int cols, std::mt19937_64& rng) {
    size_t blocks = size_t(rows) * (cols / 256);
    for (size_t b = 0; b < blocks; ++b) {
        Byte* p = buf.data() + offset + b * 66;
        uint16_t d = __half_as_ushort(__float2half(0.05f));
        std::memcpy(p, &d, 2);
        for (int j = 2; j < 66; ++j) p[j] = Byte(rng() & 0xff);
    }
}

int main() {
    Stream stream;
    std::mt19937_64 rng(424242);

    // Allocate 12 resident IQ2_XXS experts + 1 shared Q5_K expert
    constexpr size_t GateBytes = size_t(H) * (D / 256) * 66;
    constexpr size_t DownBytes = size_t(D) * (H / 256) * 66;
    constexpr size_t Off0 = 0;
    constexpr size_t Off1 = ((GateBytes + 255) / 256) * 256 + 256;
    constexpr size_t Off2 = Off1 + ((GateBytes + 255) / 256) * 256 + 256;
    constexpr size_t ExpStride = ((Off2 + DownBytes + 4095) / 4096) * 4096;

    constexpr size_t SharedGateBytes = size_t(H) * (D / 256) * 176;
    constexpr size_t SharedDownBytes = size_t(D) * (H / 256) * 176;
    constexpr size_t SharedTotal = 2 * SharedGateBytes + SharedDownBytes;

    constexpr int NumResident = 12;
    std::vector<Byte> hostExperts(NumResident * ExpStride, 0);
    for (int e = 0; e < NumResident; ++e) {
        initIq2xxsMatrix(hostExperts, e * ExpStride + Off0, H, D, rng);
        initIq2xxsMatrix(hostExperts, e * ExpStride + Off1, H, D, rng);
        initIq2xxsMatrix(hostExperts, e * ExpStride + Off2, D, H, rng);
    }
    std::vector<Byte> hostShared(SharedTotal, 0);
    initQ5Matrix(hostShared, 0, H, D, rng);
    initQ5Matrix(hostShared, SharedGateBytes, H, D, rng);
    initQ5Matrix(hostShared, 2 * SharedGateBytes, D, H, rng);

    Arena devExperts(hostExperts.size()), devShared(hostShared.size());
    check(cudaMemcpy(devExperts.ptr, hostExperts.data(), hostExperts.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(devShared.ptr, hostShared.data(), hostShared.size(), cudaMemcpyHostToDevice));

    Arena devWorkA(B * sizeof(Work)), devWorkB(B * sizeof(Work));
    Arena devStateA(B * sizeof(State)), devStateB(B * sizeof(State));
    Arena devRoutes(B * sizeof(Route));
    Arena devMeta(sizeof(SparkLayerMeta)), devPol(sizeof(SparkPolicy));
    Arena devReply(sizeof(SparkLayerReply)), devGroup(sizeof(SparkDeviceGroup)), devSharedGroup(sizeof(SparkDeviceGroup));
    Arena devTimeline(sizeof(Timeline)), devSnap(sizeof(SparkMissSnapshot)), devPos(sizeof(int));

    std::normal_distribution<float> dist(0.f, 0.8f);
    std::vector<Work> initW(B);
    std::vector<State> initS(B);
    std::memset(initW.data(), 0, B * sizeof(Work));
    std::memset(initS.data(), 0, B * sizeof(State));
    for (int k = 0; k < B; ++k) {
        for (int i = 0; i < D; ++i) initW[k].x[i] = dist(rng);
        for (int i = 0; i < 4 * D; ++i) initS[k].h[i] = dist(rng);
        for (int i = 0; i < 4; ++i) {
            initS[k].b.pre[i] = 0.25f;
            initS[k].b.post[i] = 0.5f + 0.1f * i;
        }
        for (int i = 0; i < 16; ++i) initS[k].b.comb[i] = (i % 5 == 0) ? 0.8f : 0.05f;
        for (int i = 0; i < KEEP_BLOCKS; ++i) initS[k].selectedBlocks[i] = k * 1000 + i;
        for (int i = 0; i < 3 * D; ++i) initS[k].taps[i] = float(k + i * 0.001f);
    }

    SparkLayerMeta hMeta{};
    hMeta.expertBase = devExperts.ptr;
    hMeta.expertBytes = ExpStride;
    hMeta.offset[0] = Off0; hMeta.offset[1] = Off1; hMeta.offset[2] = Off2;
    hMeta.gateType = 16; hMeta.downType = 16;
    std::fill_n(hMeta.loc, N, int16_t(-1));
    std::fill_n(hMeta.hostLoc, N, int16_t(-1));
    for (int e = 0; e < NumResident; ++e) hMeta.loc[e * 7] = int16_t(e); // sparse resident IDs
    check(cudaMemcpy(devMeta.ptr, &hMeta, sizeof(hMeta), cudaMemcpyHostToDevice));

    // Test 1: Bitwise FFN output parity across count = 1, 2, 5, 8 (All-Hit with dropped cold tail routes!)
    for (int count : {1, 2, 5, 8}) {
        for (int turbo : {1, 0}) {
            SparkPolicy hPol{2, 0, 0.40f, 0.55f, 1, turbo};
            check(cudaMemcpy(devPol.ptr, &hPol, sizeof(hPol), cudaMemcpyHostToDevice));

            Route raw[B]{};
            for (int k = 0; k < count; ++k) {
                // Top-2 mandatory are resident (e.g. 0, 7, 14, 21), ranks 3..5 include cold tail IDs (3, 5)
                // and equal-weight ties to test router-slot tie breaking!
                raw[k].id[0] = ((k * 2) % NumResident) * 7;
                raw[k].id[1] = ((k * 2 + 1) % NumResident) * 7;
                raw[k].id[2] = 3; // cold
                raw[k].id[3] = ((k * 2 + 3) % NumResident) * 7; // hot
                raw[k].id[4] = 5; // cold, tied weight with slot 3!
                raw[k].id[5] = ((k * 2 + 5) % NumResident) * 7; // hot
                raw[k].w[0] = 0.42f;
                raw[k].w[1] = 0.38f;
                raw[k].w[2] = 0.21f;
                raw[k].w[3] = 0.19f;
                raw[k].w[4] = 0.19f;
                raw[k].w[5] = 0.11f;
            }
            check(cudaMemcpy(devRoutes.ptr, raw, count * sizeof(Route), cudaMemcpyHostToDevice));
            check(cudaMemcpy(devWorkA.ptr, initW.data(), B * sizeof(Work), cudaMemcpyHostToDevice));
            check(cudaMemcpy(devWorkB.ptr, initW.data(), B * sizeof(Work), cudaMemcpyHostToDevice));
            check(cudaMemcpy(devStateA.ptr, initS.data(), B * sizeof(State), cudaMemcpyHostToDevice));
            check(cudaMemcpy(devStateB.ptr, initS.data(), B * sizeof(State), cudaMemcpyHostToDevice));

            // Reference CPU path
            Route cpuRoutes[B];
            std::memcpy(cpuRoutes, raw, sizeof(raw));
            if (turbo) {
                for (int k = 0; k < count; ++k) cpuPolicySelect(hMeta.loc, hMeta.hostLoc, hPol, cpuRoutes + k, 1);
            } else {
                cpuPolicySelect(hMeta.loc, hMeta.hostLoc, hPol, cpuRoutes, count);
            }

            Group sharedCpu{};
            sharedCpu.items[0].p[0] = devShared.ptr;
            sharedCpu.items[0].p[1] = devShared.ptr + SharedGateBytes;
            sharedCpu.items[0].p[2] = devShared.ptr + 2 * SharedGateBytes;
            for (int k = 0; k < count; ++k) sharedCpu.items[0].add(k, K);
            fastExperts<true>(13, sharedCpu, 1, (Work*)devWorkA.ptr, stream);
            fastExperts<false>(13, sharedCpu, 1, (Work*)devWorkA.ptr, stream);

            Group jobsCpu{};
            int reqIds[U]{}, total = 0;
            for (int k = 0; k < count; ++k) {
                for (int e = 0; e < K; ++e) {
                    if (!cpuRoutes[k].w[e]) continue;
                    int id = cpuRoutes[k].id[e];
                    int i = 0;
                    while (i < total && reqIds[i] != id) ++i;
                    if (i == total) {
                        reqIds[i] = id;
                        int slot = hMeta.loc[id];
                        require(slot >= 0, "expected hit in test 1");
                        const Byte* dst = devExperts.ptr + uint64_t(slot) * ExpStride;
                        jobsCpu.items[i].p[0] = dst + Off0;
                        jobsCpu.items[i].p[1] = dst + Off1;
                        jobsCpu.items[i].p[2] = dst + Off2;
                        ++total;
                    }
                    jobsCpu.items[i].add(k, e);
                }
            }
            fastExperts<true>(16, jobsCpu, total, (Work*)devWorkA.ptr, stream);
            fastExperts<false>(16, jobsCpu, total, (Work*)devWorkA.ptr, stream);
            for (int k = 0; k < count; ++k) {
                combineSelected<<<D / 256, 256, 0, stream>>>(((Work*)devWorkA.ptr)[k].parts, cpuRoutes[k], ((State*)devStateA.ptr)[k].ff);
            }
            expand<<<dim3(20, count), 256, 0, stream>>>(((State*)devStateA.ptr)->h, &((State*)devStateA.ptr)->b,
                                                        ((State*)devStateA.ptr)->ff, sizeof(State) / 4);

            // Device fast-path
            SparkDeviceGroup hSharedDev{};
            hSharedDev.count = 1;
            hSharedDev.maxWidth = count;
            hSharedDev.g = sharedCpu;
            check(cudaMemcpy(devSharedGroup.ptr, &hSharedDev, sizeof(hSharedDev), cudaMemcpyHostToDevice));

            auto* replyPtr = (SparkLayerReply*)devReply.ptr;
            auto* dgPtr = (SparkDeviceGroup*)devGroup.ptr;
            auto* sgPtr = (SparkDeviceGroup*)devSharedGroup.ptr;
            int gridJobs = std::min(12, count * K);
            prepareLayerRoutesKernel<<<1, 32, 0, stream>>>(count, (Route*)devRoutes.ptr, (SparkLayerMeta*)devMeta.ptr,
                                                           (SparkPolicy*)devPol.ptr, replyPtr, dgPtr);
            quantWorkIfHit<<<dim3(D / 256, count), 256, 0, stream>>>((Work*)devWorkB.ptr, &replyPtr->status);
            launchDeviceExperts<true>(13, 1, count, sgPtr, (Work*)devWorkB.ptr, &replyPtr->status, stream);
            quantHiddenDevice<<<dim3(H / 256, 1, count), 256, 0, stream>>>((Work*)devWorkB.ptr, sgPtr, &replyPtr->status);
            launchDeviceExperts<false>(13, 1, count, sgPtr, (Work*)devWorkB.ptr, &replyPtr->status, stream);
            launchDeviceExperts<true>(16, gridJobs, count, dgPtr, (Work*)devWorkB.ptr, nullptr, stream);
            quantHiddenDevice<<<dim3(H / 256, gridJobs, count), 256, 0, stream>>>((Work*)devWorkB.ptr, dgPtr, nullptr);
            launchDeviceExperts<false>(16, gridJobs, count, dgPtr, (Work*)devWorkB.ptr, nullptr, stream);
            combineSelectedDevice<<<dim3(D / 256, count), 256, 0, stream>>>((Work*)devWorkB.ptr, (State*)devStateB.ptr,
                                                                            replyPtr, (SparkPolicy*)devPol.ptr);
            expandIfHit<<<dim3(20, count), 256, 0, stream>>>((State*)devStateB.ptr, &replyPtr->status);
            check(cudaStreamSynchronize(stream));

            SparkLayerReply gotReply{};
            check(cudaMemcpy(&gotReply, replyPtr, sizeof(gotReply), cudaMemcpyDeviceToHost));
            require(gotReply.status == SparkHit && gotReply.usedJobs == total, "unexpected status or job count");
            for (int k = 0; k < count; ++k) {
                require(std::memcmp(&gotReply.routes[k], &cpuRoutes[k], sizeof(Route)) == 0, "route bitwise mismatch");
            }

            std::vector<State> outA(B), outB(B);
            check(cudaMemcpy(outA.data(), devStateA.ptr, B * sizeof(State), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(outB.data(), devStateB.ptr, B * sizeof(State), cudaMemcpyDeviceToHost));
            for (int k = 0; k < count; ++k) {
                require(std::memcmp(outA[k].ff, outB[k].ff, sizeof(outA[k].ff)) == 0, "ff bitwise mismatch");
                require(std::memcmp(outA[k].h, outB[k].h, sizeof(outA[k].h)) == 0, "residual h bitwise mismatch");
            }
        }
    }

    // Test 2: Mandatory cold miss triggers SparkMiss, leaves h untouched, and snapshot save/restore recovers corrupted state
    {
        SparkPolicy hPol{2, 0, 0.40f, 0.55f, 1, 1};
        check(cudaMemcpy(devPol.ptr, &hPol, sizeof(hPol), cudaMemcpyHostToDevice));
        Route missRoute{};
        missRoute.id[0] = 11; // cold mandatory leader!
        missRoute.id[1] = 0; missRoute.id[2] = 7; missRoute.id[3] = 14; missRoute.id[4] = 21; missRoute.id[5] = 28;
        for (int e = 0; e < K; ++e) missRoute.w[e] = 0.25f;
        check(cudaMemcpy(devRoutes.ptr, &missRoute, sizeof(Route), cudaMemcpyHostToDevice));
        check(cudaMemcpy(devWorkB.ptr, initW.data(), B * sizeof(Work), cudaMemcpyHostToDevice));
        check(cudaMemcpy(devStateB.ptr, initS.data(), B * sizeof(State), cudaMemcpyHostToDevice));
        int pos = 17;
        check(cudaMemcpy(devPos.ptr, &pos, sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemset(devTimeline.ptr, 7, sizeof(Timeline)));

        auto* replyPtr = (SparkLayerReply*)devReply.ptr;
        auto* dgPtr = (SparkDeviceGroup*)devGroup.ptr;
        prepareLayerRoutesKernel<<<1, 32, 0, stream>>>(1, (Route*)devRoutes.ptr, (SparkLayerMeta*)devMeta.ptr,
                                                       (SparkPolicy*)devPol.ptr, replyPtr, dgPtr);
        transferMissSnapshotKernel<false><<<dim3(32, 1), 256, 0, stream>>>(
            1, (State*)devStateB.ptr, (Work*)devWorkB.ptr, (Timeline*)devTimeline.ptr, true,
            (int*)devPos.ptr, replyPtr, (SparkMissSnapshot*)devSnap.ptr);
        check(cudaStreamSynchronize(stream));

        SparkLayerReply gotReply{};
        check(cudaMemcpy(&gotReply, replyPtr, sizeof(gotReply), cudaMemcpyDeviceToHost));
        require(gotReply.status == SparkMiss && gotReply.usedJobs == 0, "expected SparkMiss");

        // Clobber State, Work::x and Timeline::selected as a lookahead layer would, then restore!
        check(cudaMemset(devStateB.ptr, 0, sizeof(State)));
        check(cudaMemset(devWorkB.ptr, 0, sizeof(Work)));
        check(cudaMemset(devTimeline.ptr, 0, sizeof(Timeline)));
        transferMissSnapshotKernel<true><<<dim3(32, 1), 256, 0, stream>>>(
            1, (State*)devStateB.ptr, (Work*)devWorkB.ptr, (Timeline*)devTimeline.ptr, true,
            (int*)devPos.ptr, nullptr, (SparkMissSnapshot*)devSnap.ptr);
        check(cudaStreamSynchronize(stream));

        State restoredS{};
        Work restoredW{};
        check(cudaMemcpy(&restoredS, devStateB.ptr, sizeof(State), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&restoredW, devWorkB.ptr, sizeof(Work), cudaMemcpyDeviceToHost));
        require(std::memcmp(restoredS.h, initS[0].h, sizeof(restoredS.h)) == 0, "restored h mismatch");
        require(std::memcmp(&restoredS.b, &initS[0].b, sizeof(Mix)) == 0, "restored Mix b mismatch");
        require(std::memcmp(restoredW.x, initW[0].x, sizeof(restoredW.x)) == 0, "restored Work::x mismatch");
        require(std::memcmp(restoredS.selectedBlocks, initS[0].selectedBlocks, sizeof(restoredS.selectedBlocks)) == 0,
                "restored selectedBlocks mismatch");
        require(std::memcmp(restoredS.taps, initS[0].taps, sizeof(restoredS.taps)) == 0, "restored taps mismatch");
    }

    // Test 3: Duplicate / invalid route returns SparkInvalid (-1), never SparkHit or SparkMiss
    {
        SparkPolicy hPol{2, 0, 0.40f, 0.55f, 1, 1};
        check(cudaMemcpy(devPol.ptr, &hPol, sizeof(hPol), cudaMemcpyHostToDevice));
        Route bad{};
        for (int e = 0; e < K; ++e) { bad.id[e] = 0; bad.w[e] = 0.25f; } // duplicate ID 0!
        check(cudaMemcpy(devRoutes.ptr, &bad, sizeof(Route), cudaMemcpyHostToDevice));
        prepareLayerRoutesKernel<<<1, 32, 0, stream>>>(1, (Route*)devRoutes.ptr, (SparkLayerMeta*)devMeta.ptr,
                                                       (SparkPolicy*)devPol.ptr, (SparkLayerReply*)devReply.ptr,
                                                       (SparkDeviceGroup*)devGroup.ptr);
        check(cudaStreamSynchronize(stream));
        SparkLayerReply gotReply{};
        check(cudaMemcpy(&gotReply, devReply.ptr, sizeof(gotReply), cudaMemcpyDeviceToHost));
        require(gotReply.status == SparkInvalid, "expected SparkInvalid on duplicate expert ID");
    }

    std::printf("spark_dispatch ok: 0-ULP bitwise parity, miss snapshot recovery & invalid route checks PASS\n");
    return 0;
}
