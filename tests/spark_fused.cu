// Standalone CUDA parity and microbenchmark test for src/spark_fused.cuh.
//   nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_fused.cu -lcublas -o build/spark_fused
//   build/spark_fused [--bench]

#include <math_constants.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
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
#include "spark_fused.cuh"

namespace {
using namespace tc;

inline uint32_t f32bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
inline uint16_t f16bits(__half x) { uint16_t u; std::memcpy(&u, &x, 2); return u; }

struct DiffStats {
    size_t bits = 0;
    double maxRel = 0.0;
    bool nonFinite = false;
    void add(float ref, float got) {
        if (!std::isfinite(ref) || !std::isfinite(got)) {
            if (f32bits(ref) != f32bits(got)) { nonFinite = true; ++bits; }
            return;
        }
        if (f32bits(ref) != f32bits(got)) ++bits;
        double d = std::fabs(double(got) - double(ref));
        double r = (ref == 0.f && got == 0.f) ? 0.0 : d / std::max(std::fabs(double(ref)), 1e-30);
        if (r > maxRel) maxRel = r;
    }
};

// Populate diverse rows: normal, large outliers (including cancelling pairs),
// all-zeros, tiny 1e-3, large 1e3, and log-uniform 1e-3..1e3 scales.
void fillRow(PrefillRow& row, Residual& res, int k, std::mt19937_64& rng, bool stressEdge = false) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    int kind = k % 6;

    uint32_t sentinel = 0x3f123400u | (unsigned(k) & 0xffu);
    float sVal; std::memcpy(&sVal, &sentinel, 4);
    std::fill_n(row.q, 32768, sVal);
    std::fill_n(row.x, D, sVal);
    std::fill_n(row.tmp, D, sVal);

    float scaleH = 1.f;
    if (kind == 2) scaleH = 0.f;
    else if (kind == 3) scaleH = 1e-3f;
    else if (kind == 4) scaleH = 1e3f;
    else if (kind == 5) scaleH = std::pow(10.f, -3.f + 6.f * ud(rng));

    for (int i = 0; i < 4 * D; i++) row.h[i] = kind == 2 ? 0.f : nd(rng) * scaleH;
    if (kind == 1 || stressEdge) {
        for (int m = 0; m < 16; m++) {
            int idx = int(rng() % (4 * D));
            float mag = 500.f + 5000.f * ud(rng);
            row.h[idx] = (m & 1 ? -mag : mag);
            if (stressEdge && idx + 256 < 4 * D) row.h[idx + 256] = -(m & 1 ? -mag : mag);
        }
        if (stressEdge && kind == 2) {
            for (int i = 0; i < 64; i++) row.h[i] = -0.0f;
        }
    }
    std::memcpy(res.h, row.h, sizeof(res.h));

    for (int j = 0; j < 4; j++) {
        row.a.pre[j] = 0.1f + 0.8f * ud(rng);
        row.a.post[j] = 0.2f + 1.6f * ud(rng);
        row.b.pre[j] = 0.1f + 0.8f * ud(rng);
        row.b.post[j] = 0.2f + 1.6f * ud(rng);
    }
    for (int j = 0; j < 16; j++) {
        row.a.comb[j] = 0.05f + 0.4f * ud(rng);
        row.b.comb[j] = 0.05f + 0.4f * ud(rng);
    }
    res.mix = row.b;

    float scaleQ = kind == 2 ? 0.f : (kind == 3 ? 1e-3f : (kind == 4 ? 1e2f : 1.f));
    for (int i = 0; i < D; i++) row.tmp[i] = kind == 2 ? 0.f : nd(rng) * scaleH;
    for (int i = 0; i < 32768; i++) row.q[i] = kind == 2 ? 0.f : nd(rng) * scaleQ;
    if (kind == 1 || stressEdge) {
        for (int m = 0; m < 32; m++) {
            int idx = int(rng() % 32768);
            row.q[idx] = (m & 1 ? -1.f : 1.f) * (200.f + 2000.f * ud(rng));
        }
    }
    reinterpret_cast<Work*>(&row)->tickets = 0;
}

struct TestEnv {
    static constexpr int MAX_N = 2048;
    static constexpr int RES_STRIDE = int(sizeof(Residual) / 4);
    cudaStream_t s{};
    Arena rowsRef{size_t(MAX_N) * sizeof(PrefillRow)};
    Arena rowsTest{size_t(MAX_N) * sizeof(PrefillRow)};
    Arena resRef{size_t(MAX_N) * sizeof(Residual)};
    Arena resTest{size_t(MAX_N) * sizeof(Residual)};
    Arena halfRef{size_t(MAX_N) * 64 * HD * sizeof(__half)};
    Arena halfTest{size_t(MAX_N) * 64 * HD * sizeof(__half)};
    Arena fnDev{size_t(24) * 4 * D * sizeof(float)};
    Arena scaleDev{3 * sizeof(float)};
    Arena biasDev{24 * sizeof(float)};
    Arena normDev{D * sizeof(float)};
    Arena gateDev{4 * D * sizeof(float)};
    Arena freqDev{2 * 32 * sizeof(float)}; // freqs[0] standard, freqs[1] YaRN

    TestEnv() {
        check(cudaStreamCreate(&s));
        std::mt19937_64 rng(42);
        std::normal_distribution<float> ndFn(0.f, 0.02f), ndNorm(1.f, 0.25f), ndGate(0.f, 0.5f);
        std::uniform_real_distribution<float> udBias(-1.5f, 1.5f);

        std::vector<float> hFn(size_t(24) * 4 * D), hScale{0.05f, 0.08f, 0.03f}, hBias(24), hNorm(D), hGate(4 * D), hFreq(64);
        for (auto& v : hFn) v = ndFn(rng);
        for (auto& v : hBias) v = udBias(rng);
        for (auto& v : hNorm) v = ndNorm(rng);
        for (auto& v : hGate) v = ndGate(rng);
        for (int i = 0; i < 32; i++) {
            hFreq[i] = float(std::pow(10000.0, -double(i) / 32.0));
            double r = std::min(1.0, std::max(0.0, (double(i) - 4.0) / 16.0));
            hFreq[32 + i] = float(std::pow(160000.0, -double(i) / 32.0) * (1.0 - r + r / 16.0));
        }

        check(cudaMemcpy(fnDev.ptr, hFn.data(), hFn.size() * 4, cudaMemcpyHostToDevice));
        check(cudaMemcpy(scaleDev.ptr, hScale.data(), 12, cudaMemcpyHostToDevice));
        check(cudaMemcpy(biasDev.ptr, hBias.data(), 96, cudaMemcpyHostToDevice));
        check(cudaMemcpy(normDev.ptr, hNorm.data(), D * 4, cudaMemcpyHostToDevice));
        check(cudaMemcpy(gateDev.ptr, hGate.data(), 4 * D * 4, cudaMemcpyHostToDevice));
        check(cudaMemcpy(freqDev.ptr, hFreq.data(), 64 * 4, cudaMemcpyHostToDevice));
    }
    ~TestEnv() { cudaStreamDestroy(s); }

    void seedBatch(int n, uint64_t seed, bool stressEdge = false) {
        std::mt19937_64 rng(seed);
        constexpr int CH = 64;
        std::vector<PrefillRow> hRows(CH);
        std::vector<Residual> hRes(CH);
        for (int off = 0; off < n; off += CH) {
            int cnt = std::min(CH, n - off);
            for (int i = 0; i < cnt; i++) fillRow(hRows[i], hRes[i], off + i, rng, stressEdge);
            check(cudaMemcpy(rowsRef.ptr + size_t(off) * sizeof(PrefillRow), hRows.data(), size_t(cnt) * sizeof(PrefillRow), cudaMemcpyHostToDevice));
            check(cudaMemcpy(rowsTest.ptr + size_t(off) * sizeof(PrefillRow), hRows.data(), size_t(cnt) * sizeof(PrefillRow), cudaMemcpyHostToDevice));
            check(cudaMemcpy(resRef.ptr + size_t(off) * sizeof(Residual), hRes.data(), size_t(cnt) * sizeof(Residual), cudaMemcpyHostToDevice));
            check(cudaMemcpy(resTest.ptr + size_t(off) * sizeof(Residual), hRes.data(), size_t(cnt) * sizeof(Residual), cudaMemcpyHostToDevice));
        }
    }

    template<bool ffn>
    bool checkMixNorm(const char* tag, int n, bool useResH, uint64_t seed, bool stressEdge = false, bool separateWork = false) {
        seedBatch(n, seed, stressEdge);
        auto tRef = (PrefillRow*)rowsRef.ptr, tTest = (PrefillRow*)rowsTest.ptr;
        auto rTest = (Residual*)resTest.ptr;
        const float* hPtr = useResH ? rTest->h : tTest->h;
        int hStride = useResH ? RES_STRIDE : stridePF;

        std::unique_ptr<Arena> sepWorkRef, sepWorkTest;
        Work* wRef = (Work*)tRef;
        Work* wTest = (Work*)tTest;
        if (separateWork) {
            sepWorkRef = std::make_unique<Arena>(size_t(n) * sizeof(Work));
            sepWorkTest = std::make_unique<Arena>(size_t(n) * sizeof(Work));
            check(cudaMemset(sepWorkRef->ptr, 0, size_t(n) * sizeof(Work)));
            check(cudaMemset(sepWorkTest->ptr, 0, size_t(n) * sizeof(Work)));
            wRef = (Work*)sepWorkRef->ptr;
            wTest = (Work*)sepWorkTest->ptr;
        }

        mixNorm<ffn><<<dim3(25, n), 256, 0, s>>>(
            tRef, (const float*)fnDev.ptr, (const float*)scaleDev.ptr,
            (const float*)biasDev.ptr, (const float*)normDev.ptr, wRef);
        launchMixNorm<ffn>(
            tTest, hPtr, hStride, (const float*)fnDev.ptr, (const float*)scaleDev.ptr,
            (const float*)biasDev.ptr, (const float*)normDev.ptr, wTest, n, s);
        check(cudaStreamSynchronize(s));
        check(cudaGetLastError());

        DiffStats mixDiff, txDiff, wxDiff;
        size_t guardErr = 0;
        constexpr int CH = 64;
        std::mt19937_64 rngInit(seed);
        std::vector<PrefillRow> bRef(CH), bTest(CH), bInit(CH);
        std::vector<Residual> bResRef(CH), bResTest(CH), bResInit(CH);
        std::vector<Work> bwRef(separateWork ? CH : 1), bwTest(separateWork ? CH : 1);

        for (int off = 0; off < n; off += CH) {
            int cnt = std::min(CH, n - off);
            for (int i = 0; i < cnt; i++) fillRow(bInit[i], bResInit[i], off + i, rngInit, stressEdge);
            check(cudaMemcpy(bRef.data(), tRef + off, size_t(cnt) * sizeof(PrefillRow), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bTest.data(), tTest + off, size_t(cnt) * sizeof(PrefillRow), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bResRef.data(), (Residual*)resRef.ptr + off, size_t(cnt) * sizeof(Residual), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bResTest.data(), rTest + off, size_t(cnt) * sizeof(Residual), cudaMemcpyDeviceToHost));
            if (separateWork) {
                check(cudaMemcpy(bwRef.data(), wRef + off, size_t(cnt) * sizeof(Work), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(bwTest.data(), wTest + off, size_t(cnt) * sizeof(Work), cudaMemcpyDeviceToHost));
            }
            for (int i = 0; i < cnt; i++) {
                const auto& A = bRef[i]; const auto& B = bTest[i]; const auto& I = bInit[i];
                const auto& mA = ffn ? A.b : A.a; const auto& mB = ffn ? B.b : B.a;
                for (int j = 0; j < 4; j++) { mixDiff.add(mA.pre[j], mB.pre[j]); mixDiff.add(mA.post[j], mB.post[j]); }
                for (int j = 0; j < 16; j++) mixDiff.add(mA.comb[j], mB.comb[j]);
                for (int j = 0; j < D; j++) txDiff.add(A.x[j], B.x[j]);
                if constexpr (ffn) {
                    const float* wxA = separateWork ? bwRef[i].x : reinterpret_cast<const Work*>(&A)->x;
                    const float* wxB = separateWork ? bwTest[i].x : reinterpret_cast<const Work*>(&B)->x;
                    for (int j = 0; j < D; j++) wxDiff.add(wxA[j], wxB[j]);
                    if (std::memcmp(&A.a, &B.a, sizeof(Mix)) != 0) ++guardErr;
                    if (!separateWork) {
                        constexpr size_t wxOff = offsetof(Work, x) / 4;
                        for (size_t j = 0; j < wxOff; j++) if (f32bits(I.q[j]) != f32bits(B.q[j])) ++guardErr;
                        for (size_t j = wxOff + D; j < 32768; j++) if (f32bits(I.q[j]) != f32bits(B.q[j])) ++guardErr;
                    } else {
                        if (std::memcmp(I.q, B.q, sizeof(I.q)) != 0) ++guardErr;
                    }
                } else {
                    if (std::memcmp(&A.b, &B.b, sizeof(Mix)) != 0) ++guardErr;
                    if (std::memcmp(I.q, B.q, sizeof(I.q)) != 0) ++guardErr;
                }
                // Verify h, res, t->tmp (intentionally untouched), and tickets == 0
                if (std::memcmp(I.h, B.h, sizeof(I.h)) != 0) ++guardErr;
                if (std::memcmp(I.tmp, B.tmp, sizeof(I.tmp)) != 0) ++guardErr;
                if (std::memcmp(&bResRef[i], &bResTest[i], sizeof(Residual)) != 0) ++guardErr;
                unsigned tkt = separateWork ? bwTest[i].tickets : reinterpret_cast<const Work*>(&B)->tickets;
                if (tkt != 0) ++guardErr;
            }
        }
        bool ok = !mixDiff.nonFinite && !txDiff.nonFinite && !wxDiff.nonFinite &&
                  mixDiff.bits == 0 && txDiff.bits == 0 && wxDiff.bits == 0 && guardErr == 0;
        printf("%-18s n=%4d ffn=%d h=%s | bits(mix=%zu tx=%zu wx=%zu) rel=%.1e guard=%zu -> %s\n",
               tag, n, int(ffn), useResH ? "Res" : "Row",
               mixDiff.bits, txDiff.bits, wxDiff.bits,
               std::max({mixDiff.maxRel, txDiff.maxRel, wxDiff.maxRel}), guardErr, ok ? "PASS" : "FAIL");
        return ok;
    }

    template<bool round>
    bool checkRotateGather(const char* tag, int n, int pos, uint64_t seed, bool yarnFreq = false, bool stressEdge = false) {
        seedBatch(n, seed, stressEdge);
        auto tRef = (PrefillRow*)rowsRef.ptr, tTest = (PrefillRow*)rowsTest.ptr;
        auto hRef = (__half*)halfRef.ptr, hTest = (__half*)halfTest.ptr;
        const float* fq = (const float*)freqDev.ptr + (yarnFreq ? 32 : 0);

        rotate<<<dim3(64, n), 512, 0, s>>>(tRef->q, fq, pos, round ? 1 : 0, round, nullptr, nullptr, stridePF);
        gatherTC<__half><<<dim3(128, n), 256, 0, s>>>(tRef->q, hRef, 64 * HD, nullptr);
        if constexpr (round) launchRotateRoundGather(tTest->q, fq, pos, hTest, n, stridePF, s);
        else launchRotateGather(tTest->q, fq, pos, hTest, n, stridePF, s);
        check(cudaStreamSynchronize(s));
        check(cudaGetLastError());

        size_t bitErr = 0, guardErr = 0;
        constexpr int CH = 64;
        std::mt19937_64 rngInit(seed);
        std::vector<PrefillRow> bInit(CH), bTestRow(CH);
        std::vector<Residual> bResInit(CH);
        std::vector<__half> bRef(size_t(CH) * 64 * HD), bTest(size_t(CH) * 64 * HD);
        for (int off = 0; off < n; off += CH) {
            int cnt = std::min(CH, n - off);
            size_t elems = size_t(cnt) * 64 * HD;
            for (int i = 0; i < cnt; i++) fillRow(bInit[i], bResInit[i], off + i, rngInit, stressEdge);
            check(cudaMemcpy(bRef.data(), hRef + size_t(off) * 64 * HD, elems * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bTest.data(), hTest + size_t(off) * 64 * HD, elems * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bTestRow.data(), tTest + off, size_t(cnt) * sizeof(PrefillRow), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < elems; i++) if (f16bits(bRef[i]) != f16bits(bTest[i])) ++bitErr;
            for (int i = 0; i < cnt; i++) if (std::memcmp(bInit[i].q, bTestRow[i].q, sizeof(bInit[i].q)) != 0) ++guardErr;
        }
        bool ok = (bitErr == 0 && guardErr == 0);
        printf("%-18s n=%4d pos=%6d | bit_mismatches=%zu q_guard=%zu -> %s\n", tag, n, pos, bitErr, guardErr, ok ? "PASS" : "FAIL");
        return ok;
    }

    bool checkExpandAugment(int n, bool useResH, uint64_t seed, bool stressEdge = false) {
        auto tRef = (PrefillRow*)rowsRef.ptr, tTest = (PrefillRow*)rowsTest.ptr;
        auto rTest = (Residual*)resTest.ptr;
        float* hPtr = useResH ? rTest->h : tTest->h;
        int hStride = useResH ? RES_STRIDE : stridePF;

        seedBatch(n, seed, stressEdge);
        expand<<<dim3(D / 256, n), 256, 0, s>>>(tRef->h, &tRef->a, tRef->tmp, stridePF);
        expandAt<<<dim3(D / 256, n), 256, 0, s>>>(tTest, hPtr, hStride);
        check(cudaStreamSynchronize(s));
        check(cudaGetLastError());

        size_t expBits = 0, expGuard = 0;
        constexpr int CH = 64;
        std::vector<PrefillRow> bRef(CH), bTest(CH);
        std::vector<Residual> bResRef(CH), bResTest(CH);
        for (int off = 0; off < n; off += CH) {
            int cnt = std::min(CH, n - off);
            check(cudaMemcpy(bRef.data(), tRef + off, size_t(cnt) * sizeof(PrefillRow), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bTest.data(), tTest + off, size_t(cnt) * sizeof(PrefillRow), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bResRef.data(), (Residual*)resRef.ptr + off, size_t(cnt) * sizeof(Residual), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bResTest.data(), rTest + off, size_t(cnt) * sizeof(Residual), cudaMemcpyDeviceToHost));
            for (int i = 0; i < cnt; i++) {
                const float* gotH = useResH ? bResTest[i].h : bTest[i].h;
                for (int j = 0; j < 4 * D; j++) if (f32bits(bRef[i].h[j]) != f32bits(gotH[j])) ++expBits;
                if (useResH && std::memcmp(&bResRef[i].mix, &bResTest[i].mix, sizeof(Mix)) != 0) ++expGuard;
                if (std::memcmp(&bRef[i].a, &bTest[i].a, sizeof(Mix)) != 0) ++expGuard;
                if (std::memcmp(bRef[i].tmp, bTest[i].tmp, sizeof(bRef[i].tmp)) != 0) ++expGuard;
            }
        }
        bool ok1 = (expBits == 0 && expGuard == 0);
        printf("%-18s n=%4d h=%s       | bit_mismatches=%zu guard=%zu -> %s\n",
               "expandAt", n, useResH ? "Res" : "Row", expBits, expGuard, ok1 ? "PASS" : "FAIL");

        seedBatch(n, seed + 1, stressEdge);
        augment<<<dim3(4, n), 256, 0, s>>>(tRef, (const float*)gateDev.ptr);
        augmentAt<<<dim3(4, n), 256, 0, s>>>(tTest, hPtr, hStride, (const float*)gateDev.ptr);
        check(cudaStreamSynchronize(s));
        check(cudaGetLastError());

        size_t augBits = 0, augGuard = 0;
        for (int off = 0; off < n; off += CH) {
            int cnt = std::min(CH, n - off);
            check(cudaMemcpy(bRef.data(), tRef + off, size_t(cnt) * sizeof(PrefillRow), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bTest.data(), tTest + off, size_t(cnt) * sizeof(PrefillRow), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bResRef.data(), (Residual*)resRef.ptr + off, size_t(cnt) * sizeof(Residual), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bResTest.data(), rTest + off, size_t(cnt) * sizeof(Residual), cudaMemcpyDeviceToHost));
            for (int i = 0; i < cnt; i++) {
                const float* gotH = useResH ? bResTest[i].h : bTest[i].h;
                for (int j = 0; j < 4 * D; j++) if (f32bits(bRef[i].h[j]) != f32bits(gotH[j])) ++augBits;
                if (useResH && std::memcmp(&bResRef[i].mix, &bResTest[i].mix, sizeof(Mix)) != 0) ++augGuard;
                if (std::memcmp(bRef[i].egkv, bTest[i].egkv, sizeof(bRef[i].egkv)) != 0) ++augGuard;
            }
        }
        bool ok2 = (augBits == 0 && augGuard == 0);
        printf("%-18s n=%4d h=%s       | bit_mismatches=%zu guard=%zu -> %s\n",
               "augmentAt", n, useResH ? "Res" : "Row", augBits, augGuard, ok2 ? "PASS" : "FAIL");
        return ok1 && ok2;
    }

    bool checkUnalignedRotate() {
        int n = 13, uStride = 64 * HD + 1;
        Arena qRef(size_t(n) * uStride * 4), qTest(size_t(n) * uStride * 4);
        std::mt19937_64 rng(888);
        std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<float> hq(size_t(n) * uStride);
        for (auto& v : hq) v = nd(rng);
        auto hRef = (__half*)halfRef.ptr, hTest = (__half*)halfTest.ptr;
        auto runOne = [&](bool round, const char* tag) {
            check(cudaMemcpy(qRef.ptr, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(qTest.ptr, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
            rotate<<<dim3(64, n), 512, 0, s>>>((float*)qRef.ptr, (const float*)freqDev.ptr, 700000, round ? 1 : 0, round, nullptr, nullptr, uStride);
            gatherTC<__half><<<dim3(128, n), 256, 0, s>>>((const float*)qRef.ptr, hRef, 64 * HD, nullptr, uStride);
            if (round) launchRotateRoundGather((const float*)qTest.ptr, (const float*)freqDev.ptr, 700000, hTest, n, uStride, s);
            else launchRotateGather((const float*)qTest.ptr, (const float*)freqDev.ptr, 700000, hTest, n, uStride, s);
            check(cudaStreamSynchronize(s));
            check(cudaGetLastError());
            std::vector<__half> bRef(size_t(n) * 64 * HD), bTest(size_t(n) * 64 * HD);
            check(cudaMemcpy(bRef.data(), hRef, bRef.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(bTest.data(), hTest, bTest.size() * 2, cudaMemcpyDeviceToHost));
            size_t err = 0;
            for (size_t i = 0; i < bRef.size(); i++) if (f16bits(bRef[i]) != f16bits(bTest[i])) ++err;
            bool ok = (err == 0);
            printf("%-18s n=%4d pos=700000 | bit_mismatches=%zu q_guard=0 -> %s\n", tag, n, err, ok ? "PASS" : "FAIL");
            return ok;
        };
        return runOne(false, "unalignRotGather") && runOne(true, "unalignRotRndGath");
    }

    bool runParity() {
        bool ok = true;
        const int sizes[] = {1, 3, 13, 16, 128, 513, 2048};
        for (int n : sizes) {
            ok &= checkMixNorm<false>("mixNorm", n, true, 1000 + n * 17);
            ok &= checkMixNorm<true> ("mixNorm", n, true, 2000 + n * 17);
            if (n == 13 || n == 513 || n == 2048) {
                ok &= checkMixNorm<false>("mixNorm", n, false, 1500 + n * 17);
                ok &= checkMixNorm<true> ("mixNorm", n, false, 2500 + n * 17);
            }
            for (int pos : {0, 700000}) {
                ok &= checkRotateGather<false>("rotateGather", n, pos, 3000 + n * 31 + pos);
                ok &= checkRotateGather<true> ("rotateRoundGather", n, pos, 4000 + n * 31 + pos);
            }
            ok &= checkExpandAugment(n, true, 5000 + n * 13);
        }
        // Extra coverage: cancelling outliers & -0.0f stress, YaRN freq, separate Work*, Row h, unaligned stride
        ok &= checkMixNorm<false>("mixNorm_stress", 16, true, 9001, true);
        ok &= checkMixNorm<true> ("mixNorm_stress", 16, true, 9002, true);
        ok &= checkMixNorm<true> ("mixNorm_sepWork", 64, true, 9003, true, true);
        ok &= checkRotateGather<false>("rotGather_YaRN", 16, 700000, 9004, true, true);
        ok &= checkRotateGather<true> ("rotRndGath_YaRN", 16, 700000, 9005, true, true);
        ok &= checkExpandAugment(16, false, 9006, true);
        ok &= checkUnalignedRotate();
        return ok;
    }

    template<class Fn>
    double timeMs(Fn fn, int warmup = 2, int reps = 10) {
        for (int i = 0; i < warmup; i++) fn();
        check(cudaStreamSynchronize(s));
        cudaEvent_t a, b; check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
        std::vector<double> vals; vals.reserve(reps);
        for (int i = 0; i < reps; i++) {
            check(cudaEventRecord(a, s)); fn(); check(cudaEventRecord(b, s));
            check(cudaEventSynchronize(b)); check(cudaGetLastError());
            float ms = 0.f; check(cudaEventElapsedTime(&ms, a, b));
            vals.push_back(ms);
        }
        cudaEventDestroy(a); cudaEventDestroy(b);
        std::sort(vals.begin(), vals.end());
        return vals[reps / 2];
    }

    void runBench() {
        const float *fn = (const float*)fnDev.ptr, *sc = (const float*)scaleDev.ptr, *bi = (const float*)biasDev.ptr;
        const float *nm = (const float*)normDev.ptr, *fq = (const float*)freqDev.ptr, *gt = (const float*)gateDev.ptr;
        auto t = (PrefillRow*)rowsTest.ptr; auto w = (Work*)rowsTest.ptr;
        auto r = (Residual*)resTest.ptr; auto hout = (__half*)halfTest.ptr;

        printf("\n=== KERNEL RESOURCES ===\n");
        auto show = [](const char* name, const void* k) {
            cudaFuncAttributes a{}; check(cudaFuncGetAttributes(&a, k));
            printf("  %-24s regs=%3d local=%4zu smem=%5zu\n", name, a.numRegs, a.localSizeBytes, a.sharedSizeBytes);
        };
        show("mixNormSmall<0>", (const void*)mixNormSmall<false>);
        show("mixNormSmall<1>", (const void*)mixNormSmall<true>);
        show("mixNormBatch<0,4>", (const void*)mixNormBatch<false, 4>);
        show("mixNormBatch<1,4>", (const void*)mixNormBatch<true, 4>);
        show("rotateGatherVec4TC<0>", (const void*)rotateGatherVec4TC<false>);
        show("rotateGatherVec4TC<1>", (const void*)rotateGatherVec4TC<true>);

        seedBatch(2048, 2026);
        for (int n : {2048, 13}) {
            printf("\n=== BENCH n=%d (median ms of 10) ===\n", n);
            double pm0 = timeMs([&]{ mixNorm<false><<<dim3(25, n), 256, 0, s>>>(t, fn, sc, bi, nm, w); });
            double pm1 = timeMs([&]{ mixNorm<true> <<<dim3(25, n), 256, 0, s>>>(t, fn, sc, bi, nm, w); });
            double fm0 = timeMs([&]{ launchMixNorm<false>(t, r->h, RES_STRIDE, fn, sc, bi, nm, w, n, s); });
            double fm1 = timeMs([&]{ launchMixNorm<true> (t, r->h, RES_STRIDE, fn, sc, bi, nm, w, n, s); });
            double fm0R = timeMs([&]{ launchMixNorm<false>(t, t->h, stridePF, fn, sc, bi, nm, w, n, s); });
            double fm1R = timeMs([&]{ launchMixNorm<true> (t, t->h, stridePF, fn, sc, bi, nm, w, n, s); });
            double sw0 = timeMs([&]{ swapResidual<false><<<dim3(D / 256, n), 256, 0, s>>>(t, r, w, false); });
            double sw1 = timeMs([&]{ swapResidual<true> <<<dim3(D / 256, n), 256, 0, s>>>(t, r, w, false); });
            printf("  mixNorm<false>   prod=%.3f ms | fused(Res)=%.3f ms (%.2fx) | fused(Row)=%.3f ms | swap<0>=%.3f ms\n",
                   pm0, fm0, pm0 / fm0, fm0R, sw0);
            printf("  mixNorm<true>    prod=%.3f ms | fused(Res)=%.3f ms (%.2fx) | fused(Row)=%.3f ms | swap<1>=%.3f ms\n",
                   pm1, fm1, pm1 / fm1, fm1R, sw1);

            double r0 = timeMs([&]{ rotate<<<dim3(64, n), 512, 0, s>>>(t->q, fq, 0, 0, false, nullptr, nullptr, stridePF); });
            double g0 = timeMs([&]{ gatherTC<__half><<<dim3(128, n), 256, 0, s>>>(t->q, hout, 64 * HD, nullptr); });
            double rg = timeMs([&]{ launchRotateGather(t->q, fq, 0, hout, n, stridePF, s); });
            printf("  rotateGather     prod=%.3f + %.3f = %.3f ms | fused=%.3f ms (%.2fx)\n",
                   r0, g0, r0 + g0, rg, (r0 + g0) / rg);

            double r1 = timeMs([&]{ rotate<<<dim3(64, n), 512, 0, s>>>(t->q, fq, 0, 1, true, nullptr, nullptr, stridePF); });
            double rrg = timeMs([&]{ launchRotateRoundGather(t->q, fq, 0, hout, n, stridePF, s); });
            printf("  rotateRoundGath  prod=%.3f + %.3f = %.3f ms | fused=%.3f ms (%.2fx)\n",
                   r1, g0, r1 + g0, rrg, (r1 + g0) / rrg);

            double e0 = timeMs([&]{ expand<<<dim3(D / 256, n), 256, 0, s>>>(t->h, &t->a, t->tmp, stridePF); });
            double e1 = timeMs([&]{ expandAt<<<dim3(D / 256, n), 256, 0, s>>>(t, r->h, RES_STRIDE); });
            double a0 = timeMs([&]{ augment<<<dim3(4, n), 256, 0, s>>>(t, gt); });
            double a1 = timeMs([&]{ augmentAt<<<dim3(4, n), 256, 0, s>>>(t, r->h, RES_STRIDE, gt); });
            printf("  expandAt         prod=%.3f ms | expandAt(Res)=%.3f ms\n", e0, e1);
            printf("  augmentAt        prod=%.3f ms | augmentAt(Res)=%.3f ms\n", a0, a1);
        }
    }
};
} // namespace

int main(int argc, char** argv) {
    try {
        bool doBench = false;
        for (int i = 1; i < argc; i++)
            if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
        TestEnv env;
        bool ok = env.runParity();
        if (doBench) env.runBench();
        printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
