// Standalone GPU verification & benchmark for src/spark_sample.cuh.
// Build: nvcc -std=c++17 -O3 -arch=sm_121a -Isrc tests/spark_sample.cu -o build/spark_sample
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tc {
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
} // namespace tc

#include "spark_sample.cuh"

using namespace tc;

static std::vector<double> cpuDistribution(const float* row, int vocab, double temp, double top_p) {
    float hi = row[0];
    for (int i = 1; i < vocab; ++i) hi = std::max(hi, row[i]);
    std::vector<double> probs(vocab);
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        probs[i] = std::exp((double(row[i]) - double(hi)) / temp);
        sum += probs[i];
    }
    for (int i = 0; i < vocab; ++i) probs[i] /= sum;
    if (top_p < 1.0) {
        std::vector<int> ord(vocab);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return probs[a] > probs[b]; });
        double cum = 0.0;
        for (int id : ord) {
            double prior = cum;
            cum += probs[id];
            if (prior >= top_p) probs[id] = 0.0;
        }
        double kept = 0.0;
        for (double p : probs) kept += p;
        for (double& p : probs) p /= kept;
    }
    return probs;
}

static int cpuDraw(const std::vector<double>& probs, double u) {
    double cum = 0.0;
    int lastPos = -1;
    std::vector<double> cdf(probs.size());
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) lastPos = int(i);
        cum += probs[i];
        cdf[i] = cum;
    }
    for (size_t i = 0; i < probs.size(); ++i) {
        if (u < cdf[i] / cum) return int(i);
    }
    return lastPos;
}

static int cpuVerifySample(const float* logitsIn, size_t stride, int vocab,
                           const int* inputs, int count, double temp, double top_p,
                           const double* u_rand, const SamplePenalties* pen,
                           int* emitted, int* matched, int* consumed) {
    std::vector<float> penalized;
    const float* logits = logitsIn;
    if (pen && (pen->presence != 0.0 || pen->frequency != 0.0 || pen->repetition != 1.0)) {
        penalized.assign(logitsIn, logitsIn + count * stride);
        for (int r = 0; r < count; ++r) {
            float* row = penalized.data() + r * stride;
            for (int k = 0; k < pen->count; ++k) {
                int id = pen->hostIds[k];
                int extra = 0;
                for (int j = 0; j < r; ++j) if (inputs[1 + j] == id) ++extra;
                double v = double(row[id]);
                if (pen->presence != 0.0) v -= pen->presence;
                if (pen->frequency != 0.0) v -= pen->frequency * double(pen->hostCounts[k] + extra);
                if (pen->repetition != 1.0) v = (v > 0.0) ? (v / pen->repetition) : (v * pen->repetition);
                row[id] = float(v);
            }
            for (int j = 0; j < r; ++j) if ((pen->newDraftMask >> j) & 1u) {
                int id = inputs[1 + j];
                int extra = 0;
                for (int m = 0; m < r; ++m) if (inputs[1 + m] == id) ++extra;
                double v = double(row[id]);
                if (pen->presence != 0.0) v -= pen->presence;
                if (pen->frequency != 0.0) v -= pen->frequency * double(extra);
                if (pen->repetition != 1.0) v = (v > 0.0) ? (v / pen->repetition) : (v * pen->repetition);
                row[id] = float(v);
            }
        }
        logits = penalized.data();
    }
    if (temp == 0.0) {
        std::vector<int> win(count);
        for (int r = 0; r < count; ++r) {
            const float* row = logits + r * stride;
            int bestId = 0;
            float best = row[0];
            for (int j = 1; j < vocab; ++j) {
                if (row[j] > best) {
                    best = row[j];
                    bestId = j;
                }
            }
            win[r] = bestId;
        }
        for (int r = 0; r < count - 1; ++r) {
            if (win[r] != inputs[r + 1]) {
                emitted[r] = win[r];
                *matched = r;
                *consumed = 0;
                return r + 1;
            }
            emitted[r] = inputs[r + 1];
        }
        emitted[count - 1] = win[count - 1];
        *matched = count - 1;
        *consumed = 0;
        return count;
    }
    for (int r = 0; r < count - 1; ++r) {
        auto p = cpuDistribution(logits + r * stride, vocab, temp, top_p);
        int t = inputs[r + 1];
        if (u_rand[r] < p[t]) {
            emitted[r] = t;
            continue;
        }
        p[t] = 0.0;
        double res = 0.0;
        for (double v : p) res += v;
        if (!(res > 0.0)) {
            emitted[r] = t;
            continue;
        }
        for (double& v : p) v /= res;
        emitted[r] = cpuDraw(p, u_rand[r + 1]);
        *matched = r;
        *consumed = r + 2;
        return r + 1;
    }
    auto p = cpuDistribution(logits + (count - 1) * stride, vocab, temp, top_p);
    emitted[count - 1] = cpuDraw(p, u_rand[count - 1]);
    *matched = count - 1;
    *consumed = count;
    return count;
}

int main(int argc, char** argv) {
    constexpr int V = 129280;
    constexpr size_t Stride = V + 64;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));

    float* devLogits = nullptr;
    void* devScratch = nullptr;
    void* hostPinned = nullptr;
    int* devWinners = nullptr;
    int* hostWinners = nullptr;
    check(cudaMalloc(&devLogits, SampleMaxRows * Stride * sizeof(float)));
    check(cudaMalloc(&devScratch, sizeof(SampleScratch)));
    check(cudaMallocHost(&hostPinned, sizeof(SampleHostReply) + 8192));
    check(cudaMalloc(&devWinners, SampleMaxRows * sizeof(int)));
    check(cudaMallocHost(&hostWinners, SampleMaxRows * sizeof(int)));

    std::vector<float> hostLogits(SampleMaxRows * Stride, 0.f);
    auto upload = [&](int rows) {
        check(cudaMemcpy(devLogits, hostLogits.data(), rows * Stride * sizeof(float), cudaMemcpyHostToDevice));
    };

    auto verifyMatch = [&](const char* label, int vocab, const std::vector<int>& inputs,
                           double temp, double top_p, const std::vector<double>& u,
                           const SamplePenalties* pen = nullptr) {
        upload(int(inputs.size()));
        int n = int(inputs.size());
        int gotEmit[8]{}, refEmit[8]{}, gotMatch = -1, refMatch = -1, gotUsed = -1, refUsed = -1;
        int gotN = sampleVerifyRows(devLogits, Stride, vocab, inputs.data(), n, temp, top_p,
                                    u.empty() ? nullptr : u.data(), pen, devScratch, hostPinned,
                                    devWinners, hostWinners, gotEmit, &gotMatch, &gotUsed, stream);
        int refN = cpuVerifySample(hostLogits.data(), Stride, vocab, inputs.data(), n, temp, top_p,
                                   u.empty() ? nullptr : u.data(), pen, refEmit, &refMatch, &refUsed);
        require(gotN == refN && gotMatch == refMatch && gotUsed == refUsed,
                std::string("count/matched/consumed mismatch in ") + label);
        for (int i = 0; i < gotN; ++i) {
            require(gotEmit[i] == refEmit[i],
                    std::string("token mismatch in ") + label + " at " + std::to_string(i) +
                    " got=" + std::to_string(gotEmit[i]) + " ref=" + std::to_string(refEmit[i]));
        }
    };

    // 1. Catastrophic cancellation regression probe from Astra 6.3 review:
    // logits = [0, -36, -36, -1000...], draft = 0, u_accept = nextafter(1, 0), u_draw = 0.51 -> must pick 2!
    std::fill(hostLogits.begin(), hostLogits.begin() + 2 * Stride, -1000.f);
    hostLogits[0] = 0.f;
    hostLogits[1] = -36.f;
    hostLogits[2] = -36.f;
    upload(2);
    verifyMatch("catastrophic-cancellation-top1", V, {10, 0}, 1.0, 1.0, {std::nextafter(1.0, 0.0), 0.51});
    verifyMatch("catastrophic-cancellation-topp0.99", V, {10, 0}, 1.0, 0.99, {std::nextafter(1.0, 0.0), 0.51});

    // 2. Greedy tie-break (earliest ID) + multi-row prefix acceptance/rejection
    std::fill(hostLogits.begin(), hostLogits.begin() + 5 * Stride, -2.f);
    hostLogits[0 * Stride + 42] = 7.f; hostLogits[0 * Stride + 99] = 7.f;
    hostLogits[1 * Stride + 100] = 5.f;
    hostLogits[2 * Stride + 200] = 6.f;
    hostLogits[3 * Stride + 300] = 8.f;
    upload(4);
    verifyMatch("greedy-tie-and-reject", V, {1, 42, 100, 999}, 0.0, 1.0, {});
    verifyMatch("greedy-all-accept", V, {1, 42, 100, 200}, 0.0, 1.0, {});

    // 3. NaN in trailing row 3 must STILL fail even when row 0 already rejects!
    hostLogits[3 * Stride + 12345] = std::numeric_limits<float>::quiet_NaN();
    upload(4);
    bool caughtNan = false;
    try {
        int e[4]{}, m = 0, c = 0;
        double u[4] = {0.99, 0.5, 0.5, 0.5};
        sampleVerifyRows(devLogits, Stride, V, std::vector<int>{1, 999, 100, 200}.data(), 4,
                         0.8, 0.9, u, nullptr, devScratch, hostPinned, devWinners, hostWinners, e, &m, &c, stream);
    } catch (const std::exception&) {
        caughtNan = true;
    }
    require(caughtNan, "expected NaN in trailing row to fail validation");

    // 4. Random peaked, flat, tied-boundary-1024, small-vocab=1000, edge u=0 and u=nextafter(1,0)
    std::mt19937_64 rng(20261217);
    std::normal_distribution<float> norm(0.f, 2.5f);
    for (int trial = 0; trial < 12; ++trial) {
        for (int r = 0; r < 5; ++r) {
            for (int j = 0; j < V; ++j) hostLogits[r * Stride + j] = norm(rng);
            // Boost a realistic LLM peak so both accept and reject paths fire
            hostLogits[r * Stride + (trial * 17 + r) % V] += 8.5f;
        }
        upload(5);
        int d0 = (trial * 17 + 0) % V;
        int d1 = (trial % 2 == 0) ? ((trial * 17 + 1) % V) : ((trial * 31 + 7) % V);
        std::vector<int> inp = {5, d0, d1, 19, 23};
        for (double tp : {1.0, 0.95, 0.8, 0.01}) {
            for (double u0 : {0.0, 0.25, 0.85, std::nextafter(1.0, 0.0)}) {
                std::vector<double> u = {u0, 0.37, 0.61, 0.12, std::nextafter(1.0, 0.0)};
                verifyMatch(("random-trial-" + std::to_string(trial) + "-tp-" + std::to_string(tp)).c_str(),
                            V, inp, 0.7, tp, u);
            }
        }
    }

    // Flat uniform distribution + 2000-way tie straddling 1024 + small vocab 1000
    std::fill(hostLogits.begin(), hostLogits.begin() + 2 * Stride, 0.f);
    upload(2);
    verifyMatch("flat-uniform-0.9", V, {1, 500}, 1.0, 0.9, {0.99, 0.42});
    hostLogits[0] = 10.f;
    for (int j = 1; j <= 2000; ++j) hostLogits[j] = 5.f;
    upload(1);
    verifyMatch("tie-straddle-1024", V, {1}, 1.0, 0.5, {0.73});
    verifyMatch("small-vocab-1000", 1000, {1}, 0.8, 0.9, {0.31});

    // 5. GPU penalty parity (presence + frequency + repetition + new draft tokens at temp=0 and temp=0.7)
    {
        std::fill(hostLogits.begin(), hostLogits.begin() + 4 * Stride, 0.f);
        hostLogits[0 * Stride + 10] = 5.0f; hostLogits[0 * Stride + 20] = 4.6f;
        hostLogits[1 * Stride + 20] = 4.7f; hostLogits[1 * Stride + 30] = 4.3f;
        hostLogits[2 * Stride + 30] = 4.5f; hostLogits[2 * Stride + 40] = 4.2f;
        hostLogits[3 * Stride + 40] = 4.4f; hostLogits[3 * Stride + 50] = 4.1f;
        int penIds[2] = {10, 99};
        int penCnts[2] = {3, 1};
        // Drafts are {20, 30, 40}: none in penIds, so bits 0, 1, 2 are set in newDraftMask (0b111 = 7)
        SamplePenalties pen{penIds, penCnts, 2, 7u, 0.6, 0.1, 1.05};
        verifyMatch("penalties-greedy-spec", V, {1, 20, 30, 40}, 0.0, 1.0, {}, &pen);
        verifyMatch("penalties-temp-spec", V, {1, 20, 30, 40}, 0.7, 0.95, {0.15, 0.25, 0.75, 0.42}, &pen);
    }

    std::printf("spark_sample ok: all deterministic parity, penalty & guard checks PASS\n");

    if (argc > 1 && std::string(argv[1]) == "--bench") {
        std::normal_distribution<float> benchNorm(0.f, 2.0f);
        for (int r = 0; r < 5; ++r)
            for (int j = 0; j < V; ++j) hostLogits[r * Stride + j] = benchNorm(rng);
        for (int r = 0; r < 5; ++r) hostLogits[r * Stride + r * 100] += 10.0f;
        upload(5);
        int emit[8]{}, matched = 0, used = 0;
        double u[8] = {0.2, 0.2, 0.8, 0.4, 0.6};
        int inp5[5] = {1, 0, 100, 200, 300};
        for (auto [n, tp] : std::vector<std::pair<int, double>>{{1, 0.95}, {1, 1.0}, {5, 0.95}}) {
            for (int w = 0; w < 10; ++w)
                sampleVerifyRows(devLogits, Stride, V, inp5, n, 0.7, tp, u, nullptr, devScratch, hostPinned,
                                 devWinners, hostWinners, emit, &matched, &used, stream);
            std::vector<double> us;
            for (int it = 0; it < 100; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                sampleVerifyRows(devLogits, Stride, V, inp5, n, 0.7, tp, u, nullptr, devScratch, hostPinned,
                                 devWinners, hostWinners, emit, &matched, &used, stream);
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(us.begin(), us.end());
            std::printf("bench-peaked n=%d top_p=%.2f median=%.2f us p95=%.2f us\n", n, tp, us[50], us[95]);
        }
        // Also benchmark broad/high-entropy distribution (matches tests/decode_sampling.py --bench N(0, 2.0), T=0.8)
        for (int r = 0; r < 1; ++r)
            for (int j = 0; j < V; ++j) hostLogits[r * Stride + j] = benchNorm(rng);
        upload(1);
        std::vector<double> broadUs;
        for (int it = 0; it < 50; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            sampleVerifyRows(devLogits, Stride, V, inp5, 1, 0.4, 0.95, u, nullptr, devScratch, hostPinned,
                             devWinners, hostWinners, emit, &matched, &used, stream);
            broadUs.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(broadUs.begin(), broadUs.end());
        std::printf("bench-decode_sampling_T0.4 n=1 top_p=0.95 median=%.2f us p95=%.2f us\n", broadUs[25], broadUs[47]);
    }

    cudaFreeHost(hostWinners);
    cudaFree(devWinners);
    cudaFreeHost(hostPinned);
    cudaFree(devScratch);
    cudaFree(devLogits);
    cudaStreamDestroy(stream);
    return 0;
}
