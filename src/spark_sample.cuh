#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tc {

constexpr int SampleTiles = 256;
constexpr int SampleMaxRows = 8;
constexpr int SampleMaxCand = 2048;
constexpr int SampleMaxVocab = 131072;

struct SamplePenalties {
    const int* hostIds = nullptr;
    const int* hostCounts = nullptr;
    int count = 0;
    uint32_t newDraftMask = 0;
    double presence = 0.0;
    double frequency = 0.0;
    double repetition = 1.0;
};

struct SampleDraftIds {
    int id[SampleMaxRows];
};

struct SampleRowSummary {
    float maxLogit;
    float draftLogit;
    int valid;
    int candCount;
    double sumExp;
    int candIds[SampleMaxCand];
    float candLogits[SampleMaxCand];
};

struct SampleHostReply {
    double tileSum[SampleMaxRows][SampleTiles];
    SampleRowSummary rows[SampleMaxRows];
};

struct SampleScratch {
    float tileMax[SampleMaxRows][SampleTiles];
    int tileValid[SampleMaxRows][SampleTiles];
    SampleHostReply reply;
    int penIds[SampleMaxVocab];
    int penCounts[SampleMaxVocab];
};

__device__ __forceinline__ float penalizeLogitValue(float raw, int totalCount,
                                                    double presence, double frequency, double repetition) {
    if (!isfinite(raw)) return raw;
    double v = double(raw);
    if (presence != 0.0) v -= presence;
    if (frequency != 0.0) v -= frequency * double(totalCount);
    if (repetition != 1.0) v = (v > 0.0) ? (v / repetition) : (v * repetition);
    return float(v);
}

__global__ void applyBasePenaltiesKernel(float* logits, size_t rowStride, int rows,
                                         const int* ids, const int* counts, int nPen,
                                         SampleDraftIds drafts, double presence, double frequency, double repetition) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nPen) return;
    int id = ids[k];
    int base = counts[k];
    for (int r = 0; r < rows; ++r) {
        int extra = 0;
        for (int j = 0; j < r; ++j) if (drafts.id[j] == id) ++extra;
        float* row = logits + size_t(r) * rowStride;
        row[id] = penalizeLogitValue(row[id], base + extra, presence, frequency, repetition);
    }
}

__global__ void applyNewDraftPenaltiesKernel(float* logits, size_t rowStride, int rows,
                                             SampleDraftIds drafts, uint32_t newDraftMask,
                                             double presence, double frequency, double repetition) {
    int j = threadIdx.x;
    if (j >= rows - 1 || !((newDraftMask >> j) & 1u)) return;
    int id = drafts.id[j];
    for (int r = j + 1; r < rows; ++r) {
        int extra = 0;
        for (int m = 0; m < r; ++m) if (drafts.id[m] == id) ++extra;
        float* row = logits + size_t(r) * rowStride;
        row[id] = penalizeLogitValue(row[id], extra, presence, frequency, repetition);
    }
}

__device__ __forceinline__ unsigned sampleScoreKey(float x) {
    unsigned u = (x == 0.f) ? 0u : __float_as_uint(x);
    return u ^ ((u >> 31) ? ~0u : 0x80000000u);
}

__global__ void greedyRowsKernel(const float* logits, size_t rowStride, int vocab, int* winners) {
    const float* row = logits + size_t(blockIdx.x) * rowStride;
    __shared__ float values[512];
    __shared__ int ids[512];
    int lane = threadIdx.x, id = -1;
    float best = -CUDART_INF_F;
    bool invalid = false;
    for (int i = lane; i < vocab; i += 512) {
        float a = row[i];
        invalid |= !isfinite(a);
        if (a > best) {
            best = a;
            id = i;
        }
    }
    values[lane] = invalid ? CUDART_INF_F : best;
    ids[lane] = invalid ? -1 : id;
    for (int k = 256; k; k >>= 1) {
        __syncthreads();
        if (lane < k) {
            int j = lane + k;
            if (values[j] > values[lane] || (values[j] == values[lane] && ids[j] < ids[lane])) {
                values[lane] = values[j];
                ids[lane] = ids[j];
            }
        }
    }
    if (!lane) winners[blockIdx.x] = ids[0];
}

__global__ void sampleTileMaxKernel(const float* logits, size_t rowStride, int vocab, int tileSpan, SampleScratch* s) {
    int tile = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    const float* row = logits + size_t(r) * rowStride;
    int first = tile * tileSpan;
    int last = min(vocab, first + tileSpan);
    float best = -CUDART_INF_F;
    bool invalid = false;
    for (int j = first + tid; j < last; j += 256) {
        float v = row[j];
        invalid |= !isfinite(v);
        if (v > best) best = v;
    }
    __shared__ float sMax[256];
    __shared__ int sBad[256];
    sMax[tid] = best;
    sBad[tid] = invalid ? 1 : 0;
    for (int d = 128; d; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            if (sMax[tid + d] > sMax[tid]) sMax[tid] = sMax[tid + d];
            sBad[tid] |= sBad[tid + d];
        }
    }
    if (!tid) {
        s->tileMax[r][tile] = sMax[0];
        s->tileValid[r][tile] = sBad[0] == 0;
    }
}

__global__ void sampleRowHeaderKernel(const float* logits, size_t rowStride, int vocab,
                                      SampleDraftIds drafts, SampleScratch* s) {
    int r = blockIdx.x, tid = threadIdx.x;
    __shared__ float sMax[256];
    __shared__ int sOk[256];
    sMax[tid] = s->tileMax[r][tid];
    sOk[tid] = s->tileValid[r][tid];
    for (int d = 128; d; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            if (sMax[tid + d] > sMax[tid]) sMax[tid] = sMax[tid + d];
            sOk[tid] &= sOk[tid + d];
        }
    }
    if (!tid) {
        auto& out = s->reply.rows[r];
        float hi = sMax[0];
        out.maxLogit = hi;
        out.valid = (sOk[0] && isfinite(hi)) ? 1 : 0;
        int dId = drafts.id[r];
        out.draftLogit = (dId >= 0 && dId < vocab) ? logits[size_t(r) * rowStride + dId] : -CUDART_INF_F;
    }
}

__global__ void sampleTileExpKernel(const float* logits, size_t rowStride, int vocab, int tileSpan,
                                    double temp, SampleScratch* s) {
    int tile = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    if (!s->reply.rows[r].valid) {
        if (!tid) s->reply.tileSum[r][tile] = 0.0;
        return;
    }
    const float* row = logits + size_t(r) * rowStride;
    double hi = double(s->reply.rows[r].maxLogit);
    int first = tile * tileSpan;
    int last = min(vocab, first + tileSpan);
    double acc = 0.0;
    for (int j = first + tid; j < last; j += 256) {
        acc += exp((double(row[j]) - hi) / temp);
    }
    __shared__ double sSum[256];
    sSum[tid] = acc;
    for (int d = 128; d; d >>= 1) {
        __syncthreads();
        if (tid < d) sSum[tid] += sSum[tid + d];
    }
    if (!tid) s->reply.tileSum[r][tile] = sSum[0];
}

__global__ void sampleTopCandidatesKernel(const float* logits, size_t rowStride, int vocab,
                                          bool wantTopK, SampleScratch* s) {
    int r = blockIdx.x, i = threadIdx.x, lane = i % 32, warp = i / 32;
    auto& out = s->reply.rows[r];
    __shared__ double sTile[256];
    if (i < SampleTiles) sTile[i] = s->reply.tileSum[r][i];
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (i < d) sTile[i] += sTile[i + d];
        __syncthreads();
    }
    if (!i) {
        out.sumExp = sTile[0];
        out.candCount = 0;
    }
    __syncthreads();
    if (!out.valid || !wantTopK) return;

    const float* row = logits + size_t(r) * rowStride;
    if (vocab <= SampleMaxCand) {
        for (int j = i; j < vocab; j += 512) {
            out.candIds[j] = j;
            out.candLogits[j] = row[j];
        }
        if (!i) out.candCount = vocab;
        return;
    }

    __shared__ int bins[256], need, base, eq[16], gt[16];
    __shared__ unsigned prefix;
    if (!i) {
        need = SampleMaxCand;
        prefix = 0;
        base = 0;
    }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (i < 256) bins[i] = 0;
        __syncthreads();
        for (int j = i; j < vocab; j += 512) {
            unsigned key = sampleScoreKey(row[j]);
            if ((key & mask) == prefix) {
                unsigned digit = (key >> shift) & 255u;
                unsigned peers = __match_any_sync(__activemask(), digit);
                if (lane == __ffs(peers) - 1) atomicAdd(bins + digit, __popc(peers));
            }
        }
        __syncthreads();
        if (!i) {
            int b = 255;
            while (b > 0 && need > bins[b]) {
                need -= bins[b];
                --b;
            }
            prefix |= unsigned(b) << shift;
        }
        mask |= 255u << shift;
        __syncthreads();
    }

    for (int start = 0; start < vocab; start += 512) {
        int j = start + i;
        float val = (j < vocab) ? row[j] : 0.f;
        unsigned key = (j < vocab) ? sampleScoreKey(val) : 0u;
        unsigned higher = __ballot_sync(~0u, j < vocab && key > prefix);
        unsigned same = __ballot_sync(~0u, j < vocab && key == prefix);
        if (!lane) {
            gt[warp] = __popc(higher);
            eq[warp] = __popc(same);
        }
        __syncthreads();
        int g = __popc(higher & ((1u << lane) - 1));
        int e = __popc(same & ((1u << lane) - 1));
        for (int w = 0; w < warp; ++w) {
            g += gt[w];
            e += eq[w];
        }
        bool keep = (j < vocab) && (key > prefix || (key == prefix && e < need));
        if (keep) {
            int dst = base + g + min(e, need);
            out.candIds[dst] = j;
            out.candLogits[dst] = val;
        }
        int left = need, offset = base;
        if (i == 511) {
            int ties = min(e + int(j < vocab && key == prefix), left);
            offset += g + int(j < vocab && key > prefix) + ties;
            left -= ties;
        }
        __syncthreads();
        if (i == 511) {
            need = left;
            base = offset;
        }
        __syncthreads();
    }
    if (!i) out.candCount = SampleMaxCand;
}

struct SampleProbItem {
    int id;
    double prob;
};

inline int drawNormalizedItems(const SampleProbItem* items, int count, double totalMass, double u) {
    require(count > 0 && std::isfinite(totalMass) && totalMass > 0.0, "degenerate sampling distribution");
    double cum = 0.0;
    int lastPositive = -1;
    std::vector<double> cdf(count);
    for (int i = 0; i < count; ++i) {
        double p = items[i].prob / totalMass;
        if (p > 0.0) lastPositive = items[i].id;
        cum += p;
        cdf[i] = cum;
    }
    require(lastPositive >= 0 && std::isfinite(cum) && cum > 0.0, "empty categorical support");
    for (int i = 0; i < count; ++i) {
        if (u < cdf[i] / cum) return items[i].id;
    }
    return lastPositive;
}

inline bool buildPartialTopP(const SampleRowSummary& row, int vocab, double temp, double top_p,
                             std::vector<SampleProbItem>& keptOut) {
    if (vocab <= SampleMaxCand || row.candCount < SampleMaxCand) return false;
    const int k = SampleMaxCand;
    const double hi = double(row.maxLogit);
    const double Z = row.sumExp;
    SampleProbItem cands[SampleMaxCand];
    for (int i = 0; i < k; ++i) {
        cands[i] = {row.candIds[i], std::exp((double(row.candLogits[i]) - hi) / temp) / Z};
    }
    std::sort(cands, cands + k, [](const SampleProbItem& a, const SampleProbItem& b) {
        return (a.prob != b.prob) ? (a.prob > b.prob) : (a.id < b.id);
    });
    double prior[SampleMaxCand];
    double acc = 0.0;
    for (int i = 0; i < k; ++i) {
        prior[i] = acc;
        acc += cands[i].prob;
    }
    if (!(prior[k - 1] > top_p)) return false;
    int cut = 0;
    while (cut < k && !(prior[cut] >= top_p)) ++cut;
    if (cut <= 0 || cut >= k) return false;
    if (cands[cut - 1].prob == cands[cut].prob || (prior[cut] - top_p) <= 1e-14) return false;

    keptOut.assign(cands, cands + cut);
    std::sort(keptOut.begin(), keptOut.end(), [](const SampleProbItem& a, const SampleProbItem& b) {
        return a.id < b.id;
    });
    double keptSum = 0.0;
    for (const auto& it : keptOut) keptSum += it.prob;
    if (!(keptSum > 0.0) || !std::isfinite(keptSum)) return false;
    for (auto& it : keptOut) it.prob /= keptSum;
    return true;
}

inline void buildFullDistribution(const float* hostRow, int vocab, double temp, double top_p,
                                  std::vector<SampleProbItem>& keptOut) {
    float hi = hostRow[0];
    for (int j = 1; j < vocab; ++j) if (hostRow[j] > hi) hi = hostRow[j];
    std::vector<double> probs(vocab);
    double sum = 0.0;
    for (int j = 0; j < vocab; ++j) {
        double p = std::exp((double(hostRow[j]) - double(hi)) / temp);
        probs[j] = p;
        sum += p;
    }
    require(std::isfinite(sum) && sum > 0.0, "invalid full softmax sum");
    for (int j = 0; j < vocab; ++j) probs[j] /= sum;

    if (top_p < 1.0) {
        auto cmp = [](const SampleProbItem& a, const SampleProbItem& b) {
            return (a.prob != b.prob) ? (a.prob > b.prob) : (a.id < b.id);
        };
        std::vector<SampleProbItem> ranked(vocab);
        for (int j = 0; j < vocab; ++j) ranked[j] = {j, probs[j]};

        int sortedPrefix = 0;
        for (int k : {8192, 32768}) {
            if (vocab <= k) break;
            std::nth_element(ranked.begin(), ranked.begin() + k, ranked.end(), cmp);
            double subMass = 0.0;
            for (int i = 0; i < k; ++i) subMass += ranked[i].prob;
            if (subMass > top_p + 1e-12 && ranked[k - 1].prob > ranked[k].prob) {
                std::sort(ranked.begin(), ranked.begin() + k, cmp);
                sortedPrefix = k;
                break;
            }
        }
        if (!sortedPrefix) {
            std::sort(ranked.begin(), ranked.end(), cmp);
            sortedPrefix = vocab;
        }

        std::fill(probs.begin(), probs.end(), 0.0);
        double cum = 0.0;
        for (int i = 0; i < sortedPrefix; ++i) {
            double prior = cum;
            cum += ranked[i].prob;
            if (prior >= top_p) break;
            probs[ranked[i].id] = ranked[i].prob;
        }
        double keptSum = 0.0;
        for (double p : probs) keptSum += p;
        require(std::isfinite(keptSum) && keptSum > 0.0, "empty top_p support");
        for (double& p : probs) p /= keptSum;
    }

    keptOut.clear();
    keptOut.reserve(vocab);
    for (int j = 0; j < vocab; ++j) {
        if (probs[j] > 0.0) keptOut.push_back({j, probs[j]});
    }
}

inline int drawTopP1FromTiles(const float* devRow, int vocab, int tileSpan,
                              double hi, double Z, double temp, const double* hostTileSums,
                              int excludedToken, double u, float* hostTileBuf, cudaStream_t s) {
    double tileProbs[SampleTiles];
    int excludedTile = (excludedToken >= 0) ? (excludedToken / tileSpan) : -1;
    std::vector<float> excludedBuf;
    if (excludedTile >= 0) {
        int first = excludedTile * tileSpan;
        int len = std::min(vocab, first + tileSpan) - first;
        excludedBuf.resize(len);
        check(cudaMemcpyAsync(excludedBuf.data(), devRow + first, len * sizeof(float), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        double directSum = 0.0;
        for (int i = 0; i < len; ++i) {
            int id = first + i;
            if (id == excludedToken) continue;
            directSum += std::exp((double(excludedBuf[i]) - hi) / temp);
        }
        for (int t = 0; t < SampleTiles; ++t) {
            tileProbs[t] = ((t == excludedTile) ? directSum : hostTileSums[t]) / Z;
        }
    } else {
        for (int t = 0; t < SampleTiles; ++t) tileProbs[t] = hostTileSums[t] / Z;
    }

    double total = 0.0;
    double tileCdf[SampleTiles];
    int lastPosTile = -1;
    for (int t = 0; t < SampleTiles; ++t) {
        if (tileProbs[t] > 0.0) lastPosTile = t;
        total += tileProbs[t];
        tileCdf[t] = total;
    }
    if (!(total > 0.0) || lastPosTile < 0) return -1;

    int pickedTile = lastPosTile;
    for (int t = 0; t < SampleTiles; ++t) {
        if (u < tileCdf[t] / total) {
            pickedTile = t;
            break;
        }
    }
    double priorNorm = (pickedTile > 0) ? (tileCdf[pickedTile - 1] / total) : 0.0;
    double tileNorm = tileProbs[pickedTile] / total;

    int first = pickedTile * tileSpan;
    int len = std::min(vocab, first + tileSpan) - first;
    const float* tileData = nullptr;
    if (pickedTile == excludedTile) {
        tileData = excludedBuf.data();
    } else {
        check(cudaMemcpyAsync(hostTileBuf, devRow + first, len * sizeof(float), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        tileData = hostTileBuf;
    }

    std::vector<SampleProbItem> items;
    items.reserve(len);
    double localMass = 0.0;
    for (int i = 0; i < len; ++i) {
        int id = first + i;
        if (id == excludedToken) continue;
        double p = std::exp((double(tileData[i]) - hi) / temp) / Z;
        if (p > 0.0) {
            items.push_back({id, p});
            localMass += p;
        }
    }
    if (items.empty() || !(localMass > 0.0)) return -1;
    double localU = (tileNorm > 0.0) ? std::clamp((u - priorNorm) / tileNorm, 0.0, std::nextafter(1.0, 0.0)) : 0.0;
    return drawNormalizedItems(items.data(), int(items.size()), localMass, localU);
}

inline void validateSampleArgs(const int* x, int n, int vocab, double temp, double top_p,
                               const double* u_rand, const SamplePenalties* pen,
                               const int* emitted, const int* matched) {
    require(x && emitted && matched && n >= 1 && n <= SampleMaxRows && vocab >= 1 && vocab <= SampleMaxVocab,
            "invalid sample verification window");
    for (int i = 0; i < n; ++i) require(x[i] >= 0 && x[i] < vocab, "token out of range");
    require(std::isfinite(temp) && temp >= 0.0 && std::isfinite(top_p) && top_p > 0.0 && top_p <= 1.0,
            "invalid temperature or top_p");
    if (temp > 0.0) {
        require(u_rand != nullptr, "missing sampling uniforms");
        for (int i = 0; i < n; ++i) {
            require(std::isfinite(u_rand[i]) && u_rand[i] >= 0.0 && u_rand[i] < 1.0, "invalid sampling uniform");
        }
    }
    if (pen) {
        require(pen->count >= 0 && pen->count <= vocab && (!pen->count || (pen->hostIds && pen->hostCounts)),
                "invalid penalty arrays");
        require(std::isfinite(pen->presence) && std::isfinite(pen->frequency) &&
                std::isfinite(pen->repetition) && pen->repetition > 0.0, "invalid penalty scalars");
        for (int i = 0; i < pen->count; ++i) {
            require(pen->hostIds[i] >= 0 && pen->hostIds[i] < vocab && pen->hostCounts[i] > 0,
                    "penalty token out of range");
        }
    }
}

inline int sampleVerifyRows(float* devLogits, size_t rowStride, int vocab,
                            const int* inputs, int count, double temp, double top_p,
                            const double* u_rand, const SamplePenalties* pen,
                            void* devScratch, void* hostPinned,
                            int* devWinners, int* hostWinners,
                            int* emitted, int* matched, int* u_consumed, cudaStream_t s) {
    validateSampleArgs(inputs, count, vocab, temp, top_p, u_rand, pen, emitted, matched);
    auto* scratch = reinterpret_cast<SampleScratch*>(devScratch);
    SampleDraftIds drafts{};
    for (int i = 0; i < SampleMaxRows; ++i) {
        drafts.id[i] = (i < count - 1) ? inputs[i + 1] : -1;
    }
    if (pen && (pen->presence != 0.0 || pen->frequency != 0.0 || pen->repetition != 1.0)) {
        if (pen->count > 0) {
            check(cudaMemcpyAsync(scratch->penIds, pen->hostIds, pen->count * sizeof(int), cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(scratch->penCounts, pen->hostCounts, pen->count * sizeof(int), cudaMemcpyHostToDevice, s));
            applyBasePenaltiesKernel<<<(pen->count + 255) / 256, 256, 0, s>>>(
                devLogits, rowStride, count, scratch->penIds, scratch->penCounts, pen->count,
                drafts, pen->presence, pen->frequency, pen->repetition);
        }
        if (count > 1 && pen->newDraftMask != 0) {
            applyNewDraftPenaltiesKernel<<<1, 32, 0, s>>>(
                devLogits, rowStride, count, drafts, pen->newDraftMask,
                pen->presence, pen->frequency, pen->repetition);
        }
        check(cudaGetLastError());
    }
    if (temp == 0.0) {
        greedyRowsKernel<<<count, 512, 0, s>>>(devLogits, rowStride, vocab, devWinners);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(hostWinners, devWinners, count * sizeof(int), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        for (int i = 0; i < count; ++i) {
            require(hostWinners[i] >= 0 && hostWinners[i] < vocab, "invalid verification logits");
        }
        for (int i = 0; i < count - 1; ++i) {
            if (hostWinners[i] != inputs[i + 1]) {
                emitted[i] = hostWinners[i];
                *matched = i;
                if (u_consumed) *u_consumed = 0;
                return i + 1;
            }
            emitted[i] = inputs[i + 1];
        }
        emitted[count - 1] = hostWinners[count - 1];
        *matched = count - 1;
        if (u_consumed) *u_consumed = 0;
        return count;
    }

    auto* reply = reinterpret_cast<SampleHostReply*>(hostPinned);
    int tileSpan = (vocab + SampleTiles - 1) / SampleTiles;
    bool wantTopK = top_p < 1.0;

    sampleTileMaxKernel<<<dim3(SampleTiles, count), 256, 0, s>>>(devLogits, rowStride, vocab, tileSpan, scratch);
    sampleRowHeaderKernel<<<count, 256, 0, s>>>(devLogits, rowStride, vocab, drafts, scratch);
    sampleTileExpKernel<<<dim3(SampleTiles, count), 256, 0, s>>>(devLogits, rowStride, vocab, tileSpan, temp, scratch);
    sampleTopCandidatesKernel<<<count, 512, 0, s>>>(devLogits, rowStride, vocab, wantTopK, scratch);
    check(cudaGetLastError());

    check(cudaMemcpyAsync(reply->tileSum, scratch->reply.tileSum,
                          count * SampleTiles * sizeof(double), cudaMemcpyDeviceToHost, s));
    check(cudaMemcpyAsync(reply->rows, scratch->reply.rows,
                          count * sizeof(SampleRowSummary), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));

    for (int r = 0; r < count; ++r) {
        require(reply->rows[r].valid && std::isfinite(reply->rows[r].sumExp) && reply->rows[r].sumExp > 0.0,
                "invalid verification logits");
    }

    std::vector<SampleProbItem> kept;
    std::vector<float> fallbackRow;
    float* tileStage = reinterpret_cast<float*>(reply + 1);

    for (int r = 0; r < count; ++r) {
        const auto& row = reply->rows[r];
        const float* devRow = devLogits + size_t(r) * rowStride;
        const bool isDraft = (r < count - 1);
        const int draftToken = isDraft ? inputs[r + 1] : -1;

        if (!wantTopK) {
            double hi = double(row.maxLogit), Z = row.sumExp;
            if (isDraft) {
                double pDraft = std::exp((double(row.draftLogit) - hi) / temp) / Z;
                if (u_rand[r] < pDraft) {
                    emitted[r] = draftToken;
                    continue;
                }
                int picked = drawTopP1FromTiles(devRow, vocab, tileSpan, hi, Z, temp,
                                                reply->tileSum[r], draftToken, u_rand[r + 1], tileStage, s);
                if (picked < 0) {
                    require(pDraft > 0.0, "empty residual sampling support");
                    emitted[r] = draftToken;
                    continue;
                }
                emitted[r] = picked;
                *matched = r;
                if (u_consumed) *u_consumed = r + 2;
                return r + 1;
            }
            int bonus = drawTopP1FromTiles(devRow, vocab, tileSpan, hi, Z, temp,
                                           reply->tileSum[r], -1, u_rand[count - 1], tileStage, s);
            require(bonus >= 0 && bonus < vocab, "empty bonus sampling support");
            emitted[count - 1] = bonus;
            *matched = count - 1;
            if (u_consumed) *u_consumed = count;
            return count;
        }

        if (!buildPartialTopP(row, vocab, temp, top_p, kept)) {
            if (vocab <= SampleMaxCand && row.candCount == vocab) {
                fallbackRow.resize(vocab);
                for (int j = 0; j < vocab; ++j) fallbackRow[row.candIds[j]] = row.candLogits[j];
            } else {
                fallbackRow.resize(vocab);
                check(cudaMemcpyAsync(fallbackRow.data(), devRow, vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
            }
            buildFullDistribution(fallbackRow.data(), vocab, temp, top_p, kept);
        }

        if (isDraft) {
            auto it = std::lower_bound(kept.begin(), kept.end(), draftToken,
                                       [](const SampleProbItem& a, int id) { return a.id < id; });
            bool present = (it != kept.end() && it->id == draftToken);
            double pDraft = present ? it->prob : 0.0;
            if (u_rand[r] < pDraft) {
                emitted[r] = draftToken;
                continue;
            }
            if (present) it->prob = 0.0;
            double resMass = 0.0;
            for (const auto& item : kept) resMass += item.prob;
            if (!(resMass > 0.0)) {
                require(pDraft > 0.0, "empty residual top_p support");
                emitted[r] = draftToken;
                continue;
            }
            emitted[r] = drawNormalizedItems(kept.data(), int(kept.size()), resMass, u_rand[r + 1]);
            *matched = r;
            if (u_consumed) *u_consumed = r + 2;
            return r + 1;
        }

        double totalMass = 0.0;
        for (const auto& item : kept) totalMass += item.prob;
        emitted[count - 1] = drawNormalizedItems(kept.data(), int(kept.size()), totalMass, u_rand[count - 1]);
        *matched = count - 1;
        if (u_consumed) *u_consumed = count;
        return count;
    }
    throw std::runtime_error("unreachable sampling exit");
}

} // namespace tc
