#pragma once
namespace tc {

enum SparkLayerStatus : int {
    SparkHit = 0,
    SparkMiss = 1,
    SparkInvalid = -1
};

struct SparkPolicy {
    int floor;
    int cap;
    float tau;
    float ram;
    int dynamic;
    int turbo;
};

struct SparkLayerMeta {
    const Byte* router;
    const Byte* shared[3];
    Byte* expertBase;
    uint64_t expertBytes;
    uint64_t offset[3];
    int routerBf16;
    int gateType;
    int downType;
    int16_t loc[N];
    int16_t hostLoc[N];
};

struct alignas(16) SparkLayerReply {
    int status;
    int usedJobs;
    int pad[2];
    Route routes[B];
};

struct SparkDeviceGroup {
    int count;
    int maxWidth;
    Group g;
};

struct SparkMissSnapshot {
    float h[B][4 * D];
    Mix b[B];
    float wx[B][D];
    int selected[B][TOP];
    int selectedBlocks[B][KEEP_BLOCKS];
    float taps[B][3 * D];
    Byte candidates[B][CTX / BLOCK_KEYS];
};

struct SparkDispatchDevice {
    int currentPos;
    int currentCount;
    SparkPolicy policy;
    SparkLayerMeta meta[L];
    SparkLayerReply replies[L];
    SparkDeviceGroup sharedGroups[B][L];
    SparkDeviceGroup groups[L];
    SparkMissSnapshot snapshots[2];
};

__device__ __forceinline__ bool selectDeviceRoutes(const SparkLayerMeta& meta, const SparkPolicy& pol,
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
            bool hot = meta.loc[id] >= 0, host = meta.hostLoc[id] >= 0;
            float limit = __fmul_rn(1.5f, host ? pol.ram : pol.tau);
            if (i < pol.floor || e == 0 || hot || (mass < limit && (host || cold < pol.cap))) {
                selected[id] = true;
                mass = __fadd_rn(mass, r.w[e]);
                cold += !hot && !host;
            }
        }
    }
    for (int j = 0; j < count; ++j) {
        auto& r = routes[j];
        float sum = 0.f;
        bool dropped = false;
        for (int i = 0; i < K; ++i) {
            if (selected[r.id[i]]) sum = __fadd_rn(sum, r.w[i]);
            else {
                r.w[i] = 0.f;
                dropped = true;
            }
        }
        if (!(sum > 0.f) || !isfinite(sum)) return false;
        if (dropped) {
            float scale = __fdiv_rn(1.5f, sum);
            for (int i = 0; i < K; ++i) r.w[i] = __fmul_rn(r.w[i], scale);
        }
    }
    return true;
}

__global__ void prepareLayerRoutesKernel(int count, const Route* packed, const SparkLayerMeta* meta,
                                         const SparkPolicy* pol, SparkLayerReply* reply, SparkDeviceGroup* dg) {
    int lane = threadIdx.x;
    int* words = reinterpret_cast<int*>(dg);
    for (int i = lane; i < int(sizeof(SparkDeviceGroup) / sizeof(int)); i += 32) words[i] = 0;
    __syncwarp();
    if (lane != 0) return;

    Route local[B]{};
    for (int k = 0; k < count; ++k) {
        local[k] = packed[k];
        for (int e = 0; e < K; ++e) {
            int id = local[k].id[e];
            float wt = local[k].w[e];
            if (id < 0 || id >= N || !isfinite(wt) || wt < 0.f) {
                reply->status = SparkInvalid;
                reply->usedJobs = 0;
                return;
            }
            for (int m = 0; m < e; ++m) {
                if (local[k].id[m] == id) {
                    reply->status = SparkInvalid;
                    reply->usedJobs = 0;
                    return;
                }
            }
        }
    }

    if (pol->dynamic) {
        bool ok = true;
        if (pol->turbo) {
            for (int k = 0; k < count && ok; ++k) ok = selectDeviceRoutes(*meta, *pol, local + k, 1);
        } else {
            ok = selectDeviceRoutes(*meta, *pol, local, count);
        }
        if (!ok) {
            reply->status = SparkInvalid;
            reply->usedJobs = 0;
            return;
        }
    }

    for (int k = 0; k < count; ++k) reply->routes[k] = local[k];

    int reqIds[U];
    int total = 0, maxW = 1;
    bool anyMiss = false;
    for (int k = 0; k < count; ++k) {
        for (int e = 0; e < K; ++e) {
            if (pol->dynamic && !local[k].w[e]) continue;
            int id = local[k].id[e];
            int i = 0;
            while (i < total && reqIds[i] != id) ++i;
            if (i == total) {
                reqIds[i] = id;
                int slot = meta->loc[id];
                if (slot < 0) {
                    anyMiss = true;
                } else {
                    const Byte* dst = meta->expertBase + uint64_t(slot) * meta->expertBytes;
                    for (int a = 0; a < 3; ++a) dg->g.items[i].p[a] = dst + meta->offset[a];
                }
                ++total;
            }
            auto& it = dg->g.items[i];
            it.pos[it.size] = uint16_t(k);
            it.slot[it.size] = Byte(e);
            ++it.size;
            if (it.size > maxW) maxW = it.size;
        }
    }

    if (anyMiss) {
        reply->status = SparkMiss;
        reply->usedJobs = 0;
        dg->count = 0;
        dg->maxWidth = 1;
        return;
    }
    reply->status = SparkHit;
    reply->usedJobs = total;
    dg->count = total;
    dg->maxWidth = maxW;
}

template<bool restore>
__global__ void transferMissSnapshotKernel(int count, State* d, Work* w, Timeline* kv, bool compactIndex,
                                           const int* posPtr, const SparkLayerReply* reply, SparkMissSnapshot* snap) {
    if (!restore && (!reply || reply->status != SparkMiss)) return;
    int k = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int totalThreads = gridDim.x * blockDim.x;
    int at = *posPtr + k;

    for (int i = tid; i < 4 * D; i += totalThreads) {
        if constexpr (restore) d[k].h[i] = snap->h[k][i];
        else snap->h[k][i] = d[k].h[i];
    }
    for (int i = tid; i < D; i += totalThreads) {
        if constexpr (restore) w[k].x[i] = snap->wx[k][i];
        else snap->wx[k][i] = w[k].x[i];
    }
    for (int i = tid; i < TOP; i += totalThreads) {
        if constexpr (restore) kv->selected[at % CHUNK][i] = snap->selected[k][i];
        else snap->selected[k][i] = kv->selected[at % CHUNK][i];
    }
    for (int i = tid; i < KEEP_BLOCKS; i += totalThreads) {
        if constexpr (restore) d[k].selectedBlocks[i] = snap->selectedBlocks[k][i];
        else snap->selectedBlocks[k][i] = d[k].selectedBlocks[i];
    }
    for (int i = tid; i < 3 * D; i += totalThreads) {
        if constexpr (restore) d[k].taps[i] = snap->taps[k][i];
        else snap->taps[k][i] = d[k].taps[i];
    }
    if (!compactIndex) {
        int nBlocks = (at + 1 + BLOCK_KEYS - 1) / BLOCK_KEYS;
        for (int i = tid; i < nBlocks; i += totalThreads) {
            if constexpr (restore) kv->candidates[at % CHUNK][i] = snap->candidates[k][i];
            else snap->candidates[k][i] = kv->candidates[at % CHUNK][i];
        }
    }
    if (tid == 0) {
        if constexpr (restore) d[k].b = snap->b[k];
        else snap->b[k] = d[k].b;
    }
}

__global__ void quantWorkIfHit(Work* w, const int* status) {
    if (*status != SparkHit) return;
    auto& t = w[blockIdx.y];
    int b = blockIdx.x * 8 + threadIdx.x / 32;
    pack32(t.x + 32 * b, t.qx + b);
}

__global__ void quantHiddenDevice(Work* w, const SparkDeviceGroup* dg, const int* status) {
    if (status && *status != SparkHit) return;
    int nJobs = dg->count;
    if (blockIdx.y >= nJobs) return;
    int i = blockIdx.z;
    for (int job = blockIdx.y; job < nJobs; job += gridDim.y) {
        const auto& it = dg->g.items[job];
        if (i >= it.size) continue;
        auto& t = w[it.pos[i]];
        int b = it.slot[i] * (H / 32) + blockIdx.x * 8 + threadIdx.x / 32;
        pack32(t.hidden + 32 * b, t.qh + b);
    }
}

template<int Q, bool gate, int M>
__global__ void mmqExpertDevice(const SparkDeviceGroup* dg, Work* w, const int* status = nullptr) {
    if (status && *status != SparkHit) return;
    int nJobs = dg->count;
    if (blockIdx.y >= nJobs) return;
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    constexpr int n = gate ? D : H;
    for (int job = blockIdx.y; job < nJobs; job += gridDim.y) {
        const auto& it = dg->g.items[job];
        const Q81* x[M];
        float a[M] = {};
        [[maybe_unused]] float u[M] = {};
        #pragma unroll
        for (int k = 0; k < M; ++k) {
            int pos = (M == 1 || k < it.size) ? it.pos[k] : 0;
            int slot = (M == 1 || k < it.size) ? it.slot[k] : 0;
            auto& t = w[pos];
            x[k] = gate ? t.qx : t.qh + slot * (H / 32);
        }
        for (int b = 0; b < n / 256; ++b) {
            int index = row * (n / 256) + b;
            auto v = ints<Q>(it.p[gate ? 0 : 2], index, lane);
            [[maybe_unused]] IntTile up;
            if constexpr (gate) up = ints<Q>(it.p[1], index, lane);
            #pragma unroll
            for (int k = 0; k < M; ++k) if (M == 1 || k < it.size) {
                auto& q = x[k][b * 8 + lane / 4];
                a[k] += dotQ<Q>(v, q, lane);
                if constexpr (gate) u[k] += dotQ<Q>(up, q, lane);
            }
        }
        #pragma unroll
        for (int k = 0; k < M; ++k) if (M == 1 || k < it.size) {
            auto& t = w[it.pos[k]];
            float v = sum32(a[k]);
            if constexpr (gate) {
                float bval = fmaxf(-10.f, fminf(10.f, sum32(u[k])));
                v = fminf(10.f, v);
                if (!lane) t.hidden[it.slot[k] * H + row] = v * bval / (1.f + expf(-v));
            } else if (!lane) {
                t.parts[it.slot[k] * D + row] = v;
            }
        }
    }
}

template<bool gate>
inline void launchDeviceExperts(int type, int gridJobs, int widthBound,
                                const SparkDeviceGroup* dg, Work* w, const int* status, cudaStream_t s) {
    dim3 grid((gate ? H : D) / 4, gridJobs);
    switch (type) {
#define SEND_DEV(Q) case Q: \
        if (widthBound == 1) mmqExpertDevice<Q, gate, 1><<<grid, 128, 0, s>>>(dg, w, status); \
        else if (widthBound <= 5) mmqExpertDevice<Q, gate, 5><<<grid, 128, 0, s>>>(dg, w, status); \
        else mmqExpertDevice<Q, gate, B><<<grid, 128, 0, s>>>(dg, w, status); \
        break
        SEND_DEV(13); SEND_DEV(16); SEND_DEV(17); SEND_DEV(18); SEND_DEV(19); SEND_DEV(22); SEND_DEV(29);
#undef SEND_DEV
        default: throw std::runtime_error("invalid device MMQ type");
    }
    check(cudaGetLastError());
}

__global__ void combineSelectedDevice(const Work* w, State* d, const SparkLayerReply* reply, const SparkPolicy* pol) {
    if (reply->status != SparkHit) return;
    int k = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float* parts = w[k].parts;
    const Route& r = reply->routes[k];
    float y = parts[K * D + i];
    if (pol->dynamic) {
        for (int e = 0; e < K; ++e) if (r.w[e] > 0.f) y = fmaf(parts[e * D + i], r.w[e], y);
    } else {
        for (int e = 0; e < K; ++e) y = fmaf(parts[e * D + i], r.w[e], y);
    }
    d[k].ff[i] = y;
}

__global__ void expandIfHit(State* d, const int* status) {
    if (*status != SparkHit) return;
    int k = blockIdx.y;
    int i = blockIdx.x * 256 + threadIdx.x;
    float* h = d[k].h;
    const Mix* mix = &d[k].b;
    const float* y = d[k].ff;
    float z[4];
    for (int a = 0; a < 4; ++a) z[a] = h[a * D + i];
    for (int a = 0; a < 4; ++a) {
        float v = mix->post[a] * y[i];
        for (int j = 0; j < 4; ++j) v += z[j] * mix->comb[j * 4 + a];
        h[a * D + i] = v;
    }
}

__global__ void tapMeanIfHit(const State* d, int tapIdx, const int* status) {
    if (*status != SparkHit) return;
    int k = blockIdx.y;
    int i = blockIdx.x * 256 + threadIdx.x;
    const float* h = d[k].h;
    const_cast<State*>(d)[k].taps[tapIdx * D + i] = .25f * (h[i] + h[i + D] + h[i + 2 * D] + h[i + 3 * D]);
}

struct SparkDispatch {
    Arena dev{sizeof(SparkDispatchDevice)};
    Arena hostRepliesBuf{L * sizeof(SparkLayerReply), true};
    Arena hostMetaStage{L * sizeof(SparkLayerMeta), true};
    Arena hostHeaderStage{64, true};
    SparkDispatchDevice* d = nullptr;
    SparkLayerReply* hostReplies = nullptr;
    SparkLayerMeta* metaStage = nullptr;
    Event layerDone[L];
    GraphSegment moeGraph[2][B][L];
    uint64_t syncedGpu[L]{};
    uint64_t syncedHost[L]{};
    int fixedSlots[L][4]{};
    bool fixedReady = false;
    SparkPolicy lastPolicy{-1, -1, -1.f, -1.f, -1, -1};

    SparkDispatch() {
        d = reinterpret_cast<SparkDispatchDevice*>(dev.ptr);
        hostReplies = reinterpret_cast<SparkLayerReply*>(hostRepliesBuf.ptr);
        metaStage = reinterpret_cast<SparkLayerMeta*>(hostMetaStage.ptr);
        check(cudaMemset(d, 0, sizeof(SparkDispatchDevice)));
        std::memset(metaStage, 0, L * sizeof(SparkLayerMeta));
        for (int l = 0; l < L; ++l) {
            std::fill_n(metaStage[l].loc, N, int16_t(-1));
            std::fill_n(metaStage[l].hostLoc, N, int16_t(-1));
            for (int a = 0; a < 4; ++a) fixedSlots[l][a] = -1;
        }
        check(cudaMemcpy(d->meta, metaStage, L * sizeof(SparkLayerMeta), cudaMemcpyHostToDevice));
    }

    template<class TwinT>
    bool prepareFixedWeights(TwinT& t) {
        if (fixedReady) return true;
        for (int l = 0; l < L; ++l) {
            int rSlot = t.gpu.find(t.index.router[l]);
            if (rSlot < 0) return false;
            fixedSlots[l][0] = rSlot;
            metaStage[l].router = t.gpu.at(rSlot);
            metaStage[l].routerBf16 = (t.routerType(l) == 30) ? 1 : 0;
            for (int a = 0; a < 3; ++a) {
                int sSlot = t.gpu.find(t.index.matrix(l, N, a));
                if (sSlot < 0) return false;
                fixedSlots[l][1 + a] = sSlot;
                metaStage[l].shared[a] = t.gpu.at(sSlot);
            }
            const auto& layer = t.stripe->layers[l];
            metaStage[l].expertBase = layer.device;
            metaStage[l].expertBytes = layer.bytes;
            for (int a = 0; a < 3; ++a) metaStage[l].offset[a] = layer.offset[a];
            metaStage[l].gateType = t.index.expert[l][0].type;
            metaStage[l].downType = t.index.expert[l][2].type;
        }
        check(cudaStreamSynchronize(t.transfer));
        std::vector<SparkDeviceGroup> sharedInit(B * L);
        for (int c = 1; c <= B; ++c) {
            for (int l = 0; l < L; ++l) {
                auto& sg = sharedInit[(c - 1) * L + l];
                sg = {};
                sg.count = 1;
                sg.maxWidth = c;
                for (int a = 0; a < 3; ++a) sg.g.items[0].p[a] = metaStage[l].shared[a];
                for (int k = 0; k < c; ++k) sg.g.items[0].add(k, K);
            }
        }
        check(cudaMemcpy(d->sharedGroups, sharedInit.data(),
                         sharedInit.size() * sizeof(SparkDeviceGroup), cudaMemcpyHostToDevice));
        for (int l = 0; l < L; ++l) syncedGpu[l] = syncedHost[l] = 0;
        syncDirtyLayers(t, t.compute.s, true);
        check(cudaStreamSynchronize(t.compute.s));
        fixedReady = true;
        return true;
    }

    template<class TwinT>
    void syncDirtyLayers(TwinT& t, cudaStream_t s, bool forceAll = false) {
        bool anyDirty = false;
        for (int l = 0; l < L; ++l) {
            const auto& layer = t.stripe->layers[l];
            if (!forceAll && syncedGpu[l] == layer.entries.mutations && syncedHost[l] == layer.host.mutations) continue;
            metaStage[l].expertBase = layer.device;
            metaStage[l].expertBytes = layer.bytes;
            for (int a = 0; a < 3; ++a) metaStage[l].offset[a] = layer.offset[a];
            metaStage[l].routerBf16 = (t.routerType(l) == 30) ? 1 : 0;
            for (int i = 0; i < N; ++i) {
                metaStage[l].loc[i] = int16_t(layer.entries.loc[i]);
                metaStage[l].hostLoc[i] = int16_t(layer.host.loc[i]);
            }
            if (!forceAll) {
                check(cudaMemcpyAsync(&d->meta[l], &metaStage[l], sizeof(SparkLayerMeta), cudaMemcpyHostToDevice, s));
            }
            syncedGpu[l] = layer.entries.mutations;
            syncedHost[l] = layer.host.mutations;
            anyDirty = true;
        }
        if (forceAll && anyDirty) {
            check(cudaMemcpyAsync(d->meta, metaStage, L * sizeof(SparkLayerMeta), cudaMemcpyHostToDevice, s));
        }
    }

    template<class TwinT>
    void beginWindow(TwinT& t, int pos, int count, cudaStream_t s) {
        const auto& pol = t.stripe->policy;
        SparkPolicy cur{pol.floor, pol.cap, pol.tau, pol.ram, pol.floor < K ? 1 : 0, t.turbo ? 1 : 0};
        struct Header {
            int pos;
            int count;
            SparkPolicy policy;
        };
        static_assert(sizeof(Header) <= 64 && offsetof(SparkDispatchDevice, policy) == 8);
        auto* hdr = reinterpret_cast<Header*>(hostHeaderStage.ptr);
        hdr->pos = pos;
        hdr->count = count;
        hdr->policy = cur;
        check(cudaMemcpyAsync(d, hdr, sizeof(Header), cudaMemcpyHostToDevice, s));
        lastPolicy = cur;
        syncDirtyLayers(t, s, false);
    }

    template<class TwinT>
    void submitLayer(TwinT& t, State* states, Work* w, Timeline* kv, bool compactIndex,
                     int l, int count, bool needTaps, bool useGraphs, cudaStream_t s) {
        const auto& meta = metaStage[l];
        int bf16 = meta.routerBf16;
        auto* packed = reinterpret_cast<Route*>(w + B);
        auto* bias = reinterpret_cast<float*>(t.biases.ptr) + l * N;
        auto* replyDev = &d->replies[l];
        auto* groupDev = &d->groups[l];
        auto* sharedDev = &d->sharedGroups[count - 1][l];
        auto* snapDev = &d->snapshots[l & 1];
        int gridJobs = std::min(12, count * K);

        moeGraph[bf16][count - 1][l].run(s, useGraphs, [&] {
            if (count >= 2 && t.turbo) {
                if (bf16) {
                    if (count <= 4) routeBatch<4><<<N / 4, 128, 0, s>>>((const unsigned short*)meta.router, w, count);
                    else routeBatch<B><<<N / 4, 128, 0, s>>>((const unsigned short*)meta.router, w, count);
                } else {
                    if (count <= 4) routeBatch<4><<<N / 4, 128, 0, s>>>((const float*)meta.router, w, count);
                    else routeBatch<B><<<N / 4, 128, 0, s>>>((const float*)meta.router, w, count);
                }
                rankBatch<<<count, 32, 0, s>>>(w, bias, packed);
            } else {
                if (bf16) routeWindow<<<dim3(N / 4, count), 128, 0, s>>>((const unsigned short*)meta.router, w, bias, packed);
                else routeWindow<<<dim3(N / 4, count), 128, 0, s>>>((const float*)meta.router, w, bias, packed);
            }

            prepareLayerRoutesKernel<<<1, 32, 0, s>>>(count, packed, &d->meta[l], &d->policy, replyDev, groupDev);
            transferMissSnapshotKernel<false><<<dim3(32, count), 256, 0, s>>>(
                count, states, w, kv, compactIndex, &d->currentPos, replyDev, snapDev);

            quantWorkIfHit<<<dim3(D / 256, count), 256, 0, s>>>(w, &replyDev->status);
            launchDeviceExperts<true>(13, 1, count, sharedDev, w, &replyDev->status, s);
            quantHiddenDevice<<<dim3(H / 256, 1, count), 256, 0, s>>>(w, sharedDev, &replyDev->status);
            launchDeviceExperts<false>(13, 1, count, sharedDev, w, &replyDev->status, s);

            launchDeviceExperts<true>(meta.gateType, gridJobs, count, groupDev, w, nullptr, s);
            quantHiddenDevice<<<dim3(H / 256, gridJobs, count), 256, 0, s>>>(w, groupDev, nullptr);
            launchDeviceExperts<false>(meta.downType, gridJobs, count, groupDev, w, nullptr, s);

            combineSelectedDevice<<<dim3(D / 256, count), 256, 0, s>>>(w, states, replyDev, &d->policy);
            expandIfHit<<<dim3(20, count), 256, 0, s>>>(states, &replyDev->status);
        });

        if (l >= 37 && needTaps) {
            tapMeanIfHit<<<dim3(D / 256, count), 256, 0, s>>>(states, l - 37, &replyDev->status);
        }
        size_t copyBytes = offsetof(SparkLayerReply, routes) + size_t(count) * sizeof(Route);
        check(cudaMemcpyAsync(&hostReplies[l], replyDev, copyBytes, cudaMemcpyDeviceToHost, s));
        layerDone[l].mark(s);
    }

    void restoreSnapshot(int l, int count, State* states, Work* w, Timeline* kv, bool compactIndex, cudaStream_t s) {
        transferMissSnapshotKernel<true><<<dim3(32, count), 256, 0, s>>>(
            count, states, w, kv, compactIndex, &d->currentPos, nullptr, &d->snapshots[l & 1]);
        check(cudaGetLastError());
    }

    template<class TwinT, class WindowT>
    void replayHitLayer(TwinT& t, int l, int count, TwinResult* reports, WindowT& win) {
        auto& pool = *t.stripe;
        auto& layer = pool.layers[l];
        auto& v = layer.entries;
        auto& h = layer.host;
        auto epoch = ++t.epoch;
        const Route* routes = hostReplies[l].routes;

        reports[l].vram_hits += 4;
        for (int a = 0; a < 4; ++a) {
            int slot = fixedSlots[l][a];
            t.gpu.slots[slot].at = ++t.tick;
            t.gpu.slots[slot].hold = epoch;
        }

        bool dynamic = pool.policy.floor < K;
        int reqIds[U];
        int reqFirstPos[U];
        int reqSize[U];
        int total = 0;
        layer.begin();
        pool.bypassed = 0;
        for (int k = 0; k < count; ++k) {
            auto& out = reports[k * L + l];
            if (k) out.vram_hits += 4;
            for (int e = 0; e < K; ++e) {
                int id = routes[k].id[e];
                float wt = routes[k].w[e];
                out.id[e] = id;
                out.weight[e] = wt;
                if (dynamic && !wt) continue;
                int i = 0;
                while (i < total && reqIds[i] != id) ++i;
                if (i == total) {
                    reqIds[i] = id;
                    reqFirstPos[i] = k;
                    reqSize[i] = 0;
                    ++total;
                } else {
                    out.vram_hits += 3;
                    win.reused++;
                    win.avoided += layer.bytes;
                }
                ++reqSize[i];
            }
        }
        win.unique += total;
        for (int i = 0; i < total; ++i) {
            int id = reqIds[i];
            int firstPos = reqFirstPos[i];
            int sz = reqSize[i];
            auto& out = reports[firstPos * L + l];
            bool tentative = t.turbo && firstPos > 0;
            int slot = tentative ? v.loc[id] : v.touch(id, epoch);
            int ram = tentative ? h.loc[id] : h.touch(id, epoch);
            require(slot >= 0, "unexpected nonresident expert in GPU hit replay");
            (void)ram;
            t.routedCount += sz;
            t.routedHits += sz;
            out.vram_hits += 3;
        }
    }
};

} // namespace tc
