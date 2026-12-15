// Exercise the production low-precision header without the Win32 decoder.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include "low_precision.cuh"

__global__ void round_trip(int *ok) {
    *ok = tc::round4(1.5f) == 1.5f && tc::unpack8(tc::pack8(-2.f)) == -2.f;
}

#define CHECK(call) do { \
    const auto status = (call); \
    if (status != 0) { \
        std::fprintf(stderr, "%s failed (status %d)\n", #call, int(status)); \
        return 1; \
    } \
} while (false)

int main() {
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (!count) {
        std::fprintf(stderr, "No visible CUDA devices\n");
        return 1;
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp info{};
        CHECK(cudaGetDeviceProperties(&info, i));
        std::printf("GPU %d: %s (sm_%d%d)\n", i, info.name, info.major, info.minor);
        CHECK(cudaSetDevice(i));
        cublasHandle_t handle;
        CHECK(cublasCreate(&handle));
        int *device = nullptr, ok = 0;
        CHECK(cudaMalloc(&device, sizeof(ok)));
        round_trip<<<1, 1>>>(device);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(&ok, device, sizeof(ok), cudaMemcpyDeviceToHost));
        CHECK(cudaFree(device));
        CHECK(cublasDestroy(handle));
        if (!ok) {
            std::fprintf(stderr, "GPU %d failed the FP4/FP8 check\n", i);
            return 1;
        }
        std::puts("  cuBLAS and FP4/FP8 round trip passed");
        for (int j = 0; j < count; ++j) {
            if (j == i) continue;
            int peer = 0;
            CHECK(cudaDeviceCanAccessPeer(&peer, i, j));
            std::printf("  peer access %d -> %d: %s\n", i, j, peer ? "available" : "unavailable");
        }
    }
}
