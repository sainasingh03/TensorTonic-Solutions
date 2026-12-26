#include <cuda_runtime.h>

__device__ __forceinline__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset /= 2) {
        x += __shfl_down_sync(0xffffffffu, x, offset);
    }
    return x;
}

__global__ void sum_kernel(const float* input, float* result, int N) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float x = i < N ? input[i] : 0.0f;
    float sum = warp_sum(x);

    if (tid % 32 == 0) {
        atomicAdd(result, sum);
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}