#include <cuda_runtime.h>

template<bool centered>
__global__ void reduce_values(const float* input, double* sums, const double* mean, int N) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    __shared__ double partial[256];
    double value = 0.0;
    if (i < N) {
        value = input[i];
        if (centered) {
            double delta = value - *mean;
            value = delta * delta;
        }
    }
    partial[tid] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) sums[blockIdx.x] = partial[0];
}

__global__ void finish_average(const double* sums, int count, int N, double* mean, float* output) {
    __shared__ double partial[256];
    int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < count; i += blockDim.x) sum += sums[i];
    partial[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        double average = partial[0] / N;
        if (mean) *mean = average;
        *output = static_cast<float>(average);
    }
}

extern "C" void solve(const float* input, float* mean_out, float* var_out, int N) {
    int blocks = (N + 255) / 256;
    double* sums;
    cudaMalloc(&sums, (blocks + 1) * sizeof(double));
    double* mean = sums + blocks;
    reduce_values<false><<<blocks, 256>>>(input, sums, nullptr, N);
    finish_average<<<1, 256>>>(sums, blocks, N, mean, mean_out);
    reduce_values<true><<<blocks, 256>>>(input, sums, mean, N);
    finish_average<<<1, 256>>>(sums, blocks, N, nullptr, var_out);
    cudaDeviceSynchronize();
    cudaFree(sums);
}