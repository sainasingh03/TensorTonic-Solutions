#include <cuda_runtime.h>
#include <math.h>

__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const float* x = input + row * N;
    float* y = output + row * N;

    double local = 0.0f;
    for (int j = 0; j < N; ++j) {
        double v = x[j];
        local += v * v;
    }
    double inv = 1.0 / sqrt(local / N + eps);
    for (int j = 0; j < N; ++j) {
        y[j] = static_cast<float>(x[j] * inv * gamma[j]);
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks((M + 255) / 256);
    rms_norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps);
    cudaDeviceSynchronize();
}