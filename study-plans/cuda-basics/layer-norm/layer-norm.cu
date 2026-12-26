#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    int offset = row * N;
    double sum = 0.0;
    for (int j = 0; j < N; ++j) {
        sum += input[offset + j];
    }
    double mean = sum / N;

    double squared = 0.0;
    for (int j = 0; j < N; ++j) {
        double delta = input[offset + j] - mean;
        squared += delta * delta;
    }
    double variance = squared / N;
    double scale = 1.0 / sqrt(variance + eps);
    for (int j = 0; j < N; ++j) {
        double normalized = (input[offset + j] - mean) * scale;
        output[offset + j] = static_cast<float>(normalized * gamma[j] + beta[j]);
    }
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    layer_norm_kernel<<<(M + 255) / 256, 256>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}