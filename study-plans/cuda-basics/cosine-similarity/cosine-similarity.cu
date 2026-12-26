#include <cuda_runtime.h>
#include <math.h>

__global__ void cosine_partials_kernel(const float* A, const float* B, double* scratch, int N) {
    __shared__ double sdot[256];
    __shared__ double sa[256];
    __shared__ double sb[256];

    int tid = threadIdx.x;
    double d = 0.0f, a2 = 0.0f, b2 = 0.0f;

    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += blockDim.x * gridDim.x) {
        double a = A[i], b = B[i];
        d += a * b;
        a2 += a * a;
        b2 += b * b;
    }
    sdot[tid] = d; sa[tid] = a2; sb[tid] = b2;
    __syncthreads();

    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            sdot[tid] += sdot[tid + st];
            sa[tid]   += sa[tid + st];
            sb[tid]   += sb[tid + st];
        }
        __syncthreads();
    }

    if (tid == 0) {
        scratch[3 * blockIdx.x] = sdot[0];
        scratch[3 * blockIdx.x + 1] = sa[0];
        scratch[3 * blockIdx.x + 2] = sb[0];
    }
}

__global__ void cosine_finalize_kernel(const double* scratch, float* result, int blocks) {
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (int k = 0; k < blocks; ++k) {
        dot += scratch[3 * k];
        aa += scratch[3 * k + 1];
        bb += scratch[3 * k + 2];
    }
    *result = static_cast<float>(dot / (sqrt(aa) * sqrt(bb)));
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    double* scratch;
    cudaMalloc(&scratch, 3 * blocks * sizeof(double));
    cosine_partials_kernel<<<blocks, threads>>>(A, B, scratch, N);
    cosine_finalize_kernel<<<1, 1>>>(scratch, result, blocks);
    cudaDeviceSynchronize();
    cudaFree(scratch);
}