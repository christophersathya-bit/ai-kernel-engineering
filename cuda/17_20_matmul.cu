// Lectures 17 to 20: naive matmul, tiles, 16-bit numbers on tensor cores, and cuBLAS.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include "../common/check.h"
#define T 32

__global__ void naive(const float* A, const float* B, float* C, int n) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= n || col >= n) return;
  float sum = 0;
  for (int k = 0; k < n; k++) sum += A[row * n + k] * B[k * n + col];
  C[row * n + col] = sum;
}

// n must be a multiple of T
__global__ void tiled(const float* A, const float* B, float* C, int n) {
  __shared__ float a[T][T], b[T][T];
  int x = threadIdx.x, y = threadIdx.y;
  int col = blockIdx.x * T + x, row = blockIdx.y * T + y;
  float sum = 0;
  for (int t = 0; t < n; t += T) {
    a[y][x] = A[row * n + t + x];
    b[y][x] = B[(t + y) * n + col];
    __syncthreads();
    for (int k = 0; k < T; k++) sum += a[y][k] * b[k][x];
    __syncthreads();
  }
  C[row * n + col] = sum;
}

__global__ void to_half(const float* a, __half* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = __float2half(a[i]);
}

int main() {
  const int n = 2048;
  std::vector<float> a(n * n), b(n * n);
  for (auto& v : a) v = rnd();
  for (auto& v : b) v = rnd();
  float *A = to_gpu(a), *B = to_gpu(b), *C = gpu_alloc<float>(n * n), *D = gpu_alloc<float>(n * n);
  __half *hA = gpu_alloc<__half>(n * n), *hB = gpu_alloc<__half>(n * n), *hC = gpu_alloc<__half>(n * n);
  to_half<<<n * n / 256, 256>>>(A, hA, n * n);
  to_half<<<n * n / 256, 256>>>(B, hB, n * n);
  dim3 grid(n / T, n / T), block(T, T);
  double ops = 2.0 * n * n * n;
  auto line = [&](const char* s, double ms) { printf("%-28s %8.2f ms  %7.0f GFLOPS\n", s, ms, ops / ms / 1e6); };

  line("naive", best_ms([&] { naive<<<grid, block>>>(A, B, C, n); }, 5));
  auto c1 = to_cpu(C, n * n);
  line("tiled, shared memory", best_ms([&] { tiled<<<grid, block>>>(A, B, D, n); }, 5));
  auto c2 = to_cpu(D, n * n);

  cublasHandle_t h;
  cublasCreate(&h);
  float one = 1, zero = 0;
  // cuBLAS stores columns first. For our rows-first matrices: swap A and B.
  line("cuBLAS, 32 bits", best_ms([&] {
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, C, n); }));
  auto c3 = to_cpu(C, n * n);
  __half hone = __float2half(1.0f / n), hzero = __float2half(0);  // 1/n: the sums stay small enough for FP16
  line("cuBLAS, 16 bits (tensor cores)", best_ms([&] {
    cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &hone, hB, n, hA, n, &hzero, hC, n); }));
  auto c4 = to_cpu(hC, n * n);
  cublasDestroy(h);

  double e = 0;
  for (int r = 0; r < 20; r++) {  // check 20 values against double precision
    int i = rand() % n, j = rand() % n;
    double s = 0;
    for (int k = 0; k < n; k++) s += (double)a[i * n + k] * b[k * n + j];
    for (double v : {(double)c1[i * n + j], (double)c2[i * n + j], (double)c3[i * n + j]}) e = std::fmax(e, std::fabs(v - s) / s);
    double v = (double)__half2float(c4[i * n + j]) * n;
    if (std::fabs(v - s) / s > 0.01) e = 1;
  }
  return result("matmul, all versions", e < 1e-4);
}
