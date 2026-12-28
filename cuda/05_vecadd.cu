// Lecture 5: add two lists with one million numbers. No loop in the kernel.
#include "../common/check.h"

__global__ void vecadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  int n = 1000000;
  std::vector<float> a(n), b(n), want(n);
  for (int i = 0; i < n; i++) { a[i] = rnd(); b[i] = rnd(); want[i] = a[i] + b[i]; }
  float *da = to_gpu(a), *db = to_gpu(b), *dc = gpu_alloc<float>(n);

  int threads = 256;
  int blocks = (n + threads - 1) / threads;  // round up: 3907 blocks
  vecadd<<<blocks, threads>>>(da, db, dc, n);
  CUDA(cudaGetLastError());

  return result("vecadd: 1,000,000 additions", max_diff(to_cpu(dc, n), want) == 0);
}
