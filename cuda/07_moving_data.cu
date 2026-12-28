// Lecture 7: the way to the GPU often takes longer than the work.
#include "../common/check.h"

__global__ void square(const float* a, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] * a[i];
}

int main() {
  int n = 25000000;  // 100 MB
  size_t bytes = n * sizeof(float);
  std::vector<float> normal(n, 3.0f);
  float* pinned;
  CUDA(cudaMallocHost(&pinned, bytes));  // memory that the GPU can read directly
  for (int i = 0; i < n; i++) pinned[i] = 3.0f;
  float *a = gpu_alloc<float>(n), *c = gpu_alloc<float>(n);

  double t1 = best_ms([&] { CUDA(cudaMemcpy(a, normal.data(), bytes, cudaMemcpyHostToDevice)); }, 5);
  double t2 = best_ms([&] { CUDA(cudaMemcpy(a, pinned, bytes, cudaMemcpyHostToDevice)); }, 5);
  double t3 = best_ms([&] { square<<<(n + 255) / 256, 256>>>(a, c, n); });
  printf("copy 100 MB, normal memory: %.2f ms (%.1f GB/s)\n", t1, bytes / t1 / 1e6);
  printf("copy 100 MB, pinned memory: %.2f ms (%.1f GB/s)\n", t2, bytes / t2 / 1e6);
  printf("kernel:                     %.2f ms\n", t3);

  auto got = to_cpu(c, n);
  bool ok = true;
  for (float v : got) ok &= v == 9.0f;
  return result("moving data", ok);
}
