// Lecture 12: one slow thread makes its whole warp wait. Sorted work repairs it.
#include "../common/check.h"

__global__ void work(const int* rounds, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = 0.5f;
  for (int k = 0; k < rounds[i]; k++) x = x * 0.999f + 0.001f;
  out[i] = x;
}

int main() {
  int n = 1 << 22;
  std::vector<int> mixed(n), sorted(n);
  for (int i = 0; i < n; i++) {
    mixed[i] = i % 32 == 0 ? 1000 : 10;       // one slow thread in every warp
    sorted[i] = i < n / 32 ? 1000 : 10;       // the same work, but slow threads together
  }
  int *m = to_gpu(mixed), *s = to_gpu(sorted);
  float* out = gpu_alloc<float>(n);
  double t1 = best_ms([&] { work<<<n / 256, 256>>>(m, out, n); });
  double t2 = best_ms([&] { work<<<n / 256, 256>>>(s, out, n); });
  printf("one slow thread per warp: %.2f ms\nsorted:                   %.2f ms  (%.1fx faster)\n", t1, t2, t1 / t2);
  return result("divergence", t2 < t1);
}
