// Lecture 9: the same additions in two orders. Neighbours in memory are fast, jumps are slow.
#include "../common/check.h"

// Every thread adds N numbers. stride_in is the jump inside one thread, stride_th between threads.
__global__ void add_up(const float* x, float* out, int n, int stride_in, int stride_th) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  float s = 0;
  for (int i = 0; i < n; i++) s += x[(size_t)t * stride_th + (size_t)i * stride_in];
  out[t] = s;
}

int main() {
  int n = 8192;
  float *x = to_gpu(std::vector<float>((size_t)n * n, 1.0f)), *out = gpu_alloc<float>(n);
  // Threads of one warp read neighbours at the same moment: good on a GPU
  double fast = best_ms([&] { add_up<<<n / 256, 256>>>(x, out, n, n, 1); }, 5);
  // Every thread walks along its own row: 32 different places in memory at the same moment
  double slow = best_ms([&] { add_up<<<n / 256, 256>>>(x, out, n, 1, n); }, 5);
  printf("threads side by side:   %.2f ms\n", fast);
  printf("threads far apart:      %.2f ms  (%.1fx)\n", slow, slow / fast);
  auto got = to_cpu(out, n);
  bool ok = true;
  for (float v : got) ok &= v == n;
  return result("memory order", ok);
}
