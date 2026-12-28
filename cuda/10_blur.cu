// Lecture 10: a blur over 17 numbers, directly from global memory and through shared memory.
#include "../common/check.h"

__global__ void blur_direct(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float sum = 0;
  for (int j = i - 8; j <= i + 8; j++) sum += (j >= 0 && j < n) ? in[j] : 0;
  out[i] = sum / 17;
}

__global__ void blur_shared(const float* in, float* out, int n) {
  __shared__ float s[256 + 16];
  int t = threadIdx.x, start = blockIdx.x * 256 - 8;
  for (int k = t; k < 272; k += 256) {  // load every number once
    int g = start + k;
    s[k] = (g >= 0 && g < n) ? in[g] : 0;
  }
  __syncthreads();
  float sum = 0;
  for (int j = 0; j < 17; j++) sum += s[t + j];
  if (blockIdx.x * 256 + t < n) out[blockIdx.x * 256 + t] = sum / 17;
}

int main() {
  int n = 1 << 24;
  std::vector<float> x(n);
  for (auto& v : x) v = rnd();
  float *in = to_gpu(x), *a = gpu_alloc<float>(n), *b = gpu_alloc<float>(n);
  double t1 = best_ms([&] { blur_direct<<<n / 256, 256>>>(in, a, n); });
  double t2 = best_ms([&] { blur_shared<<<n / 256, 256>>>(in, b, n); });
  printf("global memory: %.2f ms\nshared memory: %.2f ms\n", t1, t2);
  return result("blur", max_diff(to_cpu(a, n), to_cpu(b, n)) == 0);
}
