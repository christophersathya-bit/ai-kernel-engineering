// Lecture 11: add one million numbers as a tree: first inside every block, then the block sums.
#include "../common/check.h"

__global__ void block_sum(const float* in, float* out, int n) {
  __shared__ float v[256];
  int t = threadIdx.x, i = blockIdx.x * 256 + t;
  v[t] = i < n ? in[i] : 0;
  __syncthreads();
  for (int s = 128; s > 0; s /= 2) {  // 256 -> 128 -> ... -> 1
    if (t < s) v[t] += v[t + s];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x] = v[0];
}

int main() {
  int n = 1000000;
  float *a = to_gpu(std::vector<float>(n, 0.1f)), *b = gpu_alloc<float>(n);
  for (int m = n; m > 1; m = (m + 255) / 256) {  // 1,000,000 -> 3907 -> 16 -> 1
    block_sum<<<(m + 255) / 256, 256>>>(a, b, m);
    CUDA(cudaGetLastError());
    std::swap(a, b);
  }
  float tree = to_cpu(a, 1)[0], one_by_one = 0;
  for (int i = 0; i < n; i++) one_by_one += 0.1f;
  printf("tree on the GPU:       %.1f\none by one on the CPU: %.1f\n(exact: 100000.0)\n", tree, one_by_one);
  return result("reduction", std::fabs(tree - 100000) < 0.1f);
}
