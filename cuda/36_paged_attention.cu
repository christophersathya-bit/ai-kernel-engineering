// Lecture 36: the cache of one user lies in pages all over the memory. A page table finds it.
#include "../common/check.h"

__global__ void read_cache(const float* cache, const int* page_table, float* out, int n, int d) {
  int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n) return;
  int page = page_table[pos / 16];
  int slot = page * 16 + pos % 16;
  const float* key = cache + slot * d;
  out[pos] = key[0];
}

int main() {
  int pages = 64, d = 8, n = 40;  // 40 tokens need 3 pages
  std::vector<int> table = {51, 7, 30};
  std::vector<float> cache(pages * 16 * d, -1.0f);
  for (int pos = 0; pos < n; pos++) cache[(table[pos / 16] * 16 + pos % 16) * d] = (float)pos;
  float *dc = to_gpu(cache), *out = gpu_alloc<float>(n);
  int* dt = to_gpu(table);
  read_cache<<<1, 64>>>(dc, dt, out, n, d);
  auto got = to_cpu(out, n);
  bool ok = true;
  for (int i = 0; i < n; i++) ok &= got[i] == i;
  return result("paged cache: 40 tokens in pages 51, 7, 30", ok);
}
