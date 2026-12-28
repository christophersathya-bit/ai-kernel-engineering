// Lecture 38: a matrix-vector product with 8-bit whole numbers.
// Lecture 39: two 4-bit weights in one byte, one scale for every 32 weights.
#include <cstdint>
#include "../common/check.h"

__global__ void dot8(const int8_t* w, const int8_t* x, float* y, float sw, float sx, int rows, int n) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  int32_t sum = 0;  // a 32-bit sum: 8 bits would overflow at once
  for (int j = 0; j < n; j++) sum += w[r * n + j] * x[j];
  y[r] = sum * sw * sx;
}

__global__ void dequant(const uint8_t* q, const float* scale, float* w, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint8_t two = q[i / 2];
  int v = (i % 2 == 0) ? (two & 15) : (two >> 4);
  w[i] = (v - 8) * scale[i / 32];
}

int main() {
  const int R = 256, N = 4096;
  std::vector<float> w(R * N), x(N);
  float mw = 0, mx = 0;
  for (auto& v : w) { v = rnd() * 2 - 1; mw = std::fmax(mw, std::fabs(v)); }
  for (auto& v : x) { v = rnd(); mx = std::fmax(mx, std::fabs(v)); }
  float sw = mw / 127, sx = mx / 127;
  std::vector<int8_t> qw(R * N), qx(N);
  for (int i = 0; i < R * N; i++) qw[i] = (int8_t)std::lround(w[i] / sw);
  for (int i = 0; i < N; i++) qx[i] = (int8_t)std::lround(x[i] / sx);
  float* y = gpu_alloc<float>(R);
  dot8<<<1, R>>>(to_gpu(qw), to_gpu(qx), y, sw, sx, R, N);
  auto got = to_cpu(y, R);
  double err = 0, size = 0;
  for (int r = 0; r < R; r++) {
    double s = 0;
    for (int j = 0; j < N; j++) s += (double)w[r * N + j] * x[j];
    err += (got[r] - s) * (got[r] - s);
    size += s * s;
  }
  double rel = std::sqrt(err / size);
  printf("int8 error: %.2f %%\n", rel * 100);
  int bad = result("38 int8 matrix x vector", rel < 0.03);

  const int M = 1 << 16;
  std::vector<uint8_t> q(M / 2);
  std::vector<float> scale(M / 32), want(M);
  for (int g = 0; g < M / 32; g++) {
    float m = 0;
    for (int i = g * 32; i < g * 32 + 32; i++) m = std::fmax(m, std::fabs(w[i]));
    scale[g] = m / 7;
    for (int i = g * 32; i < g * 32 + 32; i++) {
      int v = (int)std::lround(w[i] / scale[g]) + 8;  // 1 ... 15
      q[i / 2] |= i % 2 ? v << 4 : v;                 // first number at the bottom, second at the top
      want[i] = (v - 8) * scale[g];
    }
  }
  float* out = gpu_alloc<float>(M);
  dequant<<<M / 256, 256>>>(to_gpu(q), to_gpu(scale), out, M);
  return bad + result("39 unpack 4-bit weights", max_diff(to_cpu(out, M), want) == 0);
}
