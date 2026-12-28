// Lectures 13 to 16: ReLU, GELU, softmax, layer normalization and convolution.
// Every kernel is compared with a simple version in double precision on the CPU.
#include "../common/check.h"

__global__ void relu(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = fmaxf(x[i], 0.0f);
}

__global__ void gelu(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678f));
}

// One thread per row. Subtract the maximum first, so that exp() cannot overflow.
__global__ void softmax(const float* x, float* y, int rows, int n) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* a = x + r * n;
  float m = a[0], s = 0;
  for (int j = 1; j < n; j++) m = fmaxf(m, a[j]);
  for (int j = 0; j < n; j++) s += expf(a[j] - m);
  for (int j = 0; j < n; j++) y[r * n + j] = expf(a[j] - m) / s;
}

// Welford's method: mean and variance in one pass, without large intermediate numbers.
__global__ void layernorm(const float* x, float* y, const float* g, const float* b, int rows, int n) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* a = x + r * n;
  float mean = 0, m2 = 0;
  for (int j = 0; j < n; j++) {
    float d = a[j] - mean;
    mean += d / (j + 1);
    m2 += d * (a[j] - mean);
  }
  float s = 1.0f / sqrtf(m2 / n + 1e-5f);
  for (int j = 0; j < n; j++) y[r * n + j] = g[j] * (a[j] - mean) * s + b[j];
}

__global__ void conv(const float* in, float* out, const float* k, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) return;
  float s = 0;
  for (int j = -1; j <= 1; j++)
    for (int i = -1; i <= 1; i++) s += k[(j + 1) * 3 + i + 1] * in[(y + j) * w + x + i];
  out[y * w + x] = s;
}

int main() {
  const int R = 256, N = 1024, n = R * N;
  std::vector<float> x(n), want(n);
  for (auto& v : x) v = rnd() * 200 - 100;  // up to 100: exp(100) does not fit into a float
  float *dx = to_gpu(x), *dy = gpu_alloc<float>(n);
  int bad = 0;

  relu<<<n / 256, 256>>>(dx, dy, n);
  for (int i = 0; i < n; i++) want[i] = x[i] > 0 ? x[i] : 0;
  bad += result("13 ReLU", max_diff(to_cpu(dy, n), want) == 0);

  std::vector<float> sm(n);
  for (int i = 0; i < n; i++) sm[i] = x[i] / 20;
  float* ds = to_gpu(sm);
  gelu<<<n / 256, 256>>>(ds, dy, n);
  for (int i = 0; i < n; i++) want[i] = float(0.5 * sm[i] * (1 + std::erf(sm[i] / std::sqrt(2.0))));
  bad += result("13 GELU", max_diff(to_cpu(dy, n), want) < 1e-5f);

  softmax<<<1, R>>>(dx, dy, R, N);
  for (int r = 0; r < R; r++) {
    double m = -1e9, s = 0;
    for (int j = 0; j < N; j++) m = std::fmax(m, x[r * N + j]);
    for (int j = 0; j < N; j++) s += std::exp(x[r * N + j] - m);
    for (int j = 0; j < N; j++) want[r * N + j] = float(std::exp(x[r * N + j] - m) / s);
  }
  bad += result("14 softmax", max_diff(to_cpu(dy, n), want) < 1e-5f);

  // Two tests: normal data, and the hard case with a large mean and a small variance.
  // Near 10,000 a float keeps only about 3 decimal places, so a small error (about 0.05) must remain.
  // The simple formula, mean(x*x) - mean(x)*mean(x), fails completely there: its variance can be negative.
  float *g = to_gpu(std::vector<float>(N, 1.0f)), *b = to_gpu(std::vector<float>(N, 0.0f));
  for (float base : {0.0f, 10000.0f}) {
    std::vector<float> y(n);
    for (int i = 0; i < n; i++) y[i] = base + rnd();
    float* dl = to_gpu(y);
    layernorm<<<1, R>>>(dl, dy, g, b, R, N);
    for (int r = 0; r < R; r++) {
      double m = 0, v = 0;
      for (int j = 0; j < N; j++) m += y[r * N + j];
      m /= N;
      for (int j = 0; j < N; j++) v += (y[r * N + j] - m) * (y[r * N + j] - m);
      for (int j = 0; j < N; j++) want[r * N + j] = float((y[r * N + j] - m) / std::sqrt(v / N + 1e-5));
    }
    float d = max_diff(to_cpu(dy, n), want);
    printf("largest error, numbers near %.0f: %g\n", base, d);
    bad += result("15 layer normalization", d < (base == 0 ? 1e-4f : 0.1f));
  }

  std::vector<float> k = {-1, 0, 1, -2, 0, 2, -1, 0, 1};  // Sobel: finds vertical edges
  float* dk = to_gpu(k);
  std::vector<float> zero(n, 0.0f);
  CUDA(cudaMemcpy(dy, zero.data(), n * 4, cudaMemcpyHostToDevice));
  conv<<<dim3(N / 16, R / 16), dim3(16, 16)>>>(ds, dy, dk, N, R);
  for (int r = 0; r < R; r++)
    for (int c = 0; c < N; c++) {
      double s = 0;
      if (r > 0 && c > 0 && r < R - 1 && c < N - 1)
        for (int j = -1; j <= 1; j++)
          for (int i = -1; i <= 1; i++) s += k[(j + 1) * 3 + i + 1] * sm[(r + j) * N + c + i];
      want[r * N + c] = float(s);
    }
  bad += result("16 convolution", max_diff(to_cpu(dy, n), want) < 1e-4f);
  return bad;
}
