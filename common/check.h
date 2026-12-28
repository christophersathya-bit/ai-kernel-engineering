// Small helpers for all CUDA examples: error checks, a timer, and a PASS / FAIL line.
#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA(call)                                                          \
  do {                                                                      \
    cudaError_t e = (call);                                                 \
    if (e != cudaSuccess) {                                                 \
      printf("CUDA error, line %d: %s\n", __LINE__, cudaGetErrorString(e)); \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

inline double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Run f() several times and return the best time. Waits for the GPU before and after (see lecture 8).
template <class F>
double best_ms(F f, int runs = 20) {
  f();  // warm up
  double best = 1e30;
  for (int r = 0; r < runs; r++) {
    CUDA(cudaDeviceSynchronize());
    double t = now_ms();
    f();
    CUDA(cudaDeviceSynchronize());
    best = std::fmin(best, now_ms() - t);
  }
  return best;
}

template <class T>
T* to_gpu(const std::vector<T>& v) {
  T* p;
  CUDA(cudaMalloc(&p, v.size() * sizeof(T)));
  CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template <class T>
T* gpu_alloc(size_t n) {
  T* p;
  CUDA(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
template <class T>
std::vector<T> to_cpu(const T* p, size_t n) {
  std::vector<T> v(n);
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

inline float rnd() { return rand() / (float)RAND_MAX; }

inline float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0;
  for (size_t i = 0; i < a.size(); i++) {
    float d = std::fabs(a[i] - b[i]);
    if (!(d <= m)) m = d;  // also catches NaN
  }
  return m;
}

inline int result(const char* name, bool ok) {
  printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  return ok ? 0 : 1;
}
