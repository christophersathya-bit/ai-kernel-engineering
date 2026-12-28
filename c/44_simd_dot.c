// Lecture 44: a dot product with one number, eight numbers, and 4 x 8 numbers at once.
// gcc -O3 -mavx2 -mfma 44_simd_dot.c -o dot -lm && ./dot      (Intel or AMD processor)
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#define N 4096
#define REPEAT 100000
static float a[N], b[N];

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e9 + t.tv_nsec;
}
static float add8(__m256 s) {
  float t[8];
  _mm256_storeu_ps(t, s);
  return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}
__attribute__((noinline)) static float dot1(const float* a, const float* b, int n) {
  float s = 0;
  for (int i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}
__attribute__((noinline)) static float dot8(const float* a, const float* b, int n) {
  __m256 s = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
  return add8(s);
}
// Every FMA waits for the last one. Four independent sums keep the processor busy.
__attribute__((noinline)) static float dot32(const float* a, const float* b, int n) {
  __m256 s[4];
  for (int k = 0; k < 4; k++) s[k] = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 32)
    for (int k = 0; k < 4; k++)
      s[k] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8 * k), _mm256_loadu_ps(b + i + 8 * k), s[k]);
  return add8(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
}
int main(void) {
  for (int i = 0; i < N; i++) { a[i] = (i % 7) * 0.1f; b[i] = (i % 5) * 0.2f; }
  float (*f[])(const float*, const float*, int) = {dot1, dot8, dot32};
  const char* name[] = {"1 number", "8 numbers", "4 x 8 numbers"};
  float r[3];
  for (int v = 0; v < 3; v++) {
    double best = 1e30;
    for (int k = 0; k < 5; k++) {
      volatile float keep;
      double t = now();
      for (int i = 0; i < REPEAT; i++) keep = f[v](a, b, N);
      best = fmin(best, (now() - t) / REPEAT);
      r[v] = keep;
    }
    printf("%-14s %6.0f ns   result %.3f\n", name[v], best, r[v]);
  }
  puts(fabsf(r[1] - r[0]) < 0.1f && fabsf(r[2] - r[0]) < 0.1f ? "PASS  same result" : "FAIL");
}
