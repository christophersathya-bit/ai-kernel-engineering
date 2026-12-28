// Lecture 28: mean and variance of every column. Three versions, the same maths.
// gcc -O3 -march=native -ffast-math 28_memory_bottleneck.c -o memory -lm && ./memory      (needs 256 MB)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define N 8192
#define X(i, j) x[(long)(i) * N + (j)]
static float *x, m[N], v[N], ref[N];

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static void down_the_columns(void) {
  for (int j = 0; j < N; j++) {
    float s = 0;
    for (int i = 0; i < N; i++) s += X(i, j);
    m[j] = s / N;
  }
  for (int j = 0; j < N; j++) {
    float s = 0;
    for (int i = 0; i < N; i++) s += (X(i, j) - m[j]) * (X(i, j) - m[j]);
    v[j] = s / N;
  }
}
static void along_the_rows(void) {
  for (int j = 0; j < N; j++) m[j] = v[j] = 0;
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) m[j] += X(i, j);
  for (int j = 0; j < N; j++) m[j] /= N;
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) v[j] += (X(i, j) - m[j]) * (X(i, j) - m[j]);
  for (int j = 0; j < N; j++) v[j] /= N;
}
static void one_pass(void) {  // Welford: read the data only once
  for (int j = 0; j < N; j++) m[j] = v[j] = 0;
  for (int i = 0; i < N; i++) {
    float k = 1.0f / (i + 1);
    for (int j = 0; j < N; j++) {
      float a = X(i, j), d = a - m[j];
      m[j] += d * k;
      v[j] += d * (a - m[j]);
    }
  }
  for (int j = 0; j < N; j++) v[j] /= N;
}
int main(void) {
  x = malloc(4L * N * N);
  for (long i = 0; i < (long)N * N; i++) x[i] = rand() / (float)RAND_MAX;
  void (*f[])(void) = {down_the_columns, along_the_rows, one_pass};
  const char* name[] = {"down the columns", "along the rows", "one pass"};
  float worst = 0;
  for (int k = 0; k < 3; k++) {
    double best = 1e30;
    for (int r = 0; r < 3; r++) { double t = now(); f[k](); best = fmin(best, now() - t); }
    for (int j = 0; j < N; j++) { if (!k) ref[j] = v[j]; worst = fmaxf(worst, fabsf(v[j] - ref[j])); }
    printf("%-17s %6.0f ms\n", name[k], best);
  }
  puts(worst < 1e-4 ? "PASS  same result" : "FAIL");
}
