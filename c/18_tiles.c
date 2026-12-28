// Lecture 18: the same matmul in three loop orders.
// gcc -O3 -march=native -ffast-math 18_tiles.c -o tiles -lm && ./tiles
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define N 1024
static float A[N * N], B[N * N], C[N * N], REF[N * N];

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static void simple(void) {  // jumps through B: almost every load misses the cache
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      float s = 0;
      for (int k = 0; k < N; k++) s += A[i * N + k] * B[k * N + j];
      C[i * N + j] = s;
    }
}
static void reordered(void) {  // walks along rows
  memset(C, 0, sizeof C);
  for (int i = 0; i < N; i++)
    for (int k = 0; k < N; k++)
      for (int j = 0; j < N; j++) C[i * N + j] += A[i * N + k] * B[k * N + j];
}
static void tiled(void) {  // works on small squares that fit into the cache
  enum { T = 64 };
  memset(C, 0, sizeof C);
  for (int ii = 0; ii < N; ii += T)
    for (int kk = 0; kk < N; kk += T)
      for (int jj = 0; jj < N; jj += T)
        for (int i = ii; i < ii + T; i++)
          for (int k = kk; k < kk + T; k++) {
            float a = A[i * N + k];
            for (int j = jj; j < jj + T; j++) C[i * N + j] += a * B[k * N + j];
          }
}
int main(void) {
  for (int i = 0; i < N * N; i++) { A[i] = rand() / (float)RAND_MAX; B[i] = rand() / (float)RAND_MAX; }
  void (*f[])(void) = {simple, reordered, tiled};
  const char* name[] = {"simple", "reordered", "tiled"};
  float worst = 0;
  for (int v = 0; v < 3; v++) {
    double best = 1e30;
    for (int r = 0; r < 3; r++) { double t = now(); f[v](); best = fmin(best, now() - t); }
    if (v == 0) memcpy(REF, C, sizeof C);
    for (int i = 0; i < N * N; i++) worst = fmaxf(worst, fabsf(C[i] - REF[i]) / REF[i]);
    printf("%-10s %7.0f ms\n", name[v], best);
  }
  puts(worst < 1e-4 ? "PASS  same result" : "FAIL");
}
