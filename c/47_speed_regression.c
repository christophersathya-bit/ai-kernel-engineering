// Lecture 47: one missing letter (0.1 instead of 0.1f). Measure many times and take the median.
// gcc -O3 -march=native 47_speed_regression.c -o speed -lm && ./speed
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define N 65536
#define RUNS 200
static float x[N], y[N];

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}
__attribute__((noinline)) static void good(const float* x, float* y, int n) {
  for (int i = 0; i < n; i++) y[i] = 0.1f * x[i] + 0.3f;
}
__attribute__((noinline)) static void slow(const float* x, float* y, int n) {
  for (int i = 0; i < n; i++) y[i] = 0.1 * x[i] + 0.3;  // double precision, and two conversions
}
static int order(const void* p, const void* q) {
  double d = *(const double*)p - *(const double*)q;
  return d < 0 ? -1 : d > 0;
}
static double median(void (*f)(const float*, float*, int)) {
  double t[RUNS];
  for (int r = 0; r < RUNS; r++) { double s = now(); f(x, y, N); t[r] = now() - s; }
  qsort(t, RUNS, sizeof(double), order);
  printf("best %5.1f  median %5.1f  slowest %5.1f us\n", t[0], t[RUNS / 2], t[RUNS - 1]);
  return t[RUNS / 2];
}
int main(void) {
  for (int i = 0; i < N; i++) x[i] = i * 0.001f;
  good(x, y, N);
  printf("0.1f: "); double old_time = median(good);
  printf("0.1 : "); double new_time = median(slow);
  puts(new_time > 1.2 * old_time ? "PASS  the guard found the slow version" : "The guard found nothing");
}
