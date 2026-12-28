// Lecture 43: the kernel of 41_square.cu, ported to AMD. Five lines changed.
#include <hip/hip_runtime.h>
__global__ void square(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i] * a[i];
}
int main() {
  int n = 1000000;
  float *a, *b;
  hipMalloc(&a, n * sizeof(float));
  hipMalloc(&b, n * sizeof(float));
  square<<<(n + 255) / 256, 256>>>(a, b, n);
  hipDeviceSynchronize();
  hipFree(a); hipFree(b);
}
