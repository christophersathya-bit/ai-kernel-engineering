// Lecture 41. See the README in this folder for the commands.
#include <cuda_runtime.h>
__global__ void square(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i] * a[i];
}
int main() {
  int n = 1000000;
  float *a, *b;
  cudaMalloc(&a, n * sizeof(float));
  cudaMalloc(&b, n * sizeof(float));
  square<<<(n + 255) / 256, 256>>>(a, b, n);
  cudaDeviceSynchronize();
  cudaFree(a); cudaFree(b);
}
