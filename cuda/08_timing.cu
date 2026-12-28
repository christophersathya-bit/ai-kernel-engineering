// Lecture 8: a launch returns at once. Without waiting, you only measure the launch.
#include "../common/check.h"

__global__ void work(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  for (int k = 0; k < 200; k++) x = x * 0.999f + 0.001f;
  a[i] = x;
}

int main() {
  int n = 1 << 24, blocks = n / 256;
  float* a = to_gpu(std::vector<float>(n, 0.5f));
  work<<<blocks, 256>>>(a, n);  // warm up
  CUDA(cudaDeviceSynchronize());

  double t0 = now_ms();
  work<<<blocks, 256>>>(a, n);
  double wrong = now_ms() - t0;  // the GPU is still working!
  CUDA(cudaDeviceSynchronize());

  t0 = now_ms();
  work<<<blocks, 256>>>(a, n);
  CUDA(cudaDeviceSynchronize());
  double right = now_ms() - t0;

  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  CUDA(cudaEventRecord(start));
  work<<<blocks, 256>>>(a, n);
  CUDA(cudaEventRecord(stop));
  CUDA(cudaEventSynchronize(stop));
  float events;
  CUDA(cudaEventElapsedTime(&events, start, stop));

  printf("without waiting:  %.3f ms  (wrong)\n", wrong);
  printf("with waiting:     %.3f ms\n", right);
  printf("with CUDA events: %.3f ms\n", events);
  return result("timing", wrong < right && events > 0);
}
