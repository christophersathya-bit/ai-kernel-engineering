// Lecture 46: many tiny kernels. Wait after each one, launch without waiting, or record a CUDA Graph.
#include "../common/check.h"

__global__ void step(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] * 0.5f + 1.0f;
}

int main() {
  const int n = 1024, K = 100;
  float* a = to_gpu(std::vector<float>(n, 0.0f));
  cudaStream_t s;
  CUDA(cudaStreamCreate(&s));

  double t1 = best_ms([&] {
    for (int k = 0; k < K; k++) { step<<<4, 256, 0, s>>>(a, n); CUDA(cudaStreamSynchronize(s)); } });
  double t2 = best_ms([&] {
    for (int k = 0; k < K; k++) step<<<4, 256, 0, s>>>(a, n);
    CUDA(cudaStreamSynchronize(s)); });

  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  for (int k = 0; k < K; k++) step<<<4, 256, 0, s>>>(a, n);  // recorded, not started
  CUDA(cudaStreamEndCapture(s, &graph));
  CUDA(cudaGraphInstantiate(&exec, graph, 0));
  double t3 = best_ms([&] { CUDA(cudaGraphLaunch(exec, s)); CUDA(cudaStreamSynchronize(s)); });

  printf("time per kernel (100 kernels)\n");
  printf("wait after every kernel: %6.2f us\n", t1 * 1000 / K);
  printf("wait only at the end:    %6.2f us\n", t2 * 1000 / K);
  printf("CUDA Graph:              %6.2f us\n", t3 * 1000 / K);
  auto got = to_cpu(a, n);
  bool ok = true;
  for (float v : got) ok &= std::fabs(v - 2) < 1e-6f;  // x = x / 2 + 1 ends at 2
  return result("streams and graphs", ok);
}
