// Lecture 29: the CUDA version of the same operator (float only).
#include <torch/extension.h>
__global__ void square_kernel(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i] * a[i];
}
torch::Tensor fast_square_cuda(torch::Tensor x) {
  auto in = x.contiguous();
  auto out = torch::empty_like(in);
  int n = in.numel();
  square_kernel<<<(n + 255) / 256, 256>>>(in.data_ptr<float>(), out.data_ptr<float>(), n);
  return out;
}
TORCH_LIBRARY_IMPL(my_ops, CUDA, m) { m.impl("fast_square", &fast_square_cuda); }
