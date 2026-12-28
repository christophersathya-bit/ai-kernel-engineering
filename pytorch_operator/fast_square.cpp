// Lecture 29: our own operator for PyTorch, CPU version.
#include <torch/extension.h>

torch::Tensor fast_square(torch::Tensor x) {
  auto in = x.contiguous();
  auto out = torch::empty_like(in);
  AT_DISPATCH_FLOATING_TYPES(in.scalar_type(), "fast_square", [&] {
    const scalar_t* a = in.data_ptr<scalar_t>();
    scalar_t* b = out.data_ptr<scalar_t>();
    for (int64_t i = 0; i < in.numel(); i++) b[i] = a[i] * a[i];
  });
  return out;
}

TORCH_LIBRARY(my_ops, m) {
  m.def("fast_square(Tensor x) -> Tensor");
}
TORCH_LIBRARY_IMPL(my_ops, CPU, m) {
  m.impl("fast_square", &fast_square);
}
