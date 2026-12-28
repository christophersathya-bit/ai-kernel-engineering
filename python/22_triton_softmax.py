"""Lecture 22: five steps of softmax in one kernel.   TRITON_INTERPRET=1 runs it without a GPU."""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x, out, stride, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)                      # one block per row
    idx = tl.arange(0, BLOCK)
    mask = idx < n
    a = tl.load(x + row * stride + idx, mask=mask, other=-float("inf"))
    a = a - tl.max(a, axis=0)                   # no overflow in exp()
    e = tl.exp(a)
    tl.store(out + row * stride + idx, e / tl.sum(e, axis=0), mask=mask)


device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
rows, n = 16, 1000
x = torch.randn(rows, n, device=device) * 5
out = torch.zeros_like(x)
softmax_kernel[(rows,)](x, out, n, n, BLOCK=triton.next_power_of_2(n))
diff = (out - torch.softmax(x, 1)).abs().max().item()
print("PASS" if diff < 1e-6 else "FAIL", f" Triton softmax, largest difference {diff:.1e}")
