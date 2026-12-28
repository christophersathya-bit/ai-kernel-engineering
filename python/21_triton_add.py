"""Lecture 21: your first Triton kernel. Add two lists.

No graphics card? Start it like this, then Triton runs the kernel on the CPU:
    TRITON_INTERPRET=1 python 21_triton_add.py
"""
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x, y, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                      # which block am I?
    idx = pid * BLOCK + tl.arange(0, BLOCK)     # all positions of this block
    mask = idx < n                              # do not read or write after the end
    a = tl.load(x + idx, mask=mask)
    b = tl.load(y + idx, mask=mask)
    tl.store(out + idx, a + b, mask=mask)


device = "cuda" if torch.cuda.is_available() else "cpu"
n = 1000
x = torch.arange(n, dtype=torch.float32, device=device)
y = torch.full((n,), 10.0, device=device)
out = torch.zeros(n, device=device)
grid = (triton.cdiv(n, 256),)                   # 1000 numbers -> 4 blocks
add_kernel[grid](x, y, out, n, BLOCK=256)
print("PASS" if torch.equal(out, x + y) else "FAIL", " Triton add, blocks:", grid[0])
