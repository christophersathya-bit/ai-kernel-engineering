"""Lecture 24: no error message, but a big bug. This kernel has no mask and writes after the end.

Always start this one with TRITON_INTERPRET=1 (on the CPU). The extra memory is ours, so nothing breaks.
"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
import triton.language as tl


@triton.jit
def bad_add(x, y, out, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + idx, tl.load(x + idx) + tl.load(y + idx))      # BUG: no mask


n = 1000
memory = torch.full((1100,), 7.0)               # the last 100 numbers belong to somebody else
x, y = torch.ones(1100), torch.ones(1100)
bad_add[(triton.cdiv(n, 256),)](x, y, memory, BLOCK=256)
damaged = int((memory[n:] != 7).sum())
print("result correct:", bool((memory[:n] == 2).all()), "| damaged numbers after the end:", damaged)
print("PASS" if damaged == 24 else "FAIL", " the bug was found (4 x 256 - 1000 = 24)")
