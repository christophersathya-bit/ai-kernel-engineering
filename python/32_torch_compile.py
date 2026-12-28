"""Lecture 32: one line joins many small kernels. Needs a C++ compiler on the CPU."""
import time
import torch

torch.set_num_threads(1)


def f(x):
    y = x * 2 + 1
    y = torch.tanh(y)
    y = y * y + x
    return torch.sqrt(torch.abs(y) + 1)


g = torch.compile(f)                            # the one line
x = torch.randn(4096, 4096)
t = time.time()
g(x)
print(f"first call, with compiling: {time.time() - t:.1f} s")


def best_ms(h):
    best = 1e9
    for _ in range(10):
        t = time.perf_counter()
        h(x)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


print(f"normal: {best_ms(f):.0f} ms, compiled: {best_ms(g):.0f} ms")
print("PASS" if torch.allclose(f(x), g(x), atol=1e-5) else "FAIL", " same result")
