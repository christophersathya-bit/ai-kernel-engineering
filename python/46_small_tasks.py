"""Lecture 46: 1000 small tasks one by one, or together in one batch."""
import time
import torch

torch.set_num_threads(1)
small = [torch.randn(64) for _ in range(1000)]
batch = torch.stack(small)


def best_us(f):
    best = 1e9
    for _ in range(20):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best * 1e6


a, b = best_us(lambda: [x * 2 + 1 for x in small]), best_us(lambda: batch * 2 + 1)
print(f"one by one: {a:.0f} us, one batch: {b:.0f} us ({a / b:.0f}x)")
print("PASS" if torch.equal(torch.stack([x * 2 + 1 for x in small]), batch * 2 + 1) else "FAIL", " same result")
