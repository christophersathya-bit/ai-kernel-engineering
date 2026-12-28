"""Lecture 25: measure first. The matmul looks expensive, but the data preparation is the problem."""
import torch
from torch.profiler import ProfilerActivity, profile, record_function

torch.set_num_threads(1)
torch.manual_seed(0)
W = torch.randn(1024, 1024)
raw = torch.randint(0, 255, (1024, 1024), dtype=torch.uint8)


def prepare_slow(raw):
    rows = []
    for r in raw:                               # one row at a time: thousands of tiny kernels
        r = r.float()
        rows.append((r - r.mean()) / r.std())
    return torch.stack(rows)


def prepare_fast(raw):
    x = raw.float()                             # all rows together
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)


def step(prepare):
    with record_function("prepare data"):
        x = prepare(raw)
    with record_function("matmul"):
        y = x @ W
    with record_function("softmax"):
        return torch.softmax(y, 1)


for name, prepare in (("slow", prepare_slow), ("fixed", prepare_fast)):
    step(prepare)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(10):
            step(prepare)
    t = {e.key: e.cpu_time_total / 10 / 1000 for e in prof.key_averages()}
    print(name, {k: f"{t[k]:.1f} ms" for k in ("prepare data", "matmul", "softmax")})
diff = (prepare_slow(raw) - prepare_fast(raw)).abs().max().item()
print("PASS" if diff < 1e-5 else "FAIL", " both versions give the same result")
