"""Lectures 33 and 34: attention from scratch, and the FlashAttention idea (one block at a time)."""
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)


def attention(q, k, v):
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])     # every token looks at every token
    return torch.softmax(scores, -1) @ v


def flash(q, k, v, B=256):
    """Same result, but the full grid of scores never exists. Only a B x B block does."""
    n, d = q.shape[-2:]
    rows = []
    for i in range(0, n, B):
        qi = q[..., i:i + B, :]
        m = torch.full(qi.shape[:-1] + (1,), -float("inf"))       # largest score so far
        total = torch.zeros_like(m)                               # sum of exp() so far
        out = torch.zeros_like(qi)                                # weighted sum so far
        for j in range(0, n, B):
            s = qi @ k[..., j:j + B, :].transpose(-1, -2) / math.sqrt(d)
            new_m = torch.maximum(m, s.max(-1, keepdim=True).values)
            repair = torch.exp(m - new_m)                         # a new maximum rescales the old sums
            p = torch.exp(s - new_m)
            total = repair * total + p.sum(-1, keepdim=True)
            out = repair * out + p @ v[..., j:j + B, :]
            m = new_m
        rows.append(out / total)
    return torch.cat(rows, -2)


# three words by hand
Q = K = torch.tensor([[1.0, 0], [0, 1], [1, 1]])
V = torch.tensor([[1.0, 0], [0, 1], [2, 2]])
print("scores:\n", Q @ K.T / math.sqrt(2), "\nresult:\n", attention(Q, K, V))

q, k, v = (torch.randn(1, 8, 1024, 64) for _ in range(3))
ref = F.scaled_dot_product_attention(q, k, v)
for name, f in (("attention", attention), ("flash", flash)):
    d = (f(q, k, v) - ref).abs().max().item()
    print("PASS" if d < 1e-5 else "FAIL", f" {name}, difference to PyTorch {d:.1e}")
for n in (4096, 32768):
    print(f"{n} tokens: full grid {n * n * 2 / 1e6:.0f} MB per head in 16 bits")
