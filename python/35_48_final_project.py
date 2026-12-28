"""Lectures 35 and 48: make a slow language model fast, step by step. The text must never change.

The model is small and its weights are random: only the speed counts here.
"""
import math
import time
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(0)
D, LAYERS, HEADS, TOKENS = 256, 4, 4, 400
W = [[torch.randn(D, D) / math.sqrt(D) for _ in range(5)] for _ in range(LAYERS)]
EMB = torch.randn(1000, D)


# Step 0: every operation is its own small kernel
def norm_slow(x):
    m = x.mean(-1, keepdim=True)
    v = ((x - m) ** 2).mean(-1, keepdim=True)
    return (x - m) / torch.sqrt(v + 1e-5)


def attention_slow(q, k, v):
    n = q.shape[-2]
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -float("inf"))
    e = (s - s.max(-1, keepdim=True).values).exp()
    return (e / e.sum(-1, keepdim=True)) @ v


# Step 1: fused kernels
def norm_fused(x):
    return F.layer_norm(x, (D,))


def attention_fused(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=q.shape[-2] > 1)


def layer(x, w, attention, norm, cache=None, pos=0):
    b = x.shape[0]
    q, k, v = [(x @ w[i]).view(b, -1, HEADS, D // HEADS).transpose(1, 2) for i in range(3)]
    if cache is not None:                       # Step 2: keep old keys and values
        n = k.shape[2]
        cache[0][:, :, pos:pos + n] = k
        cache[1][:, :, pos:pos + n] = v
        k, v = cache[0][:, :, :pos + n], cache[1][:, :, :pos + n]
    y = attention(q, k, v).transpose(1, 2).reshape(b, -1, D)
    x = x + y @ w[3]
    return norm(x + torch.tanh(x @ w[4]))


def generate(attention, norm, use_cache, users=1):
    ids = torch.arange(1, users + 1)[:, None]
    caches = [[torch.empty(users, HEADS, TOKENS + 1, D // HEADS) for _ in range(2)] if use_cache else None
              for _ in range(LAYERS)]
    start = time.perf_counter()
    for t in range(TOKENS):
        h = EMB[ids[:, -1:]] if use_cache else EMB[ids]           # one new token, or everything again
        for l in range(LAYERS):
            h = layer(h, W[l], attention, norm, caches[l], t)
        ids = torch.cat([ids, (h[:, -1] @ EMB.T).argmax(-1, keepdim=True)], 1)
    return ids, time.perf_counter() - start


reference = None
for name, *options in (("0 start", attention_slow, norm_slow, False),
                       ("1 fused kernels", attention_fused, norm_fused, False),
                       ("2 + KV cache", attention_fused, norm_fused, True),
                       ("3 + 32 users", attention_fused, norm_fused, True, 32)):
    ids, seconds = min((generate(*options) for _ in range(2)), key=lambda r: r[1])
    if reference is None:
        reference = ids
    same = torch.equal(ids[0], reference[0])
    print("PASS" if same else "FAIL", f" {name:16s} {TOKENS * ids.shape[0] / seconds:7.0f} tokens per second, same text: {same}")
