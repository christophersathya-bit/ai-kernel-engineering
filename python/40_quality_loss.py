"""Lecture 40: train a very small language model, then remove bits and measure the damage (perplexity).

Usage: python 40_quality_loss.py any_large_text_file.txt      (takes a few minutes on a CPU)
"""
import copy
import math
import re
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
text = re.sub(r"\s+", " ", open(sys.argv[1], errors="ignore").read())
chars = sorted(set(text))
code = {c: i for i, c in enumerate(chars)}
data = torch.tensor([code[c] for c in text])
cut = int(len(data) * 0.9)
train, test = data[:cut], data[cut:]
CONTEXT, WIDTH = 64, 128


class Layer(nn.Module):
    def __init__(self, d=WIDTH, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        x = x + self.out(y)
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.place = nn.Embedding(len(chars), WIDTH), nn.Parameter(torch.zeros(CONTEXT, WIDTH))
        self.layers = nn.Sequential(*[Layer() for _ in range(3)])
        self.norm, self.last = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, len(chars))

    def forward(self, x):
        return self.last(self.norm(self.layers(self.token(x) + self.place[: x.shape[1]])))


def perplexity(model):
    x = test[: len(test) // (CONTEXT + 1) * (CONTEXT + 1)].view(-1, CONTEXT + 1)[:600]
    with torch.no_grad():
        return math.exp(F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()))


def quantize(w, bits, group=32):
    k = 2 ** (bits - 1) - 1
    g = w.reshape(-1, group)
    scale = g.abs().amax(1, keepdim=True) / k
    return (torch.round(g / scale).clamp(-k, k) * scale).reshape(w.shape)


model = Model()
print(f"{len(data)} characters, {sum(p.numel() for p in model.parameters())} parameters")
opt = torch.optim.AdamW(model.parameters(), 1e-3)
for step in range(int(sys.argv[2]) if len(sys.argv) > 2 else 3000):
    at = torch.randint(0, len(train) - CONTEXT - 1, (16,))
    x = torch.stack([train[j : j + CONTEXT] for j in at])
    y = torch.stack([train[j + 1 : j + CONTEXT + 1] for j in at])
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        print(f"step {step}, loss {loss.item():.2f}")

print(f"32 bits: perplexity {perplexity(model):.2f}")
for bits in (8, 4, 3, 2):
    small = copy.deepcopy(model)
    for name, part in small.named_modules():
        if isinstance(part, nn.Linear) and name != "last":
            part.weight.data = quantize(part.weight.data, bits)
    print(f"{bits:2d} bits: perplexity {perplexity(small):.2f}")
