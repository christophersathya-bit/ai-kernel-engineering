"""Lectures 37 to 39: number formats, int8 with one scale, and 4 bits in groups of 32."""
import torch

torch.manual_seed(0)
print("pi and the largest number in every format")
for name in ("float32", "bfloat16", "float16", "float8_e4m3fn", "float8_e5m2"):
    t = getattr(torch, name)
    print(f"  {name:14s} {torch.tensor([3.14159265]).to(t).float().item():.6f}   {torch.finfo(t).max:g}")
print("  70000 in float16 =", torch.tensor([70000.0]).to(torch.float16).item())


def quantize(t, bits, group=None):
    """group=None: one scale for everything. Otherwise one scale for every `group` numbers."""
    x = t.reshape(1, -1) if group is None else t.reshape(-1, group)
    k = 2 ** (bits - 1) - 1
    scale = x.abs().amax(1, keepdim=True) / k
    return (torch.round(x / scale).clamp(-k, k) * scale).reshape(t.shape)


def error(a, b):
    return ((a - b).norm() / b.norm()).item() * 100


A, B = torch.randn(512, 512), torch.randn(512, 512)
e = error(quantize(A, 8) @ quantize(B, 8), A @ B)
print(f"int8 matmul: {e:.1f} % difference")

W = torch.randn(1000, 1000) * 0.1
W[3, 5] = 10                                    # one extreme value
print(f"one extreme value: {error(quantize(W, 8), W):.0f} % error, with one scale per row {error(quantize(W, 8, 1000), W):.0f} %")

W = torch.randn(4096, 4096) * 0.05
e32, e4096 = error(quantize(W, 4, 32), W), error(quantize(W, 4, 4096), W)
print(f"4 bits: {e32:.0f} % error with groups of 32, {e4096:.0f} % with groups of 4096")
low, high = 15, 4
byte = low + high * 16
print(f"pack {low} and {high}: {byte}, unpack: {byte & 15} and {byte >> 4}")
print("PASS" if e < 3 and e32 < e4096 and (byte & 15, byte >> 4) == (low, high) else "FAIL", " low precision")
