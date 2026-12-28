"""Lecture 23: matmul with block sizes that you can change.   TRITON_INTERPRET=1 runs it without a GPU.

On a real GPU, let Triton try several block sizes and keep the fastest:
    @triton.autotune(configs=[triton.Config({"BM": 64, "BN": 64, "BK": 32}),
                              triton.Config({"BM": 128, "BN": 128, "BK": 64})], key=["M", "N", "K"])
"""
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    pa = A + m[:, None] * K + k[None, :]
    pb = B + k[:, None] * N + n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for t in range(0, tl.cdiv(K, BK)):
        a = tl.load(pa, mask=(m[:, None] < M) & (k[None, :] < K - t * BK), other=0.0)
        b = tl.load(pb, mask=(n[None, :] < N) & (k[:, None] < K - t * BK), other=0.0)
        acc = tl.dot(a, b, acc)
        pa += BK
        pb += BK * N
    pc = C + m[:, None] * N + n[None, :]
    tl.store(pc, acc, mask=(m[:, None] < M) & (n[None, :] < N))


device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
M, N, K = 60, 70, 50                            # not multiples of the block size: the masks must work
A, B = torch.rand(M, K, device=device), torch.rand(K, N, device=device)
C = torch.zeros(M, N, device=device)
matmul_kernel[(triton.cdiv(M, 32), triton.cdiv(N, 32))](A, B, C, M, N, K, BM=32, BN=32, BK=16)
diff = (C - A @ B).abs().max().item()
print("PASS" if diff < 1e-4 else "FAIL", f" Triton matmul, largest difference {diff:.1e}")
