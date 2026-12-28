"""Lecture 45: four workers add their gradients. Runs on the CPU (gloo). On GPUs, use "nccl"."""
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, n):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    dist.init_process_group("gloo", rank=rank, world_size=n)
    x = torch.tensor([1.0, 2, 3, 4]) * (rank + 1)
    before = x.tolist()
    dist.all_reduce(x)                          # now everybody has the sum of everybody
    ok = x.tolist() == [10, 20, 30, 40]
    print("PASS" if ok else "FAIL", f" worker {rank + 1}: {before} -> {x.tolist()}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, (4,), 4)
