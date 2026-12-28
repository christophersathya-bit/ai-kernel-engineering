# Lectures 41 to 43: compilers and other cards

**41. From CUDA to machine code** (needs the CUDA Toolkit)

```
nvcc -ptx -arch=sm_89 41_square.cu -o square.ptx
nvcc -cubin -arch=sm_89 41_square.cu -o square.cubin
nvdisasm square.cubin
```

**42. MLIR** (needs `mlir-opt`, for example from the Ubuntu package `mlir-18-tools`)

```
mlir-opt-18 --canonicalize 42_constants.mlir
mlir-opt-18 --linalg-fuse-elementwise-ops 42_fusion.mlir
```

**43. Port to AMD** (needs HIP). The simple parts of a port are only new names:

```
sed 's/cuda_runtime.h/hip\/hip_runtime.h/; s/cuda\([A-Z]\)/hip\1/g' 41_square.cu > square.hip
hipcc --offload-arch=gfx1100 43_square.hip -o square
```

The HIP kernel was compiled for `gfx1030` and `gfx1100`, but **not run on an AMD card**. Look for the number 32 in your own kernels: many AMD cards have groups of 64 threads.
