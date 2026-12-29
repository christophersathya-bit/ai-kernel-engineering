# AI Kernel Engineering: From Basics to Advanced

Code for the free YouTube course on [Pentyra Science](https://www.youtube.com/playlist?list=PLa6yORnK35_0). A *kernel* is a small program that runs on a graphics card, and AI models are built from them. Every lecture explains the idea first, then shows a practical example.

Every example checks its own result and prints `PASS` or `FAIL`.

## Start here

| You have | Do this |
|---|---|
| **An NVIDIA card, Windows** | Install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and Visual Studio (C++), then start `build_and_run.bat` |
| **An NVIDIA card, Linux** | Install the CUDA Toolkit, then `sh build_and_run.sh` |
| **No graphics card** | Use the `python` and `c` folders. `pip install torch triton` (Triton needs Linux, or WSL on Windows) |

Triton kernels run without a card like this: `TRITON_INTERPRET=1 python python/21_triton_add.py`

## Lectures and code

| Module | Lecture | Code |
|---|---|---|
| **1 GPU Foundations** | [1 What Is an AI Kernel?](https://youtu.be/KhruySPPG6w) | |
| | [2 CPU or GPU?](https://youtu.be/ndcB3yuUdE4) | |
| | [3 Inside a GPU](https://youtu.be/WVAmIhhfgEQ) | |
| | [4 Set Up Your GPU Lab](https://youtu.be/w2jmh4G4itI) | [hello](cuda/04_hello.cu) |
| **2 CUDA Basics** | [5 Your First CUDA Kernel](https://youtu.be/7oLUtdZ24eI) | [vecadd](cuda/05_vecadd.cu) |
| | [6 Threads, Blocks and Grids](https://youtu.be/rrRVwcH5nyo) | [brighten an image](cuda/06_brighten.cu) |
| | [7 Moving Data to the GPU](https://youtu.be/YXncyeA_VZE) | [copy times](cuda/07_moving_data.cu) |
| | [8 Time a Kernel Correctly](https://youtu.be/IuMqOOFaU44) | [three ways to measure](cuda/08_timing.cu) |
| **3 Memory and Parallel Patterns** | [9 GPU Memory Hierarchy](https://youtu.be/pjVj1yAA1tM) | [memory order](cuda/09_memory_order.cu) |
| | [10 Using Shared Memory](https://youtu.be/BfqGxilEI8Q) | [blur](cuda/10_blur.cu) |
| | [11 Reductions and Scans](https://youtu.be/y3eHY0d-hcc) | [sum as a tree](cuda/11_reduction.cu) |
| | [12 Warps and Divergence](https://youtu.be/xB7rbDz-6ok) | [one slow thread](cuda/12_divergence.cu) |
| **4 Neural Network Kernels** | [13 ReLU and GELU](https://youtu.be/ZNcaBaHV5e0), [14 Softmax](https://youtu.be/q_SmXAz_jTY), [15 Layer Normalization](https://youtu.be/ar_-_qvKuvA), [16 Convolution](https://youtu.be/p7QRR9hO4O8) | [all five kernels](cuda/13_16_nn_kernels.cu) |
| **5 Matrix Multiplication** | [17 Naive](https://youtu.be/0_7bqWl_jTQ), [18 Tiles](https://youtu.be/BNY9BmG8m8I), [19 Tensor Cores](https://youtu.be/3Qn7qKZvjVI), [20 cuBLAS](https://youtu.be/6_0S0gVQbF4) | [matmul race](cuda/17_20_matmul.cu), [tiles on a CPU](c/18_tiles.c) |
| **6 Kernels in Triton** | [21 Your First Triton Kernel](https://youtu.be/ooWKzfhtsP4) | [add](python/21_triton_add.py) |
| | [22 Fuse a Softmax](https://youtu.be/PCLhvXVD420) | [softmax](python/22_triton_softmax.py) |
| | [23 Matmul with Autotuning](https://youtu.be/psAPfZhGk0o) | [matmul](python/23_triton_matmul.py) |
| | [24 Debug a Triton Kernel](https://youtu.be/Y8SElhHxcxI) | [the missing mask](python/24_triton_missing_mask.py) |
| **7 Profiling and Optimization** | [25 Find the Slow Kernel](https://youtu.be/EWX-70TmBZE) | [PyTorch profiler](python/25_find_the_slow_step.py) |
| | [26 Read Nsight Compute](https://youtu.be/pAm3LLfPkdI), [27 The Roofline Model](https://youtu.be/fonWt_HqjM0) | |
| | [28 Fix a Memory Bottleneck](https://youtu.be/iO7-Qqu9DeA) | [mean and variance](c/28_memory_bottleneck.c) |
| **8 PyTorch Integration** | [29 Custom Operator](https://youtu.be/YpyETUqrLTQ), [30 Backward Pass](https://youtu.be/nebn7zVav8o), [31 Tests](https://youtu.be/VGlnVpi0AGU) | [pytorch_operator](pytorch_operator) |
| | [32 Fusion with torch.compile](https://youtu.be/jlEU5DtuL9U) | [one line](python/32_torch_compile.py) |
| **9 Attention Kernels** | [33 Attention from Scratch](https://youtu.be/HTmDU_vLwM8), [34 How FlashAttention Works](https://youtu.be/oEz5BtquWb0) | [both versions](python/33_34_attention.py) |
| | [35 The KV Cache](https://youtu.be/03_cKyOYbB8) | [in the final project](python/35_48_final_project.py) |
| | [36 Paged Attention](https://youtu.be/CN4jODQBKYo) | [page table](cuda/36_paged_attention.cu) |
| **10 Low-Precision Kernels** | [37 FP16, BF16, FP8](https://youtu.be/aUEaLOF8vhM), [38 INT8](https://youtu.be/Wv355xYAN8g), [39 Four Bits](https://youtu.be/O9aXimhlPq8) | [Python](python/37_39_low_precision.py), [CUDA](cuda/38_39_quantization.cu) |
| | [40 Measure Quality Loss](https://youtu.be/iBrvysFt6L8) | [train and measure](python/40_quality_loss.py) |
| **11 Compilers and Portability** | [41 Machine Code](https://youtu.be/PnoNmyjM870), [42 MLIR](https://youtu.be/jZwKZoq9oQg), [43 Port to AMD](https://youtu.be/D02o_7zWd6Q) | [compilers](compilers) |
| | [44 Fast CPU Kernels](https://youtu.be/D4Ej2dJLET0) | [dot product](c/44_simd_dot.c) |
| **12 Production Kernels** | [45 Multi-GPU Communication](https://youtu.be/0wWRk2dHN-0) | [all-reduce](python/45_all_reduce.py) |
| | [46 Cut Launch Overhead](https://youtu.be/SGQm96r1Jl8) | [streams and graphs](cuda/46_streams_and_graphs.cu), [small tasks](python/46_small_tasks.py) |
| | [47 Stop Speed Regressions](https://youtu.be/86XNxjQFiMQ) | [the missing letter](c/47_speed_regression.c) |
| | [48 Final Project](https://youtu.be/qGkbDii08Y0) | [82 to 7168 tokens per second, one CPU core](python/35_48_final_project.py) |

All 48 lectures are online: [full playlist](https://www.youtube.com/playlist?list=PLa6yORnK35_0). Short versions: [Shorts playlist](https://www.youtube.com/playlist?list=PLHIM3SPzWhVA).

## Measured on a real card

NVIDIA RTX 2000 Ada (laptop, 8 GB), Windows, CUDA 12.8, 28 December 2026. Another program was using the card at the same time, so your numbers can be better.

| Lecture | Test | Result |
|---|---|---|
| 7 | Copy 100 MB to the card | 17.7 ms, with pinned memory 9.1 ms (the kernel itself: 1.5 ms) |
| 8 | The same kernel, timed without and with waiting | 0.02 ms (wrong) and 1.09 ms |
| 9 | Good and bad memory order | 1.75 ms and 4.36 ms |
| 10 | Blur from global and shared memory | 0.92 ms and 0.83 ms: modern caches already help a lot |
| 12 | One slow thread per warp, and sorted | 1.25 ms and 0.12 ms |
| [17 to 20](https://youtu.be/0_7bqWl_jTQ) | 2048 x 2048 matmul: naive, tiles, cuBLAS, cuBLAS in 16 bits | [29 to 44, 26, 3, and 0.5 ms](https://youtu.be/YpyETUqrLTQ) |
| 46 | One tiny kernel: always waiting, waiting at the end, CUDA Graph | 69 to 91, 15, and 2.3 microseconds |

## What was tested, and what was not

- All CUDA programs in `cuda` ran on the card above and passed.
- The Python and C examples ran on a CPU under Linux. Triton kernels ran in Triton's CPU test mode, not on a card.
- The PyTorch operator was tested in its CPU version. The CUDA version was only compiled.
- The AMD (HIP) kernel was only compiled.
- Times in the videos marked "measured" come from one CPU core and differ on your computer.

## Licence

MIT: use the code freely, also in your own projects.
