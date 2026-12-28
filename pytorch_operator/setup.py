"""python setup.py build_ext --inplace      (builds the CUDA part only if PyTorch finds a GPU)"""
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension

gpu = torch.cuda.is_available()
files = ["fast_square.cpp"] + (["fast_square_cuda.cu"] if gpu else [])
setup(name="my_ops", ext_modules=[(CUDAExtension if gpu else CppExtension)("my_ops", files)],
      cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)})
