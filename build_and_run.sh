#!/bin/sh
# Linux: compile and run every CUDA example. Needs the CUDA Toolkit.
cd "$(dirname "$0")/cuda" && mkdir -p ../bin
for f in *.cu; do
  echo; echo "=== ${f%.cu}"
  nvcc -O2 -std=c++17 -o "../bin/${f%.cu}" "$f" -lcublas && "../bin/${f%.cu}"
done
