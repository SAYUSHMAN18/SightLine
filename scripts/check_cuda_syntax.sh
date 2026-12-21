#!/usr/bin/env bash
# Host syntax check of the CUDA kernel via a shim (no GPU/nvcc needed). Real validation = nvcc build + numeric diff
# against sightline/core/raycast.py on a GPU box.
set -euo pipefail
cd "$(dirname "$0")/../cuda"
tmp=$(mktemp --suffix=.cpp)
{ echo '#include "cuda_shim.h"'; sed 's|#include <cuda_runtime.h>||' fuse_3dfov_zbuffer.cu; } > "$tmp"
g++ -std=c++17 -fsyntax-only -I. -Wall -Wno-unused-function "$tmp" && echo "CUDA kernel: host syntax OK (not compiled with nvcc)"
