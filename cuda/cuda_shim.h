// Host-only shim so `g++ -fsyntax-only` can parse the .cu file. Provides just enough CUDA surface; does NOT execute.
#pragma once
#include <cmath>
#include <cstddef>
#include <algorithm>
#define __device__
#define __global__
#define __shared__ static
#define __forceinline__ inline
struct float3 { float x, y, z; };
inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
struct dim3_ { unsigned x = 0, y = 0, z = 0; };
static dim3_ blockIdx, threadIdx, blockDim;
inline void __syncthreads() {}
using std::min; using std::max;
