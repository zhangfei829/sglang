// Compile-only probe: does gfx1250 give one wave a SIMD (4-wave WGs) more than 512 VGPRs? A 128x128 wave tile:
// 8 x 8 accumulators of 16x16 (512 VGPRs) and A / B fragments of a 128-K half (128 VGPRs), double-buffered.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -c -Rpass-analysis=kernel-resource-usage
#include <hip/hip_runtime.h>
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) v8i l_v8i;

__device__ __forceinline__ v16i widen(v8i a) {
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  return __builtin_shufflevector(a, z, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

template <int MA, int NB>
__global__ void __launch_bounds__(128, 1) big(float* out, int n, int sa, int sb) {
  extern __shared__ __align__(16) uint8_t smem[];
  const l_v8i* const s = (const l_v8i*)smem;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  v8f acc[MA][NB];
#pragma unroll
  for (int i = 0; i < MA; i++)
#pragma unroll
    for (int j = 0; j < NB; j++) acc[i][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  v8i a[2][MA], b[2][NB];
#pragma unroll
  for (int i = 0; i < MA; i++) a[0][i] = s[(wave * 64 + i) * 32 + lane];
#pragma unroll
  for (int j = 0; j < NB; j++) b[0][j] = s[(wave * 64 + 32 + j) * 32 + lane];
  for (int k = 0; k < n; k++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int nx = (k * 2 + h + 1) & 7;
#pragma unroll
      for (int i = 0; i < MA; i++) a[h ^ 1][i] = s[(nx * 16 + i) * 32 + lane];
#pragma unroll
      for (int j = 0; j < NB; j++) b[h ^ 1][j] = s[(nx * 16 + 8 + j) * 32 + lane];
#pragma unroll
      for (int i = 0; i < MA; i++)
#pragma unroll
        for (int j = 0; j < NB; j++)
          acc[i][j] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, widen(a[h][i]), 4, widen(b[h][j]), (short)0,
                                                                       acc[i][j], 0, 0, sa, 0, 0, sb, false, false);
    }
    __builtin_amdgcn_s_barrier();
  }
  float* const o = out + ((size_t)blockIdx.x * 4 + wave) * MA * NB * 8 * 32;
#pragma unroll
  for (int i = 0; i < MA; i++)
#pragma unroll
    for (int j = 0; j < NB; j++)
#pragma unroll
      for (int q = 0; q < 8; q++) o[((i * NB + j) * 8 + q) * 32 + lane] = acc[i][j][q];
}
template __global__ void big<8, 8>(float*, int, int, int);
template __global__ void big<4, 8>(float*, int, int, int);
