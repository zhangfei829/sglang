// Microbenchmark (one GPU): WMMA and LDS throughput of the GEMM1 main loop's two candidate shapes on LDS operands.
//   128x128: one 4-wave WG a CU, every wave a 128x128 tile (8 x 8 accumulators, one wave a SIMD, ~676 VGPRs)
//   64x128:  two 4-wave WGs a CU, every wave a 64x128 tile (the format-77 main kernel's 8 waves a CU)
// A step = two 128-K halves and one s_barrier; a half reads every fragment of the next half (32 B a lane each) and
// issues this half's MA x NB scaled fp4 WMMAs (16x16x128). Modes: 0 reads + WMMA, 1 WMMA only, 2 reads only,
// 3 reads + WMMA + async global->LDS loads of 68 KB a step a CU (GEMM1's stage bytes; from an L2-resident 256 KB
// buffer, never waited on before the end, so ASYNCcnt throttles them), 4 = 3 without WMMA, 5 and 6 = 0 and 3 with
// the reads issued between the WMMAs (sched_group_barrier: one LDS read, then MA x NB / reads WMMAs, repeated).
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_wv cx_wv.hip ; Run: ./cx_wv [steps]
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x)                                                                              \
  do {                                                                                     \
    hipError_t e_ = (x);                                                                   \
    if (e_ != hipSuccess) {                                                                \
      printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__);                \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) uint8_t l_u8;
typedef __attribute__((address_space(3))) v4i l_v4i;
typedef __attribute__((address_space(1))) v4i g_v4i;

__device__ __forceinline__ v16i widen(v8i a) {
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  return __builtin_shufflevector(a, z, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
// a fragment: 1 KB, lane l's 32 B at l * 16 and 512 + l * 16 (each read 512 contiguous bytes: conflict-free)
__device__ __forceinline__ v8i rd(const l_u8* p) {
  return __builtin_shufflevector(*(const l_v4i*)p, *(const l_v4i*)(p + 512), 0, 1, 2, 3, 4, 5, 6, 7);
}
template <typename T>
__host__ __device__ __forceinline__ void keep(const T& v) {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" ::"v"(v));
#else
  (void)v;
#endif
}

constexpr int OPB = 64 * 1024;   // operand region: 4 sets x 16 row groups x 1 KB (32 B a lane)
constexpr int SRCB = 256 * 1024;  // async load source (L2-resident)

template <int MA, int NB, int MODE, int LPL>  // LPL: 16-B async loads a lane a step (MODE 3, 4)
__global__ void __launch_bounds__(128, 1) wv(float* out, const uint8_t* src, int n, int sab, long long* clk) {
  extern __shared__ __align__(16) uint8_t smem[];
  l_u8* const s = (l_u8*)smem;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  for (int i = tid; i < OPB / 16; i += 128) *(l_v4i*)(s + i * 16) = *(const v4i*)(src + i * 16);
  __syncthreads();
  const long long c0 = clock64(), w0 = wall_clock64();
  constexpr bool RD = MODE != 1, MM = MODE != 2 && MODE != 4, LD = MODE == 3 || MODE == 4 || MODE == 6,
                 ILV = MODE >= 5;
  v8f acc[MA][NB];
#pragma unroll
  for (int i = 0; i < MA; i++)
#pragma unroll
    for (int j = 0; j < NB; j++) acc[i][j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  v8i a[2][MA], b[2][NB];
#pragma unroll
  for (int i = 0; i < MA; i++) a[0][i] = a[1][i] = rd(s + i * 1024 + lane * 16);
#pragma unroll
  for (int j = 0; j < NB; j++) b[0][j] = b[1][j] = rd(s + (8 + j) * 1024 + lane * 16);
  for (int k = 0; k < n; k++) {
    if constexpr (LD) {
#pragma unroll
      for (int q = 0; q < LPL; q++) {
        const int g = (k * LPL + q) * 128 + tid;
        __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)(src + (size_t)(g % (SRCB / 16)) * 16),
                                                       (l_v4i*)(s + OPB + ((k & 1) * LPL + q) * 2048 + tid * 16), 0,
                                                       0);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      if constexpr (RD) {
        const l_u8* const ns = s + ((2 * k + h + 1) & 3) * 16384 + lane * 16;
#pragma unroll
        for (int i = 0; i < MA; i++) a[h ^ 1][i] = rd(ns + i * 1024);
#pragma unroll
        for (int j = 0; j < NB; j++) b[h ^ 1][j] = rd(ns + (8 + j) * 1024);
      }
      if constexpr (MM) {
#pragma unroll
        for (int i = 0; i < MA; i++)
#pragma unroll
          for (int j = 0; j < NB; j++)
            acc[i][j] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, widen(a[h][i]), 4, widen(b[h][j]), (short)0,
                                                                         acc[i][j], 0, 0, sab, 0, 0, sab, false, false);
      } else {
#pragma unroll
        for (int i = 0; i < MA; i++) keep(a[h ^ 1][i]);
#pragma unroll
        for (int j = 0; j < NB; j++) keep(b[h ^ 1][j]);
      }
      if constexpr (ILV) {
        constexpr int NR = (MA + NB) * 2, PER = MA * NB / NR, REST = MA * NB - PER * NR;
#pragma unroll
        for (int g = 0; g < NR; g++) {
          __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);
          __builtin_amdgcn_sched_group_barrier(0x008, PER, 0);
        }
        if constexpr (REST > 0) __builtin_amdgcn_sched_group_barrier(0x008, REST, 0);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __builtin_amdgcn_s_barrier();
  }
  if constexpr (LD) __builtin_amdgcn_s_wait_asynccnt(0);
  const long long c1 = clock64(), w1 = wall_clock64();
  if (tid == 0) {
    clk[blockIdx.x * 2] = c1 - c0;
    clk[blockIdx.x * 2 + 1] = w1 - w0;
  }
  float* const o = out + ((size_t)blockIdx.x * 4 + wave) * MA * NB * 8 * 32;
#pragma unroll
  for (int i = 0; i < MA; i++)
#pragma unroll
    for (int j = 0; j < NB; j++)
#pragma unroll
      for (int q = 0; q < 8; q++) o[((i * NB + j) * 8 + q) * 32 + lane] = acc[i][j][q];
}

static int ncu = 0;
static float* d_out = nullptr;
static uint8_t* d_src = nullptr;
static long long* d_clk = nullptr;

template <int MA, int NB, int MODE, int LPL>
void run(const char* name, int wpc, int n) {
  auto k = wv<MA, NB, MODE, LPL>;
  constexpr bool LD = MODE == 3 || MODE == 4 || MODE == 6;
  const size_t lds = OPB + (LD ? (size_t)2 * LPL * 2048 : 0);
  CK(hipFuncSetAttribute((const void*)k, hipFuncAttributeMaxDynamicSharedMemorySize, (int)lds));
  int occ = 0;
  CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, 128, lds));
  const int grid = ncu * wpc;
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  for (int w = 0; w < 2; w++) k<<<grid, 128, lds>>>(d_out, d_src, n, 0x7f7f7f7f, d_clk);
  CK(hipDeviceSynchronize());
  float best = 1e30f;
  for (int r = 0; r < 5; r++) {
    CK(hipEventRecord(e0));
    k<<<grid, 128, lds>>>(d_out, d_src, n, 0x7f7f7f7f, d_clk);
    CK(hipEventRecord(e1));
    CK(hipEventSynchronize(e1));
    float ms = 0;
    CK(hipEventElapsedTime(&ms, e0, e1));
    best = std::min(best, ms);
  }
  std::vector<long long> c(grid * 2);
  CK(hipMemcpy(c.data(), d_clk, grid * 2 * sizeof(long long), hipMemcpyDeviceToHost));
  std::vector<double> mhz(grid);
  for (int i = 0; i < grid; i++) mhz[i] = c[2 * i + 1] > 0 ? 100.0 * c[2 * i] / c[2 * i + 1] : 0;
  std::sort(mhz.begin(), mhz.end());
  const double us = best * 1e3, f = mhz[grid / 2];
  const double steps = (double)grid * n, cyc = us * f;  // cycles in the run at the median clock
  const double flops = MODE == 2 || MODE == 4 ? 0 : steps * 4 * 2 * MA * NB * 65536.0;
  const double rdb = MODE == 1 ? 0 : steps * 4 * 2 * (MA + NB) * 1024.0;
  const double wrb = LD ? steps * 128 * LPL * 16.0 : 0;
  printf("%-34s occ %d grid %4d: %8.1f us %6.2f PFLOPS | LDS read %5.1f B/clk/CU, write %5.1f | clock %5.0f MHz\n",
         name, occ, grid, us, flops / us * 1e-9, rdb / ncu / cyc, wrb / ncu / cyc, f);
  CK(hipEventDestroy(e0));
  CK(hipEventDestroy(e1));
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 2000;
  int dev = 0;
  CK(hipGetDevice(&dev));
  CK(hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev));
  printf("CUs %d, %d steps a WG (2 halves of 128 K and an s_barrier each)\n", ncu, n);
  CK(hipMalloc(&d_out, (size_t)ncu * 2 * 4 * 64 * 8 * 32 * sizeof(float)));
  CK(hipMalloc(&d_src, SRCB));
  CK(hipMalloc(&d_clk, (size_t)ncu * 2 * 2 * sizeof(long long)));
  std::vector<uint8_t> h(SRCB);
  uint32_t x = 12345;
  for (auto& v : h) {
    x = x * 1664525u + 1013904223u;
    v = (uint8_t)(x >> 24);
  }
  CK(hipMemcpy(d_src, h.data(), SRCB, hipMemcpyHostToDevice));
  run<8, 8, 0, 34>("128x128 1 WG: reads + WMMA", 1, n);
  run<4, 8, 0, 17>("64x128 2 WGs: reads + WMMA", 2, n);
  run<8, 8, 1, 34>("128x128 1 WG: WMMA only", 1, n);
  run<4, 8, 1, 17>("64x128 2 WGs: WMMA only", 2, n);
  run<8, 8, 2, 34>("128x128 1 WG: reads only", 1, n);
  run<4, 8, 2, 17>("64x128 2 WGs: reads only", 2, n);
  run<8, 8, 3, 34>("128x128 1 WG: reads + WMMA + loads", 1, n);
  run<4, 8, 3, 17>("64x128 2 WGs: reads + WMMA + loads", 2, n);
  run<8, 8, 4, 34>("128x128 1 WG: reads + loads", 1, n);
  run<4, 8, 4, 17>("64x128 2 WGs: reads + loads", 2, n);
  run<8, 8, 5, 34>("128x128 1 WG: reads + WMMA, ilv", 1, n);
  run<4, 8, 5, 17>("64x128 2 WGs: reads + WMMA, ilv", 2, n);
  run<8, 8, 6, 34>("128x128 1 WG: reads+WMMA+loads, ilv", 1, n);
  run<4, 8, 6, 17>("64x128 2 WGs: reads+WMMA+loads, ilv", 2, n);
  printf("===WV_DONE\n");
  return 0;
}
