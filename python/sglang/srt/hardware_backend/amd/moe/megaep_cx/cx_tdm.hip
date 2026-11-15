// TDM (tensor_load_to_lds) for the GEMM1 operand stream: (1) single-WG check of a 32-row x 128-B tile from a 3584-B
// row pitch into 144-B LDS rows; (2) does a TDM write into LDS contend with ds_load reads like the per-lane async
// loads do? Each round a wave: RD ds_load_b128, NT TDM tiles (4 KB each) or NA async b128, NM fp4 WMMAs.
// Run: ./cx_tdm check | ./cx_tdm bench
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                               \
  do {                                                                      \
    hipError_t e_ = (x);                                                    \
    if (e_ != hipSuccess) {                                                 \
      printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__); \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) uint8_t l_u8;
typedef __attribute__((address_space(3))) v4i l_v4i;
typedef __attribute__((address_space(1))) v4i g_v4i;

constexpr int LDS_BYTES = 256 * 1024, XROW = 3584, RP = 144, TROWS = 32;

__device__ __forceinline__ v16i widen(v8i a) {
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  return __builtin_shufflevector(a, z, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
// wave-uniform 64-bit address; both halves unsigned before the shift (a sign-extended high half faults)
__device__ __forceinline__ uint64_t uni64(const void* p) {
  const uint64_t v = (uint64_t)p;
  const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
  const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
  return ((uint64_t)hi << 32) | lo;
}
// TROWS rows x 128 B (32 dwords) at src (row pitch XROW) -> LDS rows of RP = 128 + 16 B (pad 4 dwords every 32)
__device__ __forceinline__ void tdm_tile(const uint8_t* src, uint32_t lds_off) {
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr((uint32_t)__builtin_amdgcn_readfirstlane((int)lds_off));
  g0.globalAddr(uni64(src));
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(2);
  g1.tensorDim0(32);
  g1.tensorDim1(TROWS);
  g1.tensorDim0Stride(XROW / 4);
  g1.tensorDim1Stride(TROWS * XROW / 4);
  g1.tileDim0(32);
  g1.tileDim1(TROWS);
  g1.padEnable(true);
  g1.padInterval(4);
  g1.padAmount(3);
  const v4i z4 = {0, 0, 0, 0};
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_load_to_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0);
  asm volatile("s_nop 0");
}

// (1) wave 0 moves one tile; every thread compares LDS with global
__global__ void __launch_bounds__(256, 1) k_check(const uint8_t* src, int col, int* bad) {
  extern __shared__ __align__(16) uint8_t smem[];
  l_u8* const lds = (l_u8*)smem;
  for (int i = threadIdx.x; i < TROWS * RP; i += 256) lds[i] = 0xee;
  __syncthreads();
  if (threadIdx.x < 32) {
    tdm_tile(src + col, (uint32_t)(uintptr_t)(lds + 4096));
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }
  __syncthreads();
  int nb = 0;
  for (int i = threadIdx.x; i < TROWS * RP; i += 256) {
    const int r = i / RP, c = i % RP;
    const uint8_t got = lds[4096 + i];
    if (c < 128) nb += got != src[(size_t)r * XROW + col + c];
  }
  if (nb) atomicAdd(bad, nb);
}

// (2) per round a lane: RD ds_load_b128 (distinct 2 KB-strided addresses in a 128 KB region), a wave: NT TDM tiles or
// NA async b128 (a lane) into its own LDS slot, NM WMMAs on register operands. Source rows from a window of nrows rows.
template <int RD, int NT, int NA, int NM>
__global__ void __launch_bounds__(256, 1) k_mix(const uint8_t* src, int nrows, int iters, uint32_t* sink) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  for (int i = tid; i < 131072 / 4; i += 256) ((uint32_t*)smem)[i] = i * 2654435761u;
  __syncthreads();
  l_u8* const lds = (l_u8*)smem;
  const l_u8* const p = lds + tid * 16;
  const uint32_t slot = 131072 + wave * (2 * TROWS * RP);  // 9216 B a wave
  v4i x = {0, 0, 0, 0};
  v8i a, b;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    a[i] = tid * 7 + i;
    b[i] = tid * 13 + i;
  }
  v8f c[8];
#pragma unroll
  for (int j = 0; j < 8; j++) c[j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < RD; j++) x ^= *(const l_v4i*)(p + ((j * 2048 + it * 512) & 0x1ffff));
    const int row = (int)((blockIdx.x * 37u + wave * 5u + (uint32_t)it * 64u) % (uint32_t)(nrows - 2 * TROWS));
    const uint8_t* const s0 = src + (size_t)row * XROW + (it % 28) * 128;
#pragma unroll
    for (int t = 0; t < NT; t++) tdm_tile(s0 + (size_t)t * TROWS * XROW, slot + t * TROWS * RP);
#pragma unroll
    for (int q = 0; q < NA; q++)  // NA x 512 B a wave: 4 rows x 128 B each
      __builtin_amdgcn_global_load_async_to_lds_b128(
          (g_v4i*)(s0 + (size_t)(q * 4 + (lane >> 3)) * XROW + (lane & 7) * 16),
          (l_v4i*)(lds + slot + (q * 4 + (lane >> 3)) % (2 * TROWS) * RP + (lane & 7) * 16), 0, 0);
#pragma unroll
    for (int m = 0; m < NM; m++)
      c[m % 8] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, widen(a), 4, widen(b), (short)0, c[m % 8], 0, 0,
                                                                  0x7f7f7f7f, 0, 0, 0x7f7f7f7f, false, false);
    if constexpr (NT > 0) __builtin_amdgcn_s_wait_tensorcnt(NT);
    if constexpr (NA > 0) __builtin_amdgcn_s_wait_asynccnt(NA);
  }
  __builtin_amdgcn_s_wait_tensorcnt(0);
  __builtin_amdgcn_s_wait_asynccnt(0);
  float s = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) s += c[j][0];
  if ((x.x ^ x.y ^ x.z ^ x.w) == 0x12345678 || s == 1234.5f) sink[tid] = 1;
}

template <int RD, int NT, int NA, int NM, typename TF>
static void run_mix(const char* name, const uint8_t* src, int nrows, int ncu, uint32_t* sink, TF&& timed) {
  static_assert(NT <= 2 && NA <= 16, "a wave reads at most 2 x TROWS rows from row");
  if (nrows > 8192) {
    printf("nrows %d past the source buffer\n", nrows);
    exit(1);
  }
  CK(hipFuncSetAttribute((const void*)k_mix<RD, NT, NA, NM>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  const int iters = 2000;
  const double s = timed([&]() { k_mix<RD, NT, NA, NM><<<ncu, 256, LDS_BYTES>>>(src, nrows, iters, sink); });
  const double ns = s / iters * 1e9, ld = (NT * TROWS * 128.0 + NA * 512.0) * 8;  // bytes a CU a round
  printf("mix %-30s (rd %2d, tdm %d, async %2d, wmma %2d): %7.1f ns a round | LDS rd %4.0f GB/s/CU, load %4.0f GB/s/CU, "
         "wmma %5.2f PF\n",
         name, RD, NT, NA, NM, ns, RD * 4096.0 / ns, ld / ns, (double)ncu * 8 * NM * 65536.0 / ns / 1e6);
}

int main(int argc, char** argv) {
  const bool bench = argc > 1 && argv[1][0] == 'b';
  int dev = 0, ncu = 0;
  CK(hipGetDevice(&dev));
  CK(hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev));
  const size_t nsrc = (size_t)8192 * XROW;  // 28 MB
  uint8_t* src;
  CK(hipMalloc(&src, nsrc));
  std::vector<uint8_t> h(nsrc);
  for (size_t i = 0; i < nsrc; i++) h[i] = (uint8_t)(i * 2654435761u >> 13);
  CK(hipMemcpy(src, h.data(), nsrc, hipMemcpyHostToDevice));
  int* bad;
  CK(hipMalloc(&bad, sizeof(int)));
  CK(hipFuncSetAttribute((const void*)k_check, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  for (int col : {0, 128, 3456}) {
    CK(hipMemset(bad, 0, sizeof(int)));
    k_check<<<1, 256, LDS_BYTES>>>(src, col, bad);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    int hb = -1;
    CK(hipMemcpy(&hb, bad, sizeof(int), hipMemcpyDeviceToHost));
    printf("check col %4d: %d of %d bytes wrong\n", col, hb, TROWS * 128);
    if (hb != 0) {
      printf("TDM_CHECK_FAILED\n");
      return 1;
    }
  }
  printf("TDM_CHECK_OK\n");
  if (!bench) return 0;

  uint32_t* sink;
  CK(hipMalloc(&sink, 1 << 20));
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  auto timed = [&](auto&& fn) {
    fn();
    CK(hipDeviceSynchronize());
    float best = 1e30f;
    for (int r = 0; r < 3; r++) {
      CK(hipEventRecord(e0));
      fn();
      CK(hipEventRecord(e1));
      CK(hipEventSynchronize(e1));
      float ms;
      CK(hipEventElapsedTime(&ms, e0, e1));
      best = ms < best ? ms : best;
    }
    return best * 1e-3;
  };
  const int l2rows = 512;  // 1.8 MB window: L2-resident
  run_mix<52, 0, 0, 0>("LDS reads", src, l2rows, ncu, sink, timed);
  run_mix<0, 2, 0, 0>("tdm", src, l2rows, ncu, sink, timed);
  run_mix<0, 0, 16, 0>("async", src, l2rows, ncu, sink, timed);
  run_mix<52, 2, 0, 0>("LDS reads + tdm", src, l2rows, ncu, sink, timed);
  run_mix<52, 0, 16, 0>("LDS reads + async", src, l2rows, ncu, sink, timed);
  run_mix<0, 0, 0, 64>("wmma", src, l2rows, ncu, sink, timed);
  run_mix<52, 0, 0, 64>("LDS reads + wmma", src, l2rows, ncu, sink, timed);
  run_mix<52, 2, 0, 64>("LDS reads + tdm + wmma", src, l2rows, ncu, sink, timed);
  run_mix<52, 0, 16, 64>("LDS reads + async + wmma", src, l2rows, ncu, sink, timed);
  run_mix<52, 2, 0, 64>("all, tdm, 28 MB window", src, 8192, ncu, sink, timed);
  printf("tdm bench done\n");
  return 0;
}
