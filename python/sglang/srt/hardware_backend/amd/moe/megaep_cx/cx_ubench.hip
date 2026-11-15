// gfx1250 ceilings for the GEMM1 design: shader clock, LDS read bandwidth, fp4 WMMA rate (2 / 1 waves a SIMD),
// async global->LDS throughput (L2-resident source). One WG per CU (256 KB dynamic LDS). Run: ./cx_ubench
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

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

constexpr int LDS_BYTES = 256 * 1024;

__device__ __forceinline__ v16i widen(v8i a) {
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  return __builtin_shufflevector(a, z, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// per block: out[0] = shader clocks, out[1] = wall clocks (100 MHz) of wave 0
__global__ void __launch_bounds__(256, 1) k_lds(int iters, uint32_t* sink, long long* clk) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x;
  for (int i = tid; i < 65536 / 4; i += 256) ((uint32_t*)smem)[i] = i * 2654435761u;
  __syncthreads();
  const long long c0 = clock64(), w0 = wall_clock64();
  v4i x = {0, 0, 0, 0};
  const l_u8* const p = (const l_u8*)smem + tid * 16;  // a wave reads 512 contiguous bytes: conflict-free
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < 16; j++) x ^= *(const l_v4i*)(p + ((j * 4096 + it * 512) & 0xffff));
  }
  const long long c1 = clock64(), w1 = wall_clock64();
  if ((x.x ^ x.y ^ x.z ^ x.w) == 0x12345678) sink[tid] = 1;
  if (tid == 0) {
    clk[blockIdx.x * 2] = c1 - c0;
    clk[blockIdx.x * 2 + 1] = w1 - w0;
  }
}

template <int NACC>
__global__ void __launch_bounds__(256, 1) k_wmma(int iters, float* sink) {
  const int tid = threadIdx.x;
  v8i a, b;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    a[i] = tid * 7 + i;
    b[i] = tid * 13 + i;
  }
  v8f c[NACC];
#pragma unroll
  for (int j = 0; j < NACC; j++) c[j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < NACC; j++)
      c[j] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, widen(a), 4, widen(b), (short)0, c[j], 0, 0, 0x7f7f7f7f,
                                                              0, 0, 0x7f7f7f7f, false, false);
  }
  float s = 0;
#pragma unroll
  for (int j = 0; j < NACC; j++) s += c[j][0] + c[j][7];
  if (s == 1234.5f) sink[tid] = s;
}

// every lane: 16-B async loads from a window of span bytes (a power of two, shared by all blocks) into a 64 KB LDS ring
__global__ void __launch_bounds__(256, 1) k_async(const uint8_t* src, uint32_t span, int iters, uint32_t* sink) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x;
  // blocks start span / grid apart: a window larger than the caches streams from HBM
  const uint32_t mask = span - 1, base = (uint32_t)((uint64_t)blockIdx.x * span / gridDim.x) & ~4095u;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int p = 0; p < 16; p++) {
      const uint32_t off = (base + (uint32_t)(it * 16 + p) * 4096u + tid * 16) & mask;
      __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)(src + off), (l_v4i*)((l_u8*)smem + p * 4096 + tid * 16),
                                                     0, 0);
    }
    __builtin_amdgcn_s_wait_asynccnt(16);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  __syncthreads();
  if (((uint32_t*)smem)[tid] == 0x12345678u) sink[tid] = 1;
}

// GEMM1 stage mix, per round a lane: RD ds_load_b128 (LDS reads), WR async b128 loads (window span, power of two)
// into a second LDS region, NM fp4 WMMAs on register operands. Independent streams: which resources they share.
template <int RD, int WR, int NM>
__global__ void __launch_bounds__(256, 1) k_mix(const uint8_t* src, uint32_t span, int iters, uint32_t* sink) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x;
  static_assert(RD <= 64, "reads: 64 distinct 2 KB-strided addresses a lane in the 128 KB read region");
  for (int i = tid; i < 131072 / 4; i += 256) ((uint32_t*)smem)[i] = i * 2654435761u;
  __syncthreads();
  const uint32_t mask = span - 1, base = (uint32_t)((uint64_t)blockIdx.x * span / gridDim.x) & ~4095u;
  const l_u8* const p = (const l_u8*)smem + tid * 16;
  l_u8* const q0 = (l_u8*)smem + 131072 + tid * 16;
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
#pragma unroll
    for (int q = 0; q < WR; q++) {
      const uint32_t off = (base + (uint32_t)(it * WR + q) * 4096u + tid * 16) & mask;
      __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)(src + off), (l_v4i*)(q0 + q * 4096), 0, 0);
    }
#pragma unroll
    for (int m = 0; m < NM; m++)
      c[m % 8] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, widen(a), 4, widen(b), (short)0, c[m % 8], 0, 0,
                                                                  0x7f7f7f7f, 0, 0, 0x7f7f7f7f, false, false);
    if constexpr (WR > 0) __builtin_amdgcn_s_wait_asynccnt(2 * WR);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
  float s = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) s += c[j][0];
  if ((x.x ^ x.y ^ x.z ^ x.w) == 0x12345678 || s == 1234.5f) sink[tid] = 1;
}

template <int RD, int WR, int NM, typename TF>
static void run_mix(const char* name, const uint8_t* src, uint32_t span, int ncu, uint32_t* sink, TF&& timed) {
  CK(hipFuncSetAttribute((const void*)k_mix<RD, WR, NM>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  const int iters = 2000;
  const double s = timed([&]() { k_mix<RD, WR, NM><<<ncu, 256, LDS_BYTES>>>(src, span, iters, sink); });
  const double ns = s / iters * 1e9;
  printf("mix %-26s (rd %2d, async %2d, wmma %2d a lane a round): %7.1f ns a round | LDS rd %.0f GB/s/CU, async %.0f "
         "GB/s/CU, wmma %.2f PF\n",
         name, RD, WR, NM, ns, RD * 4096.0 / ns, WR * 4096.0 / ns, (double)ncu * 8 * NM * 65536.0 / ns / 1e6);
}

int main(int argc, char** argv) {
  const bool mix_only = argc > 1 && argv[1][0] == 'm';
  int dev = 0, ncu = 0, clk_khz = 0;
  CK(hipGetDevice(&dev));
  CK(hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev));
  CK(hipDeviceGetAttribute(&clk_khz, hipDeviceAttributeClockRate, dev));
  printf("CUs %d, max clock %.0f MHz\n", ncu, clk_khz / 1e3);
  uint32_t* sink;
  long long* clk;
  CK(hipMalloc(&sink, 1 << 20));
  CK(hipMalloc(&clk, ncu * 2 * sizeof(long long)));
  CK(hipFuncSetAttribute((const void*)k_lds, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  CK(hipFuncSetAttribute((const void*)k_async, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  CK(hipFuncSetAttribute((const void*)k_wmma<8>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
  CK(hipFuncSetAttribute((const void*)k_wmma<16>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_BYTES));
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
    return best * 1e-3;  // s
  };

  // LDS read bandwidth + shader clock
  if (!mix_only) {
    const int iters = 20000;
    const double s = timed([&]() { k_lds<<<ncu, 256, LDS_BYTES>>>(iters, sink, clk); });
    long long h[2];
    CK(hipMemcpy(h, clk, sizeof(h), hipMemcpyDeviceToHost));
    const double ghz = (double)h[0] / ((double)h[1] / 100e6) / 1e9;
    const double bytes = (double)ncu * 256 * 16 * 16 * iters;
    printf("LDS read: %.1f TB/s total, %.1f B/clk/CU at %.2f GHz (wave-0 clock %lld cyc / %lld wall)\n", bytes / s / 1e12,
           bytes / s / ncu / (ghz * 1e9), ghz, h[0], h[1]);
  }
  // WMMA fp4 rate: 8 waves / CU (2 a SIMD) and 4 waves / CU (1 a SIMD)
  for (int nt : {256, 128}) {
    if (mix_only) break;
    const int iters = 20000;
    double s8 = timed([&]() { k_wmma<8><<<ncu, nt, LDS_BYTES>>>(iters, (float*)sink); });
    double s16 = timed([&]() { k_wmma<16><<<ncu, nt, LDS_BYTES>>>(iters / 2, (float*)sink); });
    const double flop = (double)ncu * (nt / 32) * 8 * iters * 16 * 16 * 128 * 2;
    printf("WMMA fp4 16x16x128, %d waves/CU: %.2f PF (8 acc), %.2f PF (16 acc)\n", nt / 32, flop / s8 / 1e15,
           flop / s16 / 1e15);
  }
  // async global->LDS: 16 loads (64 KB a block) a round, at most 32 in flight a lane
  uint8_t* src;
  CK(hipMalloc(&src, 1u << 30));
  CK(hipMemset(src, 1, 1u << 30));
  {
    for (uint32_t sp : {1u << 20, 2u << 20, 32u << 20, 1u << 30}) {
      const int iters = 2000;
      const double s = timed([&]() { k_async<<<ncu, 256, LDS_BYTES>>>(src, sp, iters, sink); });
      const double bytes = (double)ncu * 256 * 16 * 16 * iters;
      printf("async global->LDS (window %u MB): %.1f TB/s total, %.1f GB/s/CU\n", sp >> 20, bytes / s / 1e12,
             bytes / s / ncu / 1e9);
    }
    for (int g : {2, 4}) {  // more blocks than CUs: 2 or 4 x CUs with 64 KB LDS each (several blocks a CU)
      const int iters = 2000;
      const double s = timed([&]() { k_async<<<ncu * g, 256, 65536>>>(src, 2u << 20, iters, sink); });
      const double bytes = (double)ncu * g * 256 * 16 * 16 * iters;
      printf("async global->LDS, %d x CUs blocks of 64 KB: %.1f TB/s total, %.1f GB/s/CU\n", g, bytes / s / 1e12,
             bytes / s / ncu / 1e9);
    }
  }
  // one GEMM1 stage a wave (256x256 tile, 8 waves): 52 ds_load_b128, 17 async b128, 64 WMMAs; 2 MB window
  {
    const uint32_t sp = 2u << 20;
    run_mix<52, 0, 0>("LDS reads", src, sp, ncu, sink, timed);
    run_mix<0, 17, 0>("async", src, sp, ncu, sink, timed);
    run_mix<0, 0, 64>("wmma", src, sp, ncu, sink, timed);
    run_mix<52, 17, 0>("LDS reads + async", src, sp, ncu, sink, timed);
    run_mix<52, 0, 64>("LDS reads + wmma", src, sp, ncu, sink, timed);
    run_mix<0, 17, 64>("async + wmma", src, sp, ncu, sink, timed);
    run_mix<52, 17, 64>("all three", src, sp, ncu, sink, timed);
    run_mix<52, 17, 64>("all three, 1 GB window", src, 1u << 30, ncu, sink, timed);
  }
  printf("ubench done\n");
  return 0;
}
