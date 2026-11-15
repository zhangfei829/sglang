// Where the WGs of a CU-masked stream land on GPU 0, and whether a mask's CUs all hold a WG at once.
//   1. one mask bit at a time: one WG, its shader engine (s_sendmsg_rtn 0x87), shader array, WGP and SIMD (HW_ID1)
//   2. no mask: 256 WGs (one a CU by LDS), the place of each block index
//   3. CX_G12PROBE's GEMM2 masks (m CUs a 32-bit word) and their complements: n WGs (one a CU) spinning 1 ms each,
//      host time (2 ms or more: not all at once) and the WGs a shader engine
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>
#define CK(x)                                                                    \
  do {                                                                           \
    hipError_t e_ = (x);                                                         \
    if (e_ != hipSuccess) {                                                      \
      printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__);     \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

constexpr int LDS = 200 * 1024;  // one WG a CU

__global__ void where(unsigned* o, long long spin) {
  extern __shared__ unsigned char lds[];
  if (threadIdx.x == 0) {
    const unsigned msg = __builtin_amdgcn_s_sendmsg_rtn(0x87);
    const unsigned hw = __builtin_amdgcn_s_getreg((31 << 11) | (0 << 6) | 23);
    const long long t0 = wall_clock64();
    while (wall_clock64() - t0 < spin) __builtin_amdgcn_s_sleep(8);
    lds[blockIdx.x % 64] = (unsigned char)msg;
    o[blockIdx.x * 2] = msg;
    o[blockIdx.x * 2 + 1] = hw | (lds[blockIdx.x % 64] == 255 ? 1u << 31 : 0u);
  }
}

struct Place {
  int se, sa, wgp, simd;
};
static Place place(unsigned msg, unsigned hw) {
  return Place{(int)(msg & 15), (int)((hw >> 16) & 1), (int)((hw >> 10) & 15), (int)((hw >> 8) & 3)};
}

int main() {
  CK(hipSetDevice(0));
  hipDeviceProp_t p;
  CK(hipGetDeviceProperties(&p, 0));
  printf("GPU 0: %s, %d CUs\n", p.gcnArchName, p.multiProcessorCount);
  CK(hipFuncSetAttribute((const void*)where, hipFuncAttributeMaxDynamicSharedMemorySize, LDS));
  unsigned* d;
  CK(hipMalloc(&d, 4096 * 2 * sizeof(unsigned)));
  std::vector<unsigned> h(4096 * 2);
  auto run = [&](const uint32_t* mask, int n, long long spin, double* ms) {
    hipStream_t s;
    if (mask) CK(hipExtStreamCreateWithCUMask(&s, 8, mask));
    else CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    CK(hipMemsetAsync(d, 0xff, (size_t)n * 2 * sizeof(unsigned), s));
    CK(hipStreamSynchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    where<<<n, 64, LDS, s>>>(d, spin);
    CK(hipGetLastError());
    CK(hipStreamSynchronize(s));
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CK(hipMemcpy(h.data(), d, (size_t)n * 2 * sizeof(unsigned), hipMemcpyDeviceToHost));
    CK(hipStreamDestroy(s));
  };
  // 1. each mask bit alone
  printf("1. mask bit c alone -> se.sa.wgp.simd of its WG (rows: 32-bit words, columns: bits)\n");
  std::vector<unsigned> rmsg(256), rhw(256);
  for (int w = 0; w < 8; w++) {
    printf("word %d:", w);
    for (int b = 0; b < 32; b++) {
      uint32_t m[8] = {};
      m[w] = 1u << b;
      run(m, 1, 1000, nullptr);
      const Place q = place(h[0], h[1]);
      rmsg[32 * w + b] = h[0];
      rhw[32 * w + b] = h[1];
      printf(" %d.%d.%d.%d", q.se, q.sa, q.wgp, q.simd);
    }
    printf("\n");
  }
  printf("1b. raw s_sendmsg_rtn 0x87 >> 4 of each bit (rows: words):\n");
  for (int w = 0; w < 8; w++) {
    printf("word %d:", w);
    for (int b = 0; b < 32; b++) printf(" %x", rmsg[32 * w + b] >> 4);
    printf("\n");
  }
  printf("1c. raw HW_ID1 of bits 0..7: ");
  for (int b = 0; b < 8; b++) printf(" %08x", rhw[b]);
  printf("; raw msg of bits 0..7:");
  for (int b = 0; b < 8; b++) printf(" %08x", rmsg[b]);
  printf("\n");
  {
    std::map<long long, int> seen;
    int dup = 0;
    for (int c = 0; c < 256; c++) dup += seen[((long long)rmsg[c] << 32) | (rhw[c] & 0x3ff00u)]++ > 0;
    printf("1d. %zu distinct (msg, HW_ID1 bits 17:8) over the 256 bits, %d repeats\n", seen.size(), dup);
  }
  // 2. no mask, 256 WGs
  {
    double ms;
    run(nullptr, 256, 100000, &ms);
    printf("2. no mask, 256 WGs of 1 ms: %.2f ms; block b -> se.sa.wgp.simd, b = 0..63:\n  ", ms);
    for (int b = 0; b < 64; b++) {
      const Place q = place(h[2 * b], h[2 * b + 1]);
      printf(" %d.%d.%d.%d", q.se, q.sa, q.wgp, q.simd);
      if (b % 16 == 15) printf("\n  ");
    }
    std::map<int, int> per_se;
    std::map<long long, int> slots;
    for (int b = 0; b < 256; b++) {
      const Place q = place(h[2 * b], h[2 * b + 1]);
      per_se[q.se]++;
      slots[((long long)q.se << 16) | (q.sa << 8) | (q.wgp << 2) | q.simd]++;
    }
    printf("WGs a shader engine:");
    for (auto& kv : per_se) printf(" %d:%d", kv.first, kv.second);
    printf(" | %zu distinct se.sa.wgp.simd\n", slots.size());
    printf("block b -> raw msg >> 4 for b < 32:");
    for (int b = 0; b < 32; b++) printf(" %x", h[2 * b] >> 4);
    printf("\n");
  }
  // 3. CX_G12PROBE's masks (c3ad0b79's: cells (word, bit % 8), then the words / SA-0 halves of cx_layer now)
  for (int g12 : {128, 112, 96, -128, -112, -96, -144, -160}) {
    uint32_t ma[8] = {}, mb[8] = {};
    const int m = abs(g12) / 8;
    if (g12 > 0) {
      for (int c = 0; c < 256; c++) {
        const int b = c / 32, x = c % 8, j = c % 32 / 8;
        const int cnt = m / 8 + ((x - b + 8) % 8 < m % 8 ? 1 : 0);
        (j < cnt ? mb : ma)[b] |= 1u << (c % 32);
      }
    } else {
      for (int w = 0; w < m / 4; w++) mb[w] = 0xffffffffu;
      if (m % 4) mb[m / 4] = 0x0000ffffu;
      for (int w = 0; w < 8; w++) ma[w] = ~mb[w];
    }
    for (int side = 0; side < 2; side++) {
      const int n = side ? 256 - abs(g12) : abs(g12);
      double ms;
      run(side ? ma : mb, n, 100000, &ms);
      std::map<int, int> per_se;
      std::map<long long, int> slots;
      for (int b = 0; b < n; b++) {
        const Place q = place(h[2 * b], h[2 * b + 1]);
        per_se[q.se]++;
        slots[((long long)q.se << 16) | (q.sa << 8) | (q.wgp << 2) | q.simd]++;
      }
      printf("3. %s mask of CX_G12PROBE=%d (%s): %d WGs of 1 ms in %.2f ms, %zu distinct places; WGs a shader engine:",
             side ? "GEMM1" : "GEMM2", abs(g12), g12 > 0 ? "cells" : "words", n, ms, slots.size());
      for (auto& kv : per_se) printf(" %d:%d", kv.first, kv.second);
      printf("\n");
    }
  }
  printf("===CUMAP_DONE\n");
  return 0;
}
