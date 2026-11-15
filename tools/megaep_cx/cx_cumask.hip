// Which CUs does a stream's CU mask (hipExtStreamCreateWithCUMask) leave a kernel? For each mask, a kernel of as
// many WGs as the mask has bits (each with LDS enough that only one fits a CU) spins SPIN us a WG: its time shows
// how many ran at once, and the distinct (XCD = WG index % 8, __smid()) pairs which CUs they got.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_cumask cx_cumask.hip ; Run: ./cx_cumask [spin_us]
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <set>
#include <vector>

#define CK(x)                                                               \
  do {                                                                      \
    hipError_t e_ = (x);                                                    \
    if (e_ != hipSuccess) {                                                 \
      printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__); \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

constexpr int LDS = 200 * 1024;

__global__ void spin(uint32_t* id, uint64_t ticks) {
  extern __shared__ uint8_t smem[];
  if (threadIdx.x == 0) {
    smem[0] = 1;
    const uint64_t t0 = wall_clock64();
    while (wall_clock64() - t0 < ticks) __builtin_amdgcn_s_sleep(8);
    id[blockIdx.x] = (blockIdx.x % 8) * 4096 + __smid() + smem[0] - 1;
  }
}

int main(int argc, char** argv) {
  const double spin_us = argc > 1 ? atof(argv[1]) : 50.0;
  CK(hipSetDevice(0));
  hipDeviceProp_t p;
  CK(hipGetDeviceProperties(&p, 0));
  const int ncu = p.multiProcessorCount;
  int wck = 0;  // kHz
  CK(hipDeviceGetAttribute(&wck, hipDeviceAttributeWallClockRate, 0));
  printf("CUs %d, wall clock %d kHz, spin %.0f us a WG, %d B LDS a WG\n", ncu, wck, spin_us, LDS);
  CK(hipFuncSetAttribute((const void*)spin, hipFuncAttributeMaxDynamicSharedMemorySize, LDS));
  const uint64_t ticks = (uint64_t)(spin_us * wck / 1000.0);
  uint32_t* did = nullptr;
  CK(hipMalloc(&did, 4096 * sizeof(uint32_t)));
  struct M {
    const char* name;
    std::vector<uint32_t> m;
  };
  std::vector<M> ms;
  auto add = [&](const char* name, auto pred) {
    M x{name, std::vector<uint32_t>((ncu + 31) / 32, 0)};
    for (int c = 0; c < ncu; c++)
      if (pred(c)) x.m[c / 32] |= 1u << (c % 32);
    ms.push_back(x);
  };
  add("all", [](int) { return true; });
  add("c%32%8 == c/32 (cx_stage2 forwarder)", [](int c) { return c % 32 % 8 == c / 32; });
  add("not that (cx_stage2 GEMM2)", [](int c) { return c % 32 % 8 != c / 32; });
  add("c < 32", [](int c) { return c < 32; });
  add("c >= 32", [](int c) { return c >= 32; });
  add("c % 8 == 0", [](int c) { return c % 8 == 0; });
  add("c % 8 != 0", [](int c) { return c % 8 != 0; });
  add("c % 32 < 4", [](int c) { return c % 32 < 4; });
  add("c % 32 >= 4", [](int c) { return c % 32 >= 4; });
  add("c < 128", [](int c) { return c < 128; });
  for (const M& x : ms) {
    int nb = 0;
    for (uint32_t w : x.m) nb += __builtin_popcount(w);
    hipStream_t s;
    CK(hipExtStreamCreateWithCUMask(&s, (uint32_t)x.m.size(), x.m.data()));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    float best = 1e30f;
    std::vector<uint32_t> id(nb);
    for (int rep = 0; rep < 3; rep++) {
      CK(hipMemset(did, 0xff, nb * sizeof(uint32_t)));
      CK(hipDeviceSynchronize());
      CK(hipEventRecord(e0, s));
      spin<<<nb, 64, LDS, s>>>(did, ticks);
      CK(hipEventRecord(e1, s));
      CK(hipEventSynchronize(e1));
      float ms_ = 0;
      CK(hipEventElapsedTime(&ms_, e0, e1));
      best = std::min(best, ms_);
    }
    CK(hipMemcpy(id.data(), did, nb * sizeof(uint32_t), hipMemcpyDeviceToHost));
    std::set<uint32_t> u(id.begin(), id.end());
    std::set<uint32_t> xcd;
    for (uint32_t v : id) xcd.insert(v / 4096);
    printf("%-40s bits %3d: %8.1f us = %5.2f spins -> ~%5.1f WGs at once; distinct (XCD, smid) %3zu over %zu XCDs\n",
           x.name, nb, best * 1e3, best * 1e3 / spin_us, nb / std::max(1.0, (double)(int)(best * 1e3 / spin_us + 0.5)),
           u.size(), xcd.size());
    CK(hipStreamDestroy(s));
  }
  printf("===CUMASK_PROBE_DONE\n");
  return 0;
}
