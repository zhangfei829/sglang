// TDM scatter store with LDS row padding (gfx1250): how pad_interval / pad_amount change where the 8 tile rows are read
// from in LDS. Every LDS dword holds its own index (4-B elements, 128 a 512-B row; all 320 KB allocated, so no setting
// reads past the allocation), so each output element says which LDS dword it came from. One wave, one op per setting;
// tile rows go to global rows idx[i] (one index out of bounds: dropped).
// Prints, per setting, the LDS element each of rows 0-1 starts at and the first skip inside row 0.
// Then, with 2+ GPUs, one store into GPU 1's memory.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_tdmpad cx_tdmpad.hip ; Run: ./cx_tdmpad
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
typedef __attribute__((address_space(3))) uint32_t l_u32;

constexpr int RE = 128, NR = 8, OUT_ROWS = 16, BOUND = 12, LDS_E = 81920;  // row elements, rows, LDS dwords

// pad_on < 0: no pad fields, but the LDS tile rows are -pad_on dwords longer than the global rows (clipped by the bound)
__global__ void __launch_bounds__(32) k(uint32_t* out, int pad_on, int pi, int pa) {
  extern __shared__ __align__(16) uint8_t smem[];
  l_u32* const base = (l_u32*)smem;
  for (int i = threadIdx.x; i < LDS_E; i += 32) base[i] = (uint32_t)i;
  __syncthreads();
  // tile rows 0..7 -> global rows 5, 0, 7, 2, BOUND (the first index past the end: dropped), 3, 1, 6
  const v4i i0{5, 0, 7, 2}, i1{BOUND, 3, 1, 6};
  const uint64_t v = (uint64_t)out;
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr((uint32_t)(uintptr_t)base);
  g0.globalAddr(((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(v >> 32)) << 32) |
                (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)v));
  g0.gatherMode(1, 1);
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(2);
  if (pad_on > 0) {
    g1.padEnable(true);
    g1.padInterval(pi);
    g1.padAmount(pa);
  }
  g1.tensorDim0(RE);
  g1.tensorDim1(BOUND);
  g1.tileDim0(RE + (pad_on < 0 ? -pad_on : 0));
  g1.tileDim1(NR);
  g1.tensorDim0Stride(RE);
  const v8i z8{0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, i0, i1, z8, 0);
  asm volatile("s_nop 0");
  __builtin_amdgcn_s_wait_tensorcnt(0);
}

static const int IDX[NR] = {5, 0, 7, 2, BOUND, 3, 1, 6};

static std::vector<uint32_t> run(uint32_t* out, int pad_on, int pi, int pa) {
  CK(hipMemset(out, 0xFF, (size_t)OUT_ROWS * RE * 4));
  CK(hipDeviceSynchronize());
  k<<<1, 32, LDS_E * 4>>>(out, pad_on, pi, pa);
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());
  std::vector<uint32_t> h((size_t)OUT_ROWS * RE);
  CK(hipMemcpy(h.data(), out, h.size() * 4, hipMemcpyDeviceToHost));
  return h;
}
// tile row i as stored (global row IDX[i]); returns its first LDS dword, writes the first skip inside the row
static int row_start(const std::vector<uint32_t>& h, int i, int* skip_at, int* skip_by) {
  const uint32_t* r = h.data() + (size_t)IDX[i] * RE;
  *skip_at = -1;
  *skip_by = 0;
  for (int c = 1; c < RE; c++)
    if (r[c] != r[c - 1] + 1) {
      *skip_at = c;
      *skip_by = (int)r[c] - (int)r[c - 1] - 1;
      break;
    }
  return (int)r[0];
}
static bool dropped_ok(const std::vector<uint32_t>& h) {
  for (int g = 0; g < OUT_ROWS; g++) {
    bool written = false;
    for (int i = 0; i < NR; i++) written |= IDX[i] == g && IDX[i] < BOUND;
    if (!written)
      for (int c = 0; c < RE; c++)
        if (h[(size_t)g * RE + c] != 0xFFFFFFFFu) return false;
  }
  return true;
}

int main() {
  int nd = 0;
  CK(hipGetDeviceCount(&nd));
  CK(hipSetDevice(0));
  CK(hipFuncSetAttribute((const void*)k, hipFuncAttributeMaxDynamicSharedMemorySize, LDS_E * 4));
  uint32_t* out;
  CK(hipMalloc(&out, (size_t)OUT_ROWS * RE * 4));
  int sa, sb;
  {
    const auto h = run(out, 0, 0, 0);
    const int r0 = row_start(h, 0, &sa, &sb), r1 = row_start(h, 1, &sa, &sb);
    printf("no padding: row 0 at LDS element %d, row 1 at %d, skip in row 1 at %d (+%d), unwritten rows %s\n", r0, r1,
           sa, sb, dropped_ok(h) ? "untouched" : "WRITTEN");
  }
  for (const int ex : {4, 8}) {
    const auto h = run(out, -ex, 0, 0);
    bool ok = dropped_ok(h);
    for (int i = 0; i < NR && ok; i++)
      if (IDX[i] < BOUND) ok = row_start(h, i, &sa, &sb) == i * (RE + ex) && sa < 0;
    printf("LDS tile rows %d dwords, global rows %d: %s\n", RE + ex, RE, ok ? "rows match (tail clipped)" : "MISMATCH");
  }
  if (nd >= 2) {
    int can = 0;
    CK(hipDeviceCanAccessPeer(&can, 0, 1));
    if (can) {
      CK(hipDeviceEnablePeerAccess(1, 0));
      CK(hipSetDevice(1));
      uint32_t* po;
      CK(hipMalloc(&po, (size_t)OUT_ROWS * RE * 4));
      CK(hipSetDevice(0));
      const auto h = run(po, -4, 0, 0);
      bool ok = dropped_ok(h);
      for (int i = 0; i < NR && ok; i++)
        if (IDX[i] < BOUND) ok = row_start(h, i, &sa, &sb) == i * (RE + 4) && sa < 0;
      printf("peer (GPU 0 LDS -> GPU 1 memory): %s\n", ok ? "rows match" : "MISMATCH");
      CK(hipSetDevice(1));
      CK(hipFree(po));
    } else {
      printf("GPU 0 cannot access GPU 1\n");
    }
  }
  CK(hipSetDevice(0));
  CK(hipFree(out));
  printf("===TDMPAD_DONE\n");
  return 0;
}
