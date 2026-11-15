// Load-path microbenchmark (gfx1250): WG b streams its contiguous chunk of a ~2.4 GB buffer through an NS-slot LDS
// ring of 64-KB stages (512 rows of 128 B, the shape of a GEMM1 weight stage), no compute; one WG a CU.
// Mode 0: async b128 loads, each thread 16 of 16 B a stage (GEMM1's weight loads); mode 1: TDM, each wave one
// 64-row tile a stage; mode 2: TDM, wave 0 one 512-row tile a stage. SAME=1: every WG reads WG 0's chunk (L2 hits).
// After the stream every thread compares its 16-B chunks of the last stage with global memory.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_ldbw cx_ldbw.hip ; Run: ./cx_ldbw
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>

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
typedef __attribute__((address_space(3))) uint8_t l_u8;
typedef __attribute__((address_space(3))) v4i l_v4i;
typedef __attribute__((address_space(1))) v4i g_v4i;

constexpr int STG = 65536, ROWB = 128, NT = 256;

__device__ __forceinline__ void ald(const uint8_t* src, l_u8* dst) {
  __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)src, (l_v4i*)dst, 0, 0);
}
// TDM load: rows x 128 B, contiguous in global memory, to LDS at byte lds (same 128-B pitch)
__device__ __forceinline__ void tdm_ld(uint32_t lds, const uint8_t* g, int rows) {
  const uint64_t v = (uint64_t)g;
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(lds);
  g0.globalAddr(((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(v >> 32)) << 32) |
                (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)v));
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(2);  // 4-B elements
  g1.tensorDim0(ROWB / 4);
  g1.tensorDim1(rows);
  g1.tileDim0(ROWB / 4);
  g1.tileDim1(rows);
  g1.tensorDim0Stride(ROWB / 4);
  const v4i z4 = {0, 0, 0, 0};
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_load_to_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0);
}
template <int MODE>
__device__ __forceinline__ void wait_n(int n) {  // at most n stages of this wave's loads in flight (n in 0..3)
  if constexpr (MODE == 0) {
    if (n >= 3) __builtin_amdgcn_s_wait_asynccnt(48);
    else if (n == 2) __builtin_amdgcn_s_wait_asynccnt(32);
    else if (n == 1) __builtin_amdgcn_s_wait_asynccnt(16);
    else __builtin_amdgcn_s_wait_asynccnt(0);
  } else {
    if (n >= 3) __builtin_amdgcn_s_wait_tensorcnt(3);
    else if (n == 2) __builtin_amdgcn_s_wait_tensorcnt(2);
    else if (n == 1) __builtin_amdgcn_s_wait_tensorcnt(1);
    else __builtin_amdgcn_s_wait_tensorcnt(0);
  }
}
// AH: stages of loads a wave leaves in flight when it waits for the next one (GEMM1's ring: NS - 3)
template <int MODE, int NS, int AH = NS - 2>
__global__ void __launch_bounds__(NT, 1) ldbw(const uint8_t* src, size_t chunk, int same, unsigned long long* bad) {
  extern __shared__ __align__(16) uint8_t smem[];
  l_u8* const base = (l_u8*)smem;
  const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const uint8_t* const g = src + (same ? 0 : (size_t)blockIdx.x * chunk);
  const int nst = (int)(chunk / STG);
  auto issue = [&](int s) __attribute__((always_inline)) {
    l_u8* const st = base + (s % NS) * STG;
    const uint8_t* const gs = g + (size_t)s * STG;
    if constexpr (MODE == 0) {
#pragma unroll
      for (int p = 0; p < 16; p++) ald(gs + p * 4096 + tid * 16, st + p * 4096 + tid * 16);
    } else if constexpr (MODE == 1) {
      tdm_ld((uint32_t)(uintptr_t)(st + wave * 8192), gs + wave * 8192, 64);
    } else {
      if (wave == 0) tdm_ld((uint32_t)(uintptr_t)st, gs, 512);
    }
  };
  for (int s = 0; s < NS - 1 && s < nst; s++) issue(s);
  for (int s = 0; s < nst; s++) {
    // stage s landed: of this wave's loads at most the stages s + 1 .. min(s + AH, nst - 1) still in flight
    wait_n<MODE>(std::min(AH, nst - 1 - s));
    __syncthreads();
    if (s + NS - 1 < nst) issue(s + NS - 1);
  }
  if constexpr (MODE == 0) __builtin_amdgcn_s_wait_asynccnt(0);
  else __builtin_amdgcn_s_wait_tensorcnt(0);
  __syncthreads();
  const int s = nst - 1;
  const l_u8* const st = base + (s % NS) * STG;
  const uint8_t* const gs = g + (size_t)s * STG;
  unsigned long long nb = 0;
  for (int p = 0; p < 16; p++) {
    const v4i a = *(const l_v4i*)(st + p * 4096 + tid * 16);
    const v4i b = *(const v4i*)(gs + p * 4096 + tid * 16);
    nb += (a[0] != b[0]) + (a[1] != b[1]) + (a[2] != b[2]) + (a[3] != b[3]);
  }
  if (nb) atomicAdd(bad, nb);
}
// GEMM1-tail-shaped stream: WG b = (token tile b / nwt, weight tile b % nwt); a stage = WR weight rows (own region of
// the buffer), TR token rows (the token tile's region, shared by its nwt WGs) and (WR + TR) x 8 B of scales, each
// 128 B a row; 28 stages (H = 7168 in 256-K steps). Loads only, the ring as in GEMM1 (NS - 3 stages ahead at the wait).
// NOX: no token-row loads; NOS: no scale loads.
constexpr int KST = 28;
// DM (scale loads of lanes past the scales): 0 = one 16-B dummy LDS target and global chunk 0 for all (GEMM1);
// 1 = a dummy 16-B LDS slot and global chunk of its own each; 2 = no load: the waves whose scale loads are all past
// the end skip them, each wave waiting with its own count
template <int WR, int TR, int NS, bool NOX = false, bool NOS = false, int DM = 0>
__global__ void __launch_bounds__(NT, 1) ldg1(const uint8_t* W, const uint8_t* X, const uint8_t* S, int nwt,
                                              const int* nreal) {
  if (nreal && (int)blockIdx.x >= __builtin_amdgcn_readfirstlane(*nreal)) return;  // a grid sized by a bound
  extern __shared__ __align__(16) uint8_t smem[];
  l_u8* const base = (l_u8*)smem;
  constexpr int AREG = WR * 128, BREG = TR * 128, SREG = (WR + TR) * 8, STG1 = AREG + BREG + SREG;
  constexpr int LA = WR * 8 / NT, LB = TR * 8 / NT, NSC = (WR + TR) / 2;
  constexpr int LS = (NSC + NT - 1) / NT, LPS = LA + (NOX ? 0 : LB) + (NOS ? 0 : LS);
  static_assert(TR * 8 % NT == 0 && WR * 8 % NT == 0, "rows");
  static_assert((NS - 3) * LPS <= 63, "asynccnt");
  l_u8* const dummy = base + NS * STG1;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  // DM 2: scale loads of this wave a stage (pass p has a chunk p NT + 32 wave + lane < NSC for p < nls)
  const int nls = DM == 2 ? (32 * wave < NSC ? (NSC - 32 * wave + NT - 1) / NT : 0) : LS;
  const int tile = blockIdx.x / nwt;
  const uint8_t* const wg = W + (size_t)blockIdx.x * KST * AREG;
  const uint8_t* const xg = X + (size_t)tile * KST * BREG;
  const uint8_t* const sg = S + (size_t)blockIdx.x * KST * SREG;
  auto issue = [&](int s) __attribute__((always_inline)) {
    l_u8* const st = base + (s % NS) * STG1;
#pragma unroll
    for (int p = 0; p < LA; p++) ald(wg + (size_t)s * AREG + p * 4096 + tid * 16, st + p * 4096 + tid * 16);
    if constexpr (!NOX) {
#pragma unroll
      for (int p = 0; p < LB; p++) {
        const int c = p * NT + tid;
        ald(xg + (size_t)s * BREG + c * 16, st + AREG + c * 16);
      }
    }
    if constexpr (!NOS) {  // DM 0 / 1: every lane issues LS loads (the masked ones to a dummy LDS target)
#pragma unroll
      for (int p = 0; p < LS; p++) {
        const int c = p * NT + tid;
        const bool ok = c < NSC;
        if constexpr (DM == 0) {
          ald(sg + (size_t)s * SREG + (ok ? c : 0) * 16, ok ? st + AREG + BREG + c * 16 : dummy);
        } else if constexpr (DM == 1) {
          ald(sg + (size_t)s * SREG + (ok ? c : tid) * 16, ok ? st + AREG + BREG + c * 16 : dummy + tid * 16);
        } else {
          if (p < nls && ok) ald(sg + (size_t)s * SREG + c * 16, st + AREG + BREG + c * 16);
        }
      }
    }
  };
  // wait until at most k stages of this wave's loads are in flight (DM 2: a wave's own count a stage)
  auto waitk = [&](int k) __attribute__((always_inline)) {
    if constexpr (DM == 2 && !NOS) {
      if (nls == LS) {
        if (k >= 3) __builtin_amdgcn_s_wait_asynccnt(3 * LPS);
        else if (k == 2) __builtin_amdgcn_s_wait_asynccnt(2 * LPS);
        else if (k == 1) __builtin_amdgcn_s_wait_asynccnt(LPS);
        else __builtin_amdgcn_s_wait_asynccnt(0);
      } else if (nls == LS - 1) {
        if (k >= 3) __builtin_amdgcn_s_wait_asynccnt(3 * (LPS - 1));
        else if (k == 2) __builtin_amdgcn_s_wait_asynccnt(2 * (LPS - 1));
        else if (k == 1) __builtin_amdgcn_s_wait_asynccnt(LPS - 1);
        else __builtin_amdgcn_s_wait_asynccnt(0);
      } else {
        if (k >= 3) __builtin_amdgcn_s_wait_asynccnt(3 * (LPS - 2));
        else if (k == 2) __builtin_amdgcn_s_wait_asynccnt(2 * (LPS - 2));
        else if (k == 1) __builtin_amdgcn_s_wait_asynccnt(LPS - 2);
        else __builtin_amdgcn_s_wait_asynccnt(0);
      }
    } else {
      if (k >= 3) __builtin_amdgcn_s_wait_asynccnt(3 * LPS);
      else if (k == 2) __builtin_amdgcn_s_wait_asynccnt(2 * LPS);
      else if (k == 1) __builtin_amdgcn_s_wait_asynccnt(LPS);
      else __builtin_amdgcn_s_wait_asynccnt(0);
    }
  };
  static_assert(DM != 2 || LS <= 2, "DM 2: LS - nls in 0..2");
  for (int s = 0; s < NS - 1; s++) issue(s);
  for (int s = 0; s < KST; s++) {
    waitk(std::min(NS - 3, KST - 1 - s));
    __syncthreads();
    if (s + NS - 1 < KST) issue(s + NS - 1);
  }
  __builtin_amdgcn_s_wait_asynccnt(0);
}
// bound > 0: a grid of bound x nwt WGs, the first ntile x nwt of them real (count read from *nreal on the device)
static int* g_nreal = nullptr;
static int g_bound = 0;
template <int WR, int TR, int NS, bool NOX = false, bool NOS = false, int DM = 0>
static void g1launch(int ntile, int nwt, const uint8_t* W, const uint8_t* X, const uint8_t* S, hipStream_t st,
                     int slot = 0) {
  constexpr int LDS = NS * (WR * 128 + TR * 128 + (WR + TR) * 8) + (DM == 1 ? 4096 : 16);
  static_assert(LDS <= 327680, "LDS");
  static bool set = false;
  if (!set) {
    CK(hipFuncSetAttribute((const void*)ldg1<WR, TR, NS, NOX, NOS, DM>, hipFuncAttributeMaxDynamicSharedMemorySize,
                           LDS));
    set = true;
  }
  if (g_bound > 0)
    ldg1<WR, TR, NS, NOX, NOS, DM><<<g_bound * nwt, NT, LDS, st>>>(W, X, S, nwt, g_nreal + slot);
  else
    ldg1<WR, TR, NS, NOX, NOS, DM><<<ntile * nwt, NT, LDS, st>>>(W, X, S, nwt, nullptr);
}
// the 1K tails: 10 tiles of 32 tokens, 51 of 64, 45 of 128 (512-, 512-, 256-row weight tiles), each kernel in its own
// part of the weight, token and scale buffers
constexpr size_t MB = 1 << 20;
template <bool NOX, bool NOS, int DM = 0>
static void g1case(const char* name, int which, const uint8_t* W, const uint8_t* X, const uint8_t* S,
                   hipStream_t* st) {
  hipEvent_t e0, e1, ej[3];
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  for (int k = 0; k < 3; k++) CK(hipEventCreateWithFlags(&ej[k], hipEventDisableTiming));
  auto go = [&]() {
    CK(hipEventRecord(e0, st[0]));
    for (int k = 1; k < 3; k++) CK(hipStreamWaitEvent(st[k], e0, 0));
    if (which & 1) g1launch<512, 32, 4, NOX, NOS, DM>(10, 12, W, X, S, st[0], 0);
    if (which & 2) g1launch<512, 64, 4, NOX, NOS, DM>(51, 12, W + 224 * MB, X + 2 * MB, S + 16 * MB, st[1], 1);
    if (which & 4) g1launch<256, 128, 6, NOX, NOS, DM>(45, 24, W + 1352 * MB, X + 16 * MB, S + 96 * MB, st[2], 2);
    for (int k = 1; k < 3; k++) {
      CK(hipEventRecord(ej[k], st[k]));
      CK(hipStreamWaitEvent(st[0], ej[k], 0));
    }
    CK(hipEventRecord(e1, st[0]));
  };
  go();
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());
  std::vector<float> t;
  for (int rep = 0; rep < 7; rep++) {
    go();
    CK(hipEventSynchronize(e1));
    float ms;
    CK(hipEventElapsedTime(&ms, e0, e1));
    t.push_back(ms * 1e3f);
  }
  std::sort(t.begin(), t.end());
  const double wb = ((which & 1) ? 120.0 * 512 : 0) + ((which & 2) ? 612.0 * 512 : 0) + ((which & 4) ? 1080.0 * 256 : 0);
  const double bytes = wb * 128 * KST;
  printf("ldg1 %-34s: best %.1f us median %.1f us -> weights %.0f MB at %.2f TB/s (best)\n", name, t[0], t[3],
         bytes / 1e6, bytes / (t[0] * 1e-6) / 1e12);
}
__global__ void fill(uint32_t* p, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)(i * 2654435761u) ^ (uint32_t)(i >> 7);
}
template <int MODE, int NS, int AH = NS - 2>
static void run(const char* name, const uint8_t* d, size_t chunk, int nwg, int same, unsigned long long* dbad) {
  constexpr int LDS = NS * STG;
  CK(hipFuncSetAttribute((const void*)ldbw<MODE, NS, AH>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS));
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  CK(hipMemset(dbad, 0, sizeof(unsigned long long)));
  ldbw<MODE, NS, AH><<<nwg, NT, LDS>>>(d, chunk, same, dbad);  // warm-up
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());
  std::vector<float> t;
  for (int rep = 0; rep < 7; rep++) {
    CK(hipEventRecord(e0));
    ldbw<MODE, NS, AH><<<nwg, NT, LDS>>>(d, chunk, same, dbad);
    CK(hipEventRecord(e1));
    CK(hipEventSynchronize(e1));
    float ms;
    CK(hipEventElapsedTime(&ms, e0, e1));
    t.push_back(ms * 1e3f);
  }
  // the same kernel 20 times back to back, timed by one event pair and by the host clock around the same launches
  CK(hipDeviceSynchronize());
  const auto h0 = std::chrono::steady_clock::now();
  CK(hipEventRecord(e0));
  for (int rep = 0; rep < 20; rep++) ldbw<MODE, NS, AH><<<nwg, NT, LDS>>>(d, chunk, same, dbad);
  CK(hipEventRecord(e1));
  CK(hipEventSynchronize(e1));
  const double hus = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / 20;
  float ms20;
  CK(hipEventElapsedTime(&ms20, e0, e1));
  unsigned long long bad = 0;
  CK(hipMemcpy(&bad, dbad, sizeof(bad), hipMemcpyDeviceToHost));
  std::sort(t.begin(), t.end());
  const double bytes = (double)chunk * nwg;
  printf("ldbw %-28s same %d: best %.1f us median %.1f us -> %.2f TB/s (best); check %llu bad words\n", name, same,
         t[0], t[3], bytes / (t[0] * 1e-6) / 1e12, bad);
  printf("     20 back to back: events %.1f us a run, host clock %.1f us a run -> %.2f TB/s (host)\n", ms20 * 1e3 / 20,
         hus, bytes / (hus * 1e-6) / 1e12);
}
int main() {
  int ncu = 0;
  CK(hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, 0));
  const size_t chunk = (size_t)144 * STG;  // 9 MiB a WG
  const size_t total = chunk * ncu;
  printf("CUs %d, %zu MB streamed a run\n", ncu, total >> 20);
  uint8_t* d = nullptr;
  CK(hipMalloc((void**)&d, total));
  fill<<<4096, 256>>>((uint32_t*)d, total / 4);
  unsigned long long* dbad = nullptr;
  CK(hipMalloc((void**)&dbad, sizeof(unsigned long long)));
  CK(hipDeviceSynchronize());
  const int only = getenv("LDBW_MODE") ? atoi(getenv("LDBW_MODE")) : -1;
  if (only == 8) {
    uint8_t *X = nullptr, *S = nullptr;
    CK(hipMalloc((void**)&X, 40 * MB));
    CK(hipMalloc((void**)&S, 192 * MB));
    fill<<<4096, 256>>>((uint32_t*)X, 40 * MB / 4);
    fill<<<4096, 256>>>((uint32_t*)S, 192 * MB / 4);
    hipStream_t st[3];
    for (int k = 0; k < 3; k++) CK(hipStreamCreateWithFlags(&st[k], hipStreamNonBlocking));
    CK(hipDeviceSynchronize());
    g1case<false, false>("tail32 512x32 ns4 alone", 1, d, X, S, st);
    g1case<false, false>("tail64 512x64 ns4 alone", 2, d, X, S, st);
    g1case<false, false>("tail128 256x128 ns6 alone", 4, d, X, S, st);
    g1case<false, false>("all three, 3 streams", 7, d, X, S, st);
    g1case<true, false>("all three, no token-row loads", 7, d, X, S, st);
    g1case<false, true>("all three, no scale loads", 7, d, X, S, st);
    g1case<true, true>("all three, weights only", 7, d, X, S, st);
    printf("===LDBW_DONE\n");
    return 0;
  }
  if (only == 9) {  // grids sized by a bound of 96 tiles a kind, the real WG counts read on the device
    uint8_t *X = nullptr, *S = nullptr;
    CK(hipMalloc((void**)&X, 40 * MB));
    CK(hipMalloc((void**)&S, 192 * MB));
    fill<<<4096, 256>>>((uint32_t*)X, 40 * MB / 4);
    fill<<<4096, 256>>>((uint32_t*)S, 192 * MB / 4);
    const int hreal[3] = {120, 612, 1080};
    CK(hipMalloc((void**)&g_nreal, sizeof(hreal)));
    CK(hipMemcpy(g_nreal, hreal, sizeof(hreal), hipMemcpyHostToDevice));
    hipStream_t st[3];
    for (int k = 0; k < 3; k++) CK(hipStreamCreateWithFlags(&st[k], hipStreamNonBlocking));
    CK(hipDeviceSynchronize());
    for (int rnd = 0; rnd < 3; rnd++) {
      g_bound = 0;
      g1case<false, false>("all three, exact grids", 7, d, X, S, st);
      g_bound = 96;
      g1case<false, false>("all three, grids of 96 tiles a kind", 7, d, X, S, st);
    }
    printf("===LDBW_DONE\n");
    return 0;
  }
  for (int same = 0; same < 2; same++) {
    if (only < 0 || only == 0) run<0, 4>("async b128 ns4", d, chunk, ncu, same, dbad);
    if (only < 0 || only == 1) run<1, 4>("TDM wave 64 rows ns4", d, chunk, ncu, same, dbad);
    if (only < 0 || only == 2) run<2, 4>("TDM wave0 512 rows ns4", d, chunk, ncu, same, dbad);
    if (only < 0 || only == 3) run<1, 5>("TDM wave 64 rows ns5", d, chunk, ncu, same, dbad);
    if (only < 0 || only == 4) run<0, 5>("async b128 ns5", d, chunk, ncu, same, dbad);
    if (only == 7) {  // one GEMM1 tile's K loop (28 stages) a WG, 5 WGs a CU: what refilling the ring per WG costs
      run<0, 4>("async ns4 28 st x 5 WG/CU", d, (size_t)28 * STG, ncu * 5, same, dbad);
      run<0, 4>("async ns4 140 st x 1 WG/CU", d, (size_t)140 * STG, ncu, same, dbad);
      run<0, 4>("async ns4 14 st x 10 WG/CU", d, (size_t)14 * STG, ncu * 10, same, dbad);
    }
    if (only == 5 || only == 6) {
      run<0, 4, 1>("async ns4 ahead 1", d, chunk, ncu, same, dbad);
      run<0, 4, 2>("async ns4 ahead 2", d, chunk, ncu, same, dbad);
      run<0, 3, 1>("async ns3 ahead 1", d, chunk, ncu, same, dbad);
      run<0, 5, 1>("async ns5 ahead 1", d, chunk, ncu, same, dbad);
      run<0, 5, 3>("async ns5 ahead 3", d, chunk, ncu, same, dbad);
    }
  }
  printf("===LDBW_DONE\n");
  return 0;
}
