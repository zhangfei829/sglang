// Remote-write microbenchmark (gfx1250, 4 GPUs, one process, peer access): every GPU at once writes BYTES into each of
// the other 3 GPUs (WG b writes peer b % 3), 16-B stores, one WG a CU per peer group. Patterns:
//   0: contiguous; each peer's region is filled front to back
//   1: GEMM2-epilogue-like: a unit is 128 rows x one 512-B column (one of 28 in a row), the rows scattered over the
//      region, row pitch 14336 B (a bf16 7168-wide row); a WG writes whole units
//   2: as 1 with a 16384-B row pitch
//   3: local: as 0, into the GPU's own memory (3 x BYTES), no remote traffic
//   4: as 1, but each wave writes its 16 rows of a unit with two TDM scatter stores of 8 LDS rows (as the GEMM2
//      epilogue does) and waits for them before the next unit
//   5: as 4, a wave keeping up to 8 TDM stores in flight
//   6: as 4, but each TDM store writes 2 of its 8 rows (the other indices out of bounds): 4x the stores, same bytes
//   7: as 6, a wave keeping up to 32 TDM stores in flight
//   8: as 4, but the 128 rows of a unit consecutive in the region, and each wave writes its 16 with one TDM 2D tile store
//   9: as 8, but wave 0 writes all 128 rows of a unit with one TDM 2D tile store
//  10: as 4 (two TDM scatter stores of 8 rows a wave), but the 128 rows of a unit consecutive in the region, as 8
//  11: as 10, but a wave goes on to its next unit once at most CX_P2PINF (0, 2, 6, 14, 30 or 62) of its stores are
//      still in flight, instead of 0
//  12: as 5, but a WG writes its units to the peers in turn (unit u of WG b to peer (b + u) % peers) instead of
//      to one peer
//  13: waves 0-3 of a WG store as 5 (32 rows of a unit a wave), while waves 4-7 read the same bytes of the GPU's
//      own memory into LDS with 16-B async loads (32 a lane a unit, at most 31 in flight)
//  14: as 13, but every wave does both: its 16 rows of a unit's stores, then 16 async loads a lane
//  15: as 13, the loads only (waves 0-3 idle);  16: as 13, the stores only (waves 4-7 idle)
//  (13-16: CX_P2PLOOP=n reads each unit n times over, the stores staying at once; the GB/s count the stores)
//  17: remote reads: every wave reads its 16 rows of a unit from the peer's region into LDS (16-B async loads, at
//      most 15 in flight a wave), nothing stored;  18: as 17, from the GPU's own memory
//  19: as 17, with 16-B vector loads into registers (summed into one word a lane, written once at the end)
//  20: as 13, but waves 4-7 read the same bytes of the peer's region instead (remote reads: every GPU pushes to its
//      peers and pulls from them at once, so its memory sends twice the stores' bytes);  21: as 20, the loads only
// Patterns 8-11 store LDS row i of a WG (0-127, element e) as ((i * 263 + e) & 0xffff); CX_P2PCHK=1 checks every
// element the warm-up launch wrote (the regions set to 0xff bytes first).
// CX_P2PSEND / CX_P2PTO (GPU bit masks, default 15): only the GPUs in CX_P2PSEND write, each into those of CX_P2PTO
// other than itself (its WGs split evenly among them); patterns 0-2 and 4-10.
// CX_P2PUC=1 allocates the regions uncached (hipDeviceMallocUncached).
// CX_P2PLOOP=n: a launch of patterns 0, 3 and 8-11 writes its data n times over (one long launch, WGs resident);
// CX_P2PREPS: timed launches (default 10, 40 below 256 MB); CX_P2PSELF=1: patterns 4-10 write the GPU's own memory.
// Timed by the host clock around REPS back-to-back launches on all 4 GPUs (and per GPU by an event pair).
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_p2p cx_p2p.hip ; Run: ./cx_p2p MB_PER_PEER [patterns...]
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <algorithm>
#include <chrono>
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

constexpr int NR = 4, NT = 256, H = 7168, YTP = 528;
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) uint8_t l_u8;
typedef __attribute__((address_space(3))) v4i l_v4i;
typedef __attribute__((address_space(1))) v4i g_v4i;
struct Dst {
  uint8_t* p[3];
  int np;  // the regions in p, 1 .. 3
};

// TDM scatter store: 8 LDS rows (YTP bytes apart, from byte lds) -> rows i0, i1 of the bf16 tensor at g (H elements a
// row, bound rows), 256 elements a row (cx_gemm2.hip's tdm_rows)
__device__ __forceinline__ void tdm_rows(uint32_t lds, const uint16_t* g, v4i i0, v4i i1, uint32_t bound) {
  const uint64_t v = (uint64_t)g;
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(lds);
  g0.globalAddr(((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(v >> 32)) << 32) |
                (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)v));
  g0.gatherMode(1, 1);
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(1);
  g1.tensorDim0(256);
  g1.tensorDim1(bound);
  g1.tileDim0(YTP / 2);
  g1.tileDim1(8);
  g1.tensorDim0Stride(H);
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, i0, i1, z8, 0);
  asm volatile("s_nop 0");
}

// TDM 2D tile store: nr LDS rows (YTP bytes apart, from byte lds) -> the first nr rows of the bf16 tensor at g (H
// elements a row), 256 elements a row
__device__ __forceinline__ void tdm_tile(uint32_t lds, const uint16_t* g, uint32_t nr) {
  const uint64_t v = (uint64_t)g;
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(lds);
  g0.globalAddr(((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(v >> 32)) << 32) |
                (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)v));
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(1);
  g1.tensorDim0(256);
  g1.tensorDim1(nr);
  g1.tileDim0(YTP / 2);
  g1.tileDim1(nr);
  g1.tensorDim0Stride(H);
  const v4i z4 = {0, 0, 0, 0};
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0);
  asm volatile("s_nop 0");
}

// CX_P2PCHK: count the elements of the first n of a region (patterns 8-10) that differ from the LDS rows stored there
__global__ void chk(const uint16_t* r, size_t n, unsigned long long* bad) {
  unsigned long long b = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    b += r[i] != (uint16_t)((uint32_t)(i / H % 128) * 263 + (uint32_t)(i % 256));
  if (b) atomicAdd(bad, b);
}

__global__ void __launch_bounds__(NT) push(Dst d, size_t bytes, int pat, uint32_t pitch, int loops, int inf,
                                           const uint8_t* own) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int peer = blockIdx.x % d.np, blk = blockIdx.x / d.np, nblk = gridDim.x / d.np;
  uint8_t* const dst = d.p[peer];
  const uint4 v = make_uint4(threadIdx.x, blockIdx.x, 1, 2);
  if (pat >= 17 && pat <= 19) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint32_t rows = (uint32_t)(bytes / (2 * H));
    const size_t nunits = (size_t)rows / 128 * 28;
    const uint8_t* const base = pat == 18 ? own + (size_t)peer * bytes : dst;
    l_u8* const lb = (l_u8*)smem + wave * 8192 + lane * 16;
    v4i acc = {0, 0, 0, 0};
    for (size_t u = blk; u < nunits; u += nblk) {
      const uint8_t* const s = base + (u * 128 + (size_t)wave * 16) * 512 + lane * 16;
      if (pat == 19) {
#pragma unroll
        for (int j = 0; j < 16; j++) acc += *(const v4i*)(s + j * 512);
      } else {
        for (int j = 0; j < 16; j++)
          __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)(s + j * 512), (l_v4i*)(lb + (j & 15) * 512), 0, 0);
        __builtin_amdgcn_s_wait_asynccnt(15);
      }
    }
    __builtin_amdgcn_s_wait_asynccnt(0);
    if (pat == 19 && acc.x + acc.y + acc.z + acc.w == 0x12345678) ((int*)dst)[threadIdx.x] = acc.x;
  } else if ((pat >= 13 && pat <= 16) || pat == 20 || pat == 21) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint32_t rows = (uint32_t)(bytes / (2 * H));
    const size_t nunits = (size_t)rows / 128 * 28;
    const bool both = pat == 14;
    const bool st = both || (pat != 15 && pat != 21 && wave < 4), ld = both || (pat != 16 && wave >= 4);
    const int rpw = both ? 16 : 32;      // rows of a unit a wave stores / loads
    const int wi = both ? wave : wave & 3;  // place among the waves that store / load
    const uint32_t lds = (uint32_t)(uintptr_t)(smem + wave * 8 * YTP);
    l_u8* const lb = (l_u8*)smem + 8 * 8 * YTP + wave * 16384 + lane * 16;
    for (size_t u = blk; u < nunits; u += nblk) {
      const uint32_t col = (uint32_t)(u % 28), tile = (uint32_t)(u / 28);
      if (st) {
        for (int c = 0; c < rpw / 8; c++) {
          const uint32_t i0 = tile * 128 + wi * rpw + c * 8;
          int ix[8];
#pragma unroll
          for (int q = 0; q < 8; q++) ix[q] = (int)(((uint64_t)(i0 + q) * 2654435761u) % rows);
          const v4i a = {ix[0], ix[1], ix[2], ix[3]}, b = {ix[4], ix[5], ix[6], ix[7]};
          tdm_rows(lds, (const uint16_t*)(dst + col * 512), a, b, rows);
        }
        __builtin_amdgcn_s_wait_tensorcnt(8);
      }
      if (ld) {
        const uint8_t* const s = (pat >= 20 ? dst : own) + (u * 128 + (size_t)wi * rpw) * 512 + lane * 16;
        for (int l = 0; l < loops; l++) {
          for (int j = 0; j < rpw; j++)
            __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)(s + j * 512), (l_v4i*)(lb + j * 512), 0, 0);
          if (both) __builtin_amdgcn_s_wait_asynccnt(16);
          else __builtin_amdgcn_s_wait_asynccnt(31);
        }
      }
    }
    __builtin_amdgcn_s_wait_tensorcnt(0);
    __builtin_amdgcn_s_wait_asynccnt(0);
  } else if ((pat >= 4 && pat <= 7) || pat == 12) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t rows = (uint32_t)(bytes / (2 * H));
    const size_t nunits = (size_t)rows / 128 * 28;
    const uint32_t lds = (uint32_t)(uintptr_t)(smem + wave * 8 * YTP);
    const int rpo = pat == 6 || pat == 7 ? 2 : 8;  // rows an op writes; its other indices are the bound (dropped)
    int pu = peer;
    for (size_t u = blk; u < nunits; u += nblk) {
      const uint32_t col = (uint32_t)(u % 28), tile = (uint32_t)(u / 28);
      uint8_t* const du = pat == 12 ? d.p[pu] : dst;
      pu = pu + 1 == d.np ? 0 : pu + 1;
      for (int c = 0; c < 16 / rpo; c++) {
        const uint32_t i0 = tile * 128 + wave * 16 + c * rpo;
        int ix[8];
#pragma unroll
        for (int q = 0; q < 8; q++) ix[q] = q < rpo ? (int)(((uint64_t)(i0 + q) * 2654435761u) % rows) : (int)rows;
        const v4i a = {ix[0], ix[1], ix[2], ix[3]}, b = {ix[4], ix[5], ix[6], ix[7]};
        tdm_rows(lds, (const uint16_t*)(du + col * 512), a, b, rows);
      }
      if (pat == 4 || pat == 6)
        __builtin_amdgcn_s_wait_tensorcnt(0);
      else if (pat == 5 || pat == 12)
        __builtin_amdgcn_s_wait_tensorcnt(8);
      else
        __builtin_amdgcn_s_wait_tensorcnt(32);
    }
    __builtin_amdgcn_s_wait_tensorcnt(0);
  } else if (pat >= 8 && pat <= 11) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    uint16_t* const s16 = (uint16_t*)smem;
    for (int i = threadIdx.x; i < 128 * (YTP / 2); i += NT) s16[i] = (uint16_t)(i / (YTP / 2) * 263 + i % (YTP / 2));
    __syncthreads();
    const uint32_t rows = (uint32_t)(bytes / (2 * H));
    const size_t nunits = (size_t)rows / 128 * 28;
    const uint32_t lds = (uint32_t)(uintptr_t)smem;
    for (size_t lu = blk; lu < nunits * (size_t)loops; lu += nblk) {
      const size_t u = lu % nunits;
      const uint32_t col = (uint32_t)(u % 28), tile = (uint32_t)(u / 28);
      const uint16_t* const g = (const uint16_t*)(dst + (size_t)tile * 128 * (2 * H) + col * 512);
      if (pat == 8) {
        tdm_tile(lds + wave * 16 * YTP, g + (size_t)wave * 16 * H, 16);
      } else if (pat == 9) {
        if (wave == 0) tdm_tile(lds, g, 128);
      } else {
        for (int c = 0; c < 2; c++) {
          const int i0 = (int)(tile * 128) + wave * 16 + c * 8;
          const v4i a = {i0, i0 + 1, i0 + 2, i0 + 3}, b = {i0 + 4, i0 + 5, i0 + 6, i0 + 7};
          tdm_rows(lds + (wave * 16 + c * 8) * YTP, (const uint16_t*)(dst + col * 512), a, b, rows);
        }
      }
      if (pat != 11 || inf <= 0)
        __builtin_amdgcn_s_wait_tensorcnt(0);
      else if (inf <= 2)
        __builtin_amdgcn_s_wait_tensorcnt(2);
      else if (inf <= 6)
        __builtin_amdgcn_s_wait_tensorcnt(6);
      else if (inf <= 14)
        __builtin_amdgcn_s_wait_tensorcnt(14);
      else if (inf <= 30)
        __builtin_amdgcn_s_wait_tensorcnt(30);
      else
        __builtin_amdgcn_s_wait_tensorcnt(62);
    }
    __builtin_amdgcn_s_wait_tensorcnt(0);
  } else if (pat == 0 || pat == 3) {
    uint4* const q = (uint4*)dst;
    const size_t n = bytes / 16;
    for (int l = 0; l < loops; l++)
      for (size_t i = (size_t)blk * NT + threadIdx.x; i < n; i += (size_t)nblk * NT) q[i] = v;
  } else {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t rows = (uint32_t)(bytes / pitch);
    const size_t nunits = (size_t)rows / 128 * 28;
    for (size_t u = blk; u < nunits; u += nblk) {
      const uint32_t col = (uint32_t)(u % 28), tile = (uint32_t)(u / 28);
#pragma unroll 4
      for (int k = 0; k < 16; k++) {
        const uint32_t i = tile * 128 + wave * 16 + k;
        const uint32_t row = (uint32_t)(((uint64_t)i * 2654435761u) % rows);
        *(uint4*)(dst + (size_t)row * pitch + col * 512 + lane * 16) = v;
      }
    }
  }
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: cx_p2p MB_PER_PEER [patterns...]\n");
    return 1;
  }
  const size_t bytes = (size_t)atoi(argv[1]) << 20;
  std::vector<int> pats;
  for (int i = 2; i < argc; i++) pats.push_back(atoi(argv[i]));
  if (pats.empty()) pats = {3, 0, 1, 2};
  // Patterns 20 and 21 (remote async loads, 32 a wave a unit, with or without the TDM stores) are refused: C1
  // (2026-11-14 19:43) and C7 (20:27) both hung within seconds of the first job that ran them (16 21 20 at 64 MB),
  // needed a BMC reset and came back without amdgpu
  for (int p : pats)
    if (p == 20 || p == 21) {
      printf("ABORT: pattern %d is disabled (it hung two nodes)\n", p);
      return 1;
    }
  int nd = 0, ncu = 0;
  CK(hipGetDeviceCount(&nd));
  if (nd != NR) {
    printf("need %d GPUs, have %d\n", NR, nd);
    return 1;
  }
  CK(hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, 0));
  for (int a = 0; a < NR; a++)
    for (int b = 0; b < NR; b++)
      if (a != b) {
        CK(hipSetDevice(a));
        hipError_t e = hipDeviceEnablePeerAccess(b, 0);
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e);
        (void)hipGetLastError();
      }
  uint8_t* in[NR][NR] = {};  // in[d][s]: the region on GPU d that GPU s writes (s == d: its local buffer)
  hipStream_t st[NR];
  hipEvent_t e0[NR], e1[NR];
  // CX_P2PUC=1: the regions uncached (hipDeviceMallocUncached, as mori's symmetric heap) instead of hipMalloc's
  const bool uc = getenv("CX_P2PUC") && atoi(getenv("CX_P2PUC"));
  for (int d = 0; d < NR; d++) {
    CK(hipSetDevice(d));
    for (int s = 0; s < NR; s++) {
      const size_t n = s == d ? 3 * bytes : bytes;
      if (uc)
        CK(hipExtMallocWithFlags((void**)&in[d][s], n, hipDeviceMallocUncached));
      else
        CK(hipMalloc(&in[d][s], n));
    }
    CK(hipStreamCreate(&st[d]));
    CK(hipEventCreate(&e0[d]));
    CK(hipEventCreate(&e1[d]));
  }
  // CX_P2PG: WGs a CU (default 3); CX_P2PN: CUs to fill (default all); CX_P2PLDS: dynamic LDS bytes a WG at least (more
  // than half the CU's LDS keeps one WG a CU, so a grid of CX_P2PN WGs uses CX_P2PN CUs)
  const int gm = getenv("CX_P2PG") ? atoi(getenv("CX_P2PG")) : 3;
  const int nc = getenv("CX_P2PN") ? std::min(atoi(getenv("CX_P2PN")), ncu) : ncu;
  const int xlds = getenv("CX_P2PLDS") ? atoi(getenv("CX_P2PLDS")) : 0;
  const int smask = getenv("CX_P2PSEND") ? atoi(getenv("CX_P2PSEND")) : 15;
  const int tmask = getenv("CX_P2PTO") ? atoi(getenv("CX_P2PTO")) : 15;
  const int reps = getenv("CX_P2PREPS") ? atoi(getenv("CX_P2PREPS")) : bytes >= (256u << 20) ? 10 : 40;
  const int loops = getenv("CX_P2PLOOP") ? std::max(atoi(getenv("CX_P2PLOOP")), 1) : 1;
  const bool self = getenv("CX_P2PSELF") && atoi(getenv("CX_P2PSELF"));
  const int inf = getenv("CX_P2PINF") ? atoi(getenv("CX_P2PINF")) : 0;
  // CX_P2PMASK (256 CUs): the senders' streams only on the CUs c with 1: cx_stage2.hip's forwarder layout for CX_P2PN
  // CUs, 2: c % 8 == 0, 3: c < 32, 4: c % 64 < 8, 5: c % 32 < 4 (2 .. 5: 32 CUs, set CX_P2PN=32)
  const int pmask = getenv("CX_P2PMASK") ? std::min(std::max(atoi(getenv("CX_P2PMASK")), 0), 5) : 0;
  const char* const mname[6] = {"", ", forwarder CUs", ", CUs c % 8 == 0", ", CUs c < 32", ", CUs c % 64 < 8",
                                ", CUs c % 32 < 4"};
  if (pmask) {
    uint32_t m[8] = {};
    int nm1 = 0;
    for (int c = 0; c < 256; c++) {
      const int j = c % 32 / 8, mm = c % 32 % 8, x = c / 32;
      const bool fw = (mm == x && j < std::min(nc, 32) / 8) || (mm == (x + 4) % 8 && j < std::max(nc - 32, 0) / 8);
      const bool f = pmask == 1 ? fw : pmask == 2 ? c % 8 == 0 : pmask == 3 ? c < 32 : pmask == 4 ? c % 64 < 8 : c % 32 < 4;
      if (f) m[c / 32] |= 1u << (c % 32), nm1++;
    }
    if (ncu != 256 || nm1 != nc) {
      printf("ABORT: CX_P2PMASK %d gives %d CUs of %d, CX_P2PN %d\n", pmask, nm1, ncu, nc);
      return 1;
    }
    for (int d = 0; d < NR; d++) {
      CK(hipSetDevice(d));
      CK(hipStreamDestroy(st[d]));
      CK(hipExtStreamCreateWithCUMask(&st[d], 8, m));
    }
  }
  printf("CUs %d (filling %d%s), %zu MB to each target a launch, WGs a CU %d, LDS a WG >= %d B, %d launches back to "
         "back%s, senders mask %d, targets mask %d, loops %d%s, pattern 11 in flight %d\n",
         ncu, nc, mname[pmask], bytes >> 20, gm, xlds, reps, uc ? ", uncached" : "", smask, tmask, loops,
         self ? ", own memory" : "", inf);
  const bool chkon = getenv("CX_P2PCHK") && atoi(getenv("CX_P2PCHK"));
  const char* nm[22] = {"contiguous",
                        "128-row units, pitch 14336",
                        "128-row units, pitch 16384",
                        "local, contiguous",
                        "TDM 8 rows, wait each unit",
                        "TDM 8 rows, 8 in flight",
                        "TDM 2 rows, wait each unit",
                        "TDM 2 rows, 32 in flight",
                        "TDM 2D 16 rows a wave",
                        "TDM 2D 128 rows a WG",
                        "TDM 8 rows, consecutive",
                        "TDM 8 rows, consec., deep",
                        "TDM 8 rows, peers in turn",
                        "stores w0-3, loads w4-7",
                        "stores + loads, each wave",
                        "loads only, w4-7",
                        "stores only, w0-3",
                        "remote reads, async to LDS",
                        "local reads, async to LDS",
                        "remote reads, vector loads",
                        "stores w0-3, remote loads w4-7",
                        "remote loads only, w4-7"};
  for (int pat : pats) {
    if (pat < 0 || pat > 21) continue;
    const uint32_t pitch = pat == 2 ? 16384 : 14336;
    // bytes a launch writes to each peer: the units cover whole 128-row tiles of 28 512-B columns
    const bool sl = (pat >= 13 && pat <= 16) || pat >= 20;  // stores w0-3 / loads w4-7 kinds
    const int lp = ((pat >= 8 && pat <= 11) || pat == 0 || pat == 3 || sl) ? loops : 1;
    const double wb = (pat >= 13 ? 1 : lp) *
                      ((pat == 0 || pat == 3) ? (double)bytes : (double)(bytes / pitch / 128) * 28 * 128 * 512);
    const int lds =
        std::max(sl          ? NT / 32 * (8 * YTP + 16384)
                 : pat >= 17 ? NT / 32 * 8192
                 : pat >= 8  ? 128 * YTP
                 : pat >= 4  ? NT / 32 * 8 * YTP
                             : 0,
                 xlds);
    Dst dd[NR];
    int to[NR][3] = {}, grid[NR] = {};
    bool snd[NR] = {};
    for (int d = 0; d < NR; d++) {
      int k = 0;
      for (int p = 0; p < NR; p++)
        if (p != d && (pat == 3 || (tmask >> p & 1))) {
          to[d][k] = p;
          dd[d].p[k] = pat == 3 ? in[d][d] + (size_t)k * bytes : in[p][d];
          k++;
        }
      if (self && pat >= 4 && k > 0) {
        k = 1;
        to[d][0] = d;
        dd[d].p[0] = in[d][d];
      }
      dd[d].np = k;
      snd[d] = (smask >> d & 1) && k > 0;
      grid[d] = k ? nc / k * k * gm : 0;
    }
    if (!snd[0] && !snd[1] && !snd[2] && !snd[3]) {
      printf("%-28s no GPU sends\n", nm[pat]);
      continue;
    }
    const bool ck = chkon && pat >= 8 && pat <= 11;
    if (ck)
      for (int d = 0; d < NR; d++)
        for (int k = 0; snd[d] && k < dd[d].np; k++) {
          CK(hipSetDevice(to[d][k]));
          CK(hipMemset(in[to[d][k]][d], 0xff, bytes));
        }
    for (int d = 0; d < NR; d++) {
      CK(hipSetDevice(d));
      CK(hipFuncSetAttribute((const void*)push, hipFuncAttributeMaxDynamicSharedMemorySize, lds));
    }
    for (int d = 0; d < NR; d++) {  // warm-up
      if (!snd[d]) continue;
      CK(hipSetDevice(d));
      push<<<grid[d], NT, lds, st[d]>>>(dd[d], bytes, pat, pitch, lp, inf, in[d][d]);
      CK(hipGetLastError());
    }
    for (int d = 0; d < NR; d++) {
      CK(hipSetDevice(d));
      CK(hipDeviceSynchronize());
    }
    if (ck) {
      unsigned long long tot = 0;
      int nreg = 0;
      const size_t n = (size_t)(bytes / (2 * H)) / 128 * 128 * H;
      for (int d = 0; d < NR; d++)
        for (int k = 0; snd[d] && k < dd[d].np; k++) {
          CK(hipSetDevice(to[d][k]));
          unsigned long long* bad = nullptr;
          unsigned long long hb = 0;
          CK(hipMalloc(&bad, sizeof(hb)));
          CK(hipMemset(bad, 0, sizeof(hb)));
          chk<<<ncu * 4, 256>>>((const uint16_t*)in[to[d][k]][d], n, bad);
          CK(hipMemcpy(&hb, bad, sizeof(hb), hipMemcpyDeviceToHost));
          CK(hipFree(bad));
          tot += hb;
          nreg++;
        }
      printf("%-28s check: %llu differing elements in %d x %zu\n", nm[pat], tot, nreg, n);
      if (tot) {
        printf("ABORT: check failed\n");
        return 3;
      }
    }
    const auto h0 = std::chrono::steady_clock::now();
    for (int d = 0; d < NR; d++) {
      if (!snd[d]) continue;
      CK(hipSetDevice(d));
      CK(hipEventRecord(e0[d], st[d]));
    }
    for (int i = 0; i < reps; i++)  // launch i on every GPU before launch i + 1 on any, so the GPUs start together
      for (int d = 0; d < NR; d++) {
        if (!snd[d]) continue;
        CK(hipSetDevice(d));
        push<<<grid[d], NT, lds, st[d]>>>(dd[d], bytes, pat, pitch, lp, inf, in[d][d]);
      }
    for (int d = 0; d < NR; d++) {
      if (!snd[d]) continue;
      CK(hipSetDevice(d));
      CK(hipEventRecord(e1[d], st[d]));
    }
    for (int d = 0; d < NR; d++) {
      if (!snd[d]) continue;
      CK(hipSetDevice(d));
      CK(hipStreamSynchronize(st[d]));
    }
    const double hus = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / reps;
    float ev[NR] = {};
    int nout = 0, ns = 0;
    for (int d = 0; d < NR; d++) {
      if (!snd[d]) continue;
      CK(hipEventElapsedTime(&ev[d], e0[d], e1[d]));
      ev[d] *= 1e3f / reps;
      nout += dd[d].np;
      ns++;
    }
    printf("%-28s host %8.1f us a launch -> %7.1f GB/s out per sending GPU, %7.1f in all | events %7.1f %7.1f %7.1f "
           "%7.1f us\n",
           nm[pat], hus, (double)nout / ns * wb / (hus * 1e-6) / 1e9, nout * wb / (hus * 1e-6) / 1e9, ev[0], ev[1],
           ev[2], ev[3]);
  }
  printf("===P2P_DONE\n");
  return 0;
}
