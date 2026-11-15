// MegaEP (Cursor branch) prefill GEMM2: grouped a4w4 down GEMM (MXFP4 W2 x MXFP4 h) x router weight -> bf16 y.
// Formats (K = I = 3072 in 12 stages of 256; E8M0 scales blocked by stage):
//   W  [E][I/256][H][128]          fp4 W2, K-blocked: a stage of a weight tile is one contiguous block of 128-B rows
//   WS [E][I/256][H][8]            byte kb*4 + q: K block (stage, 128-K half kb, 32-K quarter q)
//   X  [I/256][M/16][8][16][16 B]  h as GEMM1 writes it (stage, 16-token block, 32-feature group, token, its codes)
//   XS [I/256][M][8]               h scales
//   wt [M]                         router weight of each row
//   Y  [M][H]                      bf16 y = wt * (h . W2^T), rows in the dispatch order (expert regions as in GEMM1)
// Main loop = GEMM1's best path (cx_gemm1.hip variant 77): NS-slot LDS ring of 256-K stages filled by async loads
// (a stage's loads issued at once), 128-B LDS rows with 16-B chunks XOR-swizzled by (row >> 1) & 7, every wave reads
// the next 128-K half's fragments after half of this half's WMMAs, one split barrier a stage. The h loads move each
// contiguous 16-B chunk of the blocked layout to its token row in LDS, so B fragments read as in GEMM1.
// Epilogue: a wave turns each 16-token x 64-dim block of its tile into bf16 in a private 2 KB LDS block and writes it
// out as 16 rows of 128 B (four full rows a store instruction).
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_gemm2 cx_gemm2.hip ; Run: ./cx_gemm2 T [variant [pol]]
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <utility>
#include <type_traits>

#define CK(x)                                                                              \
  do {                                                                                     \
    hipError_t e_ = (x);                                                                   \
    if (e_ != hipSuccess) {                                                                \
      printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__);                \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

namespace cx {
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v16i __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) uint8_t l_u8;
typedef __attribute__((address_space(3))) v4i l_v4i;
typedef __attribute__((address_space(3))) int l_i32;
typedef __attribute__((address_space(1))) v4i g_v4i;

constexpr int H = 7168, I = 3072, N2 = H;
constexpr int SK = 256, NSTEP = I / SK, RB = SK / 2;  // 12 stages; an operand row of a stage is 128 B
constexpr int LDS_CU = 327680;
constexpr int YTP = 528;  // TDM y tile: LDS pitch of a 512-B bf16 row (the tensor bound clips the other 16 B)

__device__ __forceinline__ v16i widen(v8i a) {
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  return __builtin_shufflevector(a, z, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
__device__ __forceinline__ v8i cat2(v4i a, v4i b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7); }
// Scale VGPRs cover 32 rows: lanes 0-15 the even tile (sel 0), lanes 16-31 the odd tile (sel 1).
template <int SA, int SB>
__device__ __forceinline__ v8f mma(v8i a, v8i b, int sa, int sb, v8f c) {
  return __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, widen(a), 4, widen(b), (short)0, c, SA, 0, sa, SB, 0,
                                                           sb, false, false);
}
// CP: cache policy (1 = non-temporal; scope 8 = SE, 16 = device, 24 = system)
template <int CP = 0>
__device__ __forceinline__ void ald(const uint8_t* src, l_u8* dst) {
  __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)src, (l_v4i*)dst, 0, CP);
}
// TDM scatter store: 8 LDS rows (2 TW bytes apart, from byte lds) -> rows i0, i1 of the bf16 tensor at g (H elements a
// row, bound rows), 256 elements a row; an index >= bound is dropped. Completes asynchronously (s_wait_tensorcnt).
template <int CP = 0, int TW = YTP / 2>
__device__ __forceinline__ void tdm_rows(uint32_t lds, const uint16_t* g, v4i i0, v4i i1, uint32_t bound) {
  const uint64_t v = (uint64_t)g;
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(lds);
  g0.globalAddr(((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(v >> 32)) << 32) |
                (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)v));
  g0.gatherMode(1, 1);  // 8 32-bit row indices
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(1);
  g1.tensorDim0(256);
  g1.tensorDim1(bound);
  g1.tileDim0(TW);
  g1.tileDim1(8);
  g1.tensorDim0Stride(H);
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, i0, i1, z8, CP);
  asm volatile("s_nop 0");
}
template <typename F, int... I_>
__device__ __forceinline__ void sfor_(F&& f, std::integer_sequence<int, I_...>) {
  (f(std::integral_constant<int, I_>{}), ...);
}
template <int N, typename F>  // f(std::integral_constant<int, 0..N-1>), unrolled
__device__ __forceinline__ void sfor(F&& f) {
  sfor_(f, std::make_integer_sequence<int, N>{});
}
// LDS read units of a 128-K half in consumption order: A pair + its scales, B pair + its scales, ...
// (code: type * 64 + index; type 0 = A frag, 1 = B frag, 2 = A scale VGPR, 3 = B scale VGPR)
template <int MA, int NB>
__host__ __device__ constexpr int unit_of(int u) {
  int c = 0;
  for (int n2 = 0; n2 < NB / 2; n2++)
    for (int i2 = 0; i2 < MA / 2; i2++) {
      if (n2 == 0) {
        if (c++ == u) return 2 * i2;
        if (c++ == u) return 2 * i2 + 1;
        if (c++ == u) return 128 + i2;
      }
      if (i2 == 0) {
        if (c++ == u) return 64 + 2 * n2;
        if (c++ == u) return 64 + 2 * n2 + 1;
        if (c++ == u) return 192 + n2;
      }
    }
  return -1;
}
template <int LPS, int K>  // at most min(K, ahead) stages of this wave's loads still in flight
__device__ __forceinline__ void wait_ahead(int ahead) {
  if constexpr (K == 0) {
    __builtin_amdgcn_s_wait_asynccnt(0);
  } else {
    if (ahead >= K) __builtin_amdgcn_s_wait_asynccnt(K * LPS);
    else wait_ahead<LPS, K - 1>(ahead);
  }
}

template <int NW, int WW, int MA, int NB, int NS>
struct Cfg {
  static constexpr int WT = NW / WW, NT = NW * 32;
  static constexpr int WR = WW * MA * 16, TR = WT * NB * 16;
  static constexpr int AREG = WR * RB, BREG = TR * RB, ASC = WR * 8, BSC = TR * 8;
  static constexpr int STG = AREG + BREG + ASC + BSC;
  static constexpr int RING = NS * STG + 16;  // + the 16-B target of masked scale loads
  static constexpr int YST = NW * 4096;       // epilogue: two 2 KB blocks a wave
  static constexpr bool YIN = RING + YST > LDS_CU;  // no room: the blocks reuse the ring once every wave left it
  static constexpr int LDS = YIN ? RING : RING + YST;
  static constexpr int LA = WR * 8 / NT, LB = TR * 8 / NT;  // 16-B async loads a thread a stage
  static constexpr int NSC = (WR + TR) / 2, LS = (NSC + NT - 1) / NT;
  static constexpr int LPS = LA + LB + LS;
  static constexpr int NWT = N2 / WR;
};

struct G2Args {
  const uint8_t* W;
  const uint8_t* WS;
  const uint8_t* X;
  const uint8_t* XS;
  const float* wt;
  uint16_t* Y;
  const int4* tiles;  // {expert, first row, rows, -}
  int M;
  // P & 65536: row m goes to rank dst[m].x's receive buffer [T * 6][H], slot dst[m].y (source token * 6 + pick)
  uint16_t *peer0, *peer1, *peer2, *peer3;
  const int2* dst;
  // g2p: WG b walks units[uofs[b] .. uofs[b + 1]), unit = {expert, first row, rows, weight tile}
  const int4* units;
  const int* uofs;
  // g2p P & 524288: this rank, and the staging slots of the rows bound for other ranks (gridDim * NW * NB * 2 KB)
  int self;
  uint8_t* stg;
  // g2p P & 1048576 with P & 65536: rows of each receive buffer (T * 6)
  int rrows;
  // g2p: 1 = the passes of h loads wholly past a unit's rows read one 16-B chunk on every lane (same load count)
  int padskip;
  // g2p: 1 = a wave whose token rows all lie past a unit's rows skips the unit's LDS reads, WMMAs and y staging
  int iw;
  // g2p P & 2097152 (TDM y, push): every rank's receive buffer as rows of one view at fbase (H elements a row, fbound
  // rows); rank k's slot s is row roffk + s (flat_view)
  const uint16_t* fbase;
  int roff0, roff1, roff2, roff3, fbound;
  // g2p P & 268435456 (TDM y): WG b issues the stores of a unit at k-step (b / 8) % kst of the next unit (at most
  // NSTEP - AH - 1), so that the WGs of an XCD send at different times
  int kst;
  // g2p P & 1073741824: once unit i's tile is stored, uflag[i] = fepoch (relaxed, agent scope)
  uint32_t* uflag;
  uint32_t fepoch;
  // g2p P & 4294967296 (probe, y in the ring): WG b's wave 0 writes gts[8 b ..]: wall clocks (100 MHz) in the k-loops,
  // from a k-loop's end until its tile's stores are issued, waiting for those stores, from then until the next k-loop
  // starts; the WG's whole time and its units
  unsigned long long* gts;
};

// P bits: 65536 = send each y row to its source rank (see G2Args) instead of Y; g2p: 4194304 = early refill (see g2p),
// 2097152 = with TDM y and 65536: one scatter store an 8-row chunk, over the single view of G2Args::fbase;
// 67108864 = with 2097152: two y tiles, so a unit's stores leave while the next unit runs and fills the other;
// 268435456 = with TDM y: the stores of a unit leave during the next unit, at k-step G2Args::kst;
// 536870912 = with 268435456: only the first half of the waves issue global loads, only the second half y stores;
// 1073741824 = with TDM y in the ring (134217728), not 65536: rows bound for rank `self` go to its receive buffer, the
// others to Y, and G2Args::uflag marks each unit once its tile is stored (for a forwarder that sends Y's rows on).
// 8589934592 = with TDM y, to dst: each chunk loads its destinations just before its stores (by default the epilogue
// loads every chunk's at once, before the y writes).
// Timing probe (right results): g2p 4294967296 with 134217728 = where a WG's time goes (G2Args::gts).
// Probes (wrong results): 8 = no epilogue, 2048 = loads only (no LDS reads, no WMMAs),
// 512 = every tile streams expert 0's weights and token tile 0 (L2-resident),
// g2p: 8388608 = no global loads (the LDS reads and WMMAs run on whatever the ring holds),
// 16777216 = no weight loads (h and the scales still stream), 33554432 = no weight fragment reads (the WMMAs take h
// fragments as A); both = the time of a kernel whose weights never pass through LDS, before their loads
template <int NW, int WW, int MA, int NB, int NS, long long P>
__global__ void __launch_bounds__(NW * 32, 1) g2k(G2Args a) {
  using C = Cfg<NW, WW, MA, NB, NS>;
  static_assert(MA == 4 && NB % 2 == 0, "wave tile: 64 dims (the epilogue's 128-B rows) x a multiple of 32 tokens");
  static_assert(C::LA * C::NT == C::WR * 8 && C::LB * C::NT == C::TR * 8, "loads");
  static_assert((NS - 2) * C::LPS <= 63, "asynccnt");
  static_assert(C::NT % 128 == 0, "a pass of h loads covers whole 16-token blocks");
  static_assert(NS >= 3 && NSTEP >= NS, "ring");
  static_assert(C::WR % 64 == 0 && N2 % C::WR == 0, "weight tiles");
  static_assert(C::LDS <= LDS_CU, "LDS");
  extern __shared__ __align__(16) uint8_t smem[];
  l_u8* const base = (l_u8*)smem;
  l_u8* const dummy = base + NS * C::STG;
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wq = wave % WW, wtq = wave / WW;
  // WG b = (token tile b / NWT, weight tile b % NWT); a partial token tile reads TR rows, stores only nrows
  const int4 tl = a.tiles[blockIdx.x / C::NWT];
  const int wt = blockIdx.x % C::NWT;
  const int e = __builtin_amdgcn_readfirstlane(tl.x), t0 = __builtin_amdgcn_readfirstlane(tl.y),
            nrows = __builtin_amdgcn_readfirstlane(tl.z);
  const int ew = (P & 512) ? 0 : e, tx = (P & 512) ? 0 : t0;
  const uint8_t* const Wb = a.W + ((size_t)ew * NSTEP * N2 + (size_t)wt * C::WR) * RB;
  const uint8_t* const WSb = a.WS + ((size_t)ew * NSTEP * N2 + (size_t)wt * C::WR) * 8;
  const uint8_t* const Xb = a.X + (size_t)tx * RB;  // a stage of TR rows: TR / 16 consecutive 2 KB blocks
  const uint8_t* const XSb = a.XS + (size_t)tx * 8;
  const size_t wstep = (size_t)N2 * RB, xstep = (size_t)a.M * RB, ws_step = (size_t)N2 * 8, xs_step = (size_t)a.M * 8;

  // a pass of NT 16-B loads covers RPP rows of either operand at consecutive global addresses. A (row-major rows):
  // lane tid -> row tid / 8, chunk tid % 8. B (blocked h): lane tid -> 16-token block tid / 128, feature group
  // (tid / 16) % 8, token tid % 16 -> chunk (group) of row 16 (tid / 128) + token. Rows of a pass start at multiples
  // of 16, so a lane's swizzle (row >> 1) & 7 is the same in every pass.
  constexpr int RPP = C::NT / 8;
  const uint32_t gofs = (uint32_t)tid * 16;
  const uint32_t lofsA = (uint32_t)(tid >> 3) * RB + (uint32_t)((tid & 7) ^ ((tid >> 4) & 7)) * 16;
  const uint32_t tk = (uint32_t)tid & 15, fg = ((uint32_t)tid >> 4) & 7;
  const uint32_t lofsB = ((uint32_t)(tid >> 7) * 16 + tk) * RB + (fg ^ (tk >> 1)) * 16;
  auto is1 = [&](int s, auto pc) __attribute__((always_inline)) {
    constexpr int p = decltype(pc)::value;
    l_u8* const st = base + (s % NS) * C::STG;
    if constexpr (p < C::LA) {
      ald(Wb + s * wstep + gofs + p * RPP * RB, st + lofsA + p * RPP * RB);
    } else if constexpr (p < C::LA + C::LB) {
      ald(Xb + s * xstep + gofs + (p - C::LA) * RPP * RB, st + C::AREG + lofsB + (p - C::LA) * RPP * RB);
    } else {
      const int iw = wave * 32 + (p - C::LA - C::LB) * C::NT;  // (wave-uniform: weight-scale range is 32-aligned)
      if (iw < C::WR / 2) {
        ald(WSb + s * ws_step + (iw + lane) * 16, st + C::AREG + C::BREG + (iw + lane) * 16);
      } else {
        const int i = iw - C::WR / 2 + lane;
        const bool ok = i < C::TR / 2;
        ald(XSb + s * xs_step + (ok ? i : 0) * 16, ok ? st + C::AREG + C::BREG + C::ASC + i * 16 : dummy);
      }
    }
  };
  auto issue = [&](int s) __attribute__((always_inline)) { sfor<C::LPS>([&](auto p) { is1(s, p); }); };

  v8f acc[MA][NB];
  const int hh = lane >> 4, r = lane & 15;
  const int ar0 = wq * MA * 16, br0 = wtq * NB * 16;
  const uint32_t aofs = (ar0 + r) * RB, bofs = C::AREG + (br0 + r) * RB;
  const uint32_t saofs = C::AREG + C::BREG + (ar0 + lane) * 8, sbofs = C::AREG + C::BREG + C::ASC + (br0 + lane) * 8;
  // lane (r, hh) reads chunks 4 kb + hh and 4 kb + hh + 2 of its row (fragment rows start at multiples of 16)
  const uint32_t sw = (uint32_t)(r >> 1) & 7;
  const uint32_t xo0 = ((0u + hh) ^ sw) * 16, xo1 = ((2u + hh) ^ sw) * 16, xo2 = ((4u + hh) ^ sw) * 16,
                 xo3 = ((6u + hh) ^ sw) * 16;
  auto fragx = [&](const l_u8* row, int kb) __attribute__((always_inline)) {
    return cat2(*(const l_v4i*)(row + (kb ? xo2 : xo0)), *(const l_v4i*)(row + (kb ? xo3 : xo1)));
  };
  struct Fr {
    v8i A[MA], B[NB];
    int sa[MA / 2], sb[NB / 2];
  };
  constexpr int NU = MA + NB + MA / 2 + NB / 2, NMM = MA * NB, LPOS = NMM / 2;
  auto ld1 = [&](Fr& F, const l_u8* st, int kb, auto uc) __attribute__((always_inline)) {
    constexpr int code = unit_of<MA, NB>(decltype(uc)::value), ty = code >> 6, ix = code & 63;
    static_assert(code >= 0, "unit");
    if constexpr (ty == 0) F.A[ix] = fragx(st + aofs + ix * 16 * RB, kb);
    else if constexpr (ty == 1) F.B[ix] = fragx(st + bofs + ix * 16 * RB, kb);
    else if constexpr (ty == 2) F.sa[ix] = *(const l_i32*)(st + saofs + ix * 256 + kb * 4);
    else F.sb[ix] = *(const l_i32*)(st + sbofs + ix * 256 + kb * 4);
  };
  auto mm1 = [&](const Fr& F, auto wc) __attribute__((always_inline)) {  // step w: tile (2 i2 + (k & 1), 2 n2 + (k >> 1))
    constexpr int w = decltype(wc)::value, k = w & 3, i2 = (w >> 2) % (MA / 2), n2 = (w >> 2) / (MA / 2);
    constexpr int i = 2 * i2 + (k & 1), n = 2 * n2 + (k >> 1);
    acc[i][n] = mma<(k & 1), (k >> 1)>(F.A[i], F.B[n], F.sa[i2], F.sb[n2], acc[i][n]);
  };
  constexpr bool CMP = !(P & 2048);
  using T_ = std::true_type;
  using F_ = std::false_type;
  // one 128-K half: stage sis's loads (iss_c) up front, then NMM WMMAs on Fc with the next half's LDS reads (into Fn)
  // after the first LPOS of them
  auto half = [&](const Fr& Fc, Fr& Fn, const l_u8* stn, int kbn, int sis, auto ldn_c,
                  auto iss_c) __attribute__((always_inline)) {
    constexpr bool RD = CMP && decltype(ldn_c)::value;
    if constexpr (decltype(iss_c)::value) issue(sis);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (CMP) {
      sfor<NMM>([&](auto wc) {
        if constexpr (RD && decltype(wc)::value == LPOS) {
          __builtin_amdgcn_sched_barrier(0);
          sfor<NU>([&](auto u) { ld1(Fn, stn, kbn, u); });
          __builtin_amdgcn_sched_barrier(0);
        }
        mm1(Fc, wc);
      });
    }
    __builtin_amdgcn_sched_barrier(0);
  };
  // Iteration s: [own loads of stage s+1 done -> barrier signal] [compute half (s,0) | read half (s,1)]
  // [barrier wait: stage s+1 landed everywhere and nobody reads stage s-1] [compute (s,1) | read (s+1,0) |
  // refill the slot of stage s-1 with stage s+NS-1]
  Fr X, Y;
  auto body = [&](int s, auto ldn_c, auto iss_c) __attribute__((always_inline)) {
    const l_u8* const st = base + (s % NS) * C::STG;
    const l_u8* const st1 = base + ((s + 1) % NS) * C::STG;
    if constexpr (decltype(ldn_c)::value) wait_ahead<C::LPS, NS - 3>(min(NS - 3, NSTEP - 2 - s));
    __builtin_amdgcn_s_barrier_signal(-1);
    half(X, Y, st, 1, 0, T_{}, F_{});
    __builtin_amdgcn_s_barrier_wait(-1);
    half(Y, X, st1, 0, s + NS - 1, ldn_c, iss_c);
  };
  sfor<NS - 1>([&](auto t) { issue(decltype(t)::value); });
  wait_ahead<C::LPS, NS - 2>(NS - 2);
  __builtin_amdgcn_s_barrier();
  sfor<NU>([&](auto u) { ld1(X, base, 0, u); });
#pragma unroll
  for (int i = 0; i < MA; i++)
#pragma unroll
    for (int n = 0; n < NB; n++) acc[i][n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  {
    int s = 0;
    for (; s <= NSTEP - NS; s++) body(s, T_{}, T_{});
    for (; s < NSTEP - 1; s++) body(s, T_{}, F_{});
    body(s, F_{}, F_{});
  }

  if constexpr ((P & 8) != 0) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < MA; i++)
#pragma unroll
      for (int n = 0; n < NB; n++)
#pragma unroll
        for (int j = 0; j < 8; j++) sum += acc[i][n][j];
    if (sum == 1234.5f) a.Y[tid] = 1;
    return;
  }
  // epilogue: tile (i, n) gives lane (r, hh) dims ar0 + 16 i + 8 hh + j of token br0 + 16 n + r. Block n (16 tokens x
  // 64 dims, 2 KB) goes to LDS rows of 128 B, chunk c of row x at ((c ^ (x & 7)) * 16): the 32 lanes of a block store
  // and of a row read hit every bank exactly twice.
  l_u8* ybuf = base + C::RING + wave * 4096;
  if constexpr (C::YIN) {
    __builtin_amdgcn_s_barrier();  // every wave has consumed its last fragments: the ring is free
    ybuf = base + wave * 4096;
  }
  uint16_t* const yrow0 = a.Y + (size_t)(t0 + br0) * H + wt * C::WR + ar0;
#pragma unroll
  for (int n = 0; n < NB; n++) {
    l_u8* const yb = ybuf + (n & 1) * 2048;
    const float w = a.wt[t0 + br0 + 16 * n + r];
#pragma unroll
    for (int i = 0; i < MA; i++) {
      const v8bf b8 = __builtin_convertvector(acc[i][n] * w, v8bf);
      *(l_v4i*)(yb + r * 128 + (((2 * i + hh) ^ (r & 7)) * 16)) = __builtin_bit_cast(v4i, b8);
    }
    asm volatile("s_wait_dscnt 0" ::: "memory");  // other lanes read what this lane stored
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int c = q * 32 + lane, x = c >> 3, ch = c & 7;
      const v4i v = *(const l_v4i*)(yb + x * 128 + ((ch ^ (x & 7)) * 16));
      if (br0 + 16 * n + x < nrows) {
        uint16_t* p;
        if constexpr ((P & 65536) != 0) {
          const int2 d = a.dst[t0 + br0 + 16 * n + x];
          uint16_t* const rb = d.x == 0 ? a.peer0 : d.x == 1 ? a.peer1 : d.x == 2 ? a.peer2 : a.peer3;
          p = rb + (size_t)d.y * H + wt * C::WR + ar0 + ch * 8;
        } else {
          p = yrow0 + (size_t)(16 * n + x) * H + ch * 8;
        }
        *(v4i*)p = v;
      }
    }
  }
}

// g2p P & 268435456: the stores of the TR x 256 tile at ytile (rows t0 .. t0 + nrows of weight tile wt) that the TDM y
// epilogue issues, by the wave at place wq of the token group starting at row br0
template <int NB, int WW, int WR, long long P>
__device__ __forceinline__ void ysend_k(const G2Args& a, l_u8* ytile, int t0, int nrows, int wt, int br0, int wq) {
  constexpr int CPW = NB * 2 / WW;
  constexpr bool PUSH = (P & 65536) != 0;
  const int bound = PUSH ? a.rrows : a.M;
#pragma unroll
  for (int q = 0; q < CPW; q++) {
    const int tr0 = br0 + 8 * (wq * CPW + q);
    uint32_t t = threadIdx.x;
    asm volatile("" : "+v"(t));
    const uint32_t ln = t & 31;
    const int row = tr0 + (int)(ln & 7);
    int dk = -1, dy = 0;
    if (ln < 8 && row < nrows) {
      if constexpr (PUSH) {
        const int2 d = a.dst[t0 + row];
        dk = d.x;
        dy = d.y;
      } else {
        dk = 0;
        dy = t0 + row;
      }
    }
    int ix[8];
#pragma unroll
    for (int i = 0; i < 8; i++) ix[i] = __builtin_amdgcn_readlane(dy, i);
    const uint32_t lds = (uint32_t)(uintptr_t)(ytile + tr0 * YTP);
#pragma unroll
    for (int k = 0; k < (PUSH ? 4 : 1); k++) {
      const uint32_t m = __builtin_amdgcn_ballot_w32(dk == k);
      if (m == 0) continue;
      const v4i i0 = {m & 1 ? ix[0] : bound, m & 2 ? ix[1] : bound, m & 4 ? ix[2] : bound, m & 8 ? ix[3] : bound};
      const v4i i1 = {m & 16 ? ix[4] : bound, m & 32 ? ix[5] : bound, m & 64 ? ix[6] : bound,
                      m & 128 ? ix[7] : bound};
      const uint16_t* const rb = !PUSH ? a.Y : k == 0 ? a.peer0 : k == 1 ? a.peer1 : k == 2 ? a.peer2 : a.peer3;
      tdm_rows(lds, rb + wt * WR, i0, i1, (uint32_t)bound);
    }
  }
}
// g2p P & 536870912: a store wave sends the chunks of the waves at place wq of all WT token groups
template <int NB, int WW, int WR, int WT, long long P>
__device__ __forceinline__ void ysend_xs(const G2Args& a, l_u8* ytile, int t0, int nrows, int wt, int wq) {
#pragma unroll
  for (int g = 0; g < WT; g++) ysend_k<NB, WW, WR, P>(a, ytile, t0, nrows, wt, g * NB * 16, wq);
}

// Persistent GEMM2, one WG a CU: WG b walks units[uofs[b] .. uofs[b + 1]) with g2k's main loop and epilogue. The ring
// is one stream of stages across units (NSTEP % NS == 0, so stage s of any unit sits in slot s % NS): the last NS - 1
// steps of a unit load the next unit's first stages, so the weights keep flowing through the epilogue, whose LDS
// blocks sit outside the ring and whose stores nobody waits for until the WG ends. The next unit's first fragments
// are read after the epilogue (holding them through it costs the 256-dim tile its registers).
// P & 4194304 (early refill): the slot of stage s is refilled with stage s + NS once every wave has read its second
// half (mid stage s) instead of with stage s + NS - 1 a stage later, so NS - 1 stages are in flight instead of NS - 2.
// P & 134217728 (two WGs a CU, with TDM y): the y tile sits in ring slots 1 .. instead of after the ring, so a WG's
// LDS is its ring alone; only the next unit's stage 0 loads during the last k-steps, its stages 1 .. AH - 1 once the
// tile's stores have read LDS. While a WG waits for that, the other WG on its CU computes.
template <int NW, int WW, int MA, int NB, int NS, long long P>
__global__ void __launch_bounds__(NW * 32, (P & 134217728) ? 2 : 1) g2p(G2Args a) {
  using C = Cfg<NW, WW, MA, NB, NS>;
  constexpr bool ER = (P & 4194304) != 0;
  constexpr int AH = ER ? NS : NS - 1;  // stages in the ring past the one in the WMMAs
  constexpr bool NOWL = (P & 16777216) != 0, NOWR = (P & 33554432) != 0;
  // P & 536870912: waves 0 .. NW/2-1 issue every async load (their own and those of wave + NW/2), waves NW/2 .. NW-1
  // every y store, so that no wave's loads land only once its own remote stores are acknowledged
  constexpr bool XS = (P & 536870912) != 0;
  constexpr int LPW = (NOWL ? C::LPS - C::LA : C::LPS) * (XS ? 2 : 1);  // async loads a thread a stage (asynccnt)
  static_assert(MA == 4 && NB % 2 == 0, "wave tile: 64 dims (the epilogue's 128-B rows) x a multiple of 32 tokens");
  static_assert(C::LA * C::NT == C::WR * 8 && C::LB * C::NT == C::TR * 8, "loads");
  static_assert((AH - 1) * C::LPS <= 63, "asynccnt");
  static_assert(!XS || ((P & 268435456) && !NOWL && (AH - 1) * LPW <= 63 && NW / 2 == WW && C::WT == 2),
                "split waves: staggered TDM y stores, the store waves cover both token groups, asynccnt");
  static_assert(C::NT % 128 == 0, "a pass of h loads covers whole 16-token blocks");
  static_assert(NS >= 3 && NSTEP % NS == 0, "ring");
  static_assert(C::WR % 64 == 0 && N2 % C::WR == 0, "weight tiles");
  static_assert(C::LDS <= LDS_CU && !C::YIN, "LDS: the epilogue blocks must not share the ring");
  static_assert(WW == 4 && C::WT * 16384 <= C::YST, "epilogue: a token group stages 16 rows of WR = 256 dims, 2 deep");
  static_assert(!(P & 1048576) ||
                    (C::RING + C::TR * YTP * ((P & 67108864) ? 2 : 1) <= LDS_CU && !(P & (524288 | 131072))),
                "TDM y: the whole tile next to the ring");
  extern __shared__ __align__(16) uint8_t smem[];
  l_u8* const base = (l_u8*)smem;
  l_u8* const dummy = base + NS * C::STG;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wq = wave % WW, wtq = wave / WW;
  int ui = __builtin_amdgcn_readfirstlane(a.uofs[blockIdx.x]);
  const int uend = __builtin_amdgcn_readfirstlane(a.uofs[blockIdx.x + 1]);
  if (ui >= uend) return;
  struct U {
    const uint8_t *W, *WS, *X, *XS;
    int t0, nrows, wt;
  };
  auto unit = [&](int i) __attribute__((always_inline)) {
    const int4 u = a.units[i];
    const int e = __builtin_amdgcn_readfirstlane(u.x), t0 = __builtin_amdgcn_readfirstlane(u.y),
              nr = __builtin_amdgcn_readfirstlane(u.z), wt = __builtin_amdgcn_readfirstlane(u.w);
    const int ew = (P & 512) ? 0 : e, tx = (P & 512) ? 0 : t0;
    const size_t wo = (size_t)ew * NSTEP * N2 + (size_t)wt * C::WR;
    return U{a.W + wo * RB, a.WS + wo * 8, a.X + (size_t)tx * RB, a.XS + (size_t)tx * 8, t0, nr, wt};
  };
  const size_t wstep = (size_t)N2 * RB, xstep = (size_t)a.M * RB, ws_step = (size_t)N2 * 8, xs_step = (size_t)a.M * 8;
  constexpr int RPP = C::NT / 8;
  // Lane-dependent offsets are recomputed where they are used from an opaque copy of the thread index: kept live
  // across the unit loop they cost the 256-token tile its last registers (spilled and reloaded in the k loop).
  auto tid_o = []() __attribute__((always_inline)) {
    uint32_t t = threadIdx.x;
    asm volatile("" : "+v"(t));
    return t;
  };
  auto is1 = [&](const U& u, int s, uint32_t go, uint32_t la, uint32_t lb, int ln, auto pc)
                 __attribute__((always_inline)) {
    constexpr int p = decltype(pc)::value;
    l_u8* const st = base + (s % NS) * C::STG;
    if constexpr (p < C::LA) {
      if constexpr (!NOWL) ald(u.W + s * wstep + go + p * RPP * RB, st + la + p * RPP * RB);
    } else if constexpr (p < C::LA + C::LB) {
      constexpr int q = p - C::LA;
      const bool ok = !a.padskip || q * RPP < u.nrows;
      ald(u.X + s * xstep + (ok ? go + q * RPP * RB : 0u), st + C::AREG + lb + q * RPP * RB);
    } else {
      const int iw = wave * 32 + (p - C::LA - C::LB) * C::NT;
      if (iw < C::WR / 2) {
        ald(u.WS + s * ws_step + (iw + ln) * 16, st + C::AREG + C::BREG + (iw + ln) * 16);
      } else {
        const int i = iw - C::WR / 2 + ln;
        const bool ok = i < C::TR / 2;
        ald(u.XS + s * xs_step + (ok ? i : 0) * 16, ok ? st + C::AREG + C::BREG + C::ASC + i * 16 : dummy);
      }
    }
  };
  // is1 for thread t of wave wv, issued by thread t - NT / 2 (XS)
  auto is1x = [&](const U& u, int s, uint32_t t, int wv, auto pc) __attribute__((always_inline)) {
    constexpr int p = decltype(pc)::value;
    const uint32_t tk = t & 15, fg = (t >> 4) & 7, go = t * 16;
    l_u8* const st = base + (s % NS) * C::STG;
    if constexpr (p < C::LA) {
      ald(u.W + s * wstep + go + p * RPP * RB, st + (t >> 3) * RB + ((t & 7) ^ fg) * 16 + p * RPP * RB);
    } else if constexpr (p < C::LA + C::LB) {
      constexpr int q = p - C::LA;
      const uint32_t lb = ((t >> 7) * 16 + tk) * RB + (fg ^ (tk >> 1)) * 16;
      const bool ok = !a.padskip || q * RPP < u.nrows;
      ald(u.X + s * xstep + (ok ? go + q * RPP * RB : 0u), st + C::AREG + lb + q * RPP * RB);
    } else {
      const int iw = wv * 32 + (p - C::LA - C::LB) * C::NT, ln = (int)(t & 31);
      if (iw < C::WR / 2) {
        ald(u.WS + s * ws_step + (iw + ln) * 16, st + C::AREG + C::BREG + (iw + ln) * 16);
      } else {
        const int i = iw - C::WR / 2 + ln;
        const bool ok = i < C::TR / 2;
        ald(u.XS + s * xs_step + (ok ? i : 0) * 16, ok ? st + C::AREG + C::BREG + C::ASC + i * 16 : dummy);
      }
    }
  };
  // lane tid -> A row tid / 8, chunk tid % 8; B 16-token block tid / 128, row tid % 16, chunk (tid / 16) % 8
  auto issue = [&](const U& u, int s) __attribute__((always_inline)) {
    if constexpr ((P & 8388608) == 0) {
      if constexpr (XS) {
        if (wave < NW / 2) {
          const uint32_t t = tid_o();
          sfor<C::LPS>([&](auto p) { is1x(u, s, t, wave, p); });
          sfor<C::LPS>([&](auto p) { is1x(u, s, t + C::NT / 2, wave + NW / 2, p); });
        }
      } else {
      const uint32_t t = tid_o(), tk = t & 15, fg = (t >> 4) & 7;
      const uint32_t go = t * 16, la = (t >> 3) * RB + ((t & 7) ^ ((t >> 4) & 7)) * 16,
                     lb = ((t >> 7) * 16 + tk) * RB + (fg ^ (tk >> 1)) * 16;
      sfor<C::LPS>([&](auto p) { is1(u, s, go, la, lb, (int)(t & 31), p); });
      }
    }
  };

  v8f acc[MA][NB];
  const int ar0 = wq * MA * 16, br0 = wtq * NB * 16;
  bool act = true;  // G2Args::iw: false while every token row of this wave lies past the unit's rows
  // fragment offsets of lane (r, hh): rows ar0 + r / br0 + r, chunks 4 kb + hh and 4 kb + hh + 2 (swizzled)
  struct Of {
    uint32_t a, b, sa, sb, x0, x1, x2, x3;
  };
  auto offs = [&]() __attribute__((always_inline)) {
    const uint32_t t = tid_o(), l = t & 31, rr = t & 15, h = l >> 4, s7 = (rr >> 1) & 7;
    return Of{(ar0 + rr) * RB,
              C::AREG + (br0 + rr) * RB,
              C::AREG + C::BREG + (ar0 + l) * 8,
              C::AREG + C::BREG + C::ASC + (br0 + l) * 8,
              ((0u + h) ^ s7) * 16,
              ((2u + h) ^ s7) * 16,
              ((4u + h) ^ s7) * 16,
              ((6u + h) ^ s7) * 16};
  };
  auto fragx = [&](const Of& o, const l_u8* row, int kb) __attribute__((always_inline)) {
    return cat2(*(const l_v4i*)(row + (kb ? o.x2 : o.x0)), *(const l_v4i*)(row + (kb ? o.x3 : o.x1)));
  };
  struct Fr {
    v8i A[MA], B[NB];
    int sa[MA / 2], sb[NB / 2];
  };
  constexpr int NU = MA + NB + MA / 2 + NB / 2, NMM = MA * NB, LPOS = NMM / 2;
  auto ld1 = [&](const Of& o, Fr& F, const l_u8* st, int kb, auto uc) __attribute__((always_inline)) {
    constexpr int code = unit_of<MA, NB>(decltype(uc)::value), ty = code >> 6, ix = code & 63;
    static_assert(code >= 0, "unit");
    if constexpr (ty == 0) {
      if constexpr (!NOWR) F.A[ix] = fragx(o, st + o.a + ix * 16 * RB, kb);
    } else if constexpr (ty == 1) F.B[ix] = fragx(o, st + o.b + ix * 16 * RB, kb);
    else if constexpr (ty == 2) F.sa[ix] = *(const l_i32*)(st + o.sa + ix * 256 + kb * 4);
    else F.sb[ix] = *(const l_i32*)(st + o.sb + ix * 256 + kb * 4);
  };
  auto ldall = [&](Fr& F, const l_u8* st, int kb) __attribute__((always_inline)) {
    const Of o = offs();
    sfor<NU>([&](auto u) { ld1(o, F, st, kb, u); });
  };
  auto mm1 = [&](const Fr& F, auto wc) __attribute__((always_inline)) {
    constexpr int w = decltype(wc)::value, k = w & 3, i2 = (w >> 2) % (MA / 2), n2 = (w >> 2) / (MA / 2);
    constexpr int i = 2 * i2 + (k & 1), n = 2 * n2 + (k >> 1);
    if constexpr (NOWR) acc[i][n] = mma<(k & 1), (k >> 1)>(F.B[i % NB], F.B[n], F.sa[i2], F.sb[n2], acc[i][n]);
    else acc[i][n] = mma<(k & 1), (k >> 1)>(F.A[i], F.B[n], F.sa[i2], F.sb[n2], acc[i][n]);
  };
  constexpr bool CMP = !(P & 2048);
  using T_ = std::true_type;
  using F_ = std::false_type;
  // one 128-K half: NMM WMMAs on Fc; after the first LPOS of them mid(), then the next half's LDS reads (into Fn)
  auto half = [&](const Fr& Fc, Fr& Fn, const l_u8* stn, int kbn, auto ldn_c, auto&& mid) __attribute__((always_inline)) {
    constexpr bool RD = CMP && decltype(ldn_c)::value;
    __builtin_amdgcn_sched_barrier(0);
    if (CMP && act) {
      sfor<NMM>([&](auto wc) {
        if constexpr (decltype(wc)::value == LPOS) {
          __builtin_amdgcn_sched_barrier(0);
          mid();
          if constexpr (RD) ldall(Fn, stn, kbn);
          __builtin_amdgcn_sched_barrier(0);
        }
        mm1(Fc, wc);
      });
    } else {
      mid();
    }
    __builtin_amdgcn_sched_barrier(0);
  };
  auto none = []() __attribute__((always_inline)) {};
  Fr X, Y;
  // the last unit's successor is itself: its first stages load again, unused (one code path for every unit)
  U cur = unit(ui), nxt = cur;
  bool more = ui + 1 < uend;
  if (more) nxt = unit(ui + 1);
  act = !a.iw || br0 < cur.nrows;
  // P & 524288 (push): the epilogue writes the rows bound for another rank to this wave's staging slot in local memory;
  // they go out during the next unit's first NB k-steps, group g (= block g: 4 rows) loaded at k-step g and stored at
  // g + 1, so the remote stores overlap WMMAs instead of stalling the whole CU at the epilogue. Each lane reads back
  // only what it wrote. The last unit's rows go after the loop.
  constexpr bool DEF = (P & 65536) && (P & 524288);
  static_assert(!DEF || (!ER && NB <= NSTEP - NS), "deferred groups: within the k-steps that refill this unit");
  uint8_t* const wstg = a.stg + ((size_t)blockIdx.x * NW + wave) * (NB * 4 * 512);
  int pt0 = 0, prows = 0, pwt = 0;
  v4i dv[4] = {};
  int2 dd[4] = {};
  auto dload = [&](int g) __attribute__((always_inline)) {
    const uint32_t ln = tid_o() & 31;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int row = br0 + 16 * g + wq * 4 + j;
      if (row < prows) {
        dd[j] = a.dst[pt0 + row];
        dv[j] = *(const v4i*)(wstg + (g * 4 + j) * 512 + ln * 16);
      }
    }
  };
  auto dsend = [&](int g) __attribute__((always_inline)) {
    const uint32_t ln = tid_o() & 31;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int row = br0 + 16 * g + wq * 4 + j;
      if (row < prows && dd[j].x != a.self) {
        uint16_t* const rb = dd[j].x == 0 ? a.peer0 : dd[j].x == 1 ? a.peer1 : dd[j].x == 2 ? a.peer2 : a.peer3;
        *(v4i*)(rb + (size_t)dd[j].y * H + pwt * C::WR + ln * 8) = dv[j];
      }
    }
  };
  // P & 268435456: the epilogue leaves the tile in LDS and records its unit in pt0 / prows / pwt; this WG's waves
  // send it after k-step kd of the next unit, past that k-step's refill (loads issued before a remote store land
  // unhindered; the ones after it wait until it is acknowledged, AH k-steps before their data is read). Not in body:
  // naming a local there, even under a false if constexpr, adds it to body's captures and changes every kernel.
  constexpr bool KST = (P & 268435456) != 0;
  static_assert(!KST || ((P & 1048576) && !(P & (2097152 | 67108864)) && NSTEP - AH >= 1),
                "staggered stores: TDM y, one tile");
  const int kd = KST ? min((int)(blockIdx.x >> 3) % max(a.kst, 1), NSTEP - AH - 1) : 0;
  constexpr bool RY = (P & 134217728) != 0;
  // (stage AH = NS - 1 of the next unit loads in its first k-step, so the tile may span slots 1 .. NS - 1)
  static_assert(!RY || ((P & 1048576) && !KST && !(P & 67108864) && !ER && C::TR * YTP <= (NS - 1) * C::STG &&
                        2 * C::RING <= LDS_CU),
                "y in the ring: TDM y, one tile, no early refill; the tile fits slots 1 .. NS - 1, two rings a CU");
  // P & 2147483648 (TDM y, one tile): a wave waits for its tile stores right after issuing them, so that no remote
  // store is in flight while the next unit's loads stream in
  constexpr bool WST = (P & 2147483648LL) != 0;
  static_assert(!WST || ((P & 1048576) && !KST && !RY && !(P & 67108864)), "stores waited at once: TDM y, one tile");
  // refill a slot with stage s + AH, past the end of this unit of the next one (nx_c); read the next stage's first
  // fragments unless it belongs to the next unit. Default: the slot of stage s-1, free once every wave is past its
  // signal of this stage. Early refill: the slot of stage s, free once every wave has read its second half (the
  // signal follows those reads), refilled after the first LPOS WMMAs of the second half.
  auto body = [&](int s, auto ldn_c, auto nx_c) __attribute__((always_inline)) {
    const l_u8* const st = base + (s % NS) * C::STG;
    const l_u8* const st1 = base + ((s + 1) % NS) * C::STG;
    auto refill = [&]() __attribute__((always_inline)) {
      if constexpr (decltype(nx_c)::value) {
        if (!RY || s + AH == NSTEP) issue(nxt, s + AH - NSTEP);
      } else {
        issue(cur, s + AH);
      }
    };
    if constexpr (decltype(ldn_c)::value) wait_ahead<LPW, AH - 2>(AH - 2);
    if constexpr (ER) {
      half(X, Y, st, 1, T_{}, none);
      asm volatile("s_wait_dscnt 0" ::: "memory");  // this wave's reads of slot s are done
      __builtin_amdgcn_s_barrier_signal(-1);
      half(Y, X, st1, 0, ldn_c, [&]() __attribute__((always_inline)) {
        __builtin_amdgcn_s_barrier_wait(-1);
        refill();
      });
    } else {
      __builtin_amdgcn_s_barrier_signal(-1);
      half(X, Y, st, 1, T_{}, none);
      __builtin_amdgcn_s_barrier_wait(-1);
      refill();
      if constexpr (DEF && !decltype(nx_c)::value) {
        if (s >= 1 && s <= NB) dsend(s - 1);
        if (s < NB) dload(s);
      }
      half(Y, X, st1, 0, ldn_c, none);
    }
  };
  // P & 4294967296 (probe): G2Args::gts, summed in wave 0's scalar registers between the points below (each but the
  // stores' issue ends at a barrier, so wave 0's clocks stand for the WG's)
  constexpr bool TSB = (P & 4294967296LL) != 0;
  static_assert(!TSB || RY, "the timing probe follows the epilogue of the y tile in the ring");
  unsigned long long tsk = 0, tse = 0, tsw = 0, tsn = 0, tsc = 0, tsb = 0;
  int tsu = 1;
  if constexpr (TSB) tsb = tsc = wall_clock64();
  sfor<AH>([&](auto t) { issue(cur, decltype(t)::value); });
  wait_ahead<LPW, AH - 1>(AH - 1);
  __builtin_amdgcn_s_barrier();
  if (act) ldall(X, base, 0);
  for (;;) {
#pragma unroll
    for (int i = 0; i < MA; i++)
#pragma unroll
      for (int n = 0; n < NB; n++) acc[i][n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
      int s = 0;
      for (; s + AH < NSTEP; s++) {
        body(s, T_{}, F_{});
        if constexpr (KST) {
          if (s == kd && prows) {
            if constexpr (XS) {
              if (wave >= NW / 2) ysend_xs<NB, WW, C::WR, C::WT, P>(a, base + C::RING, pt0, prows, pwt, wq);
            } else {
              ysend_k<NB, WW, C::WR, P>(a, base + C::RING, pt0, prows, pwt, br0, wq);
            }
            prows = 0;
          }
        }
      }
      for (; s < NSTEP - 1; s++) body(s, T_{}, T_{});
      body(s, F_{}, T_{});
    }
    if constexpr (TSB) {
      const unsigned long long c = wall_clock64();
      tsk += c - tsc;
      tsc = c;
    }
    if constexpr ((P & 8) != 0) {
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < MA; i++)
#pragma unroll
        for (int n = 0; n < NB; n++)
#pragma unroll
          for (int j = 0; j < 8; j++) sum += acc[i][n][j];
      if (sum == 1234.5f) a.Y[tid] = 1;
    } else if constexpr ((P & 1048576) != 0) {
      // TDM: the whole TR x 256 tile goes to LDS as bf16 rows YTP bytes apart (the 16 B past each 512-B row put the 16
      // rows a store writes in different banks), then each wave hands 8-row chunks of its token group to the tensor
      // data mover: one scatter store per destination rank in the chunk, the other rows' indices set to the bound so
      // they are dropped. The waves go on with the next unit while the rows leave; before the next unit writes the
      // tile, every wave waits until its stores have read LDS, and the WG syncs.
      constexpr int CPW = NB * 2 / WW;  // 8-row chunks a wave
      static_assert(CPW * WW == NB * 2, "chunks");
      constexpr bool PUSH = (P & 65536) != 0, FLAT = (P & 2097152) != 0, DBUF = (P & 67108864) != 0;
      constexpr bool FL = (P & 1073741824) != 0;
      static_assert(!FLAT || PUSH, "the single view addresses receive buffers");
      static_assert(!FL || (RY && !PUSH), "forwarded y: the tile in the ring, local stores");
      // two tiles: only the stores of the unit before the previous one must have read this tile; with the single
      // view a wave issues exactly CPW stores a unit, and they complete in order
      static_assert(!DBUF || FLAT, "two tiles count a wave's stores a unit");
      l_u8* const ytile = base + (RY ? C::STG : C::RING) + (DBUF && (ui & 1) ? C::TR * YTP : 0);
      __builtin_amdgcn_s_wait_tensorcnt(DBUF ? CPW : 0);
      __builtin_amdgcn_s_barrier();
      // every chunk's destinations loaded here at once, their latency behind the y writes: a chunk loading its own just
      // before its stores waits behind the remote stores of the chunks before it (C1 16K, config 4: GEMM2 + send
      // 1229-1233 us that way, 896-901 this way, run 1114_145011). P & 8589934592: that way, for A/B
      constexpr bool DPRE = !KST && (PUSH || FL) && (P & 8589934592LL) == 0;
      int2 dq[CPW];
      if constexpr (DPRE) {
#pragma unroll
        for (int q = 0; q < CPW; q++) {
          const int row = br0 + 8 * (wq * CPW + q) + (int)(tid_o() & 7);
          dq[q] = make_int2(-1, 0);
          if ((tid_o() & 31) < 8 && row < cur.nrows) dq[q] = a.dst[cur.t0 + row];
        }
      }
      if (act) {  // an idle wave's rows are never stored
        const uint32_t t = tid_o();
        const int r = t & 15, hh = (t >> 4) & 1;
        if constexpr (RY) {
          // one 16-token block at a time: scaling every accumulator before the first write needs registers past
          // the 64 x 128 wave tile's 512
          float wv[NB];
#pragma unroll
          for (int n = 0; n < NB; n++) wv[n] = a.wt[cur.t0 + br0 + 16 * n + r];
#pragma unroll
          for (int n = 0; n < NB; n++) {
            __builtin_amdgcn_sched_barrier(0);
            l_u8* const yr = ytile + (br0 + 16 * n + r) * YTP + (wq * 2 * MA + hh) * 16;
#pragma unroll
            for (int i = 0; i < MA; i++)
              *(l_v4i*)(yr + i * 32) = __builtin_bit_cast(v4i, __builtin_convertvector(acc[i][n] * wv[n], v8bf));
          }
        } else {
#pragma unroll
          for (int n = 0; n < NB; n++) {
            const float w = a.wt[cur.t0 + br0 + 16 * n + r];
            l_u8* const yr = ytile + (br0 + 16 * n + r) * YTP + (wq * 2 * MA + hh) * 16;
#pragma unroll
            for (int i = 0; i < MA; i++)
              *(l_v4i*)(yr + i * 32) = __builtin_bit_cast(v4i, __builtin_convertvector(acc[i][n] * w, v8bf));
          }
        }
      }
      asm volatile("s_wait_dscnt 0" ::: "memory");
      __builtin_amdgcn_s_barrier();
      if constexpr (KST) {
        pt0 = cur.t0;
        prows = cur.nrows;
        pwt = cur.wt;
      } else {
      const int bound = PUSH ? a.rrows : a.M;
#pragma unroll
      for (int q = 0; q < CPW; q++) {
        const int tr0 = br0 + 8 * (wq * CPW + q);
        const uint32_t ln = tid_o() & 31;
        const int row = tr0 + (int)(ln & 7);
        int dk = -1, dy = 0;
        if (ln < 8 && row < cur.nrows) {
          if constexpr (DPRE) {
            dk = dq[q].x;
            dy = dq[q].y;
          } else if constexpr (PUSH || FL) {
            const int2 d = a.dst[cur.t0 + row];
            dk = d.x;
            dy = d.y;
          } else {
            dk = 0;
            dy = cur.t0 + row;
          }
        }
        if constexpr (FL) {  // this rank's rows to their slots of its receive buffer, the others to their rows of Y
          const int ly = cur.t0 + row;
          int sx[8], lx[8];
#pragma unroll
          for (int i = 0; i < 8; i++) {
            sx[i] = __builtin_amdgcn_readlane(dy, i);
            lx[i] = __builtin_amdgcn_readlane(ly, i);
          }
          const uint32_t lds = (uint32_t)(uintptr_t)(ytile + tr0 * YTP);
          const uint32_t ms = __builtin_amdgcn_ballot_w32(dk == a.self),
                         mo = __builtin_amdgcn_ballot_w32(dk >= 0 && dk != a.self);
          if (ms) {
            const int b = a.rrows;
            const v4i i0 = {ms & 1 ? sx[0] : b, ms & 2 ? sx[1] : b, ms & 4 ? sx[2] : b, ms & 8 ? sx[3] : b};
            const v4i i1 = {ms & 16 ? sx[4] : b, ms & 32 ? sx[5] : b, ms & 64 ? sx[6] : b, ms & 128 ? sx[7] : b};
            const uint16_t* const rb = a.self == 0 ? a.peer0 : a.self == 1 ? a.peer1 : a.self == 2 ? a.peer2 : a.peer3;
            tdm_rows(lds, rb + cur.wt * C::WR, i0, i1, (uint32_t)b);
          }
          if (mo) {
            const int b = a.M;
            const v4i i0 = {mo & 1 ? lx[0] : b, mo & 2 ? lx[1] : b, mo & 4 ? lx[2] : b, mo & 8 ? lx[3] : b};
            const v4i i1 = {mo & 16 ? lx[4] : b, mo & 32 ? lx[5] : b, mo & 64 ? lx[6] : b, mo & 128 ? lx[7] : b};
            tdm_rows<16>(lds, a.Y + cur.wt * C::WR, i0, i1, (uint32_t)b);  // device scope: past this XCD's L2
          }
        } else if constexpr (FLAT) {
          const int fy = dk < 0 ? a.fbound : (dk == 0 ? a.roff0 : dk == 1 ? a.roff1 : dk == 2 ? a.roff2 : a.roff3) + dy;
          int fx[8];
#pragma unroll
          for (int i = 0; i < 8; i++) fx[i] = __builtin_amdgcn_readlane(fy, i);
          const v4i i0 = {fx[0], fx[1], fx[2], fx[3]}, i1 = {fx[4], fx[5], fx[6], fx[7]};
          tdm_rows((uint32_t)(uintptr_t)(ytile + tr0 * YTP), a.fbase + cur.wt * C::WR, i0, i1, (uint32_t)a.fbound);
        } else {
          int ix[8];
#pragma unroll
          for (int i = 0; i < 8; i++) ix[i] = __builtin_amdgcn_readlane(dy, i);
          const uint32_t lds = (uint32_t)(uintptr_t)(ytile + tr0 * YTP);
#pragma unroll
          for (int k = 0; k < (PUSH ? 4 : 1); k++) {
            const uint32_t m = __builtin_amdgcn_ballot_w32(dk == k);
            if (m == 0) continue;
            const v4i i0 = {m & 1 ? ix[0] : bound, m & 2 ? ix[1] : bound, m & 4 ? ix[2] : bound,
                            m & 8 ? ix[3] : bound};
            const v4i i1 = {m & 16 ? ix[4] : bound, m & 32 ? ix[5] : bound, m & 64 ? ix[6] : bound,
                            m & 128 ? ix[7] : bound};
            const uint16_t* const rb = !PUSH ? a.Y : k == 0 ? a.peer0 : k == 1 ? a.peer1 : k == 2 ? a.peer2 : a.peer3;
            tdm_rows(lds, rb + cur.wt * C::WR, i0, i1, (uint32_t)bound);
          }
        }
      }
      if constexpr (TSB) {
        const unsigned long long c = wall_clock64();
        tse += c - tsc;
        tsc = c;
      }
      if constexpr (WST) __builtin_amdgcn_s_wait_tensorcnt(0);
      }
    } else if constexpr ((P & 131072) == 0) {
      // Whole 512-B rows: the WW waves of a token group stage a 16-token block of all WR = 256 dims in LDS
      // ([16][512 B], chunk c of row x at (c ^ 2 (x & 7)) * 16, two blocks deep), then each stores 4 of its rows,
      // one row a store. (Remote writes of 128-B row pieces are slower per byte than of whole 512-B segments.)
      const uint32_t t = tid_o();
      const int lane = t & 31, r = t & 15, hh = (t >> 4) & 1;
      l_u8* const gbuf = base + C::RING + wtq * 16384;
#pragma unroll
      for (int n = 0; n < NB; n++) {
        l_u8* const yb = gbuf + (n & 1) * 8192;
        const float w = a.wt[cur.t0 + br0 + 16 * n + r];
#pragma unroll
        for (int i = 0; i < MA; i++) {
          const v8bf b8 = __builtin_convertvector(acc[i][n] * w, v8bf);
          const uint32_t c = (uint32_t)(wq * 2 * MA + 2 * i + hh) ^ (2u * (r & 7));
          *(l_v4i*)(yb + r * 512 + c * 16) = __builtin_bit_cast(v4i, b8);
        }
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier();  // the group's 4 waves wrote their 64 dims of every row
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int x = wq * 4 + j, row = br0 + 16 * n + x;
          const v4i v = *(const l_v4i*)(yb + x * 512 + (((uint32_t)lane ^ (2u * (x & 7))) * 16));
          if (row < cur.nrows) {
            uint16_t* p;
            if constexpr ((P & 65536) != 0) {
              const int2 d = a.dst[cur.t0 + row];
              uint16_t* const rb = d.x == 0 ? a.peer0 : d.x == 1 ? a.peer1 : d.x == 2 ? a.peer2 : a.peer3;
              p = DEF && d.x != a.self ? (uint16_t*)(wstg + (n * 4 + j) * 512) + lane * 8
                                       : rb + (size_t)d.y * H + cur.wt * C::WR + lane * 8;
            } else {
              p = a.Y + (size_t)(cur.t0 + row) * H + cur.wt * C::WR + lane * 8;
            }
            *(v4i*)p = v;
          }
        }
      }
    } else {
      // P & 131072: each wave stores its own 64 dims of a row (128-B pieces), no cross-wave staging
      const uint32_t t = tid_o();
      const int lane = t & 31, r = t & 15, hh = (t >> 4) & 1;
      l_u8* const ybuf = base + C::RING + wave * 4096;
      uint16_t* const yrow0 = a.Y + (size_t)(cur.t0 + br0) * H + cur.wt * C::WR + ar0;
#pragma unroll
      for (int n = 0; n < NB; n++) {
        l_u8* const yb = ybuf + (n & 1) * 2048;
        const float w = a.wt[cur.t0 + br0 + 16 * n + r];
#pragma unroll
        for (int i = 0; i < MA; i++) {
          const v8bf b8 = __builtin_convertvector(acc[i][n] * w, v8bf);
          *(l_v4i*)(yb + r * 128 + (((2 * i + hh) ^ (r & 7)) * 16)) = __builtin_bit_cast(v4i, b8);
        }
        asm volatile("s_wait_dscnt 0" ::: "memory");
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int c = q * 32 + lane, x = c >> 3, ch = c & 7;
          const v4i v = *(const l_v4i*)(yb + x * 128 + ((ch ^ (x & 7)) * 16));
          if (br0 + 16 * n + x < cur.nrows) {
            uint16_t* p;
            if constexpr ((P & 65536) != 0) {
              const int2 d = a.dst[cur.t0 + br0 + 16 * n + x];
              uint16_t* const rb = d.x == 0 ? a.peer0 : d.x == 1 ? a.peer1 : d.x == 2 ? a.peer2 : a.peer3;
              p = rb + (size_t)d.y * H + cur.wt * C::WR + ar0 + ch * 8;
            } else {
              p = yrow0 + (size_t)(16 * n + x) * H + ch * 8;
            }
            *(v4i*)p = v;
          }
        }
      }
    }
    if constexpr (DEF) {
      pt0 = cur.t0;
      prows = cur.nrows;
      pwt = cur.wt;
    }
    if constexpr (RY) {  // every wave's stores read the tile: its slots take the next unit's stages 1 .. AH - 1
      __builtin_amdgcn_s_wait_tensorcnt(0);
      __builtin_amdgcn_s_barrier();
      if constexpr (TSB) {
        const unsigned long long c = wall_clock64();
        tsw += c - tsc;
        tsc = c;
      }
      // Relaxed: the Y rows went out at device scope, and a release would write back this XCD's whole L2 (global_wb)
      // each unit. Relies on tensorcnt counting a store done once its rows are written: else the forwarder may read
      // old Y rows (CX_FWD's stress runs refill Y with NaNs to catch that).
      if constexpr ((P & 1073741824) != 0)
        if (tid_o() == 0) __hip_atomic_store(a.uflag + ui, a.fepoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      sfor<AH - 1>([&](auto t) { issue(nxt, 1 + decltype(t)::value); });
    }
    if (!more) break;
    ui++;
    cur = nxt;
    more = ui + 1 < uend;
    if (more) nxt = unit(ui + 1);
    act = !a.iw || br0 < cur.nrows;
    // stages 0 .. AH-1 of this unit are in flight: stage 0 landed everywhere -> its first fragments
    wait_ahead<LPW, AH - 1>(AH - 1);
    __builtin_amdgcn_s_barrier();
    if constexpr (TSB) {
      const unsigned long long c = wall_clock64();
      tsn += c - tsc;
      tsc = c;
      tsu++;
    }
    if (act) ldall(X, base, 0);
  }
  if constexpr (TSB) {
    if (tid_o() == 0) {
      unsigned long long* const o = a.gts + (size_t)blockIdx.x * 8;
      o[0] = tsk;
      o[1] = tse;
      o[2] = tsw;
      o[3] = tsn;
      o[4] = wall_clock64() - tsb;
      o[5] = (unsigned long long)tsu;
    }
  }
  if constexpr (DEF) {
    for (int g = 0; g < NB; g++) {
      dload(g);
      dsend(g);
    }
  }
  if constexpr (KST && XS) {  // the last unit's
    if (wave >= NW / 2) ysend_xs<NB, WW, C::WR, C::WT, P>(a, base + C::RING, pt0, prows, pwt, wq);
  } else if constexpr (KST) {
    ysend_k<NB, WW, C::WR, P>(a, base + C::RING, pt0, prows, pwt, br0, wq);
  }
  if constexpr ((P & 1048576) != 0) __builtin_amdgcn_s_wait_tensorcnt(0);  // the last tile's stores read LDS
  __builtin_amdgcn_s_wait_asynccnt(0);  // the unused reloads must land before the WG gives its LDS back
}
}  // namespace cx

// ------------------------------------------------------------------------------------------------ host test
using namespace cx;

__host__ __device__ inline uint32_t mix32(uint64_t i, uint32_t salt) {
  uint32_t h = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) * 2246822519u ^ salt;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  h *= 3266489917u;
  h ^= h >> 16;
  return h;
}
__host__ __device__ inline uint8_t gen(uint64_t i, uint32_t salt, int lo, int span) {
  const uint32_t h = mix32(i, salt);
  return span ? (uint8_t)(lo + (int)(h % (uint32_t)span)) : (uint8_t)h;
}
__global__ void fill(uint8_t* p, size_t n, uint32_t salt, int lo, int span) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = gen(i, salt, lo, span);
}
__global__ void cmp16(const uint4* a, const uint4* b, size_t n, unsigned long long* bad) {
  unsigned long long k = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint4 x = a[i], y = b[i];
    k += (x.x != y.x) | (x.y != y.y) | (x.z != y.z) | (x.w != y.w);
  }
  if (k) atomicAdd(bad, k);
}
constexpr uint32_t SW = 0x5678u, SWS = 0x6789u, SX = 0x789au, SXS = 0x89abu, SWT = 0x9abcu;
constexpr int WS_LO = 121, WS_SPAN = 3, XS_LO = 125, XS_SPAN = 3;  // weight scales 2^-6..2^-4, h 2^-2..1

static float fp4v(int nib) {
  static const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (nib & 8 ? -1.f : 1.f) * t[nib & 7];
}

struct Var {
  const char* name;
  void (*launch)(const G2Args&, int ntiles, hipStream_t);
  int lds, WR, TR;
  bool yin;
};
template <int NW, int WW, int MA, int NB, int NS, long long P>
static void launch_k(const G2Args& a, int ntiles, hipStream_t s) {
  using C = Cfg<NW, WW, MA, NB, NS>;
  static bool set[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!set[dev]) {
    CK(hipFuncSetAttribute((const void*)g2k<NW, WW, MA, NB, NS, P>, hipFuncAttributeMaxDynamicSharedMemorySize,
                           C::LDS));
    set[dev] = true;
  }
  if (ntiles <= 0) return;
  g2k<NW, WW, MA, NB, NS, P><<<ntiles * C::NWT, NW * 32, C::LDS, s>>>(a);
}
template <int NW, int WW, int MA, int NB, int NS, long long P>
static Var mkvar(const char* name) {
  using C = Cfg<NW, WW, MA, NB, NS>;
  return Var{name, launch_k<NW, WW, MA, NB, NS, P>, C::LDS, C::WR, C::TR, C::YIN};
}
struct PVar {
  const char* name;
  void (*launch)(const G2Args&, int nwg, hipStream_t);
  int lds, WR, TR;
  int wpc = 1;  // persistent WGs a CU
};
template <int NW, int WW, int MA, int NB, int NS, long long P>
constexpr int p_lds() {  // the TDM y mode keeps the whole tile in LDS after the ring (two with P & 67108864)
  using C = Cfg<NW, WW, MA, NB, NS>;
  return (P & 134217728) ? C::RING : (P & 1048576) ? C::RING + C::TR * YTP * ((P & 67108864) ? 2 : 1) : C::LDS;
}
template <int NW, int WW, int MA, int NB, int NS, long long P>
static void launch_p(const G2Args& a, int nwg, hipStream_t s) {
  constexpr int L = p_lds<NW, WW, MA, NB, NS, P>();
  static bool set[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!set[dev]) {
    CK(hipFuncSetAttribute((const void*)g2p<NW, WW, MA, NB, NS, P>, hipFuncAttributeMaxDynamicSharedMemorySize, L));
    set[dev] = true;
  }
  g2p<NW, WW, MA, NB, NS, P><<<nwg, NW * 32, L, s>>>(a);
}
template <int NW, int WW, int MA, int NB, int NS, long long P>
static PVar mkpvar(const char* name) {
  using C = Cfg<NW, WW, MA, NB, NS>;
  return PVar{name, launch_p<NW, WW, MA, NB, NS, P>, p_lds<NW, WW, MA, NB, NS, P>(), C::WR, C::TR,
              (P & 134217728) ? 2 : 1};
}
// persistent configs: index NPC y + c; c = 0: 256 dims x 256 tokens ns4, 1: 256 x 64 ns6 (experts of a few dozen rows),
// 2: 256 x 128 ns4, 3: 256 x 192 ns3, 4: 256 x 128 of 4 waves (64 x 128 each) ns3, two WGs a CU, the y tile in the
// ring (P & 134217728, y 3 only); y = 0: whole 512-B rows, 1: 128-B row pieces (P & 131072), 2: 512-B rows, the
// remote ones sent during the next unit (P & 524288, push only; needs G2Args::self / stg), 3: TDM scatter stores of the
// whole tile (P & 1048576; not 256x256, whose tile does not fit LDS next to its ring). y 1 and 2 exist for c 0 and 1.
// Modes not in MODES (bit y) and the combinations above are entries without a kernel, which pcfg_for refuses.
constexpr int NPC = 5;
template <long long P, int MODES = 15>
static std::vector<PVar> pvars_of(const char* tag) {
  static char nm[4 * NPC][80];
  const char* const md[4] = {"", " y128", " deferred", " tdm"};
  const char* const cf[NPC] = {"256x256 ns4", "256x64 ns6", "256x128 ns4", "256x192 ns3", "256x128 w4 ns3 ry"};
  for (int i = 0; i < 4 * NPC; i++) snprintf(nm[i], 80, "persistent %s%s %s", cf[i % NPC], md[i / NPC], tag);
  std::vector<PVar> v(4 * NPC, PVar{nullptr, nullptr, 0, 0, 0});
  if constexpr ((MODES & 1) != 0) {
    v[0] = mkpvar<8, 4, 4, 8, 4, P>(nm[0]);
    v[1] = mkpvar<8, 4, 4, 2, 6, P>(nm[1]);
    v[2] = mkpvar<8, 4, 4, 4, 4, P>(nm[2]);
    v[3] = mkpvar<8, 4, 4, 6, 3, P>(nm[3]);
  }
  if constexpr ((MODES & 2) != 0) {
    v[NPC] = mkpvar<8, 4, 4, 8, 4, P | 131072>(nm[NPC]);
    v[NPC + 1] = mkpvar<8, 4, 4, 2, 6, P | 131072>(nm[NPC + 1]);
  }
  if constexpr ((MODES & 4) != 0) {
    if constexpr ((P & 65536) != 0) {  // the deferred stores have no early refill
      constexpr long long PD = (P & ~4194304LL) | 524288;
      v[2 * NPC] = mkpvar<8, 4, 4, 8, 4, PD>(nm[2 * NPC]);
      v[2 * NPC + 1] = mkpvar<8, 4, 4, 2, 6, PD>(nm[2 * NPC + 1]);
    } else {  // local y: nothing to defer, y 2 = y 0
      v[2 * NPC] = mkpvar<8, 4, 4, 8, 4, P>(nm[0]);
      v[2 * NPC + 1] = mkpvar<8, 4, 4, 2, 6, P>(nm[1]);
    }
  }
  if constexpr ((MODES & 8) != 0) {
    v[3 * NPC + 1] = mkpvar<8, 4, 4, 2, 6, P | 1048576>(nm[3 * NPC + 1]);
    v[3 * NPC + 2] = mkpvar<8, 4, 4, 4, 4, P | 1048576>(nm[3 * NPC + 2]);
    v[3 * NPC + 3] = mkpvar<8, 4, 4, 6, 3, P | 1048576>(nm[3 * NPC + 3]);
    if constexpr ((P & (4194304 | 268435456 | 67108864 | 2147483648LL)) == 0)
      v[3 * NPC + 4] = mkpvar<4, 4, 4, 8, 3, P | 1048576 | 134217728>(nm[3 * NPC + 4]);
  }
  return v;
}
// TDM y with two tiles (push: P & 65536 | 2097152 | 67108864): configs 1 and 2 with fewer ring stages, so that both
// tiles fit next to the ring (256 x 64 ns4, 256 x 128 ns3). Local y (no 65536): the same configs with one tile.
template <long long P>
static std::vector<PVar> pvars_dbuf(const char* tag) {
  static char nm[2][80];
  snprintf(nm[0], 80, "persistent 256x64 ns4 tdm %s", tag);
  snprintf(nm[1], 80, "persistent 256x128 ns3 tdm %s", tag);
  constexpr long long PY = (P & 65536) ? (P | 1048576 | 2097152 | 67108864) : (P | 1048576);
  std::vector<PVar> v(4 * NPC, PVar{nullptr, nullptr, 0, 0, 0});
  v[3 * NPC + 1] = mkpvar<8, 4, 4, 2, 4, PY>(nm[0]);
  v[3 * NPC + 2] = mkpvar<8, 4, 4, 4, 3, PY>(nm[1]);
  return v;
}
// TDM y with staggered stores and split waves (P | 1048576 | 536870912, P with 268435456): configs 2 and 3; config 1
// (256 x 64 ns6: its loads a wave would overflow asynccnt) staggered but not split
template <long long P>
static std::vector<PVar> pvars_xs(const char* tag) {
  static char nm[3][80];
  snprintf(nm[0], 80, "persistent 256x64 ns6 tdm %s (not split)", tag);
  snprintf(nm[1], 80, "persistent 256x128 ns4 tdm %s", tag);
  snprintf(nm[2], 80, "persistent 256x192 ns3 tdm %s", tag);
  constexpr long long PY = P | 1048576 | 536870912;
  std::vector<PVar> v(4 * NPC, PVar{nullptr, nullptr, 0, 0, 0});
  v[3 * NPC + 1] = mkpvar<8, 4, 4, 2, 6, PY & ~536870912LL>(nm[0]);
  v[3 * NPC + 2] = mkpvar<8, 4, 4, 4, 4, PY>(nm[1]);
  v[3 * NPC + 3] = mkpvar<8, 4, 4, 6, 3, PY>(nm[2]);
  return v;
}
// Default: TDM y, 256 x 64 up to 48 rows an expert, else 256 x 128. CX_PCFG=0..3 forces the config, CX_YMODE picks y
// (see pvars_of; 256x256 has no TDM y, so CX_PCFG=0 needs CX_YMODE=0 .. 2)
static int pcfg_for(int rows_per_expert, const std::vector<PVar>& v) {
  const char* e = getenv("CX_PCFG");
  const char* y = getenv("CX_YMODE");
  const int i = (e ? atoi(e) : rows_per_expert <= 48 ? 1 : 2) + NPC * (y ? atoi(y) : 3);
  if (i < 0 || i >= (int)v.size() || !v[i].launch) {
    fprintf(stderr, "CX_PCFG / CX_YMODE: variant %d is not built\n", i);
    exit(2);
  }
  return i;
}
// P & 2097152: the single view over the four receive buffers (G2Args::fbase)
struct FlatView {
  const uint16_t* base = nullptr;
  int roff[4] = {}, bound = 0;
  void set(G2Args& a) const {
    a.fbase = base;
    a.roff0 = roff[0];
    a.roff1 = roff[1];
    a.roff2 = roff[2];
    a.roff3 = roff[3];
    a.fbound = bound;
  }
};
// r[k] = rank k's receive buffer of rrows rows, allocated FLAT_PAD bytes long: moves each up by less than a row so that
// it starts a whole number of rows past the lowest
constexpr size_t FLAT_PAD = (size_t)H * 2;
static FlatView flat_view(uint16_t* r[4], int rrows) {
  uintptr_t lo = (uintptr_t)r[0];
  for (int k = 1; k < 4; k++) lo = std::min(lo, (uintptr_t)r[k]);
  FlatView f;
  f.base = (const uint16_t*)lo;
  for (int k = 0; k < 4; k++) {
    const uintptr_t d = (uintptr_t)r[k] - lo, pad = (FLAT_PAD - d % FLAT_PAD) % FLAT_PAD;
    const uintptr_t row = (d + pad) / FLAT_PAD;
    if (pad % 256 || row + rrows >= 0x7fffffffu) {
      printf("ABORT: CX_RFLAT: buffer %d at %p, %zu rows past the lowest, moved %zu B\n", k, (void*)r[k], (size_t)row,
             (size_t)pad);
      exit(1);
    }
    r[k] = (uint16_t*)((uintptr_t)r[k] + pad);
    f.roff[k] = (int)row;
    f.bound = std::max(f.bound, (int)row + rrows);
  }
  return f;
}
// Units of the persistent kernel: an expert's rows in ceil(rows / TR) token tiles of near-equal size (starts on the
// 32-row grid of the h blocks), each times the N2 / WR weight tiles. Experts go to the XCDs (WG b runs on XCD b % 8)
// longest first onto the least loaded one; an XCD's units, ordered (expert, weight tile, token tile), are dealt
// round-robin to its WGs, so the WGs of an XCD run neighbouring units together and share weights and h in its L2.
static void build_units(const std::vector<int>& cnt, const std::vector<int>& row0, int TR, int WR, int nwg,
                        std::vector<int4>& units, std::vector<int>& uofs) {
  const int E = (int)cnt.size(), NX = 8, nwt = N2 / WR, per = nwg / NX;
  std::vector<int> order(E);
  for (int e = 0; e < E; e++) order[e] = e;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return cnt[x] > cnt[y]; });
  std::vector<double> load(NX, 0.0);
  std::vector<std::vector<int>> xe(NX);
  for (int e : order) {
    if (cnt[e] == 0) continue;
    const int nt = (cnt[e] + TR - 1) / TR;
    const int x = (int)(std::min_element(load.begin(), load.end()) - load.begin());
    xe[x].push_back(e);
    load[x] += nt + (double)cnt[e] / TR;  // a unit streams its weights whatever its rows, plus its rows' work
  }
  std::vector<std::vector<int4>> wl(nwg);
  for (int x = 0; x < NX; x++) {
    std::sort(xe[x].begin(), xe[x].end());
    int k = 0;
    for (int e : xe[x]) {
      const int nt = (cnt[e] + TR - 1) / TR, nb = (cnt[e] + 31) / 32;
      for (int w = 0; w < nwt; w++)
        for (int t = 0; t < nt; t++) {
          const int a0 = std::min(cnt[e], 32 * (nb * t / nt)), a1 = std::min(cnt[e], 32 * (nb * (t + 1) / nt));
          wl[x + NX * (k++ % per)].push_back(make_int4(e, row0[e] + a0, a1 - a0, w));
        }
    }
  }
  units.clear();
  uofs.assign(nwg + 1, 0);
  for (int b = 0; b < nwg; b++) {
    uofs[b] = (int)units.size();
    units.insert(units.end(), wl[b].begin(), wl[b].end());
  }
  uofs[nwg] = (int)units.size();
}
// WGs of the persistent GEMM2 (one a CU): all CUs, or CX_NWG of them (a multiple of 8, the XCDs stay even)
static int cu_count() {
  int dev = 0;
  CK(hipGetDevice(&dev));
  hipDeviceProp_t p;
  CK(hipGetDeviceProperties(&p, dev));
  const int n = p.multiProcessorCount / 8 * 8;
  const char* e = getenv("CX_NWG");
  return e && atoi(e) >= 8 ? std::min(atoi(e) / 8 * 8, n) : n;
}
// tail kernels (one per expert rest: the smallest token tile that covers it)
template <long long TP>
static std::vector<Var> tails_of(const char* tag) {
  static char nm[3][64];
  snprintf(nm[0], 64, "w8 512x32 ns4 %s", tag);
  snprintf(nm[1], 64, "w8 512x64 ns4 %s", tag);
  snprintf(nm[2], 64, "w8 256x128 ns6 %s", tag);
  return {mkvar<8, 8, 4, 2, 4, TP>(nm[0]), mkvar<8, 8, 4, 4, 4, TP>(nm[1]), mkvar<8, 4, 4, 4, 6, TP>(nm[2])};
}

#ifndef CX_G2_NO_MAIN
// the persistent variants of probe vsel (see main), with P | ER
template <long long ER>
static std::vector<PVar> pvars_sel(int vsel) {
  return vsel == 1   ? pvars_of<8 | ER, 9>(ER ? "[no epilogue] er" : "[no epilogue]")
         : vsel == 2 ? pvars_of<2048 | ER, 9>(ER ? "[loads only] er" : "[loads only]")
         : vsel == 3 ? pvars_of<512 | ER, 9>(ER ? "[one expert] er" : "[one expert]")
         : vsel == 4 ? pvars_of<8388608, 8>("[no global loads]")  // TDM y only, no ER: the others spill
         : vsel == 5 ? pvars_of<16777216, 8>("[no weight loads]")
         : vsel == 6 ? pvars_of<33554432, 8>("[no weight reads]")
         : vsel == 7 ? pvars_of<16777216 | 33554432, 8>("[no weight loads or reads]")
                     : pvars_of<ER>(ER ? "er" : "");
}
int main(int argc, char** argv) {
  const int T = argc > 1 ? atoi(argv[1]) : 4096;
  const int vsel = argc > 2 ? atoi(argv[2]) : 0;
  // pol 1: an expert's rest above 128 rows is one partial main tile; pol 4: each tail kernel on its own stream;
  // pol 8: the persistent kernel (g2p, one WG a CU) instead of main + tail kernels
  const int pol = argc > 3 ? atoi(argv[3]) : 5;
  const int E = 96;
  // variants (main and tails alike): 0 = full; probes (wrong results): 1 = no epilogue, 2 = loads only,
  // 3 = every tile streams expert 0's weights and token tile 0 (L2-resident); pol 8 only: 4 = no global loads,
  // 5 = no weight loads, 6 = no weight fragment reads, 7 = neither
  const std::vector<Var> mains = {mkvar<8, 4, 4, 8, 4, 0>("w8 256x256 ns4"),
                                  mkvar<8, 4, 4, 8, 4, 8>("w8 256x256 ns4 [no epilogue]"),
                                  mkvar<8, 4, 4, 8, 4, 2048>("w8 256x256 ns4 [loads only]"),
                                  mkvar<8, 4, 4, 8, 4, 512>("w8 256x256 ns4 [one expert]")};
  constexpr int NPV = 4;  // the persistent-only probes: vsel mains.size() .. mains.size() + NPV - 1
  if (vsel < 0 || vsel >= (int)mains.size() + NPV || (vsel >= (int)mains.size() && !(pol & 8))) {
    printf("variant %d out of range\n", vsel);
    return 1;
  }
  const Var& mv = mains[vsel < (int)mains.size() ? vsel : 0];
  const std::vector<Var> tails = vsel == 1   ? tails_of<8>("[no epilogue]")
                                 : vsel == 2 ? tails_of<2048>("[loads only]")
                                 : vsel == 3 ? tails_of<512>("[one expert]")
                                             : tails_of<0>("");
  // CX_G2ER=1: the persistent kernel with early refill (P & 4194304)
  const bool g2er = getenv("CX_G2ER") && atoi(getenv("CX_G2ER")) != 0;
  const std::vector<PVar> pv = g2er ? pvars_sel<4194304>(vsel) : pvars_sel<0>(vsel);
  // routing: 4T tokens (all ranks), 6 distinct experts of 384 each, uniform; this rank owns experts 0..95
  std::vector<int> cnt(E, 0);
  uint32_t seed = 777;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  for (int t = 0; t < 4 * T; t++) {
    int pick[6], np = 0;
    while (np < 6) {
      const int x = rnd() % 384;
      bool dup = false;
      for (int q = 0; q < np; q++) dup |= pick[q] == x;
      if (!dup) pick[np++] = x;
    }
    for (int q = 0; q < 6; q++)
      if (pick[q] < E) cnt[pick[q]]++;
  }
  std::vector<int> row0(E);
  std::vector<int4> tmain, ttail[3];
  int M = 0, real = 0;
  for (int e = 0; e < E; e++) {
    row0[e] = M;
    int r = 0;
    for (; cnt[e] - r >= mv.TR; r += mv.TR) tmain.push_back(make_int4(e, M + r, mv.TR, 0));
    if ((pol & 1) && cnt[e] - r > 128) {
      tmain.push_back(make_int4(e, M + r, cnt[e] - r, 0));
      r = cnt[e];
    }
    if (cnt[e] - r > 128) {  // (main TR 256: a 128-row tail tile first)
      ttail[2].push_back(make_int4(e, M + r, 128, 0));
      r += 128;
    }
    const int left = cnt[e] - r;
    if (left > 0) ttail[left <= 32 ? 0 : left <= 64 ? 1 : 2].push_back(make_int4(e, M + r, left, 0));
    M += (cnt[e] + 31) / 32 * 32 + 256;
    real += cnt[e];
  }
  const size_t nW = (size_t)E * NSTEP * N2 * RB, nWS = (size_t)E * NSTEP * N2 * 8, nX = (size_t)NSTEP * M * RB,
               nXS = (size_t)NSTEP * M * 8, nYb = (size_t)M * H * 2;
  uint8_t *dW, *dWS, *dX, *dXS;
  uint16_t* dY;
  float* dWt;
  CK(hipMalloc(&dW, nW));
  CK(hipMalloc(&dWS, nWS));
  CK(hipMalloc(&dX, nX));
  CK(hipMalloc(&dXS, nXS));
  CK(hipMalloc(&dY, nYb));
  CK(hipMalloc(&dWt, (size_t)M * sizeof(float)));
  fill<<<8192, 256>>>(dW, nW, SW, 0, 0);
  fill<<<8192, 256>>>(dWS, nWS, SWS, WS_LO, WS_SPAN);
  fill<<<8192, 256>>>(dX, nX, SX, 0, 0);
  fill<<<8192, 256>>>(dXS, nXS, SXS, XS_LO, XS_SPAN);
  std::vector<float> wt(M);
  for (int i = 0; i < M; i++) wt[i] = 0.05f + (float)(mix32(i, SWT) % 1000u) * 2.5e-4f;
  CK(hipMemcpy(dWt, wt.data(), (size_t)M * sizeof(float), hipMemcpyHostToDevice));
  CK(hipMemset(dY, 0xff, nYb));
  int4* dT[4];
  std::vector<int4>* tl[4] = {&tmain, &ttail[0], &ttail[1], &ttail[2]};
  for (int k = 0; k < 4; k++) {
    CK(hipMalloc(&dT[k], (tl[k]->size() + 1) * sizeof(int4)));
    CK(hipMemset(dT[k], 0, (tl[k]->size() + 1) * sizeof(int4)));
    if (!tl[k]->empty()) CK(hipMemcpy(dT[k], tl[k]->data(), tl[k]->size() * sizeof(int4), hipMemcpyHostToDevice));
  }
  G2Args ga{dW, dWS, dX, dXS, dWt, dY, nullptr, M};
  ga.iw = getenv("CX_G2IW") ? atoi(getenv("CX_G2IW")) : 0;  // G2Args::iw
  const bool persist = (pol & 8) != 0;
  const int pc = pcfg_for(real / E, pv), nwg = cu_count() * pv[pc].wpc;
  std::vector<int4> units;
  std::vector<int> uofs;
  int* dUofs1 = nullptr;
  if (persist) {
    build_units(cnt, row0, pv[pc].TR, pv[pc].WR, nwg, units, uofs);
    int4* dU;
    int* dUofs;
    CK(hipMalloc(&dU, units.size() * sizeof(int4)));
    CK(hipMemcpy(dU, units.data(), units.size() * sizeof(int4), hipMemcpyHostToDevice));
    CK(hipMalloc(&dUofs, uofs.size() * sizeof(int)));
    CK(hipMemcpy(dUofs, uofs.data(), uofs.size() * sizeof(int), hipMemcpyHostToDevice));
    const int one[2] = {0, 1};  // pre-flight: WG 0's first unit alone
    CK(hipMalloc(&dUofs1, sizeof(one)));
    CK(hipMemcpy(dUofs1, one, sizeof(one), hipMemcpyHostToDevice));
    ga.units = dU;
    ga.uofs = dUofs;
    size_t umin = units.size(), umax = 0;
    for (int b = 0; b < nwg; b++) {
      umin = std::min<size_t>(umin, uofs[b + 1] - uofs[b]);
      umax = std::max<size_t>(umax, uofs[b + 1] - uofs[b]);
    }
    printf("persistent: %s, %d B LDS, %d WGs, %zu units (%zu..%zu a WG)\n", pv[pc].name, pv[pc].lds, nwg,
           units.size(), umin, umax);
  }
  auto run_main = [&]() {
    G2Args g = ga;
    g.tiles = dT[0];
    mv.launch(g, (int)tmain.size(), 0);
  };
  hipStream_t st3[3];
  hipEvent_t ev0, ev3[3];
  for (int k = 0; k < 3; k++) CK(hipStreamCreateWithFlags(&st3[k], hipStreamNonBlocking));
  CK(hipEventCreateWithFlags(&ev0, hipEventDisableTiming));
  for (int k = 0; k < 3; k++) CK(hipEventCreateWithFlags(&ev3[k], hipEventDisableTiming));
  auto run_tails = [&]() {
    G2Args g = ga;
    for (int k = 0; k < 3; k++) {
      g.tiles = dT[k + 1];
      tails[k].launch(g, (int)ttail[k].size(), 0);
    }
  };
  auto run = [&]() {
    if (persist) {
      pv[pc].launch(ga, nwg, 0);
    } else if (pol & 4) {  // main on the null stream, each tail kernel on its own stream
      CK(hipEventRecord(ev0, 0));
      run_main();
      G2Args g = ga;
      for (int k = 0; k < 3; k++) {
        CK(hipStreamWaitEvent(st3[k], ev0, 0));
        g.tiles = dT[k + 1];
        tails[k].launch(g, (int)ttail[k].size(), st3[k]);
        CK(hipEventRecord(ev3[k], st3[k]));
      }
      for (int k = 0; k < 3; k++) CK(hipStreamWaitEvent(0, ev3[k], 0));
    } else {
      run_main();
      run_tails();
    }
  };
  {  // pre-flight: one token tile alone, of the first kernel that has tiles (T 512 has no main tile)
    G2Args g = ga;
    if (persist) {
      g.uofs = dUofs1;
      pv[pc].launch(g, 1, 0);
    } else {
      for (int k = 0; k < 4; k++) {
        if (tl[k]->empty()) continue;
        g.tiles = dT[k];
        (k == 0 ? mv : tails[k - 1]).launch(g, 1, 0);
        break;
      }
    }
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
  }
  run();
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());
  printf("T %d pol %d: rows %d (alloc %d), tiles main %zu (%s, %d B LDS%s) tail32 %zu tail64 %zu tail128 %zu "
         "(%s, %d B%s | %s, %d B%s | %s, %d B%s)\n",
         T, pol, real, M, tmain.size(), mv.name, mv.lds, mv.yin ? " y-in-ring" : "", ttail[0].size(),
         ttail[1].size(), ttail[2].size(), tails[0].name, tails[0].lds, tails[0].yin ? " y-in-ring" : "",
         tails[1].name, tails[1].lds, tails[1].yin ? " y-in-ring" : "", tails[2].name, tails[2].lds,
         tails[2].yin ? " y-in-ring" : "");

  // check: sampled (row, 8-dim group) against a double-precision reference built from the generator
  std::vector<double> refs, outs;
  for (int smp = 0; smp < 64; smp++) {
    const int e = rnd() % E;
    if (cnt[e] == 0) continue;
    const int row = row0[e] + rnd() % cnt[e], dg = rnd() % (H / 8);
    uint16_t yb[8];
    CK(hipMemcpy(yb, dY + (size_t)row * H + dg * 8, 16, hipMemcpyDeviceToHost));
    for (int dl = 0; dl < 8; dl++) {
      const int d = dg * 8 + dl;
      double acc = 0;
      for (int k = 0; k < I; k++) {
        const int s = k / SK, kk = k % SK;
        const size_t xi = (((size_t)s * (M / 16) + row / 16) * 8 + kk / 32) * 256 + (row % 16) * 16 + (kk % 32) / 2;
        const size_t wi = (((size_t)e * NSTEP + s) * N2 + d) * RB + kk / 2;
        const uint8_t xb = gen(xi, SX, 0, 0), wb = gen(wi, SW, 0, 0);
        const uint8_t xs = gen(((size_t)s * M + row) * 8 + kk / 32, SXS, XS_LO, XS_SPAN);
        const uint8_t ws = gen((((size_t)e * NSTEP + s) * N2 + d) * 8 + kk / 32, SWS, WS_LO, WS_SPAN);
        acc += fp4v(kk & 1 ? wb >> 4 : wb & 15) * ldexp(1.0, ws - 127) * fp4v(kk & 1 ? xb >> 4 : xb & 15) *
               ldexp(1.0, xs - 127);
      }
      const uint32_t bits = (uint32_t)yb[dl] << 16;
      float yv;
      memcpy(&yv, &bits, 4);
      refs.push_back(acc * wt[row]);
      outs.push_back(yv);
    }
  }
  double mref = 0;
  for (double v : refs) mref += fabs(v);
  mref /= refs.empty() ? 1 : (double)refs.size();
  int nbad = 0;
  double maxr = 0;
  for (size_t q = 0; q < refs.size(); q++) {
    const double err = fabs(outs[q] - refs[q]), tol = ldexp(fabs(refs[q]), -8) + 1e-4 * mref;
    nbad += !(err <= tol);
    maxr = fmax(maxr, err / tol);
  }
  printf("check: %d/%zu values within bf16 rounding (max err/tol %.3f, mean|ref| %.3f)\n", (int)refs.size() - nbad,
         refs.size(), maxr, mref);
  // CX_STRESS=n: the whole y buffer of every later run must equal that of the checked run, bit for bit
  const char* stress_env = getenv("CX_STRESS");
  const int nstress = stress_env ? atoi(stress_env) : 0;
  uint16_t* dY0 = nullptr;
  unsigned long long* dBad = nullptr;
  if (nstress > 0) {
    CK(hipMalloc(&dY0, nYb));
    CK(hipMalloc(&dBad, sizeof(unsigned long long)));
    CK(hipMemcpy(dY0, dY, nYb, hipMemcpyDeviceToDevice));
  }
  auto nbadw = [&]() {
    CK(hipMemset(dBad, 0, sizeof(unsigned long long)));
    cmp16<<<4096, 256>>>((const uint4*)dY, (const uint4*)dY0, nYb / 16, dBad);
    CK(hipGetLastError());
    unsigned long long b = 0;
    CK(hipMemcpy(&b, dBad, sizeof(b), hipMemcpyDeviceToHost));
    return b;
  };

  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  auto timeit = [&](auto&& fn) {
    float best = 1e30f;
    for (int rep = 0; rep < 5; rep++) {
      CK(hipEventRecord(e0));
      for (int q = 0; q < 10; q++) fn();
      CK(hipEventRecord(e1));
      CK(hipEventSynchronize(e1));
      float ms;
      CK(hipEventElapsedTime(&ms, e0, e1));
      best = fminf(best, ms / 10);
    }
    return best * 1e3f;
  };
  const float us_all = timeit(run), us_main = persist ? 0.f : timeit(run_main),
              us_tails = persist ? 0.f : timeit(run_tails);
  int main_rows = 0;
  for (const int4& t : tmain) main_rows += t.z;
  const double flop = 2.0 * real * N2 * (double)I, fmain = 2.0 * main_rows * N2 * (double)I;
  printf("T %d %s: %.1f us  %.2f PFLOPS (real rows) | main %.1f us %.2f PF | tails %.1f us | W2 %.2f GB -> %.1f TB/s\n",
         T, persist ? pv[pc].name : mv.name, us_all, flop / (us_all * 1e-6) / 1e15, us_main,
         us_main > 0 ? fmain / (us_main * 1e-6) / 1e15 : 0., us_tails, (nW + nWS) * 1e-9,
         (nW + nWS) / (us_all * 1e-6) / 1e12);
  if (nstress > 0) {  // the timed runs above, then nstress more, each compared in full
    unsigned long long bad = nbadw();
    int badruns = bad != 0;
    for (int q = 0; q < nstress; q++) {
      CK(hipMemset(dY, 0xff, nYb));
      run();
      CK(hipDeviceSynchronize());
      const unsigned long long b = nbadw();
      bad += b;
      badruns += b != 0;
    }
    printf("stress: %d runs after the timed ones, %d with differences, %llu differing 16-B words (%zu B compared a run)\n",
           nstress, badruns, bad, nYb);
  }
  return 0;
}
#endif
