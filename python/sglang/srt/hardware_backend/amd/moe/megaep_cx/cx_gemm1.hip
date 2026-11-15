// MegaEP (Cursor branch) prefill GEMM1: grouped a4w4 gate/up GEMM (MXFP4 weights x MXFP4 activations) + SwiGLU
// + MXFP4 h. Formats (all row-major, K contiguous; E8M0 scales blocked by 256-K stage):
//   W  [E][N1][H/2]          fp4 weights; each 32-row group = 16 gate rows (features f..f+15) then their 16 up rows
//   WS [E][H/256][N1][8]     byte kb*4 + q: K block (stage, 128-K half kb, 32-K quarter q)
//   X  [M][H/2], XS [H/256][M][8]          activations, rows grouped by expert (every expert region has 256 rows
//                                          of slack, so a tile never leaves its expert's region)
//   Hq [M][I/2], HS [I/256][M][8]          h, same formats (GEMM2's activation operand)
// WG tile WR weight rows x TR tokens; NW waves = WW (along weights) x WT (along tokens), MA x NB 16x16 tiles a wave.
// k loop: NS-slot LDS ring of 256-K stages filled by async global->LDS loads (ASYNCcnt), one s_barrier a stage.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_gemm1 cx_gemm1.hip ; Run: ./cx_gemm1 T [variant]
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
typedef __attribute__((address_space(3))) uint8_t l_u8;
typedef __attribute__((address_space(3))) v4i l_v4i;
typedef __attribute__((address_space(3))) int l_i32;
typedef __attribute__((address_space(1))) v4i g_v4i;
typedef __attribute__((address_space(1))) int g_i32;

constexpr int H = 7168, I = 3072, N1 = 2 * I, XROW = H / 2, HROW = I / 2;
constexpr int SK = 256, NSTEP = H / SK, RB = SK / 2, RP = RB + 16;  // LDS row pitch: 16-B lane reads conflict-free

__device__ __forceinline__ v16i widen(v8i a) {
  const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
  return __builtin_shufflevector(a, z, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
__device__ __forceinline__ v8i cat2(v4i a, v4i b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7); }
// FP4 operand of one 16-row x 128-K tile: lane (r, hh) reads row r at bytes hh*16 and 32 + hh*16 of the 64-B k block.
__device__ __forceinline__ v8i frag(const l_u8* p) { return cat2(*(const l_v4i*)p, *(const l_v4i*)(p + 32)); }
// Scale VGPRs cover 32 rows: lanes 0-15 the even tile (sel 0), lanes 16-31 the odd tile (sel 1).
template <int SA, int SB>
__device__ __forceinline__ v8f mma(v8i a, v8i b, int sa, int sb, v8f c) {
  return __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, widen(a), 4, widen(b), (short)0, c, SA, 0, sa, SB, 0,
                                                           sb, false, false);
}
template <typename T>
__host__ __device__ __forceinline__ void keep(const T& v) {  // v is materialized in VGPRs, no instruction
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile("" ::"v"(v));
#else
  (void)v;
#endif
}
__device__ __forceinline__ void ald(const uint8_t* src, l_u8* dst) {
  __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)src, (l_v4i*)dst, 0, 0);
}
// probes: the first 4 B of the same 16 (one async load all the same, a quarter of the bytes)
__device__ __forceinline__ void ald4(const uint8_t* src, l_u8* dst) {
  __builtin_amdgcn_global_load_async_to_lds_b32((g_i32*)src, (l_i32*)dst, 0, 0);
}
// cluster load: rendezvous with the masked peers (which must issue the same load), data into each peer's LDS
__device__ __forceinline__ void ald_mc(const uint8_t* src, l_u8* dst, int mask) {
  __builtin_amdgcn_cluster_load_async_to_lds_b128((g_v4i*)src, (l_v4i*)dst, 0, 0, mask);
}
// TDM descriptors take wave-uniform addresses; both halves unsigned before the shift (a sign-extended high half faults)
__device__ __forceinline__ uint64_t uni64(const void* p) {
  const uint64_t v = (uint64_t)p;
  const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
  const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
  return ((uint64_t)hi << 32) | lo;
}
__device__ __forceinline__ void tdm_issue(const gfx1250_TDM_GROUP0& g0, const gfx1250_TDM_GROUP1& g1) {
  const v4i z4 = {0, 0, 0, 0};
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_load_to_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 0);
  asm volatile("s_nop 0");
}
// rows x 128 B at src (global row pitch bytes) -> LDS rows of RP bytes (TDM pads 4 dwords after every 32).
// mask != 0: a cluster load that rendezvouses with the masked peers, which must issue the same load.
__device__ __forceinline__ void tdm_rows(const uint8_t* src, const l_u8* dst, int rows, int pitch, int mask = 0) {
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr((uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(uintptr_t)dst));
  g0.globalAddr(uni64(src));
  gfx1250_TDM_GROUP1 g1;
  if (mask) g1.workgroupMask(mask);
  g1.dataSize(2);
  g1.tensorDim0(RB / 4);
  g1.tensorDim1(rows);
  g1.tensorDim0Stride(pitch / 4);
  g1.tensorDim1Stride(rows * pitch / 4);
  g1.tileDim0(RB / 4);
  g1.tileDim1(rows);
  g1.padEnable(true);
  g1.padInterval(4);
  g1.padAmount(3);
  tdm_issue(g0, g1);
}
// n contiguous bytes (a multiple of 4) -> LDS
__device__ __forceinline__ void tdm_flat(const uint8_t* src, const l_u8* dst, int n) {
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr((uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(uintptr_t)dst));
  g0.globalAddr(uni64(src));
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(2);
  g1.tensorDim0(n / 4);
  g1.tensorDim1(1);
  g1.tensorDim0Stride(n / 4);
  g1.tensorDim1Stride(1);
  g1.tileDim0(n / 4);
  g1.tileDim1(1);
  tdm_issue(g0, g1);
}
template <typename F, int... I>
__device__ __forceinline__ void sfor_(F&& f, std::integer_sequence<int, I...>) {
  (f(std::integral_constant<int, I>{}), ...);
}
template <int N, typename F>  // f(std::integral_constant<int, 0..N-1>), unrolled
__device__ __forceinline__ void sfor(F&& f) {
  sfor_(f, std::make_integer_sequence<int, N>{});
}
// n items spread over the first span steps: step w issues items [spread(w), spread(w + 1))
__host__ __device__ constexpr int spread(int w, int n, int span) {
  return (w * n + span - 1) / span < n ? (w * n + span - 1) / span : n;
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
// load modes: 0 = LPS async loads a lane a stage, 1 = LPS TDMs a wave a stage, 2 = one TDM and LS async loads
template <int MODE, int LPS, int LS, int K>  // at most K stages still in flight
__device__ __forceinline__ void wait_k() {
  if constexpr (MODE == 0) {
    __builtin_amdgcn_s_wait_asynccnt(K * LPS);
  } else if constexpr (MODE == 1) {
    __builtin_amdgcn_s_wait_tensorcnt(K * LPS);
  } else {
    __builtin_amdgcn_s_wait_tensorcnt(K);
    __builtin_amdgcn_s_wait_asynccnt(K * LS);
  }
}
template <int MODE, int LPS, int LS, int K>  // at most min(K, ahead) stages still in flight
__device__ __forceinline__ void wait_ahead(int ahead) {
  if constexpr (K == 0) {
    wait_k<MODE, LPS, LS, 0>();
  } else {
    if (ahead >= K) wait_k<MODE, LPS, LS, K>();
    else wait_ahead<MODE, LPS, LS, K - 1>(ahead);
  }
}

// E8M0 of an MXFP4 block: the smallest power of two s with amax / s <= 6.
__host__ __device__ inline int e8_fp4(float amax) {
  uint32_t b;
  float x = amax * (1.f / 6.f);
  memcpy(&b, &x, 4);
  const int e = (int)(b >> 23) + ((b & 0x7fffff) != 0);
  return e < 1 ? 1 : (e > 254 ? 254 : e);
}
// FP4 e2m1 code of v (|v| <= 6 after scaling), round to nearest even: [0,2) step 0.5, [2,4) step 1, [4,6] step 2.
__host__ __device__ inline uint32_t e2m1(float v) {
  uint32_t vb, ab;
  memcpy(&vb, &v, 4);
  const float a = fminf(fabsf(v), 6.f);
  memcpy(&ab, &a, 4);
  int E = (int)(ab >> 23) - 127;
  E = E < 0 ? 0 : (E > 2 ? 2 : E);
  const uint32_t mb = (uint32_t)(128 - E) << 23;
  float m;
  memcpy(&m, &mb, 4);
  const float t = a * m + 12582912.f;  // a * 2^(1-E) in [0, 4] rounded to an integer by the add
  uint32_t tb;
  memcpy(&tb, &t, 4);
  return ((tb & 7u) + 2u * (uint32_t)E) | ((vb >> 28) & 8u);
}

// LDS row pitch of the operands: RP (16 B of padding) or, P & 2^31, RB with the 16-B chunks of row x XOR-swizzled by
// (x >> 1) & 7 (the 16 rows x 2 chunks of a fragment read still hit every bank exactly twice)
template <long long P>
constexpr int pitch_of() {
  return (P & 2147483648LL) ? RB : RP;
}
template <int NW, int WW, int MA, int NB, int NS, int PITCH = RP>
struct Cfg {
  static constexpr int WT = NW / WW, NT = NW * 32;
  static constexpr int WR = WW * MA * 16, TR = WT * NB * 16;
  static constexpr int AREG = WR * PITCH, BREG = TR * PITCH, ASC = WR * 8, BSC = TR * 8;
  static constexpr int STG = AREG + BREG + ASC + BSC;
  static constexpr int LDS = NS * STG + 16;
  static constexpr int LA = WR * 8 / NT, LB = TR * 8 / NT;  // 16-B async loads a thread a stage
  static constexpr int NSC = (WR + TR) / 2, LS = (NSC + NT - 1) / NT;
  static constexpr int LPS = LA + LB + LS;
  static constexpr int NWT = N1 / WR;
};

struct G1Args {
  const uint8_t* W;
  const uint8_t* WS;
  const uint8_t* X;
  const uint8_t* XS;
  uint8_t* Hq;
  uint8_t* HS;
  const int4* tiles;  // {expert, first row, rows, -}
  long long* clk;     // P & 1024: per WG {shader clock, 100 MHz wall clock} at start and end
  int M;
  float lim;  // SwiGLU clamp (inf: none)
  int nwgt;   // WG tiles (token tiles x NWT): the persistent grid's work
  // P & 4294967296: row m's codes are slot xrow[m] of X [H/256][S][128] (one slot a token, shared by its rows);
  // its scales stay row m of XS
  const int* xrow;
  int S;
  // g1k with P & 34359738368: a grid sized by a bound, the token tiles [0, *ntl) real
  const int* ntl;
  // P & 4294967296 with xp > 0: X is [S][xp] instead (slot i's stage s at byte i xp + s 128)
  int xp;
};

// P bits: 256 = operands and scales by TDM (a wave: its WR / NW weight rows, its TR / NW token rows, an eighth of the
// stage's scales) instead of per-lane async loads. Isolation experiments (wrong results): 2 = no main-loop loads,
// 4 = no s_barrier, 8 = no epilogue, 64 = every stage loads the same 64 KB (L2-resident), 128 = no ASYNCcnt waits,
// 512 = every tile streams expert 0's weights and token tile 0 (per XCD ~3.6 MB: L2-resident, spread over channels).
// 1024 = record the WG's shader and wall clocks (results unaffected). 2048 = no LDS reads and no WMMAs (the load
// pipeline alone). 4096 = K-blocked operands (see below). 8192 = no main-loop LDS reads (WMMAs on the prologue's
// fragments). 16384 = no WMMAs (the LDS reads land and are consumed by empty asm).
// 32768 = one data TDM a wave a stage (a wave may have only 3 TDMs in flight): A rows over waves 0 .. NW/2 - 1,
// B rows over the rest; the scales by async loads. 65536 = the next half's LDS reads interleaved with this half's
// WMMAs instead of up front. 131072 (with 32768) = launched in clusters of 2 weight tiles of one token tile, B by a
// cluster load that both peers issue. 262144 = the same clusters with B's async loads as cluster loads.
// 524288 = waves NW/2 .. NW-1 (one of the two waves on each SIMD) read the next half's fragments after the first
// half of this half's WMMAs, so the two waves of a SIMD alternate between LDS reads and WMMAs.
// 1048576 (with 524288) = the odd waves read late instead. 2097152 (with 524288) = every wave reads late.
// A late read starts after NMM/2 WMMAs; 4194304 = after NMM/4, 8388608 = after 3 NMM/4, 33554432 = after all NMM
// (the late waves compute this half, then read the next one: a checkerboard with the early waves).
// 67108864 = h codes by the packed hardware conversion (8 values an instruction) instead of e2m1().
// 536870912 = the amax exchange between the two half-waves by permlanex16 (VALU) instead of an LDS bpermute.
// Epilogue isolation experiments (wrong results): 134217728 = SwiGLU without exp / rcp, 268435456 = no h stores.
// Byte probes (wrong results; the same loads and waits, a quarter of the bytes): 8589934592 = B's main-loop async
// loads 4 B each, 17179869184 = A's. 34359738368 (g1k) = the token tile count read from *ntl, the grid a bound.
// 1073741824 = blocked h: Hq [I/256][M/16][8][16][16 B] (stage, 16-token tile, 32-feature group, token, its 32 codes)
// and W1 rows permuted inside each 64-row group (gate of feature 32G + k at row 64G + 32 (k/8 % 2) + 8 (k/16) + k % 8,
// up 16 rows later), so lane (r, hh) of a wave holds 16 consecutive features and one 8-B store a lane writes 256 B.
// WG tile bid of a grid of gdim WGs (g1k: the hardware's; g1four: this kernel's share of a merged grid)
template <int NW, int WW, int MA, int NB, int NS, long long P>
__device__ __forceinline__ void g1run(G1Args a, const int bid, const int gdim) {
  using C = Cfg<NW, WW, MA, NB, NS, pitch_of<P>()>;
  constexpr bool SWZ = (P & 2147483648LL) != 0;
  constexpr int PIT = pitch_of<P>();
  constexpr bool NCV = (P & 67108864) != 0, PLX = (P & 536870912) != 0, HB = (P & 1073741824) != 0;
  constexpr bool NOTR = (P & 134217728) != 0, NOST = (P & 268435456) != 0;
  // probes (wrong results): 68719476736 = no weight (A) async loads, 137438953472 = no weight fragment LDS reads (the
  // WMMAs take B fragments as A); both = the time of a kernel whose weights never pass through LDS, before their loads
  constexpr bool NOWA = (P & 68719476736LL) != 0, NOWR = (P & 137438953472LL) != 0;
  long long clk0 = 0, wall0 = 0;
  if constexpr ((P & 1024) != 0) {
    clk0 = clock64();
    wall0 = wall_clock64();
  }
  auto stamp = [&]() {
    if constexpr ((P & 1024) != 0) {
      const long long clk1 = clock64(), wall1 = wall_clock64();
      if (threadIdx.x == 0) {
        long long* const o = a.clk + (size_t)bid * 4;
        o[0] = clk0;
        o[1] = wall0;
        o[2] = clk1;
        o[3] = wall1;
      }
    }
  };
  constexpr bool TDM1 = (P & 32768) != 0, MCB = (P & 131072) != 0, MCA = (P & 262144) != 0;
  constexpr bool TDM = (P & 256) != 0 || TDM1;
  constexpr int TPS = TDM1 ? 1 : 3;  // TDM ops a wave a stage
  constexpr int WMODE = TDM1 ? 2 : TDM ? 1 : 0;
  static_assert(TDM1 || !TDM || (C::WR == C::TR && NW % 2 == 0 && C::WR % NW == 0),
                "TDM: each scale half over NW / 2 waves");
  static_assert(!TDM1 || (C::WR % (NW / 2) == 0 && C::TR % (NW / 2) == 0), "TDM1 rows");
  static_assert(!MCB || (TDM1 && C::NWT % 2 == 0), "cluster load of B");
  static_assert(!MCA || (!TDM && !(P & 64) && C::NWT % 2 == 0), "async cluster load of B");
  static_assert(MA % 4 == 0 && NB % 2 == 0, "tile");
  static_assert(C::LA * C::NT == C::WR * 8 && C::LB * C::NT == C::TR * 8, "loads");
  static_assert((TDM && !TDM1) || (NS - 2) * (TDM1 ? C::LS : C::LPS) <= 63, "asynccnt");
  static_assert(C::WR % 64 == 0, "scale chunks");
  static_assert(!SWZ || !TDM, "swizzled operand rows: async loads only");
  static_assert(!NOWA || (!TDM && !(P & 64)), "no weight loads: per-lane async loads only");
  extern __shared__ __align__(16) uint8_t smem[];
  l_u8* const base = (l_u8*)smem;
  l_u8* const dummy = base + NS * C::STG;
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wq = wave % WW, wtq = wave / WW;
  // operand layout: row-major (row pitch XROW, stage s at byte s * RB of the row) or, P & 4096, K-blocked
  // (W [E][H/256][N1][128], X [H/256][M][128]: a stage of a tile is one contiguous block of 128-B rows)
  constexpr bool KB = (P & 4096) != 0;
  constexpr int GP = KB ? RB : XROW;
  constexpr bool GATHER = (P & 4294967296LL) != 0;
  static_assert(!GATHER || (KB && !TDM && !(P & 64) && !(P & 512) && !MCA), "gather: K-blocked async loads only");
  const size_t wstep = KB ? (size_t)N1 * RB : (size_t)RB,
               xstep = KB ? (GATHER && a.xp ? (size_t)RB : (size_t)(GATHER ? a.S : a.M) * RB) : (size_t)RB;
  [[maybe_unused]] const uint32_t xpb = a.xp ? (uint32_t)a.xp : (uint32_t)RB;  // GATHER: bytes from a slot to the next
  // WG tile b = (token tile b / NWT, weight tile b % NWT); a partial token tile reads TR rows, stores only nrows
  struct TP {
    const uint8_t *Wb, *WSb, *Xb, *XSb;
    int t0, wt, nrows;
    uint32_t xo[GATHER ? C::LB : 1];  // GATHER: this lane's offset in each pass (its row's slot * xpb + chunk * 16)
  };
  auto tile_at = [&](int b) __attribute__((always_inline)) {
    TP p;
    const int4 tl = a.tiles[b / C::NWT];
    p.wt = b % C::NWT;
    const int e = __builtin_amdgcn_readfirstlane(tl.x);
    p.t0 = __builtin_amdgcn_readfirstlane(tl.y);
    p.nrows = __builtin_amdgcn_readfirstlane(tl.z);
    const int ew = (P & 512) ? 0 : e, tx = (P & 512) ? 0 : p.t0;
    p.Wb = a.W + (KB ? ((size_t)ew * NSTEP * N1 + (size_t)p.wt * C::WR) * RB
                     : ((size_t)ew * N1 + (size_t)p.wt * C::WR) * XROW);
    p.WSb = a.WS + ((size_t)e * NSTEP * N1 + (size_t)p.wt * C::WR) * 8;
    if constexpr (GATHER) {
      p.Xb = a.X;
#pragma unroll
      for (int q = 0; q < C::LB; q++)
        p.xo[q] = (uint32_t)a.xrow[p.t0 + (tid >> 3) + q * (C::NT / 8)] * xpb + (uint32_t)(tid & 7) * 16;
    } else {
      p.Xb = a.X + (size_t)tx * GP;
    }
    p.XSb = a.XS + (size_t)p.t0 * 8;
    return p;
  };
  // P & 16777216: persistent WGs, WG tiles blockIdx.x + k gridDim.x; the last NS - 1 steps of a tile issue the
  // next tile's first NS - 1 stages, so they load during this tile's epilogue
  constexpr bool PERS = (P & 16777216) != 0;
  static_assert(!PERS || NSTEP % NS == 0, "persistent ring: stage s of every tile in slot s % NS");
  TP cur = tile_at(bid), nxt = cur;
  const size_t xs_step = (size_t)a.M * 8, ws_step = (size_t)N1 * 8;
  // operand loads: a pass of NT lanes covers NT / 8 rows x 128 B; one 32-bit lane offset, the rest constants
  // (a pass moves NT / 8 rows, a multiple of 16, so a lane's row keeps its swizzle (row >> 1) & 7 in every pass)
  constexpr int RPP = C::NT / 8;
  static_assert(RPP % 16 == 0, "rows a pass");
  const uint32_t gofs = (uint32_t)(tid >> 3) * GP + (tid & 7) * 16,
                 lofs = (uint32_t)(tid >> 3) * PIT + (SWZ ? (uint32_t)((tid & 7) ^ ((tid >> 4) & 7)) : (uint32_t)(tid & 7)) * 16;

  // async load unit p (0 .. LPS-1) of stage s of the current tile (nx_c true: of the next tile)
  auto is1 = [&](int s, auto pc, auto nx_c) __attribute__((always_inline)) {
    constexpr int p = decltype(pc)::value;
    const TP& T = decltype(nx_c)::value ? nxt : cur;
    l_u8* const st = base + (s % NS) * C::STG;
    if constexpr ((P & 64) != 0) {
      if constexpr (p < C::LA) ald(a.W + gofs + p * RPP * XROW, st + lofs + p * RPP * PIT);
      else if constexpr (p < C::LA + C::LB)
        ald(a.X + gofs + (p - C::LA) * RPP * XROW, st + C::AREG + lofs + (p - C::LA) * RPP * PIT);
      else ald(a.WS + lane * 16, st + C::AREG + C::BREG + lane * 16);
    } else if constexpr (p < C::LA) {
      if constexpr (NOWA) {
      } else if constexpr ((P & 17179869184LL) != 0) {
        ald4(T.Wb + s * wstep + gofs + p * RPP * GP, st + lofs + p * RPP * PIT);
      } else {
        ald(T.Wb + s * wstep + gofs + p * RPP * GP, st + lofs + p * RPP * PIT);
      }
    } else if constexpr (p < C::LA + C::LB) {
      if constexpr (GATHER && (P & 8589934592LL) != 0)
        ald4(T.Xb + s * xstep + T.xo[p - C::LA], st + C::AREG + lofs + (p - C::LA) * RPP * PIT);
      else if constexpr (GATHER) ald(T.Xb + s * xstep + T.xo[p - C::LA], st + C::AREG + lofs + (p - C::LA) * RPP * PIT);
      else if constexpr (MCA) ald_mc(T.Xb + s * xstep + gofs + (p - C::LA) * RPP * GP, st + C::AREG + lofs + (p - C::LA) * RPP * PIT, 3);
      else if constexpr ((P & 8589934592LL) != 0)
        ald4(T.Xb + s * xstep + gofs + (p - C::LA) * RPP * GP, st + C::AREG + lofs + (p - C::LA) * RPP * PIT);
      else ald(T.Xb + s * xstep + gofs + (p - C::LA) * RPP * GP, st + C::AREG + lofs + (p - C::LA) * RPP * PIT);
    } else {
      const int iw = wave * 32 + (p - C::LA - C::LB) * C::NT;  // (wave-uniform: weight-scale range is 32-aligned)
      if (iw < C::WR / 2) {
        ald(T.WSb + s * ws_step + (iw + lane) * 16, st + C::AREG + C::BREG + (iw + lane) * 16);
      } else {
        const int i = iw - C::WR / 2 + lane;
        const bool ok = i < C::TR / 2;
        ald(T.XSb + s * xs_step + (ok ? i : 0) * 16, ok ? st + C::AREG + C::BREG + C::ASC + i * 16 : dummy);
      }
    }
  };
  // every load of stage s this wave issues
  constexpr int LPW = TDM ? TPS : NOWA ? C::LPS - C::LA : C::LPS;  // as ASYNCcnt counts them
  auto issue = [&](int s, auto nx_c) __attribute__((always_inline)) {
    const TP& T = decltype(nx_c)::value ? nxt : cur;
    if constexpr (TDM1) {
      constexpr int AW = C::WR / (NW / 2), BW = C::TR / (NW / 2);
      l_u8* const st = base + (s % NS) * C::STG;
      if (wave < NW / 2) {
        tdm_rows(T.Wb + s * wstep + wave * AW * GP, st + wave * AW * RP, AW, GP);
      } else {
        const int w2 = wave - NW / 2;
        tdm_rows(T.Xb + s * xstep + w2 * BW * GP, st + C::AREG + w2 * BW * RP, BW, GP, MCB ? 3 : 0);
      }
      sfor<C::LS>([&](auto q) { is1(s, std::integral_constant<int, C::LA + C::LB + decltype(q)::value>{}, nx_c); });
    } else if constexpr (TDM) {
      constexpr int AW = C::WR / NW, BW = C::TR / NW, SW = C::WR * 8 / (NW / 2);  // rows / rows / scale bytes
      l_u8* const st = base + (s % NS) * C::STG;
      tdm_rows(T.Wb + s * wstep + wave * AW * GP, st + wave * AW * RP, AW, GP);
      tdm_rows(T.Xb + s * xstep + wave * BW * GP, st + C::AREG + wave * BW * RP, BW, GP);
      if (wave < NW / 2) {
        tdm_flat(T.WSb + s * ws_step + wave * SW, st + C::AREG + C::BREG + wave * SW, SW);
      } else {
        const int w2 = wave - NW / 2;
        tdm_flat(T.XSb + s * xs_step + w2 * SW, st + C::AREG + C::BREG + C::ASC + w2 * SW, SW);
      }
    } else {
      sfor<C::LPS>([&](auto p) { is1(s, p, nx_c); });
    }
  };

  v8f acc[MA][NB];
  const int hh = lane >> 4, r = lane & 15;
  const int ar0 = wq * MA * 16, br0 = wtq * NB * 16;
  const uint32_t aofs = (ar0 + r) * PIT + (SWZ ? 0 : hh * 16), bofs = C::AREG + (br0 + r) * PIT + (SWZ ? 0 : hh * 16);
  const uint32_t saofs = C::AREG + C::BREG + (ar0 + lane) * 8, sbofs = saofs - (ar0 + lane) * 8 + C::ASC +
                                                                       (br0 + lane) * 8;
  // SWZ: lane (r, hh) reads chunks 4 kb + hh and 4 kb + hh + 2 of its row; their swizzled byte offsets
  // (fragment rows start at multiples of 16, so the swizzle of row ar0 + 16 ix + r is (r >> 1) & 7)
  const uint32_t sw = (uint32_t)(r >> 1) & 7;
  const uint32_t xo0 = ((0u + hh) ^ sw) * 16, xo1 = ((2u + hh) ^ sw) * 16, xo2 = ((4u + hh) ^ sw) * 16,
                 xo3 = ((6u + hh) ^ sw) * 16;
  auto fragx = [&](const l_u8* row, int kb) __attribute__((always_inline)) {
    if constexpr (SWZ) return cat2(*(const l_v4i*)(row + (kb ? xo2 : xo0)), *(const l_v4i*)(row + (kb ? xo3 : xo1)));
    else return frag(row + kb * 64);
  };
  // the fragments (and scales) of one 128-K half: two register sets, one consumed while the other is read from LDS
  struct Fr {
    v8i A[MA], B[NB];
    int sa[MA / 2], sb[NB / 2];
  };
  constexpr int NU = MA + NB + MA / 2 + NB / 2, NMM = MA * NB, SPAN = NMM - NMM / 4;
  auto ld1 = [&](Fr& F, const l_u8* st, int kb, auto uc) {
    constexpr int code = unit_of<MA, NB>(decltype(uc)::value), ty = code >> 6, ix = code & 63;
    static_assert(code >= 0, "unit");
    if constexpr (ty == 0) {
      if constexpr (!NOWR) F.A[ix] = fragx(st + aofs + ix * 16 * PIT, kb);
    } else if constexpr (ty == 1) {
      F.B[ix] = fragx(st + bofs + ix * 16 * PIT, kb);
    }
    else if constexpr (ty == 2) F.sa[ix] = *(const l_i32*)(st + saofs + ix * 256 + kb * 4);
    else F.sb[ix] = *(const l_i32*)(st + sbofs + ix * 256 + kb * 4);
  };
  auto mm1 = [&](const Fr& F, auto wc) {  // step w: tile (2 i2 + (k & 1), 2 n2 + (k >> 1))
    constexpr int w = decltype(wc)::value, k = w & 3, i2 = (w >> 2) % (MA / 2), n2 = (w >> 2) / (MA / 2);
    constexpr int i = 2 * i2 + (k & 1), n = 2 * n2 + (k >> 1);
    if constexpr (NOWR) acc[i][n] = mma<(k & 1), (k >> 1)>(F.B[i % NB], F.B[n], F.sa[i2], F.sb[n2], acc[i][n]);
    else acc[i][n] = mma<(k & 1), (k >> 1)>(F.A[i], F.B[n], F.sa[i2], F.sb[n2], acc[i][n]);
  };
  // one 128-K half: the next half's LDS reads (into Fn) up front (P & 65536: spread over the first RSPAN WMMAs),
  // then NMM WMMAs on Fc with stage sis's async loads spread over the first SPAN of them (P & 32: up front too)
  constexpr bool ILV = (P & 65536) != 0, CHK = (P & 524288) != 0;
  constexpr int RSPAN = NMM / 2;
  constexpr int LPOS = (P & 33554432) ? NMM : (P & 4194304) ? NMM / 4 : (P & 8388608) ? 3 * NMM / 4 : NMM / 2;
  using T_ = std::true_type;
  using F_ = std::false_type;
  using I0 = std::integral_constant<int, 0>;
  using I1 = std::integral_constant<int, 1>;
  // iss_c: 0 = no loads, 1 = stage sis of this tile, 2 = stage sis - NSTEP of the next tile (same ring slot)
  auto issue_s = [&](int sis, auto iss_c) __attribute__((always_inline)) {
    if constexpr (decltype(iss_c)::value == 2) issue(sis - NSTEP, T_{});
    else issue(sis, F_{});
  };
  auto is1_s = [&](int sis, auto pc, auto iss_c) __attribute__((always_inline)) {
    if constexpr (decltype(iss_c)::value == 2) is1(sis - NSTEP, pc, T_{});
    else is1(sis, pc, F_{});
  };
  auto half = [&](const Fr& Fc, Fr& Fn, const l_u8* stn, int kbn, int sis, auto ldn_c, auto iss_c,
                  auto grp_c) __attribute__((always_inline)) {
    constexpr bool ISS = decltype(iss_c)::value != 0 && !(P & 2), CMP = !(P & 2048), LDR = !(P & 8192),
                   MMA = !(P & 16384);
    constexpr bool RD = CMP && LDR && decltype(ldn_c)::value, RDI = RD && ILV && MMA;
    constexpr bool LATE = RD && !RDI && MMA && CHK && decltype(grp_c)::value == 1;
    if constexpr (RD && !RDI && !LATE) sfor<NU>([&](auto u) { ld1(Fn, stn, kbn, u); });
    if constexpr (ISS && ((P & 32) || TDM || !CMP)) issue_s(sis, iss_c);
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (CMP && !MMA) {  // consume the fragments without WMMAs (the reads must still land)
      if constexpr (!NOWR) sfor<MA>([&](auto i) { keep(Fc.A[decltype(i)::value]); });
      sfor<NB>([&](auto n) { keep(Fc.B[decltype(n)::value]); });
      sfor<MA / 2>([&](auto i) { keep(Fc.sa[decltype(i)::value]); });
      sfor<NB / 2>([&](auto n) { keep(Fc.sb[decltype(n)::value]); });
    }
    if constexpr (CMP && MMA) {
      sfor<NMM>([&](auto wc) {
        constexpr int w = decltype(wc)::value;
        if constexpr (LATE && w == LPOS) {
          __builtin_amdgcn_sched_barrier(0);
          sfor<NU>([&](auto u) { ld1(Fn, stn, kbn, u); });
          __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (RDI) {
          constexpr int u0 = spread(w, NU, RSPAN), u1 = spread(w + 1, NU, RSPAN);
          sfor<u1 - u0>([&](auto j) { ld1(Fn, stn, kbn, std::integral_constant<int, u0 + decltype(j)::value>{}); });
        }
        mm1(Fc, wc);
        if constexpr (ISS && !(P & 32) && !TDM) {
          constexpr int p0 = spread(w, C::LPS, SPAN), p1 = spread(w + 1, C::LPS, SPAN);
          sfor<p1 - p0>([&](auto j) { is1_s(sis, std::integral_constant<int, p0 + decltype(j)::value>{}, iss_c); });
          __builtin_amdgcn_sched_barrier(0);
        } else if constexpr (RDI) {
          __builtin_amdgcn_sched_barrier(0);
        }
      });
      if constexpr (LATE && LPOS == NMM) {
        __builtin_amdgcn_sched_barrier(0);
        sfor<NU>([&](auto u) { ld1(Fn, stn, kbn, u); });
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  };

  // Iteration s: [own loads of stage s+1 done -> barrier signal] [compute half (s,0) | read half (s,1)]
  // [barrier wait: stage s+1 landed everywhere and nobody reads stage s-1] [compute (s,1) | read (s+1,0) |
  // refill the slot of stage s-1 with stage s+NS-1]. P & 16: signal at the wait (more time for the loads).
  static_assert(NS >= 3, "ring");
  Fr X, Y;
  auto body = [&](int s, auto ldn_c, auto iss_c, auto grp_c) __attribute__((always_inline)) {
    constexpr bool LDN = decltype(ldn_c)::value;
    const l_u8* const st = base + (s % NS) * C::STG;
    const l_u8* const st1 = base + ((s + 1) % NS) * C::STG;
    constexpr bool WAITS = LDN && !(P & 128);
    // stages issued after s + 1 (PERS: the next tile's continue the count)
    const int later = PERS ? NS - 3 : min(NS - 3, NSTEP - 2 - s);
    if constexpr (!(P & 16)) {
      if constexpr (WAITS) wait_ahead<WMODE, LPW, C::LS, NS - 3>(later);
      if constexpr (!(P & 4)) __builtin_amdgcn_s_barrier_signal(-1);
    }
    half(X, Y, st, 1, 0, T_{}, I0{}, grp_c);
    if constexpr ((P & 16) != 0) {
      if constexpr (WAITS) wait_ahead<WMODE, LPW, C::LS, NS - 3>(later);
      if constexpr (!(P & 4)) __builtin_amdgcn_s_barrier_signal(-1);
    }
    if constexpr (!(P & 4)) __builtin_amdgcn_s_barrier_wait(-1);
    half(Y, X, st1, 0, s + NS - 1, ldn_c, iss_c, grp_c);
  };
  auto prologue = [&]() __attribute__((always_inline)) {
    sfor<NS - 1>([&](auto t) { issue(decltype(t)::value, F_{}); });
    wait_ahead<WMODE, LPW, C::LS, NS - 2>(NS - 2);
    __builtin_amdgcn_s_barrier();
    sfor<NU>([&](auto u) { ld1(X, base, 0, u); });
    if constexpr ((P & 8192) != 0) sfor<NU>([&](auto u) { ld1(Y, base, 1, u); });
  };
  using IT = std::integral_constant<int, PERS ? 2 : 0>;  // the last NS - 1 steps: the next tile's stages or none
  int nb = bid;  // PERS: the next tile, read where its loads start (its offsets live only from there)
  auto steps = [&](auto grp_c) __attribute__((always_inline)) {
#pragma unroll
    for (int i = 0; i < MA; i++)
#pragma unroll
      for (int n = 0; n < NB; n++) acc[i][n] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int s = 0;
    for (; s <= NSTEP - NS; s++) body(s, T_{}, I1{}, grp_c);
    if constexpr (PERS) {
      nxt = tile_at(nb);
      // s opaque from here: the next tile's ring slots are computed where they are loaded, as in the loop above,
      // instead of as constants kept in registers from the kernel's start (which spilled)
      asm volatile("" : "+s"(s));
    }
    for (; s < NSTEP - 1; s++) body(s, T_{}, IT{}, grp_c);
    body(s, F_{}, IT{}, grp_c);
  };
  auto finish = [&]() __attribute__((always_inline)) {
  if constexpr ((P & 8) != 0) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < MA; i++)
#pragma unroll
      for (int n = 0; n < NB; n++)
#pragma unroll
        for (int j = 0; j < 8; j++) sum += acc[i][n][j];
    if (sum == 1234.5f) a.Hq[tid] = 1;
    stamp();
    return;
  }
  // epilogue: tiles 4g + 2q (gate) / 4g + 2q + 1 (up) give lane (r, hh) features f0 + 32g + 16q + 8hh + j of token r
  // (HB: f0 + 32g + 16hh + 8q + j)
  const float lim = a.lim;
  const int f0 = (cur.wt * C::WR + ar0) / 2;
  const bool st_on = !NOST || lim < 0.f;  // (NOST: never at run time, so the stored values stay live)
#pragma unroll
  for (int n = 0; n < NB; n++) {
    const int row = cur.t0 + br0 + 16 * n + r;
    const bool okr = br0 + 16 * n + r < cur.nrows && st_on;
#pragma unroll
    for (int g = 0; g < MA / 4; g++) {
      float hv[16];
      float amax = 0.f;
#pragma unroll
      for (int q = 0; q < 2; q++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float gv = fminf(acc[4 * g + 2 * q][n][j], lim);
          const float uv = fminf(fmaxf(acc[4 * g + 2 * q + 1][n][j], -lim), lim);
          const float v = NOTR ? gv * uv : gv * __builtin_amdgcn_rcpf(1.f + __expf(-gv)) * uv;
          hv[q * 8 + j] = v;
          amax = fmaxf(amax, fabsf(v));
        }
      if constexpr (PLX) {  // lane l and lane l ^ 16 swap: every lane of each 16-lane row reads the other row
        const int o = __builtin_amdgcn_permlanex16(__float_as_int(amax), __float_as_int(amax), 0x76543210,
                                                   (int)0xfedcba98, false, false);
        amax = fmaxf(amax, __int_as_float(o));
      } else {
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
      }
      const int e8 = e8_fp4(amax);
      const float inv = __uint_as_float((uint32_t)(254 - e8) << 23);
      const int f = f0 + 32 * g;
      uint32_t pk[2];
#pragma unroll
      for (int q = 0; q < 2; q++) {
        pk[q] = 0;
        if constexpr (NCV) {  // the hardware divides by the scale operand and rounds like e2m1()
          const v8f h8 = {hv[q * 8], hv[q * 8 + 1], hv[q * 8 + 2], hv[q * 8 + 3],
                          hv[q * 8 + 4], hv[q * 8 + 5], hv[q * 8 + 6], hv[q * 8 + 7]};
          pk[q] = __builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(h8, __uint_as_float((uint32_t)e8 << 23));
        } else {
#pragma unroll
          for (int j = 0; j < 8; j++) pk[q] |= e2m1(hv[q * 8 + j] * inv) << (4 * j);
        }
      }
      if constexpr (HB) {  // lane (r, hh): features f + 16 hh .. + 15 of token r = bytes 8 hh .. 8 hh + 7 of its row
        uint8_t* const hp = a.Hq + (((size_t)(f / SK) * (a.M / 16) + (cur.t0 + br0) / 16 + n) * 8 + (f % SK) / 32) * 256 +
                            r * 16 + hh * 8;
        if (okr) *(uint2*)hp = make_uint2(pk[0], pk[1]);
      } else {  // lane (r, hh): features f + 16 q + 8 hh .. + 7 of token r
        uint8_t* const hp = a.Hq + (size_t)row * HROW + f / 2 + 4 * hh;
        if (okr) {
          *(uint32_t*)hp = pk[0];
          *(uint32_t*)(hp + 8) = pk[1];
        }
      }
      if (okr) a.HS[((size_t)(f / SK) * a.M + row) * 8 + ((f % SK) / 128) * 4 + (f % 128) / 32] = (uint8_t)e8;
    }
  }
  stamp();
  };
  auto run = [&](auto grp_c) __attribute__((always_inline)) {
    prologue();
    if constexpr (!PERS) {
      steps(grp_c);
      finish();
    } else {
      // the last tile re-loads its own first NS - 1 stages as "next": harmless, waited for before the exit
      for (int b = bid;;) {
        const int bn = b + gdim;
        const bool more = bn < a.nwgt;
        nb = more ? bn : b;
        steps(grp_c);
        finish();
        if (!more) break;
        wait_ahead<WMODE, LPW, C::LS, NS - 2>(NS - 2);
        __builtin_amdgcn_s_barrier();
        sfor<NU>([&](auto u) { ld1(X, base, 0, u); });
        cur = nxt;
        b = bn;
      }
      __builtin_amdgcn_s_wait_asynccnt(0);
      if constexpr (TDM) __builtin_amdgcn_s_wait_tensorcnt(0);
    }
  };
  if constexpr (CHK) {
    // the differing s_nop keeps the compiler from hoisting the common prologue above the branch
    if ((P & 2097152) || ((P & 1048576) ? (wave & 1) != 0 : wave >= NW / 2)) {
      asm volatile("s_nop 1");
      run(I1{});
    } else {
      asm volatile("s_nop 0");
      run(I0{});
    }
  } else {
    run(I0{});
  }
}
template <int NW, int WW, int MA, int NB, int NS, long long P>
__global__ void __launch_bounds__(NW * 32, 1) g1k(G1Args a) {
  using C = Cfg<NW, WW, MA, NB, NS, pitch_of<P>()>;
  if constexpr ((P & 34359738368LL) != 0) {
    if ((int)blockIdx.x / C::NWT >= __builtin_amdgcn_readfirstlane(*a.ntl)) return;
  }
  g1run<NW, WW, MA, NB, NS, P>(a, blockIdx.x, gridDim.x);
}
// the main kernel (kind 0) and the three narrow tails (tails_narrow<PT, false>: kinds 1, 2, 3 = 32-, 64-, 128-token)
// as one grid, so one launch and no join between streams. WG b runs WG tile sched[b] & 0xfffffff of kind
// sched[b] >> 28; without sched, the kinds in order (WGs [0, nwg[0]) the main token tiles, and so on).
// dnt: the token tiles of each kind read from the device instead ([4]; the grid a bound, WGs past them exit), the
// WGs in round-robin order over the kinds with WGs left (CX_G1ORD=2's order; g1three: over kinds 1 .. 3)
struct G1Four {
  G1Args a[4];
  int nwg[4];
  const int* sched;
  int rr;  // g1three without sched: 1 = round-robin over the kinds with WGs left (CX_G1ORD=2's order), 0 = in order
  const int* dnt;
};
// WG tiles a token tile of each g1four kind
constexpr int FOUR_NWT[4] = {N1 / 256, N1 / 512, N1 / 512, N1 / 256};
// WG i of kinds 0..3 with c[0..3] WGs each (i below their sum), in round-robin order over the kinds with WGs left
__device__ __forceinline__ void rr_kind4(int i, const int* c, int& k, int& b) {
  bool in[4] = {c[0] > 0, c[1] > 0, c[2] > 0, c[3] > 0};
  int done = 0, base = 0;  // done: the WGs already taken of each kind still in the rotation
  for (int it = 0; it < 4; it++) {
    int n = 0, m = 0x7fffffff;
    for (int q = 0; q < 4; q++)
      if (in[q]) n++, m = min(m, c[q]);
    if (i < base + n * (m - done)) {
      const int j = i - base;
      int r = j % n, q = 0;
      for (; q < 3; q++)
        if (in[q] && r-- == 0) break;
      k = q;
      b = done + j / n;
      return;
    }
    base += n * (m - done);
    done = m;
    for (int q = 0; q < 4; q++)
      if (in[q] && c[q] == m) in[q] = false;
  }
  k = 3;
  b = c[3];
}
// WG i of kinds 1..3 with c[1..3] WGs each, in round-robin order over the kinds that still have WGs left
__device__ __forceinline__ void rr_kind(int i, const int* c, int& k, int& b) {
  bool in[4] = {false, c[1] > 0, c[2] > 0, c[3] > 0};
  int done = 0, base = 0;  // done: the WGs already taken of each kind still in the rotation
  for (int it = 0; it < 3; it++) {
    int n = 0, m = 0x7fffffff;
    for (int q = 1; q <= 3; q++)
      if (in[q]) n++, m = min(m, c[q]);
    if (i < base + n * (m - done)) {
      const int j = i - base;
      int r = j % n, q = 1;
      for (; q < 3; q++)
        if (in[q] && r-- == 0) break;
      k = q;
      b = done + j / n;
      return;
    }
    base += n * (m - done);
    done = m;
    for (int q = 1; q <= 3; q++)
      if (in[q] && c[q] == m) in[q] = false;
  }
  k = 3;
  b = c[3];
}
template <long long PM, long long PT>
__global__ void __launch_bounds__(256, 1) g1four(G1Four f) {
  int b = blockIdx.x, k = 0, nw[4] = {f.nwg[0], f.nwg[1], f.nwg[2], f.nwg[3]};
  if (f.dnt) {
    for (int q = 0; q < 4; q++) nw[q] = __builtin_amdgcn_readfirstlane(f.dnt[q]) * FOUR_NWT[q];
    if (b >= nw[0] + nw[1] + nw[2] + nw[3]) return;
    rr_kind4(b, nw, k, b);
  } else if (f.sched) {
    const int v = __builtin_amdgcn_readfirstlane(f.sched[b]);
    k = v >> 28;
    b = v & 0xfffffff;
  } else {
    for (; k < 3 && b >= f.nwg[k]; k++) b -= f.nwg[k];
  }
  if (k == 0) return g1run<8, 4, 4, 8, 4, PM>(f.a[0], b, nw[0]);
  if (k == 1) return g1run<8, 8, 4, 2, 4, PT>(f.a[1], b, nw[1]);
  if (k == 2) return g1run<8, 8, 4, 4, 4, PT>(f.a[2], b, nw[2]);
  g1run<8, 4, 4, 4, 6, PT>(f.a[3], b, nw[3]);
}
// g1four with resident WGs (f.dnt required; the grid at most the WGs that fit at once): WG b runs the main WG tiles
// b, b + G, ... with g1run's persistent ring (each tile's last NS - 1 steps load the next one's first stages), then
// the tails' WG tiles in g1four's round-robin order over kinds 1 .. 3, i = b' + G j, b' its place by when it leaves
// the main tiles (the WGs with one main tile fewer first). A WG barrier before each tail tile: the previous tile's
// LDS reads and loads are done in every wave before another kind's layout is written.
template <long long PM, long long PT>
__global__ void __launch_bounds__(256, 1) g1fourp(G1Four f) {
  int nw[4];
  for (int q = 0; q < 4; q++) nw[q] = __builtin_amdgcn_readfirstlane(f.dnt[q]) * FOUR_NWT[q];
  const int G = gridDim.x, b = blockIdx.x;
  G1Args a = f.a[0];  // every kind's arguments but its tiles are a[0]'s (one set of them live, not four)
  if (b < nw[0]) {
    a.nwgt = nw[0];
    g1run<8, 4, 4, 8, 4, PM | 16777216>(a, b, G);
  }
  const int nt = nw[1] + nw[2] + nw[3], r = nw[0] % G;
  for (int i = (b - r + G) % G; i < nt; i += G) {
    __builtin_amdgcn_s_barrier();
    int k, bt;
    rr_kind(i, nw, k, bt);
    a.tiles = f.a[k].tiles;
    if (k == 1) g1run<8, 8, 4, 2, 4, PT>(a, bt, nw[1]);
    else if (k == 2) g1run<8, 8, 4, 4, 4, PT>(a, bt, nw[2]);
    else g1run<8, 4, 4, 4, 6, PT>(a, bt, nw[3]);
  }
}
// g1four without main token tiles (f.nwg[0] == 0): the tails' register budget, not the main kernel's
template <long long PT>
__global__ void __launch_bounds__(256, 1) g1three(G1Four f) {
  int b = blockIdx.x, k = 1;
  if (f.dnt) {
    int nw[4] = {0, 0, 0, 0};
    for (int q = 1; q < 4; q++) nw[q] = __builtin_amdgcn_readfirstlane(f.dnt[q]) * FOUR_NWT[q];
    if (b >= nw[1] + nw[2] + nw[3]) return;
    rr_kind(b, nw, k, b);
  } else if (f.sched) {
    const int v = __builtin_amdgcn_readfirstlane(f.sched[b]);
    k = v >> 28;
    b = v & 0xfffffff;
  } else if (f.rr) {
    rr_kind(b, f.nwg, k, b);
  } else {
    for (; k < 3 && b >= f.nwg[k]; k++) b -= f.nwg[k];
  }
  if (k == 1) return g1run<8, 8, 4, 2, 4, PT>(f.a[1], b, f.nwg[1]);
  if (k == 2) return g1run<8, 8, 4, 4, 4, PT>(f.a[2], b, f.nwg[2]);
  g1run<8, 4, 4, 4, 6, PT>(f.a[3], b, f.nwg[3]);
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
constexpr uint32_t SW = 0x1234u, SWS = 0x2345u, SX = 0x3456u, SXS = 0x4567u;
constexpr int WS_LO = 121, WS_SPAN = 3, XS_LO = 125, XS_SPAN = 3;  // weight scales 2^-6..2^-4, activations 2^-2..1

static float fp4v(int nib) {
  static const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (nib & 8 ? -1.f : 1.f) * t[nib & 7];
}

struct Var {
  const char* name;
  void (*launch)(const G1Args&, int ntiles, hipStream_t);
  int lds, WR, TR;
  bool clk, kb, ncv, hb, swz;
};
template <int NW, int WW, int MA, int NB, int NS, long long P>
static void launch_k(const G1Args& a, int ntiles, hipStream_t s) {
  using C = Cfg<NW, WW, MA, NB, NS, pitch_of<P>()>;
  static bool set[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!set[dev]) {
    CK(hipFuncSetAttribute((const void*)g1k<NW, WW, MA, NB, NS, P>, hipFuncAttributeMaxDynamicSharedMemorySize,
                           C::LDS));
    set[dev] = true;
  }
  if (ntiles <= 0) return;
  if constexpr ((P & 16777216) != 0) {  // persistent: as many WGs as fit at once
    static int nres = 0;
    if (!nres) {
      int nb = 0, mpc = 0;
      CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)g1k<NW, WW, MA, NB, NS, P>, NW * 32, C::LDS));
      CK(hipDeviceGetAttribute(&mpc, hipDeviceAttributeMultiprocessorCount, 0));
      nres = nb * mpc;
      printf("persistent: %d WGs a CU x %d CUs = %d resident WGs\n", nb, mpc, nres);
    }
    G1Args g = a;
    g.nwgt = ntiles * C::NWT;
    g1k<NW, WW, MA, NB, NS, P><<<std::min(g.nwgt, nres), NW * 32, C::LDS, s>>>(g);
  } else if constexpr ((P & (131072 | 262144)) != 0) {  // clusters of 2 consecutive WGs: weight tiles 2j, 2j + 1, one token tile
    hipLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(ntiles * C::NWT);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = C::LDS;
    cfg.stream = s;
    hipLaunchAttribute at[1];
    at[0].id = hipLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    CK(hipLaunchKernelEx(&cfg, g1k<NW, WW, MA, NB, NS, P>, a));
  } else {
    g1k<NW, WW, MA, NB, NS, P><<<ntiles * C::NWT, NW * 32, C::LDS, s>>>(a);
  }
}
template <int NW, int WW, int MA, int NB, int NS, long long P>
static Var mkvar(const char* name) {
  using C = Cfg<NW, WW, MA, NB, NS, pitch_of<P>()>;
  return Var{name, launch_k<NW, WW, MA, NB, NS, P>, C::LDS, C::WR, C::TR, (P & 1024) != 0, (P & 4096) != 0,
             (P & 67108864) != 0, (P & 1073741824) != 0, (P & 2147483648LL) != 0};
}
// g1four: a[k] and ntiles[k] of the main kernel (k = 0) and the 32-, 64-, 128-token tails, LDS of the largest;
// sched: nullptr or a device array of the sum of ntiles[k] FOUR_NWT[k] entries (see g1four); dnt: nullptr or the
// device's token tile counts (ntiles[k] their bounds)
template <long long PM, long long PT>
static void launch_four(const G1Args* a, const int* ntiles, hipStream_t s, const int* sched = nullptr,
                        const int* dnt = nullptr) {
  using C0 = Cfg<8, 4, 4, 8, 4, pitch_of<PM>()>;
  using C1 = Cfg<8, 8, 4, 2, 4, pitch_of<PT>()>;
  using C2 = Cfg<8, 8, 4, 4, 4, pitch_of<PT>()>;
  using C3 = Cfg<8, 4, 4, 4, 6, pitch_of<PT>()>;
  constexpr int LDS = std::max(std::max(C0::LDS, C1::LDS), std::max(C2::LDS, C3::LDS));
  static bool set[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!set[dev]) {
    CK(hipFuncSetAttribute((const void*)g1four<PM, PT>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS));
    set[dev] = true;
  }
  static_assert(C0::NWT == FOUR_NWT[0] && C1::NWT == FOUR_NWT[1] && C2::NWT == FOUR_NWT[2] && C3::NWT == FOUR_NWT[3],
                "FOUR_NWT");
  G1Four f;
  int n = 0;
  for (int k = 0; k < 4; k++) {
    f.a[k] = a[k];
    f.nwg[k] = ntiles[k] * FOUR_NWT[k];
    n += f.nwg[k];
  }
  f.sched = sched;
  f.rr = 0;
  f.dnt = dnt;
  if (n > 0) g1four<PM, PT><<<n, 256, LDS, s>>>(f);
}
// launch_four of g1fourp (dnt required): a grid of the bound or the WGs that fit at once, whichever is fewer
template <long long PM, long long PT>
static void launch_fourp(const G1Args* a, const int* ntiles, hipStream_t s, const int* dnt) {
  using C0 = Cfg<8, 4, 4, 8, 4, pitch_of<PM>()>;
  using C1 = Cfg<8, 8, 4, 2, 4, pitch_of<PT>()>;
  using C2 = Cfg<8, 8, 4, 4, 4, pitch_of<PT>()>;
  using C3 = Cfg<8, 4, 4, 4, 6, pitch_of<PT>()>;
  constexpr int LDS = std::max(std::max(C0::LDS, C1::LDS), std::max(C2::LDS, C3::LDS));
  static int fit[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!fit[dev]) {
    CK(hipFuncSetAttribute((const void*)g1fourp<PM, PT>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS));
    int occ = 0, ncu = 0;
    CK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, (const void*)g1fourp<PM, PT>, 256, LDS));
    CK(hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev));
    fit[dev] = std::max(1, occ) * ncu;
    if (getenv("CX_G1PSHOW")) printf("g1fourp: %d WGs a CU, %d CUs\n", occ, ncu);
  }
  G1Four f;
  int n = 0;
  for (int k = 0; k < 4; k++) {
    f.a[k] = a[k];
    f.nwg[k] = ntiles[k] * FOUR_NWT[k];
    n += f.nwg[k];
  }
  f.sched = nullptr;
  f.rr = 0;
  f.dnt = dnt;
  if (n > 0) g1fourp<PM, PT><<<std::min(n, fit[dev]), 256, LDS, s>>>(f);
}
// launch_four of g1three (ntiles[0] must be 0, or is ignored with dnt); rr, dnt: see G1Four
template <long long PT>
static void launch_three(const G1Args* a, const int* ntiles, hipStream_t s, const int* sched = nullptr, int rr = 0,
                         const int* dnt = nullptr) {
  using C1 = Cfg<8, 8, 4, 2, 4, pitch_of<PT>()>;
  using C2 = Cfg<8, 8, 4, 4, 4, pitch_of<PT>()>;
  using C3 = Cfg<8, 4, 4, 4, 6, pitch_of<PT>()>;
  constexpr int LDS = std::max(C1::LDS, std::max(C2::LDS, C3::LDS));
  static bool set[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!set[dev]) {
    CK(hipFuncSetAttribute((const void*)g1three<PT>, hipFuncAttributeMaxDynamicSharedMemorySize, LDS));
    set[dev] = true;
  }
  G1Four f;
  int n = 0;
  for (int k = 0; k < 4; k++) {
    f.a[k] = a[k];
    f.nwg[k] = k ? ntiles[k] * FOUR_NWT[k] : 0;
    n += f.nwg[k];
  }
  f.sched = sched;
  f.rr = rr;
  f.dnt = dnt;
  if (n > 0) g1three<PT><<<n, 256, LDS, s>>>(f);
}
// tail kernels (one per expert rest: the smallest token tile that covers it), in the main kernel's formats;
// NS32 / NS64: LDS ring depth of the 32- and 64-token tiles (4 fits only with 128-B swizzled rows)
template <long long TP, int NS32 = 3, int NS64 = 3>
static std::vector<Var> tails_for(const char* tag) {
  static char nm[3][64];
  snprintf(nm[0], 64, "w8 512x32 ns%d %s", NS32, tag);
  snprintf(nm[1], 64, "w8 512x64 ns%d %s", NS64, tag);
  snprintf(nm[2], 64, "w8 512x128 ns3 %s", tag);
  return {mkvar<8, 8, 4, 2, NS32, TP>(nm[0]), mkvar<8, 8, 4, 4, NS64, TP>(nm[1]), mkvar<8, 8, 4, 8, 3, TP>(nm[2])};
}
// swizzled rows only: 256 weight rows (4 x 2 waves) for the 128-token tail (W64: also for the 64-token one), so their
// stages are small enough for 6 / 7 ring slots
template <long long TP, bool W64>
static std::vector<Var> tails_narrow(const char* tag) {
  static char nm[3][64];
  snprintf(nm[0], 64, "w8 512x32 ns4 %s", tag);
  snprintf(nm[1], 64, W64 ? "w8 256x64 ns7 %s" : "w8 512x64 ns4 %s", tag);
  snprintf(nm[2], 64, "w8 256x128 ns6 %s", tag);
  if constexpr (W64)
    return {mkvar<8, 8, 4, 2, 4, TP>(nm[0]), mkvar<8, 4, 4, 2, 7, TP>(nm[1]), mkvar<8, 4, 4, 4, 6, TP>(nm[2])};
  else
    return {mkvar<8, 8, 4, 2, 4, TP>(nm[0]), mkvar<8, 8, 4, 4, 4, TP>(nm[1]), mkvar<8, 4, 4, 4, 6, TP>(nm[2])};
}
// tails_narrow with the 128-token tail 512 weight rows wide (8 x 1 waves of 64 x 128, ring of 3): half its WG tiles,
// each token tile's A read by 12 WGs instead of 24
template <long long TP>
static std::vector<Var> tails_wide128(const char* tag) {
  static char nm[3][64];
  snprintf(nm[0], 64, "w8 512x32 ns4 %s", tag);
  snprintf(nm[1], 64, "w8 512x64 ns4 %s", tag);
  snprintf(nm[2], 64, "w8 512x128 ns3 %s", tag);
  return {mkvar<8, 8, 4, 2, 4, TP>(nm[0]), mkvar<8, 8, 4, 4, 4, TP>(nm[1]), mkvar<8, 8, 4, 8, 3, TP>(nm[2])};
}
// tails_narrow's 32- and 64-token tails persistent (P & 16777216: a WG runs WG tiles bid, bid + grid, ... and loads the
// next one's first stages during this one's epilogue). P128: the 128-token tail too, with a ring of 4 (persistent
// needs NSTEP % NS == 0); else its ring of 6, not persistent
template <long long TP, bool P128>
static std::vector<Var> tails_pers(const char* tag) {
  constexpr long long PP = TP | 16777216;
  static char nm[3][64];
  snprintf(nm[0], 64, "w8 512x32 ns4 pers %s", tag);
  snprintf(nm[1], 64, "w8 512x64 ns4 pers %s", tag);
  snprintf(nm[2], 64, P128 ? "w8 256x128 ns4 pers %s" : "w8 256x128 ns6 %s", tag);
  if constexpr (P128)
    return {mkvar<8, 8, 4, 2, 4, PP>(nm[0]), mkvar<8, 8, 4, 4, 4, PP>(nm[1]), mkvar<8, 4, 4, 4, 4, PP>(nm[2])};
  else
    return {mkvar<8, 8, 4, 2, 4, PP>(nm[0]), mkvar<8, 8, 4, 4, 4, PP>(nm[1]), mkvar<8, 4, 4, 4, 6, TP>(nm[2])};
}
// swizzled rows only: 4-wave WGs of 256 weight rows, two a CU (each <= 160 KB of LDS), so one streams while the other
// fills its ring or runs its epilogue. ALL: also the 128-token tail (else the 8-wave 256x128 ring of 6)
template <long long TP, bool ALL>
static std::vector<Var> tails_w4(const char* tag) {
  static char nm[3][64];
  snprintf(nm[0], 64, "w4 256x32 ns4 %s", tag);
  snprintf(nm[1], 64, "w4 256x64 ns3 %s", tag);
  snprintf(nm[2], 64, ALL ? "w4 256x128 ns3 %s" : "w8 256x128 ns6 %s", tag);
  if constexpr (ALL)
    return {mkvar<4, 4, 4, 2, 4, TP>(nm[0]), mkvar<4, 4, 4, 4, 3, TP>(nm[1]), mkvar<4, 4, 4, 8, 3, TP>(nm[2])};
  else
    return {mkvar<4, 4, 4, 2, 4, TP>(nm[0]), mkvar<4, 4, 4, 4, 3, TP>(nm[1]), mkvar<8, 4, 4, 4, 6, TP>(nm[2])};
}
// swizzled rows only: 16-wave WGs of 64 x 32 wave tiles (<= 256 VGPRs, 4 waves a SIMD) for the 64-token tail (8 x 2
// waves, ALL) and the 128-token one (4 x 4 waves); the 32-token tail stays 8 waves
template <long long TP, bool ALL>
static std::vector<Var> tails_w16(const char* tag) {
  static char nm[3][64];
  snprintf(nm[0], 64, "w8 512x32 ns4 %s", tag);
  snprintf(nm[1], 64, ALL ? "w16 512x64 ns4 %s" : "w8 512x64 ns4 %s", tag);
  snprintf(nm[2], 64, "w16 256x128 ns6 %s", tag);
  if constexpr (ALL)
    return {mkvar<8, 8, 4, 2, 4, TP>(nm[0]), mkvar<16, 8, 4, 2, 4, TP>(nm[1]), mkvar<16, 4, 4, 2, 6, TP>(nm[2])};
  else
    return {mkvar<8, 8, 4, 2, 4, TP>(nm[0]), mkvar<8, 8, 4, 4, 4, TP>(nm[1]), mkvar<16, 4, 4, 2, 6, TP>(nm[2])};
}

#ifndef CX_G1_NO_MAIN
int main(int argc, char** argv) {
  const int T = argc > 1 ? atoi(argv[1]) : 4096;
  const int vsel = argc > 2 ? atoi(argv[2]) : 0;
  const int cap = argc > 3 ? atoi(argv[3]) : 0;  // > 0: time only the first cap main token tiles (cap x 24 WGs)
  // pol 1: an expert's rest above 128 rows is one partial main tile; pol 2: the tails run on a second stream;
  // pol 4: each tail kernel on its own stream (pol 8: launched largest token tiles first)
  const int pol = argc > 4 ? atoi(argv[4]) : 0;
  const int E = 96;
  // main variants (full tiles) and the tail variants (one per expert, smallest token tile that covers the rest)
  std::vector<Var> mains = {mkvar<8, 4, 4, 8, 4, 0>("w8 256x256 ns4 async-spread"),
                            mkvar<8, 4, 4, 8, 4, 32>("w8 256x256 ns4 async-burst"),
                            mkvar<8, 4, 4, 8, 4, 256>("w8 256x256 ns4 tdm"),
                            mkvar<8, 4, 4, 8, 4, 256 | 8>("w8 256x256 ns4 tdm [no epilogue]"),
                            mkvar<4, 2, 8, 8, 4, 256>("w4 256x256 (128x128 a wave) ns4 tdm"),
                            mkvar<4, 2, 8, 8, 4, 256 | 8>("w4 256x256 ns4 tdm [no epilogue]"),
                            mkvar<4, 2, 8, 8, 4, 256 | 2>("w4 256x256 ns4 tdm [no loads]"),
                            mkvar<4, 2, 8, 8, 4, 256 | 14>("w4 256x256 ns4 tdm [compute only]"),
                            mkvar<8, 4, 4, 8, 4, 2>("w8 256x256 ns4 [no loads]"),
                            mkvar<8, 4, 4, 8, 4, 8>("w8 256x256 ns4 [no epilogue]"),
                            mkvar<8, 4, 4, 8, 4, 14>("w8 256x256 ns4 [compute only]"),
                            mkvar<4, 2, 8, 8, 4, 256 | 10>("w4 256x256 ns4 tdm [barrier only]"),
                            mkvar<4, 2, 8, 8, 4, 256 | 6>("w4 256x256 ns4 tdm [epilogue only]"),
                            mkvar<4, 2, 8, 8, 4, 256 | 12>("w4 256x256 ns4 tdm [loads only]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 10>("w8 256x256 ns4 tdm [barrier only]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 6>("w8 256x256 ns4 tdm [epilogue only]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 12>("w8 256x256 ns4 tdm [loads only]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 14>("w8 256x256 ns4 tdm [compute only]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 1024>("w8 256x256 ns4 tdm [clk]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 14 | 1024>("w8 256x256 ns4 tdm [compute only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 12 | 1024>("w8 256x256 ns4 tdm [loads only, clk]"),
                            mkvar<4, 2, 8, 8, 4, 256 | 1024>("w4 256x256 ns4 tdm [clk]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 2048 | 8 | 1024>("w8 256x256 ns4 tdm [load pipeline only, clk]"),
                            mkvar<8, 4, 4, 8, 3, 256 | 2048 | 8 | 1024>("w8 256x256 ns3 tdm [load pipeline only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 2048 | 8 | 4 | 1024>("w8 256x256 ns4 tdm [loads, no barrier, clk]"),
                            mkvar<8, 4, 4, 8, 3, 256 | 1024>("w8 256x256 ns3 tdm [clk]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 2048 | 8 | 512 | 1024>("w8 ns4 tdm [load pipeline only, L2-resident, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 2048 | 8 | 1024>("w8 ns4 async [load pipeline only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 2048 | 8 | 512 | 1024>("w8 ns4 async [load pipeline only, L2-resident, clk]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 4096 | 1024>("w8 256x256 ns4 tdm kb [clk]"),
                            mkvar<8, 4, 4, 8, 4, 256 | 4096 | 2048 | 8 | 1024>("w8 ns4 tdm kb [load pipeline only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 2048 | 8 | 1024>("w8 ns4 async kb [load pipeline only, clk]"),
                            mkvar<4, 2, 8, 8, 4, 256 | 4096 | 1024>("w4 256x256 ns4 tdm kb [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 1024>("w8 256x256 ns4 async-burst kb [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 8 | 1024>("w8 async kb [loads+reads+wmma, no epi, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 8192 | 8 | 1024>("w8 async kb [loads+wmma, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 16384 | 8 | 1024>("w8 async kb [loads+reads, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 8192 | 2 | 8 | 1024>("w8 async kb [wmma only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 16384 | 2 | 8 | 1024>("w8 async kb [reads only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 1024>("w8 tdm1 kb [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 2048 | 8 | 1024>("w8 tdm1 kb [load pipeline only, clk]"),
                            mkvar<4, 2, 8, 8, 4, 32768 | 4096 | 1024>("w4 tdm1 kb [clk]"),
                            mkvar<4, 2, 8, 8, 4, 32768 | 4096 | 65536 | 1024>("w4 tdm1 kb ilv [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 65536 | 1024>("w8 tdm1 kb ilv [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 65536 | 1024>("w8 async-burst kb ilv [clk]"),
                            mkvar<4, 2, 8, 8, 4, 32768 | 4096 | 65536 | 14 | 1024>("w4 tdm1 kb ilv [compute only, clk]"),
                            mkvar<4, 2, 8, 8, 4, 32768 | 4096 | 14 | 1024>("w4 tdm1 kb [compute only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 131072 | 1024>("w8 tdm1 kb mcB [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 131072 | 2048 | 8 | 1024>(
                                "w8 tdm1 kb mcB [load pipeline only, clk]"),
                            mkvar<4, 2, 8, 8, 4, 32768 | 4096 | 65536 | 131072 | 1024>("w4 tdm1 kb ilv mcB [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 262144 | 1024>("w8 async-burst kb mcB-async [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 262144 | 2048 | 8 | 1024>(
                                "w8 async kb mcB-async [load pipeline only, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 2048 | 8 | 512 | 1024>(
                                "w8 async kb [load pipeline only, L2-resident, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 2048 | 8 | 128 | 1024>(
                                "w8 async kb [load pipeline only, no waits, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 2048 | 8 | 128 | 4 | 1024>(
                                "w8 async kb [load pipeline only, no waits, no barrier, clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 1024>("w8 async-burst kb chk [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 524288 | 1024>("w8 tdm1 kb chk [clk]"),
                            mkvar<8, 4, 4, 8, 4, 4096 | 524288 | 1024>("w8 async-spread kb chk [clk]"),
                            mkvar<8, 4, 4, 8, 4, 4096 | 1024>("w8 async-spread kb [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 1048576 | 1024>("w8 async-burst kb chk-odd [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 524288 | 1048576 | 1024>("w8 tdm1 kb chk-odd [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 1024>("w8 async-burst kb all-late [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32768 | 4096 | 524288 | 2097152 | 1024>("w8 tdm1 kb all-late [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 4194304 | 1024>(
                                "w8 async-burst kb all-late q1 [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 8388608 | 1024>(
                                "w8 async-burst kb all-late q3 [clk]"),
                            mkvar<8, 4, 4, 8, 4, 4096 | 524288 | 2097152 | 1024>("w8 async-spread kb all-late [clk]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 16777216>(
                                "w8 async-burst kb all-late persistent"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152>("w8 async-burst kb all-late"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 33554432>("w8 async-burst kb checker hi-waves"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 1048576 | 33554432>(
                                "w8 async-burst kb checker odd-waves"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 33554432>(
                                "w8 async-burst kb all read after compute"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 8>(
                                "w8 async-burst kb all-late [no epilogue]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 67108864>(
                                "w8 async-burst kb all-late cvt8"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 67108864 | 134217728>(
                                "w8 all-late cvt8 [epilogue without exp/rcp]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 67108864 | 268435456>(
                                "w8 all-late cvt8 [epilogue without stores]"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 67108864 | 536870912>(
                                "w8 async-burst kb all-late cvt8 plx"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 67108864 | 1073741824>(
                                "w8 async-burst kb all-late cvt8 hblk"),
                            mkvar<8, 4, 4, 8, 4, 32 | 4096 | 524288 | 2097152 | 67108864 | 1073741824 | 2147483648LL>(
                                "w8 async-burst kb all-late cvt8 hblk swz"),
                            // 78 .. 83: 77 without one or more of its parts (probes, wrong results)
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 8>("77 [no epilogue]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 8192>("77 [loads+wmma, no LDS reads]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 16384>("77 [loads+reads, no wmma]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 8192 | 2>("77 [wmma only]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 16384 | 2>("77 [LDS reads only]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 2>("77 [no loads]"),
                            // 84 .. 88: where 77's load time goes (probes, wrong results)
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 64>("77 [the same 64 KB every stage]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 512>("77 [expert 0, token tile 0]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 128>("77 [no load waits]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 17179869184LL | 8589934592LL>("77 [A and B loads 4 B]"),
                            mkvar<8, 4, 4, 8, 4, 3290959904LL | 17179869184LL>("77 [A loads 4 B]")};
  const Var& mv = mains[vsel];
  // tail kernels: follow the main variant's formats (a swizzled main: as 6); argv[5] (hblk formats only):
  // 0 = padded rows, NS 3; 1 = swizzled, NS 4;
  // probes of 1 (wrong results): 2 = loads only, 3 = no WMMAs (and so, without async-burst, no loads either),
  // 4 = every expert reads expert 0's weights (L2-resident); 5 = 1 with 256-row 64- and 128-token tails, 6 = only the 128;
  // 7 = 4-wave WGs, two a CU, for all three; 8 = for the 32- and 64-token tails, the 128 as in 6;
  // 9 = 16-wave WGs for the 64- and 128-token tails; 10 = only for the 128;
  // probes (wrong results): 11 / 12 = 9 loads only / L2-resident, 13 / 14 = 6 loads only / L2-resident,
  // 15 / 16 / 17 = 6 without weight loads / without weight fragment reads / without either;
  // 18 = 6 with every wave reading the next half late (the layer's tails), 19 / 20 / 21 = 18 as 15 / 16 / 17;
  // 22 = 18 without the epilogue, 23 = 18 loads only without the epilogue, 24 = 18 loads only (the epilogue still runs)
  const int tsel = argc > 5 ? atoi(argv[5]) : -1;
  constexpr long long TSW = 4096 | 67108864 | 1073741824 | 2147483648LL, TLATE = TSW | 524288 | 2097152;
  const std::vector<Var> tails =
      !mv.kb ? tails_for<0>("")
      : mv.hb && tsel == 18 ? tails_narrow<TLATE, false>("kb cvt8 hblk swz all-late")
      : mv.hb && tsel == 22 ? tails_narrow<TLATE | 8, false>("all-late [no epilogue]")
      : mv.hb && tsel == 23 ? tails_narrow<TLATE | 2048 | 8, false>("all-late [loads only, no epilogue]")
      : mv.hb && tsel == 24 ? tails_narrow<TLATE | 2048, false>("all-late [loads only]")
      : mv.hb && tsel == 19 ? tails_narrow<TLATE | 68719476736LL, false>("all-late [no weight loads]")
      : mv.hb && tsel == 20 ? tails_narrow<TLATE | 137438953472LL, false>("all-late [no weight reads]")
      : mv.hb && tsel == 21 ? tails_narrow<TLATE | 68719476736LL | 137438953472LL, false>(
                                  "all-late [no weight loads or reads]")
      : mv.hb && tsel == 15 ? tails_narrow<TSW | 68719476736LL, false>("kb cvt8 hblk swz [no weight loads]")
      : mv.hb && tsel == 16 ? tails_narrow<TSW | 137438953472LL, false>("kb cvt8 hblk swz [no weight reads]")
      : mv.hb && tsel == 17 ? tails_narrow<TSW | 68719476736LL | 137438953472LL, false>(
                                  "kb cvt8 hblk swz [no weight loads or reads]")
      : mv.hb && tsel == 11 ? tails_w16<TSW | 2048, true>("kb cvt8 hblk swz [loads only]")
      : mv.hb && tsel == 12 ? tails_w16<TSW | 512, true>("kb cvt8 hblk swz [one expert]")
      : mv.hb && tsel == 13 ? tails_narrow<TSW | 2048, false>("kb cvt8 hblk swz [loads only]")
      : mv.hb && tsel == 14 ? tails_narrow<TSW | 512, false>("kb cvt8 hblk swz [one expert]")
      : mv.hb && tsel == 9 ? tails_w16<TSW, true>("kb cvt8 hblk swz")
      : mv.hb && tsel == 10 ? tails_w16<TSW, false>("kb cvt8 hblk swz")
      : mv.hb && tsel == 7 ? tails_w4<TSW, true>("kb cvt8 hblk swz")
      : mv.hb && tsel == 8 ? tails_w4<TSW, false>("kb cvt8 hblk swz")
      : mv.hb && tsel == 5 ? tails_narrow<TSW, true>("kb cvt8 hblk swz")
      : mv.hb && (tsel == 6 || (tsel < 0 && mv.swz)) ? tails_narrow<TSW, false>("kb cvt8 hblk swz")
      : mv.hb && tsel == 2 ? tails_for<TSW | 2048, 4, 4>("kb cvt8 hblk swz [loads only]")
      : mv.hb && tsel == 3 ? tails_for<TSW | 16384, 4, 4>("kb cvt8 hblk swz [no wmma]")
      : mv.hb && tsel == 4 ? tails_for<TSW | 512, 4, 4>("kb cvt8 hblk swz [one expert]")
      : mv.hb && tsel == 1 ? tails_for<TSW, 4, 4>("kb cvt8 hblk swz")
      : mv.hb ? tails_for<4096 | 67108864 | 1073741824>("kb cvt8 hblk")
      : mv.ncv ? tails_for<4096 | 67108864>("kb cvt8")
               : tails_for<4096>("kb");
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
  const size_t nW = (size_t)E * N1 * XROW, nWS = (size_t)E * NSTEP * N1 * 8, nX = (size_t)M * XROW,
               nXS = (size_t)NSTEP * M * 8, nH = (size_t)M * HROW, nHS = (size_t)(I / SK) * M * 8;
  uint8_t *dW, *dWS, *dX, *dXS, *dH, *dHS;
  CK(hipMalloc(&dW, nW));
  CK(hipMalloc(&dWS, nWS));
  CK(hipMalloc(&dX, nX));
  CK(hipMalloc(&dXS, nXS));
  CK(hipMalloc(&dH, nH));
  CK(hipMalloc(&dHS, nHS));
  fill<<<8192, 256>>>(dW, nW, SW, 0, 0);
  fill<<<8192, 256>>>(dWS, nWS, SWS, WS_LO, WS_SPAN);
  fill<<<8192, 256>>>(dX, nX, SX, 0, 0);
  fill<<<8192, 256>>>(dXS, nXS, SXS, XS_LO, XS_SPAN);
  CK(hipMemset(dH, 0xff, nH));
  CK(hipMemset(dHS, 0xff, nHS));
  int4* dT[4];
  std::vector<int4>* tl[4] = {&tmain, &ttail[0], &ttail[1], &ttail[2]};
  for (int k = 0; k < 4; k++) {
    CK(hipMalloc(&dT[k], (tl[k]->size() + 1) * sizeof(int4)));
    if (!tl[k]->empty()) CK(hipMemcpy(dT[k], tl[k]->data(), tl[k]->size() * sizeof(int4), hipMemcpyHostToDevice));
  }
  long long* dClk;
  const size_t nclk = (size_t)tmain.size() * (N1 / 32) * 4;  // enough for any main variant (WR >= 32)
  CK(hipMalloc(&dClk, nclk * sizeof(long long)));
  CK(hipMemset(dClk, 0, nclk * sizeof(long long)));
  G1Args ga{dW, dWS, dX, dXS, dH, dHS, nullptr, dClk, M, 10.f};
  const int nmain = cap > 0 ? std::min(cap, (int)tmain.size()) : (int)tmain.size();
  auto run_main = [&]() {
    G1Args g = ga;
    g.tiles = dT[0];
    mv.launch(g, nmain, 0);
  };
  hipStream_t s1, st3[3];
  CK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
  for (int k = 0; k < 3; k++) CK(hipStreamCreateWithFlags(&st3[k], hipStreamNonBlocking));
  hipEvent_t ev0, ev1, ev3[3];
  CK(hipEventCreateWithFlags(&ev0, hipEventDisableTiming));
  CK(hipEventCreateWithFlags(&ev1, hipEventDisableTiming));
  for (int k = 0; k < 3; k++) CK(hipEventCreateWithFlags(&ev3[k], hipEventDisableTiming));
  auto run_tails_on = [&](hipStream_t s) {
    G1Args g = ga;
    for (int k = 0; k < 3; k++) {
      g.tiles = dT[k + 1];
      tails[k].launch(g, (int)ttail[k].size(), s);
    }
  };
  auto run_tails = [&]() { run_tails_on(0); };
  auto run = [&]() {
    if (pol & 4) {  // main on the null stream, each tail kernel on its own stream (their last rounds fill each other)
      CK(hipEventRecord(ev0, 0));
      run_main();
      G1Args g = ga;
      for (int j = 0; j < 3; j++) {
        const int k = (pol & 8) ? 2 - j : j;  // pol 8: the largest token tiles first
        CK(hipStreamWaitEvent(st3[k], ev0, 0));
        g.tiles = dT[k + 1];
        tails[k].launch(g, (int)ttail[k].size(), st3[k]);
        CK(hipEventRecord(ev3[k], st3[k]));
      }
      for (int k = 0; k < 3; k++) CK(hipStreamWaitEvent(0, ev3[k], 0));
    } else if (pol & 2) {
      CK(hipEventRecord(ev0, 0));
      CK(hipStreamWaitEvent(s1, ev0, 0));
      run_main();
      run_tails_on(s1);
      CK(hipEventRecord(ev1, s1));
      CK(hipStreamWaitEvent(0, ev1, 0));
    } else {
      run_main();
      run_tails();
    }
  };
  {  // pre-flight: one token tile of the main kernel alone
    G1Args g = ga;
    g.tiles = dT[0];
    mv.launch(g, 1, 0);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
  }
  run();
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());
  printf("T %d pol %d: rows %d (alloc %d), tiles main %zu (%s, %d B LDS) tail32 %zu tail64 %zu tail128 %zu "
         "(%s, %d B | %s, %d B | %s, %d B)\n",
         T, pol, real, M, tmain.size(), mv.name, mv.lds, ttail[0].size(), ttail[1].size(), ttail[2].size(),
         tails[0].name, tails[0].lds, tails[1].name, tails[1].lds, tails[2].name, tails[2].lds);

  // check: sampled (row, 32-feature group) against a double-precision reference built from the generator
  int nsc = 0, scok = 0, ncode = 0, codeok = 0;
  double sumerr = 0, sumref = 0;
  for (int smp = 0; smp < 48; smp++) {
    const int e = rnd() % E;
    if (cnt[e] == 0) continue;
    const int row = row0[e] + rnd() % cnt[e], fg = rnd() % (I / 32);
    double h[32];
    for (int fl = 0; fl < 32; fl++) {
      const int f = fg * 32 + fl;
      const int grow = mv.hb ? 64 * (f / 32) + 32 * (fl / 8 % 2) + 8 * (fl / 16) + fl % 8 : 32 * (f / 16) + f % 16;
      double acc[2] = {0, 0};
      for (int q = 0; q < 2; q++) {
        const int wr = grow + 16 * q;
        for (int k = 0; k < H; k++) {
          const int s = k / SK, sb = (k % SK) / 32;
          const size_t wi = mv.kb ? (((size_t)e * NSTEP + s) * N1 + wr) * RB + (k % SK) / 2
                                  : ((size_t)e * N1 + wr) * XROW + k / 2;
          const size_t xi = mv.kb ? ((size_t)s * M + row) * RB + (k % SK) / 2 : (size_t)row * XROW + k / 2;
          const uint8_t wb = gen(wi, SW, 0, 0);
          const uint8_t xb = gen(xi, SX, 0, 0);
          const uint8_t ws = gen((((size_t)e * NSTEP + s) * N1 + wr) * 8 + sb, SWS, WS_LO, WS_SPAN);
          const uint8_t xs = gen(((size_t)s * M + row) * 8 + sb, SXS, XS_LO, XS_SPAN);
          const double wv = fp4v(k & 1 ? wb >> 4 : wb & 15) * ldexp(1.0, ws - 127);
          const double xv = fp4v(k & 1 ? xb >> 4 : xb & 15) * ldexp(1.0, xs - 127);
          acc[q] += wv * xv;
        }
      }
      const double g = fmin(acc[0], 10.0), u = fmin(fmax(acc[1], -10.0), 10.0);
      h[fl] = g / (1 + exp(-g)) * u;
    }
    double amax = 0;
    for (int fl = 0; fl < 32; fl++) amax = fmax(amax, fabs(h[fl]));
    const int e8r = e8_fp4((float)amax);
    uint8_t hb[16], hs;
    const size_t hoff = mv.hb ? (((size_t)(fg / 8) * (M / 16) + row / 16) * 8 + fg % 8) * 256 + (row % 16) * 16
                              : (size_t)row * HROW + fg * 16;
    CK(hipMemcpy(hb, dH + hoff, 16, hipMemcpyDeviceToHost));
    const int f = fg * 32;
    CK(hipMemcpy(&hs, dHS + ((size_t)(f / SK) * M + row) * 8 + ((f % SK) / 128) * 4 + (f % 128) / 32, 1,
                 hipMemcpyDeviceToHost));
    nsc++;
    scok += hs == e8r;
    const float inv = ldexpf(1.f, 127 - e8r);
    for (int fl = 0; fl < 32; fl++) {
      const int code = fl & 1 ? hb[fl / 2] >> 4 : hb[fl / 2] & 15;
      ncode++;
      codeok += (uint32_t)code == e2m1((float)h[fl] * inv);
      sumerr += fabs(fp4v(code) * ldexp(1.0, hs - 127) - h[fl]);
      sumref += fabs(h[fl]);
    }
  }
  printf("check: scales %d/%d exact, codes %d/%d exact, mean|err|/mean|ref| %.4f (fp4 h: ~0.1)\n", scok, nsc, codeok,
         ncode, sumerr / sumref);
  // CX_STRESS=n: the whole h and scale buffers of every later run must equal those of the checked run, bit for bit
  const char* stress_env = getenv("CX_STRESS");
  const int nstress = stress_env ? atoi(stress_env) : 0;
  uint8_t *dH0 = nullptr, *dHS0 = nullptr;
  unsigned long long* dBad = nullptr;
  if (nstress > 0) {
    CK(hipMalloc(&dH0, nH));
    CK(hipMalloc(&dHS0, nHS));
    CK(hipMalloc(&dBad, sizeof(unsigned long long)));
    CK(hipMemcpy(dH0, dH, nH, hipMemcpyDeviceToDevice));
    CK(hipMemcpy(dHS0, dHS, nHS, hipMemcpyDeviceToDevice));
  }
  auto nbad = [&]() {
    CK(hipMemset(dBad, 0, sizeof(unsigned long long)));
    cmp16<<<2048, 256>>>((const uint4*)dH, (const uint4*)dH0, nH / 16, dBad);
    cmp16<<<256, 256>>>((const uint4*)dHS, (const uint4*)dHS0, nHS / 16, dBad);
    CK(hipGetLastError());
    unsigned long long b = 0;
    CK(hipMemcpy(&b, dBad, sizeof(b), hipMemcpyDeviceToHost));
    return b;
  };

  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  // CX_G1REPS: timed reps of 10 launches each (default 5; best of them, the median of the first measurement too)
  const int nreps = std::max(1, getenv("CX_G1REPS") ? atoi(getenv("CX_G1REPS")) : 5);
  std::vector<float> reps_all;
  auto timeit = [&](auto&& fn, std::vector<float>* keep) {
    float best = 1e30f;
    for (int rep = 0; rep < nreps; rep++) {
      CK(hipEventRecord(e0));
      for (int q = 0; q < 10; q++) fn();
      CK(hipEventRecord(e1));
      CK(hipEventSynchronize(e1));
      float ms;
      CK(hipEventElapsedTime(&ms, e0, e1));
      best = fminf(best, ms / 10);
      if (keep) keep->push_back(ms * 100);
    }
    return best * 1e3f;
  };
  const float us_all = timeit(run, &reps_all), us_main = timeit(run_main, nullptr),
              us_tails = timeit(run_tails, nullptr);
  std::sort(reps_all.begin(), reps_all.end());
  printf("reps %d of 10 launches: all median %.1f us, slowest %.1f us\n", nreps, reps_all[nreps / 2], reps_all.back());
  int main_rows = 0;
  for (int k = 0; k < nmain; k++) main_rows += tmain[k].z;
  if (cap > 0) printf("cap: %d main token tiles = %d WGs\n", nmain, nmain * Cfg<8, 4, 4, 8, 4>::NWT);
  const double flop = 2.0 * real * N1 * (double)H, fmain = 2.0 * main_rows * N1 * (double)H;
  printf("T %d %s: %.1f us  %.2f PFLOPS (real rows) | main %.1f us %.2f PF | tails %.1f us\n", T, mv.name, us_all,
         flop / (us_all * 1e-6) / 1e15, us_main, us_main > 0 ? fmain / (us_main * 1e-6) / 1e15 : 0., us_tails);
  if (nstress > 0) {  // the timed runs above, then nstress more, each compared in full
    unsigned long long bad = nbad();
    int badruns = bad != 0;
    for (int q = 0; q < nstress; q++) {
      CK(hipMemset(dH, 0xff, nH));
      CK(hipMemset(dHS, 0xff, nHS));
      run();
      CK(hipDeviceSynchronize());
      const unsigned long long b = nbad();
      bad += b;
      badruns += b != 0;
    }
    printf("stress: %d runs after the timed ones, %d with differences, %llu differing 16-B words (%zu + %zu B compared a run)\n",
           nstress, badruns, bad, nH, nHS);
  }
  if (mv.clk) {  // the last of 10 back-to-back main launches
    for (int q = 0; q < 10; q++) run_main();
    CK(hipDeviceSynchronize());
    const int nwg = nmain * (N1 / mv.WR);
    std::vector<long long> h((size_t)nwg * 4);
    CK(hipMemcpy(h.data(), dClk, h.size() * sizeof(long long), hipMemcpyDeviceToHost));
    double sdur = 0, sclk = 0, dmin = 1e30, dmax = 0, gmin = 1e30, gmax = 0;
    long long s0 = h[1], s1 = h[1], e1 = h[3];
    for (int b = 0; b < nwg; b++) {
      const long long* o = &h[(size_t)b * 4];
      const double dur = (o[3] - o[1]) * 0.01, ghz = (double)(o[2] - o[0]) / ((o[3] - o[1]) * 10.0);
      sdur += dur;
      sclk += (double)(o[2] - o[0]);
      dmin = std::min(dmin, dur);
      dmax = std::max(dmax, dur);
      gmin = std::min(gmin, ghz);
      gmax = std::max(gmax, ghz);
      s0 = std::min(s0, o[1]);
      s1 = std::max(s1, o[1]);
      e1 = std::max(e1, o[3]);
    }
    printf("clk: %d WGs, WG time mean %.2f us (min %.2f max %.2f), shader clock mean %.3f GHz (min %.3f max %.3f), "
           "starts spread %.2f us, first start to last end %.2f us\n",
           nwg, sdur / nwg, dmin, dmax, sclk / (sdur * 1e3), gmin, gmax, (s1 - s0) * 0.01, (e1 - s0) * 0.01);
  }
  return 0;
}
#endif  // CX_G1_NO_MAIN
