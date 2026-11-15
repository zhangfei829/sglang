// MegaEP (Cursor branch) prefill MoE layer on 4 GPUs (EP4, one process, peer access). Version A0: the routing plan
// (the row of every pick on its expert's rank, the GEMM tile lists) is built on the host; per rank the GPUs run,
// back to back on one stream:
//   qdisp      one wave a token: bf16 x -> MXFP4 in registers (an E8M0 scale a 32-value group, as GEMM1 quantizes
//              h), then each of the token's 6 picks written straight into its expert rank's K-blocked GEMM1 operand,
//              with the pick's (source rank, slot) and router weight for GEMM2. CX_DEDUP=1 (default): qdisp2, the
//              codes and a 256-B scale record once a (token, destination rank); GEMM1 reads the codes through each
//              row's token slot, xsx copies the scales into each row's XS after djoin. CX_DEDUP=2: the codes into
//              the token's first row on that rank (its home row) instead, every other row of it reads them there
//   djoin      sets this rank's slot in every rank's dispatch flags, waits until every rank has set its slot here
//   GEMM1      cx_gemm1.hip variant 77 with the tsel 6 tails, pol 7 (main and each tail kernel on its own stream)
//   GEMM2      cx_gemm2.hip persistent kernel (default config), each row sent to its token's rank
//   combine6s  waits until every rank's GEMM2 is done, sums each token's 6 rows (cx_stage2.hip)
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_layer cx_layer.hip ; Run: ./cx_layer T
#define CX_S2_NO_MAIN
#include "cx_stage2.hip"
#define CX_G1_NO_MAIN
namespace g1 {
#include "cx_gemm1.hip"
}

constexpr int NS1 = g1::cx::NSTEP, NS2 = cx::NSTEP;  // GEMM1 K = H in 28 stages, GEMM2 K = I in 12
constexpr int XROW = H / 2, HROW = I / 2, N1 = 2 * I;
// CX_XTM: a slot's row of the token-major XT [4T][XTP], its codes (group g at byte 16 g, so stage s at byte s 128)
// then its 256-B scale record
constexpr int XTP = XROW + 256;
constexpr uint32_t SXB = 0x4321u;  // x

struct RankPtr {  // one rank's dispatch targets
  uint8_t* X;
  uint8_t* XS;
  int2* dst;
  float* wt;
  int M;
  uint8_t* XT;  // CX_DEDUP: codes [H/256][4T][128], slot r T + t = token t of rank r
  uint8_t* XTS;  // CX_DEDUP: scales [4T][256], a slot's 224 bytes in group order (+ 32 of padding)
};
// x values (gen - 128) / 32: exact in bf16
__host__ __device__ inline float xval(uint64_t i, uint32_t salt) {
  return (float)((int)gen(i, salt, 0, 0) - 128) * 0.03125f;
}
__global__ void fill_x(uint16_t* p, size_t n, uint32_t salt) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint16_t)(__float_as_uint(xval(i, salt)) >> 16);
}
typedef unsigned short us2 __attribute__((ext_vector_type(2)));
// the FP4 codes of v[0..7] / 2^(e - 127), value i in bits 4 i .. 4 i + 3 (the hardware rounds like g1::cx::e2m1())
__device__ __forceinline__ int fp4x8(const float* v, int e) {
  const v8f h = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
  return (int)__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(h, __uint_as_float((uint32_t)e << 23));
}
// one wave a token: lane l quantizes the 32-value groups g = l + 32 j (j < 7) of x[t]; group g is chunk g % 8 (16 B)
// of stage g / 8 in the K-blocked operand (X [H/256][M][128] at the pick's row) and byte g % 8 of XS [H/256][M][8]
__global__ void __launch_bounds__(64) qdisp(const uint16_t* __restrict__ x, const int2* __restrict__ pdst,
                                             const float* __restrict__ pw, const RankPtr* __restrict__ rp, int T,
                                             int self) {
  const int lane = threadIdx.x & 31, t = blockIdx.x * 2 + (threadIdx.x >> 5);
  if (t >= T) return;
  const v4i* const xr = (const v4i*)(x + (size_t)t * H);
  v4i code[7];
  uint64_t sw[7];
#pragma unroll
  for (int j = 0; j < 7; j++) {
    const int g = lane + 32 * j;
    float f[32];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const v4i v = xr[g * 4 + q];
#pragma unroll
      for (int w = 0; w < 4; w++) {
        f[q * 8 + 2 * w] = __uint_as_float((uint32_t)v[w] << 16);
        f[q * 8 + 2 * w + 1] = __uint_as_float((uint32_t)v[w] & 0xffff0000u);
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(f[i]));
    const int e = g1::cx::e8_fp4(amax);
#pragma unroll
    for (int q = 0; q < 4; q++) code[j][q] = fp4x8(f + q * 8, e);
    uint64_t s8 = 0;  // the 8 scale bytes of stage lane / 8 + 4 j are in lanes 8 (lane / 8) .. 8 (lane / 8) + 7
#pragma unroll
    for (int b = 0; b < 8; b++) s8 |= (uint64_t)(__shfl(e, (lane & ~7) + b) & 0xff) << (8 * b);
    sw[j] = s8;
  }
#pragma unroll 1
  for (int k = 0; k < TOPK; k++) {
    const int2 d = pdst[t * TOPK + k];
    const int dr = __builtin_amdgcn_readfirstlane(d.x), row = __builtin_amdgcn_readfirstlane(d.y);
    const RankPtr p = rp[dr];
#pragma unroll
    for (int j = 0; j < 7; j++)
      *(v4i*)(p.X + ((size_t)((lane >> 3) + 4 * j) * p.M + row) * RB + (lane & 7) * 16) = code[j];
    if ((lane & 7) == 0) {
#pragma unroll
      for (int j = 0; j < 7; j++) *(uint64_t*)(p.XS + ((size_t)((lane >> 3) + 4 * j) * p.M + row) * 8) = sw[j];
    }
    if (lane == 0) {
      p.dst[row] = make_int2(self, t * TOPK + k);
      p.wt[row] = pw[t * TOPK + k];
    }
  }
}
// qdisp with each token's codes and scales sent once to each rank that has one of its picks: codes to slot
// self * T + t of that rank's XT, or with home to the row of the token's first pick on that rank (GEMM1 reads them
// through xrow either way), the 224 scale bytes as one 256-B record (two whole cache lines; xsx copies them into each
// row's XS); the slot and weight still go to every pick's row.
__device__ __forceinline__ uint64_t rl64(uint64_t v, int l) {
  return (uint64_t)(uint32_t)__builtin_amdgcn_readlane((int)(uint32_t)v, l) |
         (uint64_t)(uint32_t)__builtin_amdgcn_readlane((int)(uint32_t)(v >> 32), l) << 32;
}
// probe (CX_DPROBE, wrong results): 1 = no scale stores, 4 = no code stores, 8 = no weight stores;
// 16 (results right) = each pick's loads after the previous pick's remote stores (the old order); 32 / 64 (results
// right) = the values unpacked to floats, the FP4 codes by g1::cx::e2m1() / by fp4x8()
__global__ void __launch_bounds__(64) qdisp2(const uint16_t* __restrict__ x, const int2* __restrict__ pdst,
                                              const float* __restrict__ pw, const RankPtr* __restrict__ rp, int T,
                                              int self, int probe, int home) {
  __shared__ __align__(16) uint8_t srec[2][256];
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, t = blockIdx.x * 2 + wv;
  if (t >= T) return;
  // every load before the first remote store (a CU's loads issued while one of its remote stores is in flight land
  // only after that store is acknowledged): lane k < TOPK holds pick k's {rank, row} and weight, lane & (NR - 1)
  // that rank's targets
  const int2 dl = lane < TOPK ? pdst[t * TOPK + lane] : make_int2(0, 0);
  const float wl = lane < TOPK ? pw[t * TOPK + lane] : 0.f;
  const RankPtr* const rl = rp + (lane & (NR - 1));
  const uint64_t lcb = (uint64_t)(home ? rl->X : rl->XT), lxts = (uint64_t)rl->XTS, ldst = (uint64_t)rl->dst,
                 lwt = (uint64_t)rl->wt;
  const int lM = rl->M;
  const v4i* const xr = (const v4i*)(x + (size_t)t * H);
  v4i code[7];
#pragma unroll
  for (int j = 0; j < 7; j++) {
    const int g = lane + 32 * j;
    v4i v[4];
#pragma unroll
    for (int q = 0; q < 4; q++) v[q] = xr[g * 4 + q];
    int e;
    if (probe & 96) {  // the values as floats
      float f[32];
#pragma unroll
      for (int q = 0; q < 4; q++)
#pragma unroll
        for (int w = 0; w < 4; w++) {
          f[q * 8 + 2 * w] = __uint_as_float((uint32_t)v[q][w] << 16);
          f[q * 8 + 2 * w + 1] = __uint_as_float((uint32_t)v[q][w] & 0xffff0000u);
        }
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(f[i]));
      e = g1::cx::e8_fp4(amax);
      if (probe & 32) {  // the software conversion
        const float inv = ldexpf(1.f, 127 - e);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          uint32_t b = 0;
#pragma unroll
          for (int i = 0; i < 8; i++) b |= g1::cx::e2m1(f[q * 8 + i] * inv) << (4 * i);
          code[j][q] = (int)b;
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; q++) code[j][q] = fp4x8(f + q * 8, e);
      }
    } else {  // |x| of the bf16 pairs compared as 16-bit integers, the codes straight from bf16
      us2 m = {0, 0};
#pragma unroll
      for (int q = 0; q < 4; q++)
#pragma unroll
        for (int w = 0; w < 4; w++)
          m = __builtin_elementwise_max(m, __builtin_bit_cast(us2, (uint32_t)v[q][w] & 0x7fff7fffu));
      e = g1::cx::e8_fp4(__uint_as_float((uint32_t)(m.x > m.y ? m.x : m.y) << 16));
      const float sc = __uint_as_float((uint32_t)e << 23);
#pragma unroll
      for (int q = 0; q < 4; q++)
        code[j][q] = (int)__builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(__builtin_bit_cast(v8bf, v[q]), sc);
    }
    srec[wv][g] = (uint8_t)e;
  }
  if (lane < 4) *(uint64_t*)&srec[wv][224 + 8 * lane] = 0;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  const v4i rec = *(const v4i*)&srec[wv][16 * (lane & 15)];
  const size_t slot = (size_t)self * T + t, sstep = (size_t)NR * T;
  int sent = 0;  // bit d: the codes and scales are already on rank d
#pragma unroll 1
  for (int k = 0; k < TOPK; k++) {
    int dr, row, M;
    float w;
    uint8_t *cb, *xts;
    int2* dst;
    float* wt;
    if (probe & 16) {  // the pick's loads after the previous pick's remote stores
      asm volatile("" ::: "memory");
      const int2 d = pdst[t * TOPK + k];
      dr = __builtin_amdgcn_readfirstlane(d.x);
      row = __builtin_amdgcn_readfirstlane(d.y);
      w = pw[t * TOPK + k];
      const RankPtr p = rp[dr];
      cb = home ? p.X : p.XT, xts = p.XTS, dst = p.dst, wt = p.wt, M = p.M;
    } else {
      dr = __builtin_amdgcn_readlane(dl.x, k), row = __builtin_amdgcn_readlane(dl.y, k);
      w = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(wl), k));
      cb = (uint8_t*)rl64(lcb, dr), xts = (uint8_t*)rl64(lxts, dr), dst = (int2*)rl64(ldst, dr);
      wt = (float*)rl64(lwt, dr), M = __builtin_amdgcn_readlane(lM, dr);
    }
    if (!((sent >> dr) & 1)) {
      sent |= 1 << dr;
      if (!(probe & 4)) {
        const size_t cstep = home ? (size_t)M : sstep, cpos = home ? (size_t)row : slot;
#pragma unroll
        for (int j = 0; j < 7; j++)
          *(v4i*)(cb + ((size_t)((lane >> 3) + 4 * j) * cstep + cpos) * RB + (lane & 7) * 16) = code[j];
      }
      if (!(probe & 1) && lane < 16) *(v4i*)(xts + slot * 256 + 16 * lane) = rec;
    }
    if (lane == 0) {
      dst[row] = make_int2(self, t * TOPK + k);
      if (!(probe & 8)) wt[row] = w;
    }
  }
}
// qdisp2 with a block a token and a wave a 32-group chunk: lane l of wave j quantises group 32 j + l and stores its
// 16 code bytes, lanes 0 and 1 the chunk's 32 scale bytes of the record (bytes 224 .. 255 stay unwritten: nothing reads
// them), so each wave's chain of loads, conversion and stores is a seventh of a token's; wave 0 writes the slots and
// weights
__global__ void __launch_bounds__(224) qdisp3(const uint16_t* __restrict__ x, const int2* __restrict__ pdst,
                                               const float* __restrict__ pw, const RankPtr* __restrict__ rp, int T,
                                               int self, int home) {
  __shared__ __align__(16) uint8_t srec[7][32];
  const int lane = threadIdx.x & 31, j = threadIdx.x >> 5, t = blockIdx.x;
  const int2 dl = lane < TOPK ? pdst[t * TOPK + lane] : make_int2(0, 0);
  const float wl = lane < TOPK ? pw[t * TOPK + lane] : 0.f;
  const RankPtr* const rl = rp + (lane & (NR - 1));
  const uint64_t lcb = (uint64_t)(home ? rl->X : rl->XT), lxts = (uint64_t)rl->XTS, ldst = (uint64_t)rl->dst,
                 lwt = (uint64_t)rl->wt;
  const int lM = rl->M;
  const v4i* const xr = (const v4i*)(x + (size_t)t * H) + (lane + 32 * j) * 4;
  v4i v[4];
#pragma unroll
  for (int q = 0; q < 4; q++) v[q] = xr[q];
  us2 m = {0, 0};
#pragma unroll
  for (int q = 0; q < 4; q++)
#pragma unroll
    for (int w = 0; w < 4; w++) m = __builtin_elementwise_max(m, __builtin_bit_cast(us2, (uint32_t)v[q][w] & 0x7fff7fffu));
  const int e = g1::cx::e8_fp4(__uint_as_float((uint32_t)(m.x > m.y ? m.x : m.y) << 16));
  const float sc = __uint_as_float((uint32_t)e << 23);
  v4i code;
#pragma unroll
  for (int q = 0; q < 4; q++) code[q] = (int)__builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(__builtin_bit_cast(v8bf, v[q]), sc);
  srec[j][lane] = (uint8_t)e;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  const v4i rec = *(const v4i*)&srec[j][16 * (lane & 1)];
  const size_t slot = (size_t)self * T + t, sstep = (size_t)NR * T;
  int sent = 0;  // bit d: this chunk is already on rank d
#pragma unroll 1
  for (int k = 0; k < TOPK; k++) {
    const int dr = __builtin_amdgcn_readlane(dl.x, k), row = __builtin_amdgcn_readlane(dl.y, k);
    const float w = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(wl), k));
    uint8_t *const cb = (uint8_t*)rl64(lcb, dr), *const xts = (uint8_t*)rl64(lxts, dr);
    int2* const dst = (int2*)rl64(ldst, dr);
    float* const wt = (float*)rl64(lwt, dr);
    const int M = __builtin_amdgcn_readlane(lM, dr);
    if (!((sent >> dr) & 1)) {
      sent |= 1 << dr;
      const size_t cstep = home ? (size_t)M : sstep, cpos = home ? (size_t)row : slot;
      *(v4i*)(cb + ((size_t)((lane >> 3) + 4 * j) * cstep + cpos) * RB + (lane & 7) * 16) = code;
      if (lane < 2) *(v4i*)(xts + slot * 256 + 32 * j + 16 * lane) = rec;
    }
    if (j == 0 && lane == 0) {
      dst[row] = make_int2(self, t * TOPK + k);
      wt[row] = w;
    }
  }
}
// CX_DEDUP, after djoin: row m's scales from its token's record (XTS [4T][256]) into XS [H/256][M][8]; one thread a
// row, so each store instruction writes 32 consecutive rows' 8 bytes (256 contiguous bytes)
__global__ void __launch_bounds__(256) xsx(const uint8_t* __restrict__ xts, const int* __restrict__ xrow,
                                           uint8_t* __restrict__ xs, int M) {
  const int m = blockIdx.x * 256 + threadIdx.x;
  if (m >= M) return;
  const v4i* const src = (const v4i*)(xts + (size_t)xrow[m] * 256);
  v4i r[NS1 / 2];
#pragma unroll
  for (int i = 0; i < NS1 / 2; i++) r[i] = src[i];
#pragma unroll
  for (int s = 0; s < NS1; s++) {
    const v4i v = r[s / 2];
    const uint64_t w = (s & 1) ? ((uint64_t)(uint32_t)v[3] << 32) | (uint32_t)v[2]
                               : ((uint64_t)(uint32_t)v[1] << 32) | (uint32_t)v[0];
    *(uint64_t*)(xs + ((size_t)s * M + m) * 8) = w;
  }
}
// CX_GPLAN (version A1, the plan on the GPUs): qdisp2 as with CX_DEDUP=1 but without a host plan. A pick's rank is its
// expert id / NE (pe: the router's ids, 0 .. NR NE - 1); the codes and the scale record go once a (token, rank) to
// slot self T + t there. No row is known here: each pick takes its place among this rank's picks of its expert from
// an L2 atomic on scnt (an expert's counter every 128 B; djoing sends the counts and clears them), and that rank's
// xsxp makes the row from it. The token's routing record goes to slot self T + t of every rank's RT (64 B: picks 0-3 |
// picks 4-5, -1, -1 | weights 0-3 | weights 4-5, 0, 0; a pick is its expert id << 20 | its place). XTM (CX_XTM): XT
// token-major, so the codes and the scale record of a (token, rank) are one contiguous row and each of the 7 code
// stores writes 512 consecutive bytes (instead of 28 128-B pieces 4T 128 bytes apart and a record in XTS).
// LOC (CX_DPPROBE=3, wrong results): every store goes to this rank's own buffers instead (the same stores, no link).
template <bool XTM, bool LOC = false>
__global__ void __launch_bounds__(64) qdispg(const uint16_t* __restrict__ x, const int* __restrict__ pe,
                                              const float* __restrict__ pw, const RankPtr* __restrict__ rp,
                                              uint8_t* const* __restrict__ rtp, int* __restrict__ scnt, int T,
                                              int self) {
  __shared__ __align__(16) uint8_t srec[2][256];
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, t = blockIdx.x * 2 + wv;
  if (t >= T) return;
  // every load before the first remote store (see qdisp2); lane & (NR - 1) holds that rank's targets
  const int el = lane < TOPK ? pe[t * TOPK + lane] : 0;
  const float wl = lane < TOPK ? pw[t * TOPK + lane] : 0.f;
  const int pl = lane < TOPK ? atomicAdd(scnt + el * 32, 1) : 0;  // used last, so its latency hides
  const RankPtr* const rl = rp + (LOC ? self : lane & (NR - 1));
  const uint64_t lcb = (uint64_t)rl->XT, lxts = (uint64_t)rl->XTS;
  uint8_t* const lrt = rtp[LOC ? self : lane & (NR - 1)];
  const v4i* const xr = (const v4i*)(x + (size_t)t * H);
  v4i code[7];
#pragma unroll
  for (int j = 0; j < 7; j++) {
    const int g = lane + 32 * j;
    v4i v[4];
#pragma unroll
    for (int q = 0; q < 4; q++) v[q] = xr[g * 4 + q];
    us2 m = {0, 0};
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
      for (int w = 0; w < 4; w++)
        m = __builtin_elementwise_max(m, __builtin_bit_cast(us2, (uint32_t)v[q][w] & 0x7fff7fffu));
    const int e = g1::cx::e8_fp4(__uint_as_float((uint32_t)(m.x > m.y ? m.x : m.y) << 16));
    const float sc = __uint_as_float((uint32_t)e << 23);
#pragma unroll
    for (int q = 0; q < 4; q++)
      code[j][q] = (int)__builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(__builtin_bit_cast(v8bf, v[q]), sc);
    srec[wv][g] = (uint8_t)e;
  }
  if (lane < 4) *(uint64_t*)&srec[wv][224 + 8 * lane] = 0;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  const v4i rec = *(const v4i*)&srec[wv][16 * (lane & 15)];
  const size_t slot = (size_t)self * T + t, sstep = (size_t)NR * T;
  int sent = 0;  // bit d: the codes and scales are already on rank d
#pragma unroll 1
  for (int k = 0; k < TOPK; k++) {
    const int dr = __builtin_amdgcn_readlane(el, k) / NE;
    if ((sent >> dr) & 1) continue;
    sent |= 1 << dr;
    uint8_t* const cb = (uint8_t*)rl64(lcb, dr);
    if constexpr (XTM) {
      uint8_t* const row = cb + slot * XTP;
#pragma unroll
      for (int j = 0; j < 7; j++) *(v4i*)(row + 512 * j + 16 * lane) = code[j];
      if (lane < 16) *(v4i*)(row + XROW + 16 * lane) = rec;
    } else {
      uint8_t* const xts = (uint8_t*)rl64(lxts, dr);
#pragma unroll
      for (int j = 0; j < 7; j++)
        *(v4i*)(cb + ((size_t)((lane >> 3) + 4 * j) * sstep + slot) * RB + (lane & 7) * 16) = code[j];
      if (lane < 16) *(v4i*)(xts + slot * 256 + 16 * lane) = rec;
    }
  }
  int id[TOPK], wb[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    id[k] = (__builtin_amdgcn_readlane(el, k) << 20) | __builtin_amdgcn_readlane(pl, k);
    wb[k] = __builtin_amdgcn_readlane(__float_as_int(wl), k);
  }
  if (lane < 16) {  // lane l: 16-B chunk l / 4 of the routing record, to rank l % 4 (whose pointers it holds)
    const int c = lane >> 2;
    const v4i v = c == 0 ? v4i{id[0], id[1], id[2], id[3]}
                : c == 1 ? v4i{id[4], id[5], -1, -1}
                : c == 2 ? v4i{wb[0], wb[1], wb[2], wb[3]}
                         : v4i{wb[4], wb[5], 0, 0};
    *(v4i*)(lrt + slot * 64 + c * 16) = v;
  }
}
// a WG barrier for LDS only: this wave's LDS accesses done, then s_barrier. Unlike __syncthreads it does not wait
// for the wave's global stores (a remote store's acknowledgement takes microseconds).
__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}
// inclusive scan of x over the 32 lanes of a wave: DPP row shifts inside each 16-lane row, then lane 15's sum into
// the upper row
__device__ __forceinline__ int wscan(int x) {
  x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xf, 0xf, false);  // row_shr:1
  x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xf, 0xf, false);  // row_shr:2
  x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xf, 0xf, false);  // row_shr:4
  x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xf, 0xf, false);  // row_shr:8
  const int r15 = __builtin_amdgcn_readlane(x, 15);
  return (threadIdx.x & 31) >= 16 ? x + r15 : x;
}
// CX_GPLAN, after qdispg: this rank's routing plan and xsx's work, in two kernels (xsxp; xsxg, whose first XU_NWG WGs
// make the part only GEMM2 reads). The layout is the host plan's (rows grouped by expert, 32-row
// padding + 256 rows of slack each; GEMM1's tiles of each kind; GEMM2's units as build_units makes them except for
// each expert's XCD: by its place in the count order, descending with ties by expert id, dealt back and forth
// 0 .. 7, 7 .. 0, ... instead of greedily). The row of a pick of source s on expert e is row0[e] + off[s][e] + its
// place (qdispg), off[s][e] the picks of e from sources before s (H). The order of the rows inside an expert changes
// no output: every row goes through both GEMMs on its own, and the combine sums a token's picks in pick order.
// xsxp, with join (CX_GXJ=1, the default) djoing's work too: WG 0 sends this rank's counts as djoing does, and wave 0
// of every WG waits for the words of H it reads. Wave 0 lays the rows out from H (3 experts a lane, one wave scan);
// after a WG barrier (LDS only) wave 0 of WG 0 writes the counts and GEMM1's tiles, and waves 1 .. 31 take GX_RPW
// routing records at a time: a pick of this rank writes its row's xrow / dst / wt. xsxg then copies the scales into
// XS, and its first XU_NWG WGs make the rest of the plan (xsxu_wg).
struct GX {
  const uint64_t* H;  // [NR][NE]: {source s's picks of each of this rank's experts, epoch} (djoing / join)
  int join;
  uint32_t epoch;
  int* scnt;          // join: this rank's pick counts of each expert (qdispg)
  uint64_t* hd[NR];   // join: each rank's H
  unsigned int* err;  // join: 2 after a wait longer than 2 s
  const v4i* rt;      // [4T][4]: routing records (see qdispg)
  int T, self;
  int* xrow;
  int2* dst;
  float* wt;
  int* prow;    // [4T * 6]: row of each pick on this rank (for the checks; other ranks' picks not written), or nullptr
  int4* t1[4];  // GEMM1 tiles of each kind (main, 32-, 64-, 128-token)
  int* nt1;     // [4]: their counts
  int* cnt;     // [NE] rows of each expert
  int* row0;    // [NE] its first row
  int* mused;   // rows of the layout
  long long* clk;  // CX_GPCLK: wall clock (100 MHz) of WG 0's steps [0, 8), each WG's start and end [8 + 2 b], else
                   // nullptr
  int rpw;         // routing records a wave takes at a time, 1 .. GX_RPW (a lane a pick)
};
constexpr int GX_RW = 31;   // xsxp: the waves of a WG that take routing records (1 .. 31)
constexpr int GX_RPW = 32 / TOPK;
constexpr int GX_PER = 64;  // xsxu_wg: at most GEMM2's WGs on an XCD (256 or 512 WGs: one or two a CU)
__global__ void __launch_bounds__(1024) xsxp(GX p) {
  __shared__ int row0[NE], off[NR][NE], cnt[NE];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const bool ck = p.clk && blockIdx.x == 0 && lane == 0;  // CX_GPCLK stamps kept in registers until the end
  long long k0 = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0;
  if (p.clk) k0 = wall_clock64();
  if (p.join && blockIdx.x == 0 && tid < NR * NE) {  // as djoing: {count, epoch} of expert tid to its rank's H
    const int d = tid / NE, v = p.scnt[tid * 32];
    p.scnt[tid * 32] = 0;
    uint64_t* const h = d == 0 ? p.hd[0] : d == 1 ? p.hd[1] : d == 2 ? p.hd[2] : p.hd[3];
    __hip_atomic_store(h + p.self * NE + tid - d * NE, (uint64_t)p.epoch << 32 | (uint32_t)v, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
  }
  int c[3], r0[3];  // wave 0, lane l: experts 3 l .. 3 l + 2
  if (wave == 0) {
    uint64_t hw[3][NR];
#pragma unroll
    for (int j = 0; j < 3; j++)
#pragma unroll
      for (int s = 0; s < NR; s++)
        hw[j][s] = __hip_atomic_load(p.H + s * NE + 3 * lane + j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (p.join) {  // until every word read carries this layer's epoch (2 s at most, then *err = 2)
      const uint64_t t0 = wall_clock64();
      for (;;) {
        bool ok = true;
#pragma unroll
        for (int j = 0; j < 3; j++)
#pragma unroll
          for (int s = 0; s < NR; s++) ok = ok && (uint32_t)(hw[j][s] >> 32) >= p.epoch;
        if (__builtin_amdgcn_ballot_w32(!ok) == 0) break;
        if (wall_clock64() - t0 > 200000000ull) {
          if (lane == 0) __hip_atomic_store(p.err, 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          break;
        }
        __builtin_amdgcn_s_sleep(1);
#pragma unroll
        for (int j = 0; j < 3; j++)
#pragma unroll
          for (int s = 0; s < NR; s++)
            if ((uint32_t)(hw[j][s] >> 32) < p.epoch)
              hw[j][s] = __hip_atomic_load(p.H + s * NE + 3 * lane + j, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      }
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    int ls = 0;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      const int e = 3 * lane + j;
      c[j] = 0;
#pragma unroll
      for (int s = 0; s < NR; s++) {
        off[s][e] = c[j];
        c[j] += (int)(uint32_t)hw[j][s];
      }
      cnt[e] = c[j];
      ls += (c[j] + 31) / 32 * 32 + 256;
    }
    int r = wscan(ls) - ls;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      r0[j] = r;
      row0[3 * lane + j] = r;
      r += (c[j] + 31) / 32 * 32 + 256;
    }
    if (ck) k1 = wall_clock64();
  }
  lds_barrier();
  if (ck) k2 = wall_clock64();
  if (wave == 0) {
    if (blockIdx.x == 0) {  // the counts, GEMM1's tiles as the host plan: full main tiles, a rest above 128 rows as
                            // one partial main tile, else one tail tile of the narrowest kind that holds it
      int kd[3], lm = 0, l1 = 0, l2 = 0, l3 = 0;
#pragma unroll
      for (int j = 0; j < 3; j++) {
        const int rest = c[j] % 256;
        kd[j] = rest == 0 || rest > 128 ? 0 : rest <= 32 ? 1 : rest <= 64 ? 2 : 3;
        lm += c[j] / 256 + (rest > 128);
        l1 += kd[j] == 1;
        l2 += kd[j] == 2;
        l3 += kd[j] == 3;
      }
      const int im = wscan(lm), i1 = wscan(l1), i2 = wscan(l2), i3 = wscan(l3);
      int om = im - lm, o1 = i1 - l1, o2 = i2 - l2, o3 = i3 - l3;
      if (lane == 31) {
        p.nt1[0] = im;
        p.nt1[1] = i1;
        p.nt1[2] = i2;
        p.nt1[3] = i3;
        *p.mused = r0[2] + (c[2] + 31) / 32 * 32 + 256;
      }
#pragma unroll
      for (int j = 0; j < 3; j++) {
        const int e = 3 * lane + j;
        int q = 0;
        for (; c[j] - q >= 256; q += 256) p.t1[0][om++] = make_int4(e, r0[j] + q, 256, 0);
        if (c[j] - q > 128) {
          p.t1[0][om++] = make_int4(e, r0[j] + q, c[j] - q, 0);
          q = c[j];
        }
        const int4 tl = make_int4(e, r0[j] + q, c[j] - q, 0);
        if (kd[j] == 1) p.t1[1][o1++] = tl;
        if (kd[j] == 2) p.t1[2][o2++] = tl;
        if (kd[j] == 3) p.t1[3][o3++] = tl;
        p.cnt[e] = c[j];
        p.row0[e] = r0[j];
      }
    }
    if (ck) k3 = wall_clock64();
  } else {  // p.rpw consecutive records a wave at a time, lane l: pick l % TOPK of record l / TOPK
    const int rw = wave - 1, nrec = NR * p.T, sub = lane / TOPK, k = lane - sub * TOPK, rpw = p.rpw;
    for (int i0 = (blockIdx.x * GX_RW + rw) * rpw; i0 < nrec; i0 += gridDim.x * GX_RW * rpw) {
      const int i = i0 + sub;
      if (sub >= rpw || i >= nrec) continue;
      const int* const rec = (const int*)(p.rt + (size_t)i * 4);
      const int pk = rec[k];
      const float w = __int_as_float(rec[8 + k]);
      const int s = i / p.T, t = i - s * p.T, e = (pk >> 20) - p.self * NE, pl = pk & 0xfffff;
      if (pk >= 0 && (unsigned)e < (unsigned)NE && pl < (s + 1 < NR ? off[s + 1][e] : cnt[e]) - off[s][e]) {
        const int row = row0[e] + off[s][e] + pl;
        p.xrow[row] = i;
        p.dst[row] = make_int2(s, t * TOPK + k);
        p.wt[row] = w;
        if (p.prow) p.prow[(size_t)i * TOPK + k] = row;
      }
    }
    if (ck) k4 = wall_clock64();
  }
  if (p.clk) {  // [8 + 2 b]: start; [9 + 2 b]: end of the slowest wave. WG 0: [1] rows laid out, [2] barrier,
                // [3] tiles (wave 0), [4] the records of wave 1
    if (ck && wave == 0) {
      p.clk[1] = k1;
      p.clk[2] = k2;
      p.clk[3] = k3;
    }
    if (ck && wave == 1) p.clk[4] = k4;
    __syncthreads();
    if (tid == 0) {
      p.clk[8 + 2 * blockIdx.x] = k0;
      p.clk[9 + 2 * blockIdx.x] = wall_clock64();
    }
  }
}
// CX_GPLAN, WGs 0 .. XU_NWG - 1 of xsxg (only GEMM2 reads their output): the rest of the plan from xsxp's counts and
// first rows. In each WG: each expert's place in the count order and its XCD (a thread an expert), the place of its
// units there and each GEMM2 WG's first unit (wave 0, wave scans; WG 0 writes uofs); then WG b writes the units of
// experts b, b + nu, ... (a thread half an expert's weight tiles of every tl-th token tile, tl = XG_NT / (2 NE / nu)).
struct XU {
  const int* cnt;
  const int* row0;
  int4* units;
  int* uofs;
  int TR, nwg;
  int nu;  // xsxg's WGs that write the units: 1, 2, 4 or 8 (XU_NWG)
};
constexpr int XG_NT = 256;     // xsxg's WG
constexpr int XU_NWT = N2 / 256;  // GEMM2's weight tiles (WR = 256)
constexpr int XU_NWG = 8;
static_assert(NE % XU_NWG == 0 && XG_NT >= 2 * NE, "xsxu_wg");
__device__ __forceinline__ void xsxu_wg(const XU& u) {
  __shared__ __attribute__((aligned(16))) int key[NE];
  __shared__ int cnt[NE], row0[NE], xcd[NE], base[NE], woff[8 * GX_PER];
  const int tid = threadIdx.x, lane = tid & 31, nwt = XU_NWT, TR = u.TR, nwg = u.nwg, per = nwg / 8;
  if (tid < NE) {
    const int c = u.cnt[tid];
    cnt[tid] = c;
    key[tid] = c * 128 + 127 - tid;  // descending counts, ties by expert id
    row0[tid] = u.row0[tid];
  }
  lds_barrier();
  if (tid < NE) {
    const int ke = key[tid];
    int n = 0;
#pragma unroll
    for (int f = 0; f < NE / 4; f++) {
      const int4 k4 = ((const int4*)key)[f];
      n += (k4.x > ke) + (k4.y > ke) + (k4.z > ke) + (k4.w > ke);
    }
    xcd[tid] = cnt[tid] == 0 ? -1 : (n / 8) % 2 ? 7 - n % 8 : n % 8;
  }
  lds_barrier();
  if (tid < 32) {  // lane l: experts 3 l .. 3 l + 2
    int c[3], x[3], nu[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      const int e = 3 * lane + j;
      c[j] = cnt[e];
      x[j] = xcd[e];
      nu[j] = x[j] < 0 ? 0 : (c[j] + TR - 1) / TR * nwt;
    }
    // XCD q's units in order (expert, weight tile, token tile): the ones before each of its experts, their count
    int bs[3] = {0, 0, 0}, nkl = 0;
#pragma unroll
    for (int q = 0; q < 8; q++) {
      int lu = 0;
#pragma unroll
      for (int j = 0; j < 3; j++) lu += x[j] == q ? nu[j] : 0;
      const int inc = wscan(lu);
      int b = inc - lu;
#pragma unroll
      for (int j = 0; j < 3; j++)
        if (x[j] == q) {
          bs[j] = b;
          b += nu[j];
        }
      const int tq = __builtin_amdgcn_readlane(inc, 31);
      if (lane == q) nkl = tq;
    }
#pragma unroll
    for (int j = 0; j < 3; j++) base[3 * lane + j] = bs[j];
    // WG b = q + 8 i runs units i, i + per, ... of XCD q; lane l: WGs 8 i .. 8 i + 7 for i = l + 32 h, h < per / 32
    const bool w0g = blockIdx.x == 0;
    int wtot = 0;
    for (int h = 0; h < per / 32; h++) {
      const int i = lane + 32 * h;
      int wc[8], lw = 0;
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const int nk = __builtin_amdgcn_readlane(nkl, q);
        lw += wc[q] = nk > i ? (nk - i + per - 1) / per : 0;
      }
      const int wi = wscan(lw);
      int wo = wtot + wi - lw;
#pragma unroll
      for (int q = 0; q < 8; q++) {
        woff[8 * i + q] = wo;
        if (w0g) u.uofs[8 * i + q] = wo;
        wo += wc[q];
      }
      wtot += __builtin_amdgcn_readlane(wi, 31);
    }
    if (w0g && lane == 31) u.uofs[nwg] = wtot;
  }
  lds_barrier();
  static_assert(XU_NWT % 2 == 0, "xsxu_wg: half an expert's weight tiles a thread");
  const int epw = NE / u.nu, tl = XG_NT / (2 * epw);
  if (tid >= 2 * epw * tl) return;
  const int e = blockIdx.x + u.nu * (tid / (2 * tl)), xe = xcd[e];  // weight tiles w0 .. w0 + nwt / 2 - 1
  if (xe < 0) return;
  const int ce = cnt[e], nt = (ce + TR - 1) / TR, n32 = (ce + 31) / 32, re = row0[e], be = base[e];
  const int w0 = (tid / tl) & 1 ? nwt / 2 : 0;
  for (int t = tid % tl; t < nt; t += tl) {
    const int a0 = min(ce, 32 * (n32 * t / nt)), a1 = min(ce, 32 * (n32 * (t + 1) / nt));
#pragma unroll
    for (int i = 0; i < nwt / 2; i++) {
      const int w = w0 + i, k = be + w * nt + t;
      u.units[woff[xe + 8 * (k % per)] + k / per] = make_int4(e, re + a0, a1 - a0, w);
    }
  }
}
// CX_GPLAN, after xsxp: WGs 0 .. u.nu - 1 the rest of the plan (xsxu_wg), the others xsx over the rows of the GPU
// plan's layout (*mused of them; the grid a bound). A thread a row, so each stage's stores are consecutive (xsxp's
// waves a record would scatter them 8 bytes at a time). XTM: xts is XT + XROW, a slot's record at the end of its row.
template <bool XTM>
__global__ void __launch_bounds__(XG_NT) xsxg(const uint8_t* __restrict__ xts, const int* __restrict__ xrow,
                                              uint8_t* __restrict__ xs, int M, const int* __restrict__ mused, XU u) {
  if (blockIdx.x < u.nu) {
    xsxu_wg(u);
    return;
  }
  const int m = (blockIdx.x - u.nu) * XG_NT + threadIdx.x;
  if (m >= *mused) return;
  const v4i* const src = (const v4i*)(xts + (size_t)xrow[m] * (XTM ? XTP : 256));
  v4i r[NS1 / 2];
#pragma unroll
  for (int i = 0; i < NS1 / 2; i++) r[i] = src[i];
#pragma unroll
  for (int s = 0; s < NS1; s++) {
    const v4i v = r[s / 2];
    const uint64_t w = (s & 1) ? ((uint64_t)(uint32_t)v[3] << 32) | (uint32_t)v[2]
                               : ((uint64_t)(uint32_t)v[1] << 32) | (uint32_t)v[0];
    *(uint64_t*)(xs + ((size_t)s * M + m) * 8) = w;
  }
}
// CX_G1FLAG: the GEMM1 fork / join by device flags instead of events. sigk: *f = v (release, agent scope)
__global__ void sigk(uint32_t* f, uint32_t v) {
  __hip_atomic_store(f, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
// waitk: until f[0 .. n-1] all reached v (relaxed polls, then one acquire fence; gives up after 2 s with *err = 3)
__global__ void waitk(const uint32_t* f, int n, uint32_t v, unsigned int* err) {
  const uint64_t t0 = wall_clock64();
  for (int i = 0; i < n; i++)
    while ((int)(__hip_atomic_load(f + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - v) < 0) {
      if (wall_clock64() - t0 > 200000000ull) {
        __hip_atomic_store(err, 3u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        return;
      }
      __builtin_amdgcn_s_sleep(1);
    }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}
// CX_LCLK=1 (probe): the wall clock (100 MHz) once the work before it on this stream is done
__global__ void lstamp(long long* p) { *p = (long long)wall_clock64(); }
// after the qdisp before it on this stream: thread h < 4 stores epoch into slot self of rank h's dispatch flags, then
// thread 0 waits until all 4 slots of this rank's flags reached epoch (relaxed polls, one acquire fence; a wait
// longer than 2 s gives up and sets *err to 2, so it can never hang the GPU)
__global__ void djoin(uint32_t epoch, int self, uint32_t* f0, uint32_t* f1, uint32_t* f2, uint32_t* f3,
                      const uint32_t* mine, unsigned int* err) {
  if (threadIdx.x < NR) {
    uint32_t* const f = threadIdx.x == 0 ? f0 : threadIdx.x == 1 ? f1 : threadIdx.x == 2 ? f2 : f3;
    __hip_atomic_store(f + self, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  if (threadIdx.x == 0) {
    const uint64_t t0 = wall_clock64();
    for (;;) {
      uint32_t m = ~0u;
#pragma unroll
      for (int h = 0; h < NR; h++) m = min(m, __hip_atomic_load(mine + h, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
      if (m >= epoch) break;
      if (wall_clock64() - t0 > 200000000ull) {
        __hip_atomic_store(err, 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        break;
      }
      __builtin_amdgcn_s_sleep(1);
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  }
}
// CX_GPLAN: the dispatch barrier, carrying this rank's pick counts of each rank's experts (scnt, from the qdispg
// before it). Thread i stores {count, epoch} of expert i into row self of that expert's rank's H (h0 .. h3, fine
// grained) as one 8-byte word and clears the count for the next layer, then waits until word i of this rank's H
// carries epoch (relaxed polls; a wait longer than 2 s gives up and sets *err to 2). The qdispg before it finished
// all its stores, so a word with this epoch from rank s also means rank s's codes, scales and routing records are
// here.
__global__ void __launch_bounds__(NR * NE) djoing(uint32_t epoch, int self, int* __restrict__ scnt, uint64_t* h0,
                                                  uint64_t* h1, uint64_t* h2, uint64_t* h3, const uint64_t* mine,
                                                  unsigned int* err) {
  const int i = threadIdx.x, d = i / NE;
  const int v = scnt[i * 32];
  scnt[i * 32] = 0;
  uint64_t* const h = d == 0 ? h0 : d == 1 ? h1 : d == 2 ? h2 : h3;
  __hip_atomic_store(h + self * NE + i - d * NE, (uint64_t)epoch << 32 | (uint32_t)v, __ATOMIC_RELAXED,
                     __HIP_MEMORY_SCOPE_SYSTEM);
  const uint64_t t0 = wall_clock64();
  while ((uint32_t)(__hip_atomic_load(mine + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) >> 32) < epoch) {
    if (wall_clock64() - t0 > 200000000ull) {
      __hip_atomic_store(err, 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      break;
    }
    __builtin_amdgcn_s_sleep(1);
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

struct LR {
  std::vector<int> cnt, row0;
  std::vector<int4> t1[4];  // GEMM1 tiles: main, 32-, 64-, 128-token tails
  std::vector<int4> units;  // GEMM2
  std::vector<int> uofs;
  std::vector<int2> dst, src;  // of each row: (source rank, slot), (source rank, token)
  int M = 0, real = 0;
  uint16_t *x = nullptr, *Y = nullptr, *R = nullptr, *R1 = nullptr, *out = nullptr, *out0 = nullptr;
  float *dpw = nullptr, *dwt = nullptr;
  int2 *dpdst = nullptr, *ddst = nullptr;
  RankPtr* drp = nullptr;
  uint8_t *W1 = nullptr, *W1S = nullptr, *X = nullptr, *XS = nullptr, *Hq = nullptr, *HS = nullptr;
  uint8_t *W2 = nullptr, *W2S = nullptr, *stg = nullptr;
  int4* dT1[4] = {};
  long long* dclk[4] = {};  // CX_G1CLK: the clock records of tail kind k's WGs (4 each)
  int4* dU = nullptr;
  int* dUofs = nullptr;
  uint32_t *flg = nullptr, *dflg = nullptr;  // fine grained: slot h = the last epoch rank h's GEMM2 / dispatch finished
  uint32_t* gflg = nullptr;                   // CX_G1BAR: the same for GEMM1
  uint32_t* g1f = nullptr;  // CX_G1FLAG, fine grained: [0] GEMM1 may start, [1 + k] tail kernel k done (call g1n)
  uint32_t g1n = 0;
  unsigned long long* dBad = nullptr;
  unsigned long long* dcts = nullptr;  // CX_CTS: combine6s's clocks of its last call (4 a block)
  long long* lclk = nullptr;           // CX_LCLK: 8 stamps a timed layer (64 layers)
  hipStream_t s[5];  // s[4]: the dispatch under CX_OVLPROBE
  hipStream_t sA = nullptr, sB = nullptr;  // CX_G12PROBE: GEMM1's and GEMM2's CUs
  hipEvent_t evF, ev3[3], done, evD, evA, evB, evS;
  g1::G1Args g1a{}, g1g{};  // g1g: CX_DEDUP, the codes from XT (or X) through xrow (or hrow)
  G2Args ga{}, ga1{};  // ga1: GEMM2 into every rank's R1 (odd epochs)
  std::vector<int> xrow;  // CX_DEDUP: XT slot of each row (padding rows: 0)
  std::vector<int> hrow;  // CX_DEDUP=2: home row of each row (padding rows: 0)
  uint8_t *XT = nullptr, *XTS = nullptr;
  int *dxrow = nullptr, *dhrow = nullptr;
  int* dsched = nullptr;  // CX_G1ORD: the merged GEMM1's WG order (g1four's sched)
  // CX_GPLAN: the router's expert ids of this rank's picks, the routing records sent here and their pointers on
  // every rank, this rank's pick counts (qdispg's places) and the counts sent here and their pointers, and xsxp's
  // outputs besides the rows' (see GX)
  int* dpe = nullptr;
  uint8_t* RT = nullptr;
  uint8_t** drtp = nullptr;
  int* scnt = nullptr;
  uint64_t* Hc = nullptr;
  int *dcnt = nullptr, *drow0 = nullptr, *dnt1 = nullptr, *dmused = nullptr, *dprow = nullptr;
  int bt1[4] = {};  // CX_GPLAN: the tile lists' bounds (the GEMM1 grids)
  int Mh = 0;       // CX_GPLAN: the host plan's rows (M is the bound)
  long long* dgclk = nullptr;  // CX_GPCLK: xsxp's clocks of the last run (see GX)
};

int main(int argc, char** argv) {
  const int T = argc > 1 ? atoi(argv[1]) : 512;  // tokens a rank
  int ndev = 0;
  CK(hipGetDeviceCount(&ndev));
  if (ndev < NR) {
    printf("need %d GPUs, have %d\n", NR, ndev);
    return 1;
  }
  for (int g = 0; g < NR; g++) {
    CK(hipSetDevice(g));
    for (int h = 0; h < NR; h++) {
      if (h == g) continue;
      int can = 0;
      CK(hipDeviceCanAccessPeer(&can, g, h));
      if (!can) {
        printf("no peer access %d -> %d\n", g, h);
        return 1;
      }
      const hipError_t e = hipDeviceEnablePeerAccess(h, 0);
      if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e);
      (void)hipGetLastError();
    }
  }
  constexpr long long P77 = 32 | 4096 | 524288 | 2097152 | 67108864 | 1073741824 | 2147483648LL;
  constexpr long long TSW = 4096 | 67108864 | 1073741824 | 2147483648LL;
  constexpr long long GAT = 4294967296LL;  // GEMM1 reads the codes from XT through xrow
  // CX_DEDUP (default 2): a token's codes go once to each rank with one of its picks, into its home row there (1: into
  // slot self T + t of that rank's XT); 0: once to every pick's row
  // CX_GPLAN=1 (version A1, the default): the routing plan on the GPUs (qdispg, xsxp, xsxg; CX_DEDUP=1, GEMM1's grids
  // sized by bounds); the host plan below is only the checks' reference. CX_GPLAN=0: the host plan drives the layer
  const bool gpl = getenv("CX_GPLAN") ? atoi(getenv("CX_GPLAN")) != 0 : true;
  const int dmode = gpl ? 1 : getenv("CX_DEDUP") ? atoi(getenv("CX_DEDUP")) : 2;
  const bool dedup = dmode != 0, home = dmode == 2;
  // CX_XTM=1 (the default with CX_GPLAN): XT token-major [4T][XTP] (qdispg<true>, xsxg<true>, GEMM1's G1Args::xp).
  // CX_XTM=0: XT in K-blocked planes and the scale records in XTS
  const bool xtm = getenv("CX_XTM") ? atoi(getenv("CX_XTM")) != 0 : gpl;
  if (xtm && !gpl) {
    printf("ABORT: CX_XTM needs CX_GPLAN\n");
    return 1;
  }
  if (xtm) printf("CX_XTM: XT token-major, a slot's codes and scale record one %d-B row\n", XTP);
  // CX_RUC=1: the receive buffers R / R1 (every rank's GEMM2 epilogue writes them, combine reads them) uncached
  // (hipDeviceMallocUncached, as mori's symmetric heap) instead of hipMalloc's coarse-grained memory
  const bool ruc = getenv("CX_RUC") && atoi(getenv("CX_RUC")) != 0;
  if (ruc) printf("CX_RUC: R and R1 uncached\n");
  // CX_RFLAT=1: GEMM2 sends each 8-row chunk with one scatter store over a single view of the four receive buffers
  // (cx_gemm2.hip P & 2097152) instead of one store per destination rank present; CX_RFLAT=2: and two y tiles
  // (P & 67108864, pvars_dbuf: one ring stage fewer)
  const int rflat = getenv("CX_RFLAT") ? atoi(getenv("CX_RFLAT")) : 0;
  const bool flat = rflat != 0, dbuf = rflat == 2;
  // CX_KST=n: GEMM2 WG b sends a unit's TDM y stores at k-step (b / 8) % n of the next unit (cx_gemm2.hip G2Args::kst).
  // Default 2 where GEMM2 takes config 1 (at most 48 rows an expert) and no other variable picks its build. C1, 3
  // rounds at 512: layer 314.1-314.9 us against 318.1-324.9, stage 2 122.2-123.4 against 131.8-133.0 (run 1114_173648)
  const bool kst1 = T / 16 <= 48 && !getenv("CX_G2ER") && !getenv("CX_RFLAT") && !getenv("CX_DSER") &&
                    !getenv("CX_PCFG") && !getenv("CX_YMODE");
  const int kst = getenv("CX_KST") ? atoi(getenv("CX_KST")) : kst1 ? 2 : 0;
  constexpr long long BND = 34359738368LL;  // g1k: the token tile count from G1Args::ntl
  // CX_G1ORD (with CX_G1ONE): the merged GEMM1's WG order. 0: main token tiles, then the 32-, 64-, 128-token tails;
  // 1: the tails first; 2 (default): one WG of each kind in turn while it has any
  const int g1ord = getenv("CX_G1ORD") ? atoi(getenv("CX_G1ORD")) : 2;
  const int dprobe = getenv("CX_DPROBE") ? atoi(getenv("CX_DPROBE")) : 0;
  // CX_SALTROT=k (probe): GPU d gets the data (x and weights) that GPU (d + k) % 4 gets by default
  const int srot = getenv("CX_SALTROT") ? atoi(getenv("CX_SALTROT")) : 0;
  auto sal = [&](int d) { return (uint32_t)(16 * ((d + srot) % NR)); };
  const g1::Var g1m = gpl ? g1::mkvar<8, 4, 4, 8, 4, P77 | GAT | BND>(
                                "w8 256x256 ns4 async-burst kb all-late cvt8 hblk swz gather bound")
                      : dedup ? g1::mkvar<8, 4, 4, 8, 4, P77 | GAT>("w8 256x256 ns4 async-burst kb all-late cvt8 hblk swz gather")
                              : g1::mkvar<8, 4, 4, 8, 4, P77>("w8 256x256 ns4 async-burst kb all-late cvt8 hblk swz");
  // CX_G1PT (with CX_DEDUP): persistent GEMM1 tails (g1::tails_pers). 1: all three, the 128-token one with a ring of 4;
  // 2: the 32- and 64-token ones; 3 / 4: 1 / 2 with the late reads (CX_G1TB=3)
  const int g1pt = getenv("CX_G1PT") ? atoi(getenv("CX_G1PT")) : 0;
  // CX_G1PROBE (with CX_DEDUP, wrong results): the tails' main-loop async loads of B (1) or A (2) 4 B each, not 16
  const int g1probe = getenv("CX_G1PROBE") ? atoi(getenv("CX_G1PROBE")) : 0;
  // CX_G1TB (with CX_DEDUP): the tails with the main kernel's schedule: 1 = async-burst, 2 = async-burst and every
  // wave reading the next half late, 3 (default with CX_DEDUP; also the merged kernel's tails) = the late reads alone
  const int g1tb = getenv("CX_G1TB") ? atoi(getenv("CX_G1TB")) : dedup ? 3 : 0;
  if ((g1pt || g1probe || g1tb) && !dedup) {
    printf("ABORT: CX_G1PT, CX_G1PROBE and CX_G1TB need CX_DEDUP\n");
    return 1;
  }
  // CX_G1CLK=1 (default tails): each tail WG records its shader and wall clocks; after the layer's and GEMM1's timing,
  // the mean shader clock of each rank's tail kinds in the last run
  const bool g1clk = getenv("CX_G1CLK") && atoi(getenv("CX_G1CLK"));
  if (g1clk && (!dedup || g1tb != 3 || g1pt || g1probe)) {
    printf("ABORT: CX_G1CLK needs the default tails\n");
    return 1;
  }
  if (gpl && (g1tb != 3 || g1pt || g1probe || g1clk || dprobe)) {
    printf("ABORT: CX_GPLAN (on by default) needs the default tails, no CX_G1CLK and no CX_DPROBE; set CX_GPLAN=0\n");
    return 1;
  }
  // CX_T128W=1 (CX_GPLAN, CX_G1FLAG): the 128-token tail 512 weight rows wide (tails_wide128)
  const bool t128w = gpl && getenv("CX_T128W") && atoi(getenv("CX_T128W"));
  const std::vector<g1::Var> g1t = t128w ? g1::tails_wide128<TSW | GAT | 524288 | 2097152 | BND>(
                                               "kb cvt8 hblk swz gather all-late bound")
                                   : gpl ? g1::tails_narrow<TSW | GAT | 524288 | 2097152 | BND, false>(
                                             "kb cvt8 hblk swz gather all-late bound")
                                   : !dedup ? g1::tails_narrow<TSW, false>("kb cvt8 hblk swz")
                                   : g1clk ? g1::tails_narrow<TSW | GAT | 524288 | 2097152 | 1024, false>(
                                                 "kb cvt8 hblk swz gather all-late clk")
                                   : g1probe == 1 ? g1::tails_narrow<TSW | GAT | 8589934592LL, false>("gather [B 4 B]")
                                   : g1probe == 2 ? g1::tails_narrow<TSW | GAT | 17179869184LL, false>("gather [A 4 B]")
                                   : g1pt == 1 ? g1::tails_pers<TSW | GAT, true>("kb cvt8 hblk swz gather")
                                   : g1pt == 2 ? g1::tails_pers<TSW | GAT, false>("kb cvt8 hblk swz gather")
                                   : g1pt == 3 ? g1::tails_pers<TSW | GAT | 524288 | 2097152, true>(
                                                     "kb cvt8 hblk swz gather all-late")
                                   : g1pt == 4 ? g1::tails_pers<TSW | GAT | 524288 | 2097152, false>(
                                                     "kb cvt8 hblk swz gather all-late")
                                   : g1tb == 1 ? g1::tails_narrow<TSW | GAT | 32, false>("kb cvt8 hblk swz gather burst")
                                   : g1tb == 2 ? g1::tails_narrow<TSW | GAT | 32 | 524288 | 2097152, false>(
                                                     "kb cvt8 hblk swz gather burst all-late")
                                   : g1tb == 3 ? g1::tails_narrow<TSW | GAT | 524288 | 2097152, false>(
                                                     "kb cvt8 hblk swz gather all-late")
                                               : g1::tails_narrow<TSW | GAT, false>("kb cvt8 hblk swz gather");
  // CX_G2ER=1: GEMM2 with early refill (cx_gemm2.hip g2p, P & 4194304)
  const bool g2er = getenv("CX_G2ER") && atoi(getenv("CX_G2ER")) != 0;
  if (g2er && flat) {
    printf("ABORT: CX_G2ER and CX_RFLAT have no common GEMM2 build\n");
    return 1;
  }
  if (kst > 0 && (g2er || flat)) {
    printf("ABORT: CX_KST goes with neither CX_G2ER nor CX_RFLAT\n");
    return 1;
  }
  // CX_XS=1 (with CX_KST): only GEMM2 waves 0-3 issue global loads and only waves 4-7 y stores (cx_gemm2.hip pvars_xs)
  const bool xs = getenv("CX_XS") && atoi(getenv("CX_XS")) != 0;
  if (xs && kst <= 0) {
    printf("ABORT: CX_XS needs CX_KST\n");
    return 1;
  }
  // CX_DSER=1: GEMM2's chunks each load their destinations just before their stores (cx_gemm2.hip P & 8589934592)
  // instead of all of them at once before the y writes
  const bool dser = getenv("CX_DSER") && atoi(getenv("CX_DSER")) != 0;
  if (dser && (g2er || dbuf || flat || xs || kst > 0)) {
    printf("ABORT: CX_DSER goes with none of CX_G2ER, CX_RFLAT, CX_XS, CX_KST\n");
    return 1;
  }
  const std::vector<PVar> ppush = g2er      ? pvars_of<65536 | 4194304, 8>("push er")
                                  : dbuf    ? pvars_dbuf<65536>("push flat dbuf")
                                  : flat    ? pvars_of<65536 | 2097152, 8>("push flat")
                                  : xs      ? pvars_xs<65536 | 268435456>("push kst xs")
                                  : kst > 0 ? pvars_of<65536 | 268435456, 8>("push kst")
                                  : dser    ? pvars_of<65536 | 8589934592LL, 8>("push dser")
                                            : pvars_of<65536, 8>("push");
  // CX_G12PROBE=n (probe, wrong results; CX_GPLAN=0, merged GEMM1): GEMM2 on n CUs (a multiple of 16: as many on each
  // SE of each XCD) at the same time as GEMM1 on the other 256 - n, GEMM2 not waiting for GEMM1 (it reads an earlier
  // layer's h): the ceiling of running the two side by side, which spreads GEMM2's sends over GEMM1 as well
  const int g12 = getenv("CX_G12PROBE") ? atoi(getenv("CX_G12PROBE")) : 0;
  if (g12 && (g12 % 16 || g12 < 16 || g12 > 240 || gpl || cu_count() != 256)) {
    printf("ABORT: CX_G12PROBE needs a multiple of 16 from 16 to 240, CX_GPLAN=0 and 256 CUs\n");
    return 1;
  }
  if (g12)
    printf("CX_G12PROBE: GEMM2 on %d CUs beside GEMM1 on %d, not waiting for it (wrong results)\n", g12, 256 - g12);
  // CX_DPCU=n (probe, with CX_DPPROBE 1 or 3): while the dispatch alone is timed, qdispg on n CUs (16 .. 256, a
  // multiple of 16; the mask as CX_G12PROBE's), the stream joined to it by events before and after
  const int dpcu = getenv("CX_DPCU") ? atoi(getenv("CX_DPCU")) : 0;
  if (dpcu && (dpcu % 16 || dpcu < 16 || dpcu > 256 || g12 || !gpl || cu_count() != 256)) {
    printf("ABORT: CX_DPCU needs a multiple of 16 from 16 to 256, CX_GPLAN, no CX_G12PROBE and 256 CUs\n");
    return 1;
  }
  // without CX_PCFG / CX_YMODE, from 4096 tokens: GEMM2 config 4 (two WGs a CU, the y tile in the ring). C1, 3 rounds:
  // 16K layer 2663.9-2666.1 us against 2738.8-2746.4 with config 2, 4K 918.4-926.8 against 923.4-931.6
  // (runs 1114_135402, 1114_135527, 1114_135651)
  const bool c4d = !getenv("CX_PCFG") && !getenv("CX_YMODE") && T >= 4096 && !g12 && !g2er && !dbuf && !flat && !xs &&
                   kst <= 0 && (int)ppush.size() > 3 * NPC + 4 && ppush[3 * NPC + 4].launch;
  const int pc = c4d ? 3 * NPC + 4 : pcfg_for(T / 16, ppush), nwg = (g12 ? g12 : cu_count()) * ppush[pc].wpc;

  // routing as in cx_stage2: token i (rank i / T, token i % T) picks 6 distinct experts of 384, uniform
  uint32_t seed = 777;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  std::vector<int> pk((size_t)NR * T * TOPK);
  for (int i = 0; i < NR * T; i++) {
    int np = 0;
    while (np < TOPK) {
      const int x = rnd() % 384;
      bool dup = false;
      for (int q = 0; q < np; q++) dup |= pk[(size_t)i * TOPK + q] == x;
      if (!dup) pk[(size_t)i * TOPK + np++] = x;
    }
  }
  std::vector<float> pw(pk.size());
  for (size_t i = 0; i < pw.size(); i++) pw[i] = 0.05f + (float)(mix32(i, SWT) % 1000u) * 2.5e-4f;

  // plan: rows grouped by expert (32-row padding + 256 rows of slack each, as GEMM1 / GEMM2 expect), in pick order
  std::vector<LR> rk(NR);
  std::vector<std::vector<int2>> pdst(NR, std::vector<int2>((size_t)T * TOPK));  // of source rank r's picks
  for (int d = 0; d < NR; d++) rk[d].cnt.assign(NE, 0);
  for (size_t i = 0; i < pk.size(); i++) rk[pk[i] / NE].cnt[pk[i] % NE]++;
  for (int d = 0; d < NR; d++) {
    LR& K = rk[d];
    K.row0.resize(NE);
    for (int e = 0; e < NE; e++) {
      K.row0[e] = K.M;
      int q = 0;
      for (; K.cnt[e] - q >= 256; q += 256) K.t1[0].push_back(make_int4(e, K.M + q, 256, 0));
      if (K.cnt[e] - q > 128) {  // pol 1: the rest above 128 rows is one partial main tile
        K.t1[0].push_back(make_int4(e, K.M + q, K.cnt[e] - q, 0));
        q = K.cnt[e];
      }
      const int left = K.cnt[e] - q;
      if (left > 0) K.t1[left <= 32 ? 1 : left <= 64 ? 2 : 3].push_back(make_int4(e, K.M + q, left, 0));
      K.M += (K.cnt[e] + 31) / 32 * 32 + 256;
      K.real += K.cnt[e];
    }
    K.dst.assign(K.M, make_int2(0, 0));
    K.src.assign(K.M, make_int2(0, 0));
    K.xrow.assign(K.M, 0);
    K.hrow.assign(K.M, 0);
    build_units(K.cnt, K.row0, ppush[pc].TR, ppush[pc].WR, nwg, K.units, K.uofs);
  }
  {
    std::vector<std::vector<int>> used(NR, std::vector<int>(NE, 0));
    int first[NR];  // row of the current token's first pick on rank d, in pick order as qdisp2 sends (-1: none yet)
    for (size_t i = 0; i < pk.size(); i++) {
      const int d = pk[i] / NE, e = pk[i] % NE, row = rk[d].row0[e] + used[d][e]++;
      const int r = (int)(i / ((size_t)T * TOPK)), t = (int)(i / TOPK % T), k = (int)(i % TOPK);
      if (k == 0) std::fill(first, first + NR, -1);
      if (first[d] < 0) first[d] = row;
      pdst[r][(size_t)t * TOPK + k] = make_int2(d, row);
      rk[d].dst[row] = make_int2(r, t * TOPK + k);
      rk[d].src[row] = make_int2(r, t);
      rk[d].xrow[row] = r * T + t;
      rk[d].hrow[row] = first[d];
    }
  }
  // CX_GPLAN: the buffers sized for any routing (every pick on one rank: 24 T rows + each expert's padding and slack);
  // the GEMM1 grids for any tile lists (an expert of c rows has at most c / 256 + 1 main tiles and one tail)
  if (gpl)
    for (int d = 0; d < NR; d++) {
      LR& K = rk[d];
      K.Mh = K.M;
      K.M = (NR * T * TOPK + NE * (31 + 256) + 31) / 32 * 32;
      K.dst.resize(K.M, make_int2(0, 0));
      K.src.resize(K.M, make_int2(0, 0));
      K.xrow.assign(K.M, 0);
      K.hrow.assign(K.M, 0);
      K.bt1[0] = NR * T * TOPK / 256 + NE;
      for (int k = 1; k < 4; k++) K.bt1[k] = NE;
    }

  const size_t nx = (size_t)T * H, nW1 = (size_t)NE * N1 * XROW, nW1S = (size_t)NE * NS1 * N1 * 8,
               nW2 = (size_t)NE * NS2 * N2 * RB, nW2S = (size_t)NE * NS2 * N2 * 8, nR = (size_t)T * TOPK * H,
               nO = (size_t)T * H, rbytes = nR * 2 + (flat ? FLAT_PAD : 0);
  for (int d = 0; d < NR; d++) {
    CK(hipSetDevice(d));
    LR& K = rk[d];
    const size_t M = K.M;
    CK(hipMalloc(&K.x, nx * 2));
    CK(hipMalloc(&K.dpw, (size_t)T * TOPK * sizeof(float)));
    CK(hipMalloc(&K.dpdst, (size_t)T * TOPK * sizeof(int2)));
    CK(hipMalloc(&K.drp, NR * sizeof(RankPtr)));
    CK(hipMalloc(&K.W1, nW1));
    CK(hipMalloc(&K.W1S, nW1S));
    CK(hipMalloc(&K.W2, nW2));
    CK(hipMalloc(&K.W2S, nW2S));
    CK(hipMalloc(&K.X, M * XROW));
    CK(hipMalloc(&K.XT, (size_t)NR * T * (xtm ? XTP : XROW)));
    CK(hipMalloc(&K.XTS, (size_t)NR * T * 256));
    CK(hipMalloc(&K.dxrow, M * sizeof(int)));
    CK(hipMemcpy(K.dxrow, K.xrow.data(), M * sizeof(int), hipMemcpyHostToDevice));
    CK(hipMalloc(&K.dhrow, M * sizeof(int)));
    CK(hipMemcpy(K.dhrow, K.hrow.data(), M * sizeof(int), hipMemcpyHostToDevice));
    CK(hipMalloc(&K.XS, (size_t)NS1 * M * 8));
    CK(hipMalloc(&K.Hq, M * HROW));
    CK(hipMalloc(&K.HS, (size_t)NS2 * M * 8));
    CK(hipMalloc(&K.ddst, M * sizeof(int2)));
    CK(hipMalloc(&K.dwt, M * sizeof(float)));
    CK(hipMalloc(&K.Y, M * H * 2));
    if (ruc) {
      CK(hipExtMallocWithFlags((void**)&K.R, rbytes, hipDeviceMallocUncached));
      CK(hipExtMallocWithFlags((void**)&K.R1, rbytes, hipDeviceMallocUncached));
    } else {
      CK(hipMalloc(&K.R, rbytes));
      CK(hipMalloc(&K.R1, rbytes));
    }
    CK(hipMalloc(&K.out, nO * 2));
    CK(hipMalloc(&K.out0, nO * 2));
    CK(hipMalloc(&K.stg, (size_t)nwg * 8 * 32 * 512));
    CK(hipMalloc(&K.dBad, sizeof(unsigned long long)));
    CK(hipExtMallocWithFlags((void**)&K.flg, 64, hipDeviceMallocFinegrained));
    CK(hipExtMallocWithFlags((void**)&K.dflg, 64, hipDeviceMallocFinegrained));
    CK(hipExtMallocWithFlags((void**)&K.gflg, 64, hipDeviceMallocFinegrained));
    CK(hipExtMallocWithFlags((void**)&K.g1f, 64, hipDeviceMallocFinegrained));
    CK(hipMemset(K.g1f, 0, 64));
    CK(hipMemset(K.flg, 0, 64));
    CK(hipMemset(K.dflg, 0, 64));
    CK(hipMemset(K.gflg, 0, 64));
    fill_x<<<8192, 256>>>(K.x, nx, SXB + sal(d));
    g1::fill<<<8192, 256>>>(K.W1, nW1, g1::SW + sal(d), 0, 0);
    g1::fill<<<8192, 256>>>(K.W1S, nW1S, g1::SWS + sal(d), g1::WS_LO, g1::WS_SPAN);
    fill<<<8192, 256>>>(K.W2, nW2, SW + sal(d), 0, 0);
    fill<<<8192, 256>>>(K.W2S, nW2S, SWS + sal(d), WS_LO, WS_SPAN);
    CK(hipMemset(K.X, 0xff, M * XROW));
    CK(hipMemset(K.XT, 0xff, (size_t)NR * T * (xtm ? XTP : XROW)));
    CK(hipMemset(K.XTS, 0xff, (size_t)NR * T * 256));
    CK(hipMemset(K.XS, 0xff, (size_t)NS1 * M * 8));
    CK(hipMemset(K.Hq, 0xff, M * HROW));
    CK(hipMemset(K.HS, 0xff, (size_t)NS2 * M * 8));
    CK(hipMemset(K.ddst, 0, M * sizeof(int2)));
    CK(hipMemset(K.dwt, 0, M * sizeof(float)));
    CK(hipMemset(K.R, 0xff, rbytes));
    CK(hipMemset(K.R1, 0xff, rbytes));
    CK(hipMemset(K.out, 0xff, nO * 2));
    CK(hipMemcpy(K.dpw, pw.data() + (size_t)d * T * TOPK, (size_t)T * TOPK * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(K.dpdst, pdst[d].data(), (size_t)T * TOPK * sizeof(int2), hipMemcpyHostToDevice));
    for (int k = 0; k < 4; k++) {
      const size_t n1 = gpl ? (size_t)K.bt1[k] : K.t1[k].size();
      CK(hipMalloc(&K.dT1[k], (n1 + 1) * sizeof(int4)));
      CK(hipMemset(K.dT1[k], 0, (n1 + 1) * sizeof(int4)));
      if (!gpl && !K.t1[k].empty())
        CK(hipMemcpy(K.dT1[k], K.t1[k].data(), K.t1[k].size() * sizeof(int4), hipMemcpyHostToDevice));
      if (g1clk && k) CK(hipMalloc(&K.dclk[k], (K.t1[k].size() * g1::FOUR_NWT[k] + 1) * 4 * sizeof(long long)));
    }
    if (g1ord) {
      int nwg[4], pos[4] = {0, 0, 0, 0}, tot = 0;
      for (int k = 0; k < 4; k++) tot += nwg[k] = (int)K.t1[k].size() * g1::FOUR_NWT[k];
      std::vector<int> sc;
      if (g1ord == 1) {
        for (int k : {1, 2, 3, 0})
          while (pos[k] < nwg[k]) sc.push_back((k << 28) | pos[k]++);
      } else {
        while ((int)sc.size() < tot)
          for (int k = 0; k < 4; k++)
            if (pos[k] < nwg[k]) sc.push_back((k << 28) | pos[k]++);
      }
      CK(hipMalloc(&K.dsched, (tot + 1) * sizeof(int)));
      CK(hipMemcpy(K.dsched, sc.data(), tot * sizeof(int), hipMemcpyHostToDevice));
    }
    if (gpl) {  // units: an expert of c rows has at most c / TR + 1 token tiles, each times N2 / WR weight tiles
      const size_t nu = ((size_t)NR * T * TOPK / ppush[pc].TR + NE) * (N2 / ppush[pc].WR) + 1;
      CK(hipMalloc(&K.dU, nu * sizeof(int4)));
      CK(hipMemset(K.dU, 0, nu * sizeof(int4)));
      CK(hipMalloc(&K.dUofs, (nwg + 1) * sizeof(int)));
      CK(hipMemset(K.dUofs, 0, (nwg + 1) * sizeof(int)));
      std::vector<int> pe((size_t)T * TOPK);
      for (size_t i = 0; i < pe.size(); i++) pe[i] = pk[(size_t)d * T * TOPK + i];
      CK(hipMalloc(&K.dpe, pe.size() * sizeof(int)));
      CK(hipMemcpy(K.dpe, pe.data(), pe.size() * sizeof(int), hipMemcpyHostToDevice));
      CK(hipMalloc(&K.RT, (size_t)NR * T * 64));
      CK(hipMemset(K.RT, 0xff, (size_t)NR * T * 64));
      CK(hipMalloc(&K.drtp, NR * sizeof(uint8_t*)));
      CK(hipMalloc(&K.dcnt, NE * sizeof(int)));
      CK(hipMalloc(&K.drow0, NE * sizeof(int)));
      CK(hipMalloc(&K.dnt1, 4 * sizeof(int)));
      CK(hipMemset(K.dnt1, 0, 4 * sizeof(int)));
      CK(hipMalloc(&K.dmused, sizeof(int)));
      CK(hipMemset(K.dmused, 0, sizeof(int)));
      CK(hipMalloc(&K.dprow, (size_t)NR * T * TOPK * sizeof(int)));
      CK(hipMalloc(&K.scnt, (size_t)NR * NE * 32 * sizeof(int)));
      CK(hipMemset(K.scnt, 0, (size_t)NR * NE * 32 * sizeof(int)));
      CK(hipExtMallocWithFlags((void**)&K.Hc, NR * NE * sizeof(uint64_t), hipDeviceMallocFinegrained));
      CK(hipMemset(K.Hc, 0, NR * NE * sizeof(uint64_t)));
      if (getenv("CX_GPCLK") && atoi(getenv("CX_GPCLK"))) {
        CK(hipMalloc(&K.dgclk, (8 + 2 * 256) * sizeof(long long)));
        CK(hipMemset(K.dgclk, 0, (8 + 2 * 256) * sizeof(long long)));
      }
    } else {
      CK(hipMalloc(&K.dU, K.units.size() * sizeof(int4)));
      CK(hipMemcpy(K.dU, K.units.data(), K.units.size() * sizeof(int4), hipMemcpyHostToDevice));
      CK(hipMalloc(&K.dUofs, K.uofs.size() * sizeof(int)));
      CK(hipMemcpy(K.dUofs, K.uofs.data(), K.uofs.size() * sizeof(int), hipMemcpyHostToDevice));
    }
    for (int k = 0; k < 5; k++) CK(hipStreamCreateWithFlags(&K.s[k], hipStreamNonBlocking));
    if (g12) {  // mask bit 32 w + b: XCD b % 8, SE b / 8 % 2, SA b / 16, the w-th CU there (cx_cumap, run
                // 1114_130212); a XCD's WGs go to its two SEs in turn, so each needs as many CUs. GEMM2: the first m / 4
                // words (m = n / 8 a XCD), one CU in every SE and SA, and SA 0's half of the next if m % 4 == 2
      uint32_t ma[8], mb[8] = {};
      const int m = g12 / 8;
      for (int w = 0; w < m / 4; w++) mb[w] = 0xffffffffu;
      if (m % 4) mb[m / 4] = 0x0000ffffu;
      for (int w = 0; w < 8; w++) ma[w] = ~mb[w];
      CK(hipExtStreamCreateWithCUMask(&K.sA, 8, ma));
      CK(hipExtStreamCreateWithCUMask(&K.sB, 8, mb));
    } else if (dpcu) {
      uint32_t mb[8] = {};
      const int m = dpcu / 8;
      for (int w = 0; w < m / 4; w++) mb[w] = 0xffffffffu;
      if (m % 4) mb[m / 4] = 0x0000ffffu;
      CK(hipExtStreamCreateWithCUMask(&K.sB, 8, mb));
    }
    CK(hipEventCreateWithFlags(&K.evF, hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&K.evD, hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&K.evA, hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&K.evB, hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&K.evS, hipEventDisableTiming));
    for (int k = 0; k < 3; k++) CK(hipEventCreateWithFlags(&K.ev3[k], hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&K.done, hipEventDisableTiming));
    K.g1a = g1::G1Args{K.W1, K.W1S, K.X, K.XS, K.Hq, K.HS, nullptr, nullptr, K.M, 10.f};
    K.g1g = K.g1a;
    K.g1g.X = home ? K.X : K.XT;
    K.g1g.xrow = home ? K.dhrow : K.dxrow;
    K.g1g.S = home ? K.M : NR * T;
    K.g1g.xp = xtm ? XTP : 0;
    if (getenv("CX_PROBE_XSEQ") && atoi(getenv("CX_PROBE_XSEQ"))) {  // wrong results: GEMM1 reads row m from slot m % 4T
      std::vector<int> seq(M);
      for (size_t m = 0; m < M; m++) seq[m] = (int)(m % ((size_t)NR * T));
      int* dseq = nullptr;
      CK(hipMalloc(&dseq, M * sizeof(int)));
      CK(hipMemcpy(dseq, seq.data(), M * sizeof(int), hipMemcpyHostToDevice));
      K.g1g.xrow = dseq;
    }
  }
  FlatView fv, fv1;
  if (flat) {
    uint16_t* r4[4] = {rk[0].R, rk[1].R, rk[2].R, rk[3].R};
    uint16_t* q4[4] = {rk[0].R1, rk[1].R1, rk[2].R1, rk[3].R1};
    fv = flat_view(r4, T * TOPK);
    fv1 = flat_view(q4, T * TOPK);
    for (int d = 0; d < NR; d++) {
      rk[d].R = r4[d];
      rk[d].R1 = q4[d];
    }
    printf("CX_RFLAT: R rows %d %d %d %d (bound %d), R1 rows %d %d %d %d (bound %d)\n", fv.roff[0], fv.roff[1],
           fv.roff[2], fv.roff[3], fv.bound, fv1.roff[0], fv1.roff[1], fv1.roff[2], fv1.roff[3], fv1.bound);
  }
  for (int d = 0; d < NR; d++) {
    CK(hipSetDevice(d));
    LR& K = rk[d];
    RankPtr rp[NR];
    for (int h = 0; h < NR; h++)
      rp[h] = RankPtr{rk[h].X, rk[h].XS, rk[h].ddst, rk[h].dwt, rk[h].M, rk[h].XT, rk[h].XTS};
    CK(hipMemcpy(K.drp, rp, sizeof(rp), hipMemcpyHostToDevice));
    if (gpl) {
      uint8_t* rt[NR];
      for (int h = 0; h < NR; h++) rt[h] = rk[h].RT;
      CK(hipMemcpy(K.drtp, rt, sizeof(rt), hipMemcpyHostToDevice));
    }
    K.ga = G2Args{K.W2, K.W2S, K.Hq, K.HS, K.dwt, K.Y, nullptr, K.M, rk[0].R, rk[1].R, rk[2].R, rk[3].R, K.ddst,
                  K.dU, K.dUofs, d, K.stg, T * TOPK};
    K.ga.padskip = getenv("CX_PADSKIP") ? atoi(getenv("CX_PADSKIP")) : 1;
    // G2Args::iw; on by default: layer 512 304.9-307.3 us vs 310.4-312.1 off, 1K 364.7-367.2 vs 374.4-376.6, 8K / 16K
    // within the off range (run 1113_141136, 3 rounds each); 4K 813.0-822.2 vs 815.0-820.0 (run 1113_125133)
    K.ga.iw = getenv("CX_G2IW") ? atoi(getenv("CX_G2IW")) : 1;
    K.ga1 = K.ga;
    K.ga1.peer0 = rk[0].R1;
    K.ga1.peer1 = rk[1].R1;
    K.ga1.peer2 = rk[2].R1;
    K.ga1.peer3 = rk[3].R1;
    if (flat) {
      fv.set(K.ga);
      fv1.set(K.ga1);
    }
    K.ga.kst = K.ga1.kst = kst;
    if (getenv("CX_G2LPROBE") && atoi(getenv("CX_G2LPROBE"))) {  // wrong results: every GEMM2 row into this rank's R
      K.ga.peer0 = K.ga.peer1 = K.ga.peer2 = K.ga.peer3 = K.R;
      K.ga1.peer0 = K.ga1.peer1 = K.ga1.peer2 = K.ga1.peer3 = K.R1;
      K.ga.roff0 = K.ga.roff1 = K.ga.roff2 = K.ga.roff3 = fv.roff[d];
      K.ga1.roff0 = K.ga1.roff1 = K.ga1.roff2 = K.ga1.roff3 = fv1.roff[d];
    }
    CK(hipDeviceSynchronize());
  }
  for (int d = 0; d < NR; d++) {
    size_t umin = rk[d].units.size(), umax = 0;
    for (int b = 0; b < nwg; b++) {
      umin = std::min<size_t>(umin, rk[d].uofs[b + 1] - rk[d].uofs[b]);
      umax = std::max<size_t>(umax, rk[d].uofs[b + 1] - rk[d].uofs[b]);
    }
    printf("rank %d: rows %d (alloc %d); GEMM1 tiles main %zu tail32 %zu tail64 %zu tail128 %zu; GEMM2 %s, %zu units "
           "(%zu..%zu a WG)\n",
           d, rk[d].real, rk[d].M, rk[d].t1[0].size(), rk[d].t1[1].size(), rk[d].t1[2].size(), rk[d].t1[3].size(),
           ppush[pc].name, rk[d].units.size(), umin, umax);
  }

  unsigned int* herr = nullptr;  // raised by a djoin (2) or combine6s (1) that gave up waiting
  CK(hipHostMalloc((void**)&herr, sizeof(unsigned int), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
  *herr = 0;
  int* hflag = nullptr;
  CK(hipHostMalloc((void**)&hflag, sizeof(int), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
  uint32_t epoch = 0;
  const int cgrid = (int)std::min<size_t>(2048, (nO / 8 + 255) / 256);
  // CX_QD3=1 (with CX_DEDUP): the dispatch by qdisp3 (a wave a 32-group chunk of a token) instead of qdisp2
  const bool qd3 = getenv("CX_QD3") && atoi(getenv("CX_QD3"));
  if (qd3 && (!dedup || dprobe)) {
    printf("ABORT: CX_QD3 needs CX_DEDUP and no CX_DPROBE\n");
    return 1;
  }
  bool gprow = true;  // CX_GPLAN: xsxp writes each pick's row (the check after the first layer reads them)
  // CX_GXR: xsxp's routing records a wave at a time; CX_GXU: xsxg's WGs that write GEMM2's units (1, 2, 4 or 8).
  // Defaults GX_RPW and XU_NWG from 4096 tokens, 1 and 1 below (run 1113_003900: 1 - 2 us slower at 512 and 1024)
  const int gxr = getenv("CX_GXR") ? atoi(getenv("CX_GXR")) : T >= 4096 ? GX_RPW : 1;
  const int gxu = getenv("CX_GXU") ? atoi(getenv("CX_GXU")) : T >= 4096 ? XU_NWG : 1;
  if (gxr < 1 || gxr > GX_RPW || (gxu != 1 && gxu != 2 && gxu != 4 && gxu != 8)) {
    printf("ABORT: CX_GXR %d (1 .. %d) / CX_GXU %d (1, 2, 4 or 8)\n", gxr, GX_RPW, gxu);
    return 1;
  }
  auto gx_of = [&](int r, uint32_t ep, bool join) {
    LR& K = rk[r];
    GX p{};
    p.H = K.Hc;
    p.join = join;
    p.epoch = ep;
    p.scnt = K.scnt;
    for (int d = 0; d < NR; d++) p.hd[d] = rk[d].Hc;
    p.err = herr;
    p.rt = (const v4i*)K.RT;
    p.T = T;
    p.self = r;
    p.xrow = K.dxrow;
    p.dst = K.ddst;
    p.wt = K.dwt;
    p.prow = gprow ? K.dprow : nullptr;
    for (int k = 0; k < 4; k++) p.t1[k] = K.dT1[k];
    p.nt1 = K.dnt1;
    p.cnt = K.dcnt;
    p.row0 = K.drow0;
    p.mused = K.dmused;
    p.clk = K.dgclk;
    p.rpw = gxr;
    return p;
  };
  // xsxp: a wave gxr routing records at a time (GX_RW waves a WG), at most a WG a CU
  const int gxg = std::max(1, std::min(nwg, (NR * T + GX_RW * gxr - 1) / (GX_RW * gxr)));
  if (gpl && ((nwg != 256 && nwg != 8 * GX_PER) || N2 / ppush[pc].WR != XU_NWT)) {
    printf("ABORT: CX_GPLAN: xsxg lays out the units of 256 or %d WGs and %d weight tiles, not %d and %d\n",
           8 * GX_PER, XU_NWT, nwg, N2 / ppush[pc].WR);
    return 1;
  }
  // CX_GXJ=0 (CX_GPLAN): djoing's work in its own kernel instead of xsxp's. CX_GX2=1 (probe): xsxp again right after
  // (no join: the same plan and stores), so CX_GPCLK shows it with its code in the caches
  const bool gxj = !getenv("CX_GXJ") || atoi(getenv("CX_GXJ"));
  const bool gx2 = getenv("CX_GX2") && atoi(getenv("CX_GX2"));
  // CX_DPPROBE (CX_GPLAN; only the dispatch's own timing): 1 = qdispg alone, 2 = qdispg and xsxp (no xsxg),
  // 3 = qdispg alone with every store to this rank's own buffers (CX_XTM; the same stores, no link traffic),
  // 4 = qdispg, xsxp and xsxg's units WGs alone, 5 = qdispg, xsxp and xsxg's scale copy alone (no units)
  const int dpprobe = getenv("CX_DPPROBE") ? atoi(getenv("CX_DPPROBE")) : 0;
  if (dpprobe && (!gpl || (dpprobe == 3 && !xtm) || dpprobe < 0 || dpprobe > 5)) {
    printf("ABORT: CX_DPPROBE %d needs CX_GPLAN (3: and CX_XTM)\n", dpprobe);
    return 1;
  }
  int dpp_on = 0;  // dpprobe while the dispatch alone is timed
  auto disp = [&](int r, uint32_t ep, hipStream_t st) {
    CK(hipSetDevice(r));
    LR& K = rk[r];
    if (gpl) {
      hipStream_t sq = st;
      if (dpcu && dpp_on) {
        CK(hipEventRecord(K.evD, st));
        CK(hipStreamWaitEvent(K.sB, K.evD, 0));
        sq = K.sB;
      }
      if (dpp_on == 3) qdispg<true, true><<<(T + 1) / 2, 64, 0, sq>>>(K.x, K.dpe, K.dpw, K.drp, K.drtp, K.scnt, T, r);
      else if (xtm) qdispg<true><<<(T + 1) / 2, 64, 0, sq>>>(K.x, K.dpe, K.dpw, K.drp, K.drtp, K.scnt, T, r);
      else qdispg<false><<<(T + 1) / 2, 64, 0, sq>>>(K.x, K.dpe, K.dpw, K.drp, K.drtp, K.scnt, T, r);
      if (sq != st) {
        CK(hipEventRecord(K.evD, sq));
        CK(hipStreamWaitEvent(st, K.evD, 0));
      }
      if (dpp_on == 1 || dpp_on == 3) return;
      if (!gxj) djoing<<<1, NR * NE, 0, st>>>(ep, r, K.scnt, rk[0].Hc, rk[1].Hc, rk[2].Hc, rk[3].Hc, K.Hc, herr);
      xsxp<<<gxg, 1024, 0, st>>>(gx_of(r, ep, gxj));
      if (gx2) xsxp<<<gxg, 1024, 0, st>>>(gx_of(r, ep, false));
      if (dpp_on == 2) return;
      const XU u{K.dcnt, K.drow0, K.dU, K.dUofs, ppush[pc].TR, nwg, gxu};
      const int gxn = gxu + (K.M + XG_NT - 1) / XG_NT;
      if (dpp_on == 4 || dpp_on == 5) {
        XU v = u;
        if (dpp_on == 5) v.nu = 0;
        const int g = dpp_on == 4 ? gxu : gxn - gxu;
        if (xtm) xsxg<true><<<g, XG_NT, 0, st>>>(K.XT + XROW, K.dxrow, K.XS, K.M, K.dmused, v);
        else xsxg<false><<<g, XG_NT, 0, st>>>(K.XTS, K.dxrow, K.XS, K.M, K.dmused, v);
        return;
      }
      if (xtm) xsxg<true><<<gxn, XG_NT, 0, st>>>(K.XT + XROW, K.dxrow, K.XS, K.M, K.dmused, u);
      else xsxg<false><<<gxn, XG_NT, 0, st>>>(K.XTS, K.dxrow, K.XS, K.M, K.dmused, u);
      return;
    }
    if (qd3) qdisp3<<<T, 224, 0, st>>>(K.x, K.dpdst, K.dpw, K.drp, T, r, (int)home);
    else if (dedup) qdisp2<<<(T + 1) / 2, 64, 0, st>>>(K.x, K.dpdst, K.dpw, K.drp, T, r, dprobe, (int)home);
    else qdisp<<<(T + 1) / 2, 64, 0, st>>>(K.x, K.dpdst, K.dpw, K.drp, T, r);
    djoin<<<1, 32, 0, st>>>(ep, r, rk[0].dflg, rk[1].dflg, rk[2].dflg, rk[3].dflg, K.dflg, herr);
    if (dedup) xsx<<<(K.M + 255) / 256, 256, 0, st>>>(K.XTS, K.dxrow, K.XS, K.M);
  };
  // GEMM1's launch, by default CX_G1FLAG below g1cut tokens and CX_G1ONE from there.
  // CX_G1SER=1: every GEMM1 kernel on the first stream, one after the other (no fork / join events)
  // CX_G1ONE=1: the main kernel and the tails merged into one grid (g1four) on the first stream
  // CX_G1FLAG=1: the four kernels each on its stream, forked and joined by sigk / waitk; all 0: joined by events
  auto envb = [](const char* n, bool d) { return getenv(n) ? atoi(getenv(n)) != 0 : d; };
  const bool g1ser = envb("CX_G1SER", false);
  // CX_GPLAN at 2K: by flags 513.7-515.3 us in 2 of 4 runs and ~1010 in the others (GEMM1 930-945, as if its four
  // kernels ran one after another), merged 534.4-538.1 in all 4 (run 1113_134811)
  const int g1cut = 2048;
  const bool g1flag = envb("CX_G1FLAG", T < g1cut && !g1ser);
  const bool g1one = envb("CX_G1ONE", T >= g1cut && !getenv("CX_G1FLAG") && !g1ser);
  // CX_G1THREE (default 1): a merged GEMM1 without main token tiles on every rank as g1three; CX_G1RR=1: its WGs in
  // CX_G1ORD=2's order computed from the WG index instead of read from the schedule array
  bool g1three = envb("CX_G1THREE", true);
  const int g1rr = envb("CX_G1RR", false) ? 1 : 0;
  // CX_G1SPLIT=n (2 or 3; with CX_G1FLAG): the 128-token tail tiles in n launches, the second on the 32-token tail's
  // stream, the third on the main kernel's (each kernel's WGs dispatched independently of the others)
  const int g1split = std::max(1, std::min(3, getenv("CX_G1SPLIT") ? atoi(getenv("CX_G1SPLIT")) : 1));
  if (gpl && (g1flag == g1one || g1ser || g1split != 1)) {
    printf("ABORT: CX_GPLAN needs one of CX_G1FLAG / CX_G1ONE (not CX_G1SER / CX_G1SPLIT)\n");
    return 1;
  }
  // CX_G1PERS=1 (CX_GPLAN with CX_G1ONE): the merged GEMM1 as g1fourp, a grid of resident WGs; by default from
  // 8192 tokens. Run 1114_163637 (3 alternated rounds, layer medians): 16K 2319-2323 vs 2352-2364, 8K 1342-1348 vs
  // 1351-1364, 4K 830-838 vs 824-829 (slower every round), 2K 551-554 vs 551-561
  const bool g1pers = envb("CX_G1PERS", gpl && g1one && T >= 8192);
  if (g1pers && !(gpl && g1one)) {
    printf("ABORT: CX_G1PERS needs CX_GPLAN and CX_G1ONE\n");
    return 1;
  }
  if (t128w && !g1flag) {
    printf("ABORT: CX_T128W needs CX_G1FLAG (g1four's kinds are fixed)\n");
    return 1;
  }
  for (int r = 0; r < NR; r++) g1three = g1three && !gpl && rk[r].t1[0].empty();  // CX_GPLAN: counts unknown here
  const char* const g1mode = g1one ? (g1three && dedup && g1tb == 3 ? "merged tails" : "merged") : g1ser ? "serial"
                             : g1flag ? "flags" : "events";
  if (g12 && !g1one) {
    printf("ABORT: CX_G12PROBE needs the merged GEMM1 (CX_G1ONE)\n");
    return 1;
  }
  // main on s[0] (merged: on st0 if given), each tail kernel on its own stream, joined back into s[0]
  auto gemm1 = [&](int r, hipStream_t st0 = nullptr) {
    CK(hipSetDevice(r));
    LR& K = rk[r];
    if (!st0) st0 = K.s[0];
    g1::G1Args g = dedup ? K.g1g : K.g1a;
    if (g1one) {
      g1::G1Args g4[4];
      int nt[4];
      for (int k = 0; k < 4; k++) {
        g4[k] = g;
        g4[k].tiles = K.dT1[k];
        g4[k].clk = K.dclk[k];
        nt[k] = gpl ? K.bt1[k] : (int)K.t1[k].size();
      }
      if (gpl && g1pers) {
        g1::launch_fourp<P77 | GAT, TSW | GAT | 524288 | 2097152>(g4, nt, st0, K.dnt1);
      } else if (gpl) {  // the tile counts from xsxp, the grid their bounds
        g1::launch_four<P77 | GAT, TSW | GAT | 524288 | 2097152>(g4, nt, st0, nullptr, K.dnt1);
      } else if (dedup && g1tb == 3 && nt[0] == 0 && g1three && g1clk)
        g1::launch_three<TSW | GAT | 524288 | 2097152 | 1024>(g4, nt, st0, g1rr ? nullptr : K.dsched, g1rr);
      else if (dedup && g1tb == 3 && nt[0] == 0 && g1three)
        g1::launch_three<TSW | GAT | 524288 | 2097152>(g4, nt, st0, g1rr ? nullptr : K.dsched, g1rr);
      else if (dedup && g1tb == 3) g1::launch_four<P77 | GAT, TSW | GAT | 524288 | 2097152>(g4, nt, st0, K.dsched);
      else if (dedup) g1::launch_four<P77 | GAT, TSW | GAT>(g4, nt, st0, K.dsched);
      else g1::launch_four<P77, TSW>(g4, nt, st0, K.dsched);
      return;
    }
    if (g1ser) {
      for (int k = 0; k < 4; k++) {
        g.tiles = K.dT1[k];
        (k ? g1t[k - 1] : g1m).launch(g, (int)K.t1[k].size(), K.s[0]);
      }
      return;
    }
    if (g1flag) {
      auto ntiles = [&](int k) { return gpl ? K.bt1[k] : (int)K.t1[k].size(); };
      const uint32_t v = ++K.g1n;
      sigk<<<1, 1, 0, K.s[0]>>>(K.g1f, v);
      g.tiles = K.dT1[0];
      g.ntl = K.dnt1;
      g1m.launch(g, ntiles(0), K.s[0]);
      const int n3 = ntiles(3);
      auto part = [&](int j, hipStream_t st) {  // the 128-token tail tiles [j n3 / g1split, (j + 1) n3 / g1split)
        const int a0 = j * n3 / g1split, a1 = (j + 1) * n3 / g1split;
        g.tiles = K.dT1[3] + a0;
        g.ntl = K.dnt1 + 3;
        g.clk = K.dclk[3] ? K.dclk[3] + (size_t)a0 * g1::FOUR_NWT[3] * 4 : nullptr;
        g1t[2].launch(g, a1 - a0, st);
      };
      if (g1split == 3) part(2, K.s[0]);
      for (int k = 0; k < 3; k++) {
        waitk<<<1, 1, 0, K.s[k + 1]>>>(K.g1f, 1, v, herr);
        if (k < 2) {
          g.tiles = K.dT1[k + 1];
          g.ntl = K.dnt1 + k + 1;
          g.clk = K.dclk[k + 1];
          g1t[k].launch(g, ntiles(k + 1), K.s[k + 1]);
          if (k == 0 && g1split >= 2) part(1, K.s[1]);
        } else {
          part(0, K.s[3]);
        }
        sigk<<<1, 1, 0, K.s[k + 1]>>>(K.g1f + 1 + k, v);
      }
      waitk<<<1, 1, 0, K.s[0]>>>(K.g1f + 1, 3, v, herr);
      return;
    }
    CK(hipEventRecord(K.evF, K.s[0]));
    g.tiles = K.dT1[0];
    g1m.launch(g, (int)K.t1[0].size(), K.s[0]);
    for (int k = 0; k < 3; k++) {
      CK(hipStreamWaitEvent(K.s[k + 1], K.evF, 0));
      g.tiles = K.dT1[k + 1];
      g1t[k].launch(g, (int)K.t1[k + 1].size(), K.s[k + 1]);
      CK(hipEventRecord(K.ev3[k], K.s[k + 1]));
    }
    for (int k = 0; k < 3; k++) CK(hipStreamWaitEvent(K.s[0], K.ev3[k], 0));
  };
  const int cbar = getenv("CX_BAR") ? atoi(getenv("CX_BAR")) : 1;  // combine6s barrier variant (cx_stage2.hip)
  // CX_CU: combine6s chunks a thread in flight (1, 2, 4; default 4); CX_CGRID: its grid (default with CX_CU > 1: two
  // WGs a CU, all resident; CX_CU=1: one chunk a thread, up to 2048 WGs)
  const int cun = getenv("CX_CU") ? atoi(getenv("CX_CU")) : 4;
  const int cg = getenv("CX_CGRID") ? atoi(getenv("CX_CGRID")) : cun > 1 ? 2 * cu_count() * ppush[pc].wpc : cgrid;
  // CX_CTS=1 (probe): combine6s records each block's clocks; printed after the layer's and stage 2's timing
  const bool cts = getenv("CX_CTS") && atoi(getenv("CX_CTS"));
  if (cts)
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipMalloc(&rk[r].dcts, (size_t)cg * 4 * sizeof(unsigned long long)));
      CK(hipMemset(rk[r].dcts, 0, (size_t)cg * 4 * sizeof(unsigned long long)));
    }
  // CX_LCLK=1 (probe): in the layer's timing, each rank's first stream stamps its wall clock at the layer's start and
  // after its dispatch, GEMM1, GEMM2 and combine6s (5 one-thread kernels a layer); each rank's medians printed after it
  const bool lclk = getenv("CX_LCLK") && atoi(getenv("CX_LCLK"));
  if (lclk)
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipMalloc(&rk[r].lclk, 64 * 8 * sizeof(long long)));
      CK(hipMemset(rk[r].lclk, 0, 64 * 8 * sizeof(long long)));
    }
  int lsl = -1, lcn = 0;  // the stamped layer's slot (-1: no stamps), layers stamped
  auto lst = [&](int r, int pt) {
    if (lsl < 0) return;
    CK(hipSetDevice(r));
    lstamp<<<1, 1, 0, rk[r].s[0]>>>(rk[r].lclk + lsl * 8 + pt);
    CK(hipGetLastError());
  };
  // CX_G12PROBE: GEMM2 on sB from s[0]'s point of launch, s[0] then joining it and GEMM1's sA (evA) before combine6s
  auto stage2 = [&](int r, uint32_t ep) {
    CK(hipSetDevice(r));
    LR& K = rk[r];
    if (g12) {
      CK(hipEventRecord(K.evS, K.s[0]));
      CK(hipStreamWaitEvent(K.sB, K.evS, 0));
      ppush[pc].launch(ep & 1 ? K.ga1 : K.ga, nwg, K.sB);
      CK(hipEventRecord(K.evB, K.sB));
      CK(hipStreamWaitEvent(K.s[0], K.evB, 0));
      CK(hipStreamWaitEvent(K.s[0], K.evA, 0));
    } else {
      ppush[pc].launch(ep & 1 ? K.ga1 : K.ga, nwg, K.s[0]);
    }
    lst(r, 3);
    auto comb = [&](auto uc) {
      auto go = [&](auto tc) {
        combine6s<decltype(uc)::value, decltype(tc)::value><<<cg, 256, 0, K.s[0]>>>(
            ep & 1 ? K.R1 : K.R, K.out, T, ep, r, rk[0].flg, rk[1].flg, rk[2].flg, rk[3].flg, K.flg, herr, cbar,
            K.dcts);
      };
      if (cts) go(std::true_type{});
      else go(std::false_type{});
    };
    if (cun == 4) comb(std::integral_constant<int, 4>{});
    else if (cun == 2) comb(std::integral_constant<int, 2>{});
    else comb(std::integral_constant<int, 1>{});
    lst(r, 4);
  };
  // the layer: dispatch, GEMM1, stage 2. WAR: a rank's dispatch of epoch e + 1 runs after its combine of e, which
  // waited until every rank's GEMM2 of e was done (so every rank's GEMM1 and GEMM2 had read its X, XT, XS, dst, wt).
  // CX_G1BAR=1 (probe): no rank starts GEMM2 before every rank has finished GEMM1
  const bool g1bar = getenv("CX_G1BAR") && atoi(getenv("CX_G1BAR"));
  // CX_OVLPROBE=1 (the overlap's ceiling, wrong results): the dispatch on s[4], GEMM1 not waiting for it, the two
  // joined before stage 2
  const bool ovlp = getenv("CX_OVLPROBE") && atoi(getenv("CX_OVLPROBE"));
  bool lon = false;  // CX_LCLK: stamping (the layer's timing only)
  auto layer = [&]() {
    const uint32_t ep = ++epoch;
    lsl = lon ? lcn++ % 64 : -1;
    for (int r = 0; r < NR; r++) {
      LR& K = rk[r];
      if (ovlp) {
        CK(hipSetDevice(r));
        CK(hipEventRecord(K.evD, K.s[0]));
        CK(hipStreamWaitEvent(K.s[4], K.evD, 0));
        disp(r, ep, K.s[4]);
        gemm1(r);
        CK(hipEventRecord(K.evD, K.s[4]));
        CK(hipStreamWaitEvent(K.s[0], K.evD, 0));
      } else if (g12) {  // GEMM1 on sA after the dispatch; stage2 starts GEMM2 on sB from the same point
        disp(r, ep, K.s[0]);
        CK(hipEventRecord(K.evD, K.s[0]));
        CK(hipStreamWaitEvent(K.sA, K.evD, 0));
        gemm1(r, K.sA);
        CK(hipEventRecord(K.evA, K.sA));
      } else {
        lst(r, 0);
        disp(r, ep, K.s[0]);
        lst(r, 1);
        gemm1(r);
        lst(r, 2);
      }
      if (g1bar) djoin<<<1, 32, 0, rk[r].s[0]>>>(ep, r, rk[0].gflg, rk[1].gflg, rk[2].gflg, rk[3].gflg, rk[r].gflg, herr);
      stage2(r, ep);
    }
    lsl = -1;
  };
  auto disp_all = [&]() {
    const uint32_t ep = ++epoch;
    for (int r = 0; r < NR; r++) disp(r, ep, rk[r].s[0]);
  };
  auto gemm1_all = [&]() {
    for (int r = 0; r < NR; r++) gemm1(r);
  };
  auto stage2_all = [&]() {
    const uint32_t ep = ++epoch;
    for (int r = 0; r < NR; r++) stage2(r, ep);
  };
  auto sync_all = [&]() {
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipDeviceSynchronize());
    }
  };
  auto fill_all = [&]() {  // every buffer the layer writes, back to 0xff (through the caches)
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      LR& K = rk[r];
      fill_ff<<<4096, 256, 0, K.s[0]>>>((uint4*)K.X, (size_t)K.M * XROW / 16);
      fill_ff<<<4096, 256, 0, K.s[0]>>>((uint4*)K.XT, (size_t)NR * T * (xtm ? XTP : XROW) / 16);
      fill_ff<<<1024, 256, 0, K.s[0]>>>((uint4*)K.XTS, (size_t)NR * T * 256 / 16);
      fill_ff<<<1024, 256, 0, K.s[0]>>>((uint4*)K.XS, (size_t)NS1 * K.M * 8 / 16);
      fill_ff<<<4096, 256, 0, K.s[0]>>>((uint4*)K.Hq, (size_t)K.M * HROW / 16);
      fill_ff<<<1024, 256, 0, K.s[0]>>>((uint4*)K.HS, (size_t)NS2 * K.M * 8 / 16);
      fill_ff<<<4096, 256, 0, K.s[0]>>>((uint4*)K.R, nR * 2 / 16);
      fill_ff<<<4096, 256, 0, K.s[0]>>>((uint4*)K.R1, nR * 2 / 16);
      fill_ff<<<4096, 256, 0, K.s[0]>>>((uint4*)K.out, nO * 2 / 16);
      if (gpl) {
        fill_ff<<<1024, 256, 0, K.s[0]>>>((uint4*)K.RT, (size_t)NR * T * 64 / 16);
        CK(hipMemsetAsync(K.scnt, 0, (size_t)NR * NE * 32 * sizeof(int), K.s[0]));
        CK(hipMemsetAsync(K.Hc, 0, NR * NE * sizeof(uint64_t), K.s[0]));
      }
    }
    sync_all();
  };
  {  // pre-flight: the dispatch of rank 0's first two tokens alone (one block)
    CK(hipSetDevice(0));
    if (gpl) {  // then rank 0's xsxp alone (no counts sent: an empty plan, every routing record ignored)
      if (xtm)
        qdispg<true><<<1, 64, 0, rk[0].s[0]>>>(rk[0].x, rk[0].dpe, rk[0].dpw, rk[0].drp, rk[0].drtp, rk[0].scnt,
                                               std::min(T, 2), 0);
      else
        qdispg<false><<<1, 64, 0, rk[0].s[0]>>>(rk[0].x, rk[0].dpe, rk[0].dpw, rk[0].drp, rk[0].drtp, rk[0].scnt,
                                                std::min(T, 2), 0);
      CK(hipGetLastError());
      CK(hipDeviceSynchronize());
      printf("pre-flight GPU-plan dispatch done\n");
      xsxp<<<gxg, 1024, 0, rk[0].s[0]>>>(gx_of(0, 0, false));
      CK(hipGetLastError());
      CK(hipDeviceSynchronize());
      int nt[4], mu = 0;
      CK(hipMemcpy(nt, rk[0].dnt1, sizeof(nt), hipMemcpyDeviceToHost));
      CK(hipMemcpy(&mu, rk[0].dmused, sizeof(int), hipMemcpyDeviceToHost));
      printf("pre-flight xsxp done (tiles %d %d %d %d, rows %d)\n", nt[0], nt[1], nt[2], nt[3], mu);
    } else if (qd3)
      qdisp3<<<std::min(T, 2), 224, 0, rk[0].s[0]>>>(rk[0].x, rk[0].dpdst, rk[0].dpw, rk[0].drp, std::min(T, 2), 0,
                                                     (int)home);
    else if (dedup)
      qdisp2<<<1, 64, 0, rk[0].s[0]>>>(rk[0].x, rk[0].dpdst, rk[0].dpw, rk[0].drp, std::min(T, 2), 0, dprobe, (int)home);
    else qdisp<<<1, 64, 0, rk[0].s[0]>>>(rk[0].x, rk[0].dpdst, rk[0].dpw, rk[0].drp, std::min(T, 2), 0);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    printf("pre-flight dispatch done\n");
    if (g1one) {  // the merged GEMM1 alone on GPU 0, one token tile of each kind
      g1::G1Args g4[4];
      int nt[4];
      for (int k = 0; k < 4; k++) {
        g4[k] = dedup ? rk[0].g1g : rk[0].g1a;
        g4[k].tiles = rk[0].dT1[k];
        nt[k] = gpl ? rk[0].bt1[k] : std::min<int>(1, (int)rk[0].t1[k].size());
      }
      if (gpl)  // the counts of the pre-flight's empty plan: every WG of the bound exits
        g1::launch_four<P77 | GAT, TSW | GAT | 524288 | 2097152>(g4, nt, rk[0].s[0], nullptr, rk[0].dnt1);
      else if (dedup && g1tb == 3 && g1three) g1::launch_three<TSW | GAT | 524288 | 2097152>(g4, nt, rk[0].s[0]);
      else if (dedup) g1::launch_four<P77 | GAT, TSW | GAT>(g4, nt, rk[0].s[0]);
      else g1::launch_four<P77, TSW>(g4, nt, rk[0].s[0]);
      CK(hipGetLastError());
      CK(hipDeviceSynchronize());
      printf("pre-flight merged GEMM1 done (tiles %d %d %d %d)\n", nt[0], nt[1], nt[2], nt[3]);
    }
    if (g1flag) {  // the flag kernels alone on GPU 0: the fork's signal on s[0], its waits and the join on the others
      LR& K = rk[0];
      const uint32_t v = ++K.g1n;
      waitk<<<1, 1, 0, K.s[1]>>>(K.g1f, 1, v, herr);
      sigk<<<1, 1, 0, K.s[0]>>>(K.g1f, v);
      for (int k = 0; k < 3; k++) sigk<<<1, 1, 0, K.s[k + 1]>>>(K.g1f + 1 + k, v);
      waitk<<<1, 1, 0, K.s[0]>>>(K.g1f + 1, 3, v, herr);
      CK(hipGetLastError());
      CK(hipDeviceSynchronize());
      printf("pre-flight GEMM1 flags done (err %u)\n", *herr);
      if (*herr) return 1;
    }
  }
  fill_all();
  layer();
  CK(hipGetLastError());
  sync_all();
  if (*herr) {
    printf("ABORT: a %s waited more than 2 s\n", *herr == 2 ? "djoin" : *herr == 3 ? "GEMM1 flag wait" : "combine6s");
    return 1;
  }
  // CX_GPLAN: each rank's GPU plan against the host plan (counts, first rows, tile lists and the layout's rows equal;
  // each pick on a row of its expert's range, every row once; the units cover each (expert, weight tile) once), then
  // the checks below read the GPU's rows
  if (gpl) {
    long long bad = 0, usame = 0;
    for (int d = 0; d < NR; d++) {
      CK(hipSetDevice(d));
      LR& K = rk[d];
      std::vector<int> cnt(NE), row0(NE), prow((size_t)NR * T * TOPK), uofs(nwg + 1);
      int nt[4], mu = 0;
      std::vector<int2> dst(K.M);
      CK(hipMemcpy(cnt.data(), K.dcnt, NE * sizeof(int), hipMemcpyDeviceToHost));
      CK(hipMemcpy(row0.data(), K.drow0, NE * sizeof(int), hipMemcpyDeviceToHost));
      CK(hipMemcpy(nt, K.dnt1, sizeof(nt), hipMemcpyDeviceToHost));
      CK(hipMemcpy(&mu, K.dmused, sizeof(int), hipMemcpyDeviceToHost));
      CK(hipMemcpy(prow.data(), K.dprow, prow.size() * sizeof(int), hipMemcpyDeviceToHost));
      CK(hipMemcpy(dst.data(), K.ddst, dst.size() * sizeof(int2), hipMemcpyDeviceToHost));
      CK(hipMemcpy(uofs.data(), K.dUofs, uofs.size() * sizeof(int), hipMemcpyDeviceToHost));
      bad += mu != K.Mh;
      for (int e = 0; e < NE; e++) bad += cnt[e] != K.cnt[e] || row0[e] != K.row0[e];
      for (int k = 0; k < 4; k++) {
        bad += nt[k] != (int)K.t1[k].size();
        std::vector<int4> tl(K.t1[k].size());
        if (!tl.empty() && nt[k] == (int)tl.size())
          CK(hipMemcpy(tl.data(), K.dT1[k], tl.size() * sizeof(int4), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < tl.size(); i++)
          bad += tl[i].x != K.t1[k][i].x || tl[i].y != K.t1[k][i].y || tl[i].z != K.t1[k][i].z;
      }
      const int nu = uofs[nwg];
      std::vector<int4> units(std::max(nu, 0));
      if (nu > 0) CK(hipMemcpy(units.data(), K.dU, (size_t)nu * sizeof(int4), hipMemcpyDeviceToHost));
      usame += uofs == K.uofs && units.size() == K.units.size() &&
               std::equal(units.begin(), units.end(), K.units.begin(), [](const int4& a, const int4& b) {
                 return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
               });
      std::vector<int> cov((size_t)NE * (N2 / ppush[pc].WR), 0);
      for (const int4& u : units) {
        if (u.x < 0 || u.x >= NE || u.w < 0 || u.w >= N2 / ppush[pc].WR || u.y < K.row0[u.x] ||
            u.y + u.z > K.row0[u.x] + K.cnt[u.x] || u.z <= 0) {
          bad++;
          continue;
        }
        cov[(size_t)u.x * (N2 / ppush[pc].WR) + u.w] += u.z;
      }
      for (int e = 0; e < NE; e++)
        for (int w = 0; w < N2 / ppush[pc].WR; w++) bad += cov[(size_t)e * (N2 / ppush[pc].WR) + w] != K.cnt[e];
      std::vector<char> seen(K.M, 0);
      for (size_t i = 0; i < pk.size(); i++) {
        if (pk[i] / NE != d) continue;
        const int e = pk[i] % NE, r = (int)(i / ((size_t)T * TOPK)), t = (int)(i / TOPK % T), k = (int)(i % TOPK);
        const int row = prow[((size_t)r * T + t) * TOPK + k];
        if (row < K.row0[e] || row >= K.row0[e] + K.cnt[e] || seen[row] || dst[row].x != r ||
            dst[row].y != t * TOPK + k) {
          bad++;
          continue;
        }
        seen[row] = 1;
        pdst[r][(size_t)t * TOPK + k] = make_int2(d, row);
        K.dst[row] = make_int2(r, t * TOPK + k);
        K.src[row] = make_int2(r, t);
        K.xrow[row] = r * T + t;
      }
    }
    printf("GPU plan check: %lld mismatches; units identical to the host plan's on %lld of %d ranks\n", bad, usame,
           NR);
    if (bad) {
      printf("ABORT: the GPU plan differs from the host plan\n");
      return 1;
    }
    gprow = false;
  }

  // checks. host MXFP4 of x[r][t] (qdisp's arithmetic): codes [H/2] (value i in nibble i % 2 of byte i / 2), scales
  // [H/32]
  auto quant_row = [&](int r, int t, std::vector<uint8_t>& c, std::vector<uint8_t>& s) {
    c.assign(XROW, 0);
    s.assign(H / 32, 0);
    for (int g = 0; g < H / 32; g++) {
      float f[32], amax = 0.f;
      for (int i = 0; i < 32; i++) {
        f[i] = xval((size_t)t * H + g * 32 + i, SXB + sal(r));
        amax = fmaxf(amax, fabsf(f[i]));
      }
      const int e = g1::cx::e8_fp4(amax);
      const float inv = ldexpf(1.f, 127 - e);
      for (int i = 0; i < 32; i++) c[g * 16 + i / 2] |= (uint8_t)(g1::cx::e2m1(f[i] * inv) << (4 * (i & 1)));
      s[g] = (uint8_t)e;
    }
  };
  std::vector<uint8_t> qc, qs;
  // 1. dispatch: sampled picks, their row in the expert rank's operand, byte for byte
  int dok = 0;
  const int dsmp = 64;
  for (int smp = 0; smp < dsmp; smp++) {
    const int r = rnd() % NR, t = rnd() % T, k = rnd() % TOPK;
    const int2 pd = pdst[r][(size_t)t * TOPK + k];
    const LR& D = rk[pd.x];
    quant_row(r, t, qc, qs);
    bool ok = true;
    for (int st = 0; st < NS1; st++) {
      uint8_t b[128], sc[8];
      const uint8_t* const src = home    ? D.X + ((size_t)st * D.M + D.hrow[pd.y]) * RB
                                 : xtm   ? D.XT + ((size_t)r * T + t) * XTP + (size_t)st * RB
                                 : dedup ? D.XT + ((size_t)st * NR * T + (size_t)r * T + t) * RB
                                         : D.X + ((size_t)st * D.M + pd.y) * RB;
      CK(hipMemcpy(b, src, 128, hipMemcpyDeviceToHost));
      CK(hipMemcpy(sc, D.XS + ((size_t)st * D.M + pd.y) * 8, 8, hipMemcpyDeviceToHost));
      ok &= memcmp(b, qc.data() + st * 128, 128) == 0 && memcmp(sc, qs.data() + st * 8, 8) == 0;
    }
    int2 ds;
    float wt;
    CK(hipMemcpy(&ds, D.ddst + pd.y, sizeof(ds), hipMemcpyDeviceToHost));
    CK(hipMemcpy(&wt, D.dwt + pd.y, sizeof(wt), hipMemcpyDeviceToHost));
    ok &= ds.x == r && ds.y == t * TOPK + k && wt == pw[((size_t)r * T + t) * TOPK + k];
    dok += ok;
  }
  printf("dispatch check: %d/%d sampled picks exact (codes, scales, slot, weight)%s\n", dok, dsmp,
         home ? ", codes once a (token, rank), in its home row" : dedup ? ", codes once a (token, rank)" : "");
  // 2. GEMM1: sampled (rank, row, 32-feature group) against a double-precision reference from the host x codes; a
  // code or scale counts as exact if it equals the rounding of the reference scaled by 1 - 2^-16, 1 or 1 + 2^-16
  std::vector<std::vector<uint8_t>> hq(NR), hs(NR);
  for (int d = 0; d < NR; d++) {
    CK(hipSetDevice(d));
    hq[d].resize((size_t)rk[d].M * HROW);
    hs[d].resize((size_t)NS2 * rk[d].M * 8);
    CK(hipMemcpy(hq[d].data(), rk[d].Hq, hq[d].size(), hipMemcpyDeviceToHost));
    CK(hipMemcpy(hs[d].data(), rk[d].HS, hs[d].size(), hipMemcpyDeviceToHost));
  }
  int nsc = 0, scok = 0, ncode = 0, codeok = 0;
  for (int smp = 0; smp < 48; smp++) {
    const int d = rnd() % NR, e = rnd() % NE;
    const LR& D = rk[d];
    if (D.cnt[e] == 0) continue;
    const int row = D.row0[e] + rnd() % D.cnt[e], fg = rnd() % (I / 32), M = D.M;
    quant_row(D.src[row].x, D.src[row].y, qc, qs);
    double h[32];
    for (int fl = 0; fl < 32; fl++) {
      const int f = fg * 32 + fl, grow = 64 * (f / 32) + 32 * (fl / 8 % 2) + 8 * (fl / 16) + fl % 8;
      double acc[2] = {0, 0};
      for (int q = 0; q < 2; q++) {
        const int wr = grow + 16 * q;
        for (int k = 0; k < H; k++) {
          const int st = k / SK, sb = (k % SK) / 32;
          const size_t wi = (((size_t)e * NS1 + st) * N1 + wr) * RB + (k % SK) / 2;
          const uint8_t wb = g1::gen(wi, g1::SW + sal(d), 0, 0);
          const uint8_t ws = g1::gen((((size_t)e * NS1 + st) * N1 + wr) * 8 + sb, g1::SWS + sal(d), g1::WS_LO,
                                     g1::WS_SPAN);
          const int xn = (qc[k / 2] >> (4 * (k & 1))) & 15;
          acc[q] += g1::fp4v(k & 1 ? wb >> 4 : wb & 15) * ldexp(1.0, ws - 127) * g1::fp4v(xn) *
                    ldexp(1.0, qs[k / 32] - 127);
        }
      }
      const double g = fmin(acc[0], 10.0), u = fmin(fmax(acc[1], -10.0), 10.0);
      h[fl] = g / (1 + exp(-g)) * u;
    }
    double amax = 0;
    for (int fl = 0; fl < 32; fl++) amax = fmax(amax, fabs(h[fl]));
    const int f0 = fg * 32;
    const uint8_t dsc = hs[d][((size_t)(f0 / SK) * M + row) * 8 + ((f0 % SK) / 128) * 4 + (f0 % 128) / 32];
    nsc++;
    const double tie[3] = {1 - 1.0 / 65536, 1, 1 + 1.0 / 65536};
    bool sok = false;
    for (double m : tie) sok |= dsc == g1::cx::e8_fp4((float)(amax * m));
    scok += sok;
    if (!sok) continue;
    const uint8_t* hb = &hq[d][(((size_t)(fg / 8) * (M / 16) + row / 16) * 8 + fg % 8) * 256 + (row % 16) * 16];
    const float inv = ldexpf(1.f, 127 - dsc);
    for (int fl = 0; fl < 32; fl++) {
      const uint32_t code = fl & 1 ? hb[fl / 2] >> 4 : hb[fl / 2] & 15;
      bool cok = false;
      for (double m : tie) cok |= code == g1::cx::e2m1((float)(h[fl] * m) * inv);
      ncode++;
      codeok += cok;
    }
  }
  printf("GEMM1 check: scales %d/%d, codes %d/%d (exact up to ties)\n", scok, nsc, codeok, ncode);
  // 3. outputs: no receive slot left unwritten (no non-finite sum); sampled (rank, token, 8-dim group) against a
  // double-precision reference from the h the GPUs wrote (each y row and the sum are rounded to bf16 once)
  unsigned long long nonfin = 0;
  for (int r = 0; r < NR; r++) {
    CK(hipSetDevice(r));
    CK(hipMemset(rk[r].dBad, 0, sizeof(unsigned long long)));
    count_nonfinite<<<2048, 256>>>(rk[r].out, nO, rk[r].dBad);
    unsigned long long b = 0;
    CK(hipMemcpy(&b, rk[r].dBad, sizeof(b), hipMemcpyDeviceToHost));
    nonfin += b;
  }
  std::vector<double> refs, outs, mags;
  for (int smp = 0; smp < 64; smp++) {
    const int g = rnd() % NR, t = rnd() % T, dg = rnd() % (H / 8);
    uint16_t ob[8];
    CK(hipSetDevice(g));
    CK(hipMemcpy(ob, rk[g].out + (size_t)t * H + dg * 8, 16, hipMemcpyDeviceToHost));
    for (int dl = 0; dl < 8; dl++) {
      const int dim = dg * 8 + dl;
      double sum = 0, mag = 0;
      for (int k = 0; k < TOPK; k++) {
        const size_t i = ((size_t)g * T + t) * TOPK + k;
        const int2 pd = pdst[g][(size_t)t * TOPK + k];
        const int d = pd.x, row = pd.y, e = pk[i] % NE, M = rk[d].M;
        double acc = 0;
        for (int kk0 = 0; kk0 < I; kk0++) {
          const int st = kk0 / SK, kk = kk0 % SK;
          const uint8_t hb = hq[d][(((size_t)st * (M / 16) + row / 16) * 8 + kk / 32) * 256 + (row % 16) * 16 + (kk % 32) / 2];
          const uint8_t hsc = hs[d][((size_t)st * M + row) * 8 + kk / 32];
          const size_t wi = (((size_t)e * NS2 + st) * N2 + dim) * RB + kk / 2;
          const uint8_t wb = gen(wi, SW + sal(d), 0, 0);
          const uint8_t ws = gen((((size_t)e * NS2 + st) * N2 + dim) * 8 + kk / 32, SWS + sal(d), WS_LO, WS_SPAN);
          acc += fp4v(kk & 1 ? wb >> 4 : wb & 15) * ldexp(1.0, ws - 127) * fp4v(kk & 1 ? hb >> 4 : hb & 15) *
                 ldexp(1.0, hsc - 127);
        }
        sum += acc * pw[i];
        mag += fabs(acc * pw[i]);
      }
      const uint32_t bits = (uint32_t)ob[dl] << 16;
      float ov;
      memcpy(&ov, &bits, 4);
      refs.push_back(sum);
      outs.push_back(ov);
      mags.push_back(mag);
    }
  }
  double mref = 0;
  for (double v : refs) mref += fabs(v);
  mref /= refs.empty() ? 1 : (double)refs.size();
  int nbad = 0;
  double maxr = 0;
  for (size_t q = 0; q < refs.size(); q++) {
    const double err = fabs(outs[q] - refs[q]), tol = ldexp(mags[q] + fabs(refs[q]), -8) + 1e-4 * mref;
    nbad += !(err <= tol);
    maxr = fmax(maxr, err / tol);
  }
  printf("check: %llu non-finite outputs; %d/%zu sampled values within bf16 rounding (max err/tol %.3f, mean|ref| %.3f)\n",
         nonfin, (int)refs.size() - nbad, refs.size(), maxr, mref);

  // for a kernel trace: 20 back-to-back layers queued behind a blocker on every rank, nothing else
  if (getenv("CX_PROF") && atoi(getenv("CX_PROF"))) {
    sync_all();
    __atomic_store_n(hflag, 0, __ATOMIC_SEQ_CST);
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      blocker<<<1, 32, 0, rk[r].s[0]>>>(hflag);
    }
    const auto q0 = std::chrono::steady_clock::now();
    for (int q = 0; q < 20; q++) layer();
    const double qms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    __atomic_store_n(hflag, 1, __ATOMIC_SEQ_CST);
    sync_all();
    printf("queueing %.2f ms%s\n===PROF_DONE\n", qms, qms > 1500 ? " BLOCKER_TIMEOUT: the GPUs waited for the host" : "");
    return *herr ? 1 : 0;
  }

  // timing: 10 back-to-back runs, 5 times (returns the best, *med the median), every rank's first stream held by a
  // blocker until all are queued; device 0 records the start and, after joining every rank's last kernel, the end
  hipEvent_t e0, e1;
  CK(hipSetDevice(0));
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  double worst_queue_ms = 0;
  auto timeit = [&](auto&& fn, float* med) {
    float v[5];
    for (int rep = 0; rep < 5; rep++) {
      sync_all();
      __atomic_store_n(hflag, 0, __ATOMIC_SEQ_CST);
      const auto q0 = std::chrono::steady_clock::now();
      for (int r = 0; r < NR; r++) {
        CK(hipSetDevice(r));
        blocker<<<1, 32, 0, rk[r].s[0]>>>(hflag);
      }
      CK(hipSetDevice(0));
      CK(hipEventRecord(e0, rk[0].s[0]));
      for (int q = 0; q < 10; q++) fn();
      for (int r = 0; r < NR; r++) {
        CK(hipSetDevice(r));
        CK(hipEventRecord(rk[r].done, rk[r].s[0]));
      }
      CK(hipSetDevice(0));
      for (int h = 1; h < NR; h++) CK(hipStreamWaitEvent(rk[0].s[0], rk[h].done, 0));
      CK(hipEventRecord(e1, rk[0].s[0]));
      worst_queue_ms = std::max(worst_queue_ms,
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count());
      __atomic_store_n(hflag, 1, __ATOMIC_SEQ_CST);
      CK(hipEventSynchronize(e1));
      float ms;
      CK(hipEventElapsedTime(&ms, e0, e1));
      v[rep] = ms / 10 * 1e3f;
    }
    std::sort(v, v + 5);
    *med = v[2];
    return v[0];
  };
  float md_layer, md_disp, md_g1, md_s2;
  auto clk_show = [&](const char* what) {  // CX_G1CLK: the tail WGs' records of the last run
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipDeviceSynchronize());
      printf("GEMM1 clock (%s) rank %d:", what, r);
      std::vector<long long> h[4];
      long long t0 = 0x7fffffffffffffffLL;
      for (int k = 1; k < 4; k++) {
        const int n = (int)rk[r].t1[k].size() * g1::FOUR_NWT[k];
        h[k].resize((size_t)n * 4);
        if (n) CK(hipMemcpy(h[k].data(), rk[r].dclk[k], h[k].size() * sizeof(long long), hipMemcpyDeviceToHost));
        for (int b = 0; b < n; b++) t0 = std::min(t0, h[k][b * 4 + 1]);
      }
      for (int k = 1; k < 4; k++) {  // starts and ends in us from the first start of any kind
        const int n = (int)h[k].size() / 4;
        if (!n) continue;
        double cyc = 0, wall = 0;
        long long s0 = h[k][1], s1 = h[k][1], e1 = h[k][3];
        for (int b = 0; b < n; b++) {
          const long long* o = &h[k][b * 4];
          cyc += (double)(o[2] - o[0]), wall += (double)(o[3] - o[1]);
          s0 = std::min(s0, o[1]), s1 = std::max(s1, o[1]), e1 = std::max(e1, o[3]);
        }
        printf(" tail%d %d WGs, WG %.2f us, %.3f GHz, starts %.1f..%.1f, last end %.1f;", 32 << (k - 1), n,
               wall * 0.01 / n, cyc / (wall * 10.0), (s0 - t0) * 0.01, (s1 - t0) * 0.01, (e1 - t0) * 0.01);
      }
      printf("\n");
    }
  };
  // CX_CTS: each rank's last combine6s, us from its first block's start: block 0's poll (from before its flag stores
  // until every rank's flag was here), the last block's poll end, the longest fence, a block's sum (median and max),
  // the spread of the block starts, the last block's end
  auto cts_show = [&](const char* what) {
    if (!cts) return;
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipDeviceSynchronize());
      std::vector<unsigned long long> c((size_t)cg * 4);
      CK(hipMemcpy(c.data(), rk[r].dcts, c.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
      unsigned long long s0 = c[0], s1 = c[0], p1 = c[1], e1 = c[3], fmx = 0;
      std::vector<double> w(cg);
      for (int b = 0; b < cg; b++) {
        const unsigned long long* o = &c[(size_t)b * 4];
        s0 = std::min(s0, o[0]);
        s1 = std::max(s1, o[0]);
        p1 = std::max(p1, o[1]);
        e1 = std::max(e1, o[3]);
        fmx = std::max(fmx, o[2] - o[1]);
        w[b] = (double)(o[3] - o[2]) * 0.01;
      }
      std::sort(w.begin(), w.end());
      printf("combine clocks (%s) rank %d (us from the first block's start): block 0 poll %.2f | last poll end %.2f | "
             "longest fence %.2f | sum median %.2f max %.2f | starts %.2f | end %.2f\n",
             what, r, (double)(c[1] - c[0]) * 0.01, (double)(p1 - s0) * 0.01, (double)fmx * 0.01, w[cg / 2],
             w[cg - 1], (double)(s1 - s0) * 0.01, (double)(e1 - s0) * 0.01);
    }
  };
  lon = lclk;
  const float us_layer = timeit(layer, &md_layer);
  lon = false;
  // CX_LCLK: each rank's medians over the timed layers but the first two of each run of 10 (us): dispatch, GEMM1,
  // GEMM2, combine6s (its barrier wait included), the layer's span and the period to the next layer's start
  if (lclk) {
    sync_all();
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      std::vector<long long> c(64 * 8);
      CK(hipMemcpy(c.data(), rk[r].lclk, c.size() * sizeof(long long), hipMemcpyDeviceToHost));
      std::vector<double> d[6];
      for (int l = 0; l < std::min(lcn, 64); l++) {
        if (l % 10 < 2) continue;
        const long long* o = &c[(size_t)l * 8];
        for (int k = 0; k < 4; k++) d[k].push_back((o[k + 1] - o[k]) * 0.01);
        d[4].push_back((o[4] - o[0]) * 0.01);
        if (l % 10 < 9 && l + 1 < std::min(lcn, 64)) d[5].push_back((c[(size_t)(l + 1) * 8] - o[0]) * 0.01);
      }
      auto med = [](std::vector<double> v) {
        if (v.empty()) return -1.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      printf("layer clocks rank %d (median of %zu layers, us): dispatch %.1f | GEMM1 %.1f | GEMM2 %.1f | combine %.1f | "
             "span %.1f | period %.1f\n",
             r, d[0].size(), med(d[0]), med(d[1]), med(d[2]), med(d[3]), med(d[4]), med(d[5]));
    }
  }
  if (g1clk) clk_show("layer");
  cts_show("layer");
  if (gpl && rk[0].dgclk)  // CX_GPCLK: xsxp in the last layer, us from WG 0's start
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipDeviceSynchronize());
      long long c[8 + 2 * 256];
      CK(hipMemcpy(c, rk[r].dgclk, sizeof(c), hipMemcpyDeviceToHost));
      long long s0 = c[8], s1 = c[8], e1 = c[9];
      for (int b = 1; b < gxg; b++) {
        s0 = std::min(s0, c[8 + 2 * b]);
        s1 = std::max(s1, c[8 + 2 * b]);
        e1 = std::max(e1, c[9 + 2 * b]);
      }
      auto u = [&](long long v) { return (v - c[8]) * 0.01; };
      printf("xsxp clocks rank %d (us from WG 0's start): rows laid out %.2f | barrier %.2f | tiles %.2f | records "
             "%.2f | WG 0 end %.2f | WG starts %.2f .. %.2f | last end %.2f\n",
             r, u(c[1]), u(c[2]), u(c[3]), u(c[4]), u(c[9]), u(s0), u(s1), u(e1));
    }
  dpp_on = dpprobe;
  const float us_disp = timeit(disp_all, &md_disp);
  dpp_on = 0;
  if (dpprobe) {  // qdispg's places went on counting without xsxp's join to clear them
    sync_all();
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipMemset(rk[r].scnt, 0, (size_t)NR * NE * 32 * sizeof(int)));
    }
    sync_all();
    printf("CX_DPPROBE=%d: the dispatch timing is %s\n", dpprobe,
           dpprobe == 1   ? "qdispg alone"
           : dpprobe == 2 ? "qdispg and xsxp"
           : dpprobe == 3 ? "qdispg alone, every store local"
           : dpprobe == 4 ? "qdispg, xsxp and xsxg's units WGs"
                          : "qdispg, xsxp and xsxg's scale copy");
  }
  const float us_g1 = timeit(gemm1_all, &md_g1);
  if (g1clk) clk_show("GEMM1 alone");
  // CX_S2RND=1 (probe): stage 2 timed on cx_stage2's random h instead of GEMM1's
  if (getenv("CX_S2RND") && atoi(getenv("CX_S2RND"))) {
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      fill<<<8192, 256, 0, rk[r].s[0]>>>(rk[r].Hq, (size_t)rk[r].M * HROW, SX + 16 * r, 0, 0);
      fill<<<8192, 256, 0, rk[r].s[0]>>>(rk[r].HS, (size_t)NS2 * rk[r].M * 8, SXS + 16 * r, XS_LO, XS_SPAN);
    }
  }
  const float us_s2 = timeit(stage2_all, &md_s2);
  cts_show("stage 2");
  printf("T %d layer %.1f us (median %.1f) | dispatch %.1f us (%.1f) | GEMM1 %.1f us (%.1f) | stage 2 %.1f us (%.1f) "
         "(dedup %d, plan %s, XT %s, R %s, GEMM1 %s, tails %d%s; GPU time, best and median of 5; slowest queueing %.2f "
         "ms%s)\n",
         T, us_layer, md_layer, us_disp, md_disp, us_g1, md_g1, us_s2, md_s2, dmode, gpl ? "GPU" : "host",
         xtm ? "rows" : "planes", ruc ? "uncached" : "coarse", g1mode, g1tb,
         g12 ? ", GEMM2 beside GEMM1 on its own CUs (probe)" : "",
         worst_queue_ms,
         worst_queue_ms > 1500 ? " BLOCKER_TIMEOUT: numbers include host time" : "");

  // CX_STRESS=n: n more layers from 0xff-filled buffers, each rank's whole output compared with the checked run's
  const char* stress_env = getenv("CX_STRESS");
  const int nstress = stress_env ? atoi(stress_env) : 0;
  if (nstress > 0) {
    fill_all();
    layer();
    sync_all();
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipMemcpy(rk[r].out0, rk[r].out, nO * 2, hipMemcpyDeviceToDevice));
    }
    unsigned long long bad = 0;
    int badruns = 0;
    for (int q = 0; q < nstress; q++) {
      fill_all();
      layer();
      sync_all();
      unsigned long long b = 0;
      for (int r = 0; r < NR; r++) {
        CK(hipSetDevice(r));
        CK(hipMemset(rk[r].dBad, 0, sizeof(unsigned long long)));
        cmp16<<<2048, 256>>>((const uint4*)rk[r].out, (const uint4*)rk[r].out0, nO * 2 / 16, rk[r].dBad);
        unsigned long long x = 0;
        CK(hipMemcpy(&x, rk[r].dBad, sizeof(x), hipMemcpyDeviceToHost));
        b += x;
      }
      bad += b;
      badruns += b != 0;
    }
    printf("stress: %d runs, %d with differences, %llu differing 16-B words (4 x %zu B compared a run)\n", nstress,
           badruns, bad, nO * 2);
  }
  if (*herr) {
    printf("ABORT: a %s waited more than 2 s\n", *herr == 2 ? "djoin" : *herr == 3 ? "GEMM1 flag wait" : "combine6s");
    return 1;
  }
  return 0;
}
