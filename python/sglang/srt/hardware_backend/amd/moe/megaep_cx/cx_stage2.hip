// MegaEP (Cursor branch) prefill stage 2 on 4 GPUs (EP4, one process): every rank's GEMM2 (cx_gemm2.hip, P & 65536)
// sends each weighted bf16 y row to its source rank's receive buffer R [T * 6][H] (slot = token * 6 + pick); once
// every rank's GEMM2 is done, each rank sums the 6 slots of each of its tokens (fp32, bf16 out).
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_stage2 cx_stage2.hip ; Run: ./cx_stage2 T [pol]
#define CX_G2_NO_MAIN
#include "cx_gemm2.hip"
#include <chrono>

constexpr int NR = 4, TOPK = 6, NE = 96;

__device__ __forceinline__ void combine_rows(const uint16_t* __restrict__ R, uint16_t* __restrict__ out, int T) {
  constexpr int CPR = H / 8;  // 16-B chunks a row
  const size_t n = (size_t)T * CPR;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t t = i / CPR, c = i % CPR;
    v4i v[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) v[k] = *(const v4i*)(R + (t * TOPK + k) * H + c * 8);
    v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < TOPK; k++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t u = (uint32_t)v[k][j];
        s[2 * j] += __uint_as_float(u << 16);
        s[2 * j + 1] += __uint_as_float(u & 0xffff0000u);
      }
    *(v4i*)(out + t * H + c * 8) = __builtin_bit_cast(v4i, __builtin_convertvector(s, v8bf));
  }
}
// combine_rows with U chunks a thread in flight: the 6 U row loads of a pass issued before any sum (a grid that
// stays resident, each thread a few passes, instead of one chunk a thread and a second round of blocks)
template <int U>
__device__ __forceinline__ void combine_rows_u(const uint16_t* __restrict__ R, uint16_t* __restrict__ out, int T) {
  constexpr uint32_t CPR = H / 8;
  const uint32_t n = (uint32_t)T * CPR, G = gridDim.x * blockDim.x;
  for (uint32_t i0 = blockIdx.x * blockDim.x + threadIdx.x; i0 < n; i0 += U * G) {
    v4i v[U][TOPK];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint32_t i = min(i0 + u * G, n - 1), t = i / CPR, c = i % CPR;
#pragma unroll
      for (int k = 0; k < TOPK; k++) v[u][k] = *(const v4i*)(R + ((size_t)t * TOPK + k) * H + c * 8);
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint32_t i = i0 + u * G, t = i / CPR, c = i % CPR;
      v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < TOPK; k++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t w = (uint32_t)v[u][k][j];
          s[2 * j] += __uint_as_float(w << 16);
          s[2 * j + 1] += __uint_as_float(w & 0xffff0000u);
        }
      if (i < n) *(v4i*)(out + (size_t)t * H + c * 8) = __builtin_bit_cast(v4i, __builtin_convertvector(s, v8bf));
    }
  }
}
__global__ void combine6(const uint16_t* __restrict__ R, uint16_t* __restrict__ out, int T) { combine_rows(R, out, T); }
// combine6 behind a device-side barrier: block 0 sets slot `self` of every rank's flags to `epoch` (the GEMM2 before
// it on this stream has finished, so its rows are in every R), then each block waits until every rank's slot in this
// rank's flags reached `epoch`. A wait longer than 2 s gives up and raises *err, so it can never hang the GPU.
// bar (CX_BAR): 0 = each flag polled with acquire loads; 1 = all four polled with relaxed loads, one acquire fence at
// system scope once they are set; 2 = the same with the fence at agent scope. U > 1: combine_rows_u<U>
// TS (probe): block b's wall clocks at its start, when the poll ended, after the fence and at its end into
// ts[4 b .. 4 b + 3]
template <int U = 1, bool TS = false>
__global__ void combine6s(const uint16_t* __restrict__ R, uint16_t* __restrict__ out, int T, uint32_t epoch, int self,
                          uint32_t* f0, uint32_t* f1, uint32_t* f2, uint32_t* f3, const uint32_t* mine,
                          unsigned int* err, int bar, unsigned long long* ts) {
  uint64_t c0 = 0, c1 = 0, c2 = 0;
  if constexpr (TS) c0 = wall_clock64();
  if (blockIdx.x == 0 && threadIdx.x < NR) {
    uint32_t* const f = threadIdx.x == 0 ? f0 : threadIdx.x == 1 ? f1 : threadIdx.x == 2 ? f2 : f3;
    __hip_atomic_store(f + self, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  if (threadIdx.x == 0) {
    const uint64_t t0 = wall_clock64();
    if (bar == 0) {
      for (int h = 0; h < NR; h++)
        while (__hip_atomic_load(mine + h, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
          if (wall_clock64() - t0 > 200000000ull) {
            __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            break;
          }
          __builtin_amdgcn_s_sleep(1);
        }
    } else {
      for (;;) {
        uint32_t m = ~0u;
#pragma unroll
        for (int h = 0; h < NR; h++) m = min(m, __hip_atomic_load(mine + h, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
        if (m >= epoch) break;
        if (wall_clock64() - t0 > 200000000ull) {
          __hip_atomic_store(err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          break;
        }
        __builtin_amdgcn_s_sleep(1);
      }
      if constexpr (TS) c1 = wall_clock64();
      if (bar == 1) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      else __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    if constexpr (TS) c2 = wall_clock64();
  }
  __syncthreads();
  if constexpr (U > 1) combine_rows_u<U>(R, out, T);
  else combine_rows(R, out, T);
  if constexpr (TS) {
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned long long* const o = ts + 4 * blockIdx.x;
      o[0] = c0;
      o[1] = c1 ? c1 : c2;
      o[2] = c2;
      o[3] = wall_clock64();
    }
  }
}
__global__ void fill_ff(uint4* p, size_t n) {  // through the caches, unlike a DMA fill
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = make_uint4(~0u, ~0u, ~0u, ~0u);
}
// holds a stream until the host has queued every timed launch (gives up after 2 s so it can never hang the GPU)
__global__ void blocker(const volatile int* flag) {
  if (threadIdx.x == 0) {
    const uint64_t t0 = wall_clock64();
    while (*flag == 0 && wall_clock64() - t0 < 200000000ull) __builtin_amdgcn_s_sleep(8);
  }
}
// bf16 values with an all-ones exponent (a receive slot nobody wrote keeps its 0xffff fill and turns the sum to NaN)
__global__ void count_nonfinite(const uint16_t* p, size_t n, unsigned long long* bad) {
  unsigned long long k = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    k += (p[i] & 0x7f80) == 0x7f80;
  if (k) atomicAdd(bad, k);
}

// CX_FWD: the forwarder, one WG of NWV waves on each CU that GEMM2 leaves free. WG f walks units ford[f], ford[f + G],
// ... (G WGs); wave w owns rows RPW w .. RPW w + RPW - 1 of a unit (RPW = 128 / NWV). Once GEMM2 has stored the unit's
// tile (uflag[u] reached epoch), the wave copies its rows of Y and their dst entries into LDS with async loads and
// hands each 8-row chunk to the tensor data mover, one scatter store per other rank present (GEMM2 wrote this rank's
// rows straight into its receive buffer). The dst entries go through LDS, not registers: a register load would make
// every send wait for all loads in flight (s_wait_loadcnt 0), the latest unit's included. A wave has FD LDS buffers:
// while it sends unit k, the rows of units k + 1 .. k + F are on their way in, and it refills a buffer only once the
// stores of the unit that held it are done. Lane i holds the i-th unit of the current batch of 32 and its flag, so one
// load checks 32 flags. A flag not set within 2 s raises *err and is passed over, so it can never hang the GPU.
struct FwdArgs {
  const uint16_t* Y;
  const int2* dst;
  // forwarding order: unit, first row, rows | b1 << 8 | b2 << 16 | b3 << 24, column tile; b_j: the unit's rows before
  // the first one from source rank j (an expert's rows are in source-rank order)
  const int4* ford;
  const uint32_t* uflag;
  uint16_t *peer0, *peer1, *peer2, *peer3;
  unsigned int* err;
  unsigned long long* ts;  // CX_FWDTS: per wave, clocks polling, waiting for loads, waiting for stores, in all; units
  int nford, self, rrows, M;
  uint32_t epoch;
  int probe;  // CX_FWDPROBE (wrong results): bit 0 no TDM stores, bit 1 no Y loads
  int skip;   // CX_FWDSKIP (default 1): load only the rows that go to another rank
  int tl;     // CX_FWDTL=1: a wave's rows of Y in one TDM load instead of an async load a row
};
// until at most n of this wave's async loads are in flight (they complete in order)
template <int MAX>
__device__ __forceinline__ void wait_async_le(int n) {
  if (n >= MAX) {
    __builtin_amdgcn_s_wait_asynccnt(MAX);
    return;
  }
  sfor<MAX>([&](auto c) {
    if (n == decltype(c)::value) __builtin_amdgcn_s_wait_asynccnt(decltype(c)::value);
  });
}
// until at most n of this wave's TDM ops are in flight (exact up to MAX)
template <int MAX>
__device__ __forceinline__ void wait_tensor_n(int n) {
  if (n >= MAX) {
    __builtin_amdgcn_s_wait_tensorcnt(MAX);
    return;
  }
  sfor<MAX>([&](auto c) {
    if (n == decltype(c)::value) __builtin_amdgcn_s_wait_tensorcnt(decltype(c)::value);
  });
}
// TDM load at device scope: ROWS rows (nv of them real, the rest zero) of 256 bf16 from g (H elements a row) into
// LDS rows of 2 TW bytes from byte lds
template <int TW, int ROWS>
__device__ __forceinline__ void tdm_ldrows(uint32_t lds, const uint16_t* g, int nv) {
  const uint64_t v = (uint64_t)g;
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(lds);
  g0.globalAddr(((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(v >> 32)) << 32) |
                (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)v));
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(1);
  g1.tensorDim0(256);
  g1.tensorDim1(nv);
  g1.tensorDim0Stride(H);
  g1.tensorDim1Stride(nv * H);
  g1.tileDim0(TW);
  g1.tileDim1(ROWS);
  const v4i z4 = {0, 0, 0, 0};
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_load_to_lds(g0.m_bitfield, g1.m_bitfield, z4, z4, z8, 16);
  asm volatile("s_nop 0");
}
// until at most n of this wave's TDM ops are in flight, n rounded down to 0, 1, 2, 4, 8, 16 or 32 (they complete in
// order, so the ones issued before the last n are done)
__device__ __forceinline__ void wait_tensor_le(int n) {
  if (n >= 32) __builtin_amdgcn_s_wait_tensorcnt(32);
  else if (n >= 16) __builtin_amdgcn_s_wait_tensorcnt(16);
  else if (n >= 8) __builtin_amdgcn_s_wait_tensorcnt(8);
  else if (n >= 4) __builtin_amdgcn_s_wait_tensorcnt(4);
  else if (n >= 2) __builtin_amdgcn_s_wait_tensorcnt(2);
  else if (n >= 1) __builtin_amdgcn_s_wait_tensorcnt(1);
  else __builtin_amdgcn_s_wait_tensorcnt(0);
}
// LDS of a forwarder WG: per wave FD buffers of 128 / waves rows (pt bytes apart) and their dst entries (8 B each)
constexpr int fwd_lds(int fd, int pt) { return 128 * fd * (pt + 8); }
// PT: LDS pitch of a row (512, or 528 as GEMM2's y tile)
template <int NWV, int FD, int F, int PT>
__global__ void __launch_bounds__(NWV * 32, 1) fwd(FwdArgs a) {
  constexpr int RPW = 128 / NWV;       // rows a wave owns of a unit (an async load each a lane)
  constexpr int MAXA = F * (RPW + 1);  // async loads in flight at most: F units' rows and their dst entries
  static_assert((RPW == 8 || RPW == 16) && F >= 1 && FD - F >= 2 && FD - F <= 3, "8 or 16 waves; F units ahead");
  static_assert(PT == 512 || PT == 528, "row pitch");
  static_assert(fwd_lds(FD, PT) <= LDS_CU, "LDS");
  extern __shared__ __align__(16) uint8_t smem[];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
  l_u8* const wb = (l_u8*)smem + wave * FD * RPW * PT;
  l_u8* const db = (l_u8*)smem + NWV * FD * RPW * PT + wave * FD * RPW * 8;  // buffer s: RPW dst entries at s RPW 8
  const int G = gridDim.x, n = (a.nford - (int)blockIdx.x + G - 1) / G;
  if (n <= 0) return;
  // a buffer's unit: its rows and rank boundaries (ford .z), its column tile; TDM ops by its last store, async loads by
  // its last load
  int nrs[FD], wts[FD], endc[FD], aend[FD], lend[FD];  // lend: TDM ops by its TDM load (CX_FWDTL)
  int tot = 0, acnt = 0;                               // TDM ops, async loads issued
#pragma unroll
  for (int s = 0; s < FD; s++) nrs[s] = wts[s] = endc[s] = aend[s] = lend[s] = 0;
  int4 bu = make_int4(-1, 0, 0, 0);  // lane i: unit kb + i of this WG
  uint32_t rdy = 0;                  // the lanes whose unit's flag reached epoch
  int kb = -32;
  const bool ts = a.ts != nullptr;
  // tlw: when the last wait for a flag ended; tsi, tli: clocks issuing the stores, the loads
  unsigned long long tp = 0, tl = 0, tw = 0, np = 0, tlw = 0, tsi = 0, tli = 0;
  const unsigned long long tb = ts ? wall_clock64() : 0;
  auto fetch = [&](int k, auto sc) __attribute__((always_inline)) {  // unit k's rows of this wave into buffer s
    constexpr int s = decltype(sc)::value;
    unsigned long long c = ts ? wall_clock64() : 0;
    if (k >= kb + 32) {
      kb += 32;
      const int j = kb + lane;
      bu = j < n ? a.ford[blockIdx.x + j * G] : make_int4(-1, 0, 0, 0);
      rdy = 0;
    }
    const int i = k - kb;
    // relaxed, and the rows read at device scope: an acquire would invalidate this XCD's L2 (global_inv) every poll
    if (!(rdy >> i & 1)) {
      const unsigned long long c0 = wall_clock64();
      for (;;) {
        const uint32_t f =
            bu.x >= 0 ? __hip_atomic_load(a.uflag + bu.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0u;
        rdy = __builtin_amdgcn_ballot_w32(f >= a.epoch);
        np++;
        if (rdy >> i & 1) break;
        if (wall_clock64() - c0 > 200000000ull) {
          if (lane == 0) __hip_atomic_store(a.err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          rdy |= 1u << i;
          break;
        }
        __builtin_amdgcn_s_sleep(1);
      }
      if (ts) tlw = wall_clock64() - tb;
    }
    const int t0 = __builtin_amdgcn_readlane(bu.y, i), z = __builtin_amdgcn_readlane(bu.z, i),
              wt = __builtin_amdgcn_readlane(bu.w, i);
    nrs[s] = z;
    wts[s] = wt;
    const int nr = z & 255, b1 = z >> 8 & 255, b2 = z >> 16 & 255, b3 = (int)((uint32_t)z >> 24);
    const int r0 = t0 + RPW * wave;
    if (ts) {
      const unsigned long long c1 = wall_clock64();
      tp += c1 - c;
      c = c1;
    }
    wait_tensor_le(tot - endc[s]);  // the stores that last read buffer s are done
    if (ts) {
      const unsigned long long c1 = wall_clock64();
      tw += c1 - c;
      c = c1;
    }
    bool any = false;  // a row of this wave goes to another rank
    {
      l_u8* const b = wb + s * RPW * PT + lane * 16;
      const uint8_t* const src = (const uint8_t*)(a.Y + wt * 256) + lane * 16;
#pragma unroll
      for (int q = 0; q < RPW; q++) {
        const int ri = RPW * wave + q;
        const bool far = ri < nr && (ri >= b1) + (ri >= b2) + (ri >= b3) != a.self;
        any |= far;
        if (!a.tl && (far || (!a.skip && ri < nr)) && !(a.probe & 2)) {
          ald<16>(src + (size_t)(r0 + q) * H * 2, b + q * PT);
          acnt++;
        }
      }
    }
    if (a.tl && any && !(a.probe & 2)) {
      tdm_ldrows<PT / 2, RPW>((uint32_t)(uintptr_t)(wb + s * RPW * PT), a.Y + (size_t)r0 * H + wt * 256,
                              min(nr - RPW * wave, RPW));
      tot++;
    }
    lend[s] = tot;
    // lane i < RPW / 2: the dst entries of rows r0 + 2 i, r0 + 2 i + 1 (r0 and M are even, so 16-B aligned)
    if (any) {
      if (lane < RPW / 2) ald((const uint8_t*)(a.dst + min(r0 + 2 * lane, a.M - 2)), db + s * RPW * 8 + lane * 16);
      acnt++;
    }
    aend[s] = acnt;
    if (ts) tli += wall_clock64() - c;
  };
  auto send = [&](int k, auto sc) __attribute__((always_inline)) {  // buffer s's rows to the other ranks
    constexpr int s = decltype(sc)::value;
    unsigned long long c = ts ? wall_clock64() : 0;
    wait_async_le<MAXA>(acnt - aend[s]);  // this buffer's loads are done
    if (a.tl) wait_tensor_n<16>(tot - lend[s]);
    if (ts) {
      const unsigned long long c1 = wall_clock64();
      tl += c1 - c;
      c = c1;
    }
    const int z = nrs[s], wt = wts[s];
    const int nr = z & 255, b1 = z >> 8 & 255, b2 = z >> 16 & 255, b3 = (int)((uint32_t)z >> 24);
    const int ri = RPW * wave + lane;
    int dk = -1, dy = 0;
    if (lane < RPW && ri < nr) {
      dk = (ri >= b1) + (ri >= b2) + (ri >= b3);
      if (dk != a.self) {
        const l_i32* const d = (const l_i32*)(db + s * RPW * 8 + lane * 8);
        dy = d[1];
        if (d[0] != dk) __hip_atomic_store(a.err, 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      }
    }
    if (RPW * wave < nr && !(a.probe & 1)) {
      const uint32_t lb = (uint32_t)(uintptr_t)(wb + s * RPW * PT);
#pragma unroll
      for (int h = 0; h < RPW / 8; h++) {
        int ix[8];
#pragma unroll
        for (int i = 0; i < 8; i++) ix[i] = __builtin_amdgcn_readlane(dy, 8 * h + i);
#pragma unroll
        for (int r = 0; r < NR; r++) {
          if (r == a.self) continue;
          const uint32_t m = __builtin_amdgcn_ballot_w32(dk == r) >> (8 * h) & 255u;
          if (m == 0) continue;
          const int bd = a.rrows;
          const v4i i0 = {m & 1 ? ix[0] : bd, m & 2 ? ix[1] : bd, m & 4 ? ix[2] : bd, m & 8 ? ix[3] : bd};
          const v4i i1 = {m & 16 ? ix[4] : bd, m & 32 ? ix[5] : bd, m & 64 ? ix[6] : bd, m & 128 ? ix[7] : bd};
          const uint16_t* const rb = r == 0 ? a.peer0 : r == 1 ? a.peer1 : r == 2 ? a.peer2 : a.peer3;
          tdm_rows<0, PT / 2>(lb + 8 * h * PT, rb + wt * 256, i0, i1, (uint32_t)bd);
          tot++;
        }
      }
    }
    endc[s] = tot;
    if (ts) tsi += wall_clock64() - c;
  };
  sfor<F>([&](auto t) {
    if (decltype(t)::value < n) fetch(decltype(t)::value, t);
  });
  for (int k0 = 0; k0 < n; k0 += FD)
    sfor<FD>([&](auto sc) {
      constexpr int s = decltype(sc)::value;
      const int k = k0 + s;
      if (k < n) {
        send(k, sc);
        if (k + F < n) fetch(k + F, std::integral_constant<int, (s + F) % FD>{});
      }
    });
  __builtin_amdgcn_s_wait_tensorcnt(0);
  if (ts && lane == 0) {
    unsigned long long* const o = a.ts + ((size_t)blockIdx.x * NWV + wave) * 10;
    o[0] = tp;
    o[1] = tl;
    o[2] = tw;
    o[3] = wall_clock64() - tb;
    o[4] = (unsigned long long)n;
    o[5] = np;
    o[6] = tlw;
    o[7] = tb;
    o[8] = tsi;
    o[9] = tli;
  }
}
// CX_FWDSPLIT=SA: a forwarder WG of 16 waves in 8 pairs. Load wave p (0-7) copies rows 16 p .. 16 p + 15 of each
// unit and their dst entries into one of its FD LDS slots and marks the slot full; store wave p + 8 scatters a full
// slot's rows to the other ranks, keeps up to SA - 1 units' stores in flight and marks a slot free once the stores
// that read it are done. No wave both stores and loads: async loads a wave issues after one of its remote TDM stores
// wait for that store (cx_p2p patterns 13 / 14: 951.6 GB/s split vs 599.1 in the same waves on 32 CUs). A load wave
// marks a unit full once it has issued the next unit's loads, or before any wait of its own. Slot flags hold the
// unit's index + 1 (full) and the freed unit's index + 1 (free); a wait over 4 s raises *err = 3.
constexpr int fwds_lds(int fd, int pt) { return 8 * fd * (16 * (pt + 8) + 16); }
template <int FD, int PT, int SA>
__global__ void __launch_bounds__(512, 1) fwds(FwdArgs a) {
  constexpr int RPP = 16, NP = 8;  // rows of a unit a pair owns, pairs
  static_assert(FD == 4 && (SA == 3 || SA == 4) && (PT == 512 || PT == 528), "4 slots, 2 or 3 units storing");
  static_assert(fwds_lds(FD, PT) <= LDS_CU, "LDS");
  extern __shared__ __align__(16) uint8_t smem[];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31, p = wave & 7;
  l_u8* const rb = (l_u8*)smem + p * FD * RPP * PT;                      // slot s: rows at s RPP PT
  l_u8* const db = (l_u8*)smem + NP * FD * RPP * PT + p * FD * RPP * 8;  // slot s: dst entries at s RPP 8
  l_i32* const info = (l_i32*)((l_u8*)smem + NP * FD * RPP * (PT + 8)) + p * FD * 2;  // slot s: ford .z, .w
  volatile l_i32* const flags = (volatile l_i32*)((l_u8*)smem + NP * FD * RPP * (PT + 8) + NP * FD * 8);
  volatile l_i32* const full = flags + p * FD;
  volatile l_i32* const fre = flags + (NP + p) * FD;
  for (int i = threadIdx.x; i < 2 * NP * FD; i += 512) flags[i] = 0;
  __syncthreads();
  const int G = gridDim.x, n = (a.nford - (int)blockIdx.x + G - 1) / G;
  if (n <= 0) return;
  const bool ts = a.ts != nullptr;
  unsigned long long t0 = 0, t1 = 0, t2 = 0, t8 = 0, t9 = 0, np = 0, tlw = 0;
  const unsigned long long tb = ts ? wall_clock64() : 0;
  auto spin = [&](volatile l_i32* f, int v) __attribute__((always_inline)) {  // until *f >= v
    const unsigned long long c0 = wall_clock64();
    while (*f < v) {
      if (wall_clock64() - c0 > 400000000ull) {
        if (lane == 0) __hip_atomic_store(a.err, 3u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        break;
      }
      __builtin_amdgcn_s_sleep(1);
    }
    asm volatile("" ::: "memory");
  };
  if (wave < NP) {  // load wave
    int4 bu = make_int4(-1, 0, 0, 0);
    uint32_t rdy = 0;
    int kb = -32, ps = 0, pk = -1;  // pk >= 0: unit pk in slot ps is loading, not yet marked full
    auto flush = [&]() __attribute__((always_inline)) {
      if (pk < 0) return;
      __builtin_amdgcn_s_wait_asynccnt(0);
      if (a.tl) __builtin_amdgcn_s_wait_tensorcnt(0);
      asm volatile("" ::: "memory");
      if (lane == 0) full[ps] = pk + 1;
      pk = -1;
    };
    for (int k = 0; k < n; k++) {
      const int s = k % FD;
      unsigned long long c = ts ? wall_clock64() : 0;
      if (k >= FD && fre[s] < k - FD + 1) {
        flush();
        spin(fre + s, k - FD + 1);
      }
      if (ts) {
        const unsigned long long c1 = wall_clock64();
        t2 += c1 - c;
        c = c1;
      }
      if (k >= kb + 32) {
        kb += 32;
        const int j = kb + lane;
        bu = j < n ? a.ford[blockIdx.x + j * G] : make_int4(-1, 0, 0, 0);
        rdy = 0;
      }
      const int i = k - kb;
      if (!(rdy >> i & 1)) {
        const unsigned long long c0 = wall_clock64();
        for (bool first = true;; first = false) {
          const uint32_t f =
              bu.x >= 0 ? __hip_atomic_load(a.uflag + bu.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0u;
          rdy = __builtin_amdgcn_ballot_w32(f >= a.epoch);
          np++;
          if (rdy >> i & 1) break;
          if (first) flush();
          if (wall_clock64() - c0 > 200000000ull) {
            if (lane == 0) __hip_atomic_store(a.err, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            rdy |= 1u << i;
            break;
          }
          __builtin_amdgcn_s_sleep(1);
        }
        if (ts) tlw = wall_clock64() - tb;
      }
      const int u0 = __builtin_amdgcn_readlane(bu.y, i), z = __builtin_amdgcn_readlane(bu.z, i),
                wt = __builtin_amdgcn_readlane(bu.w, i);
      const int nr = z & 255, b1 = z >> 8 & 255, b2 = z >> 16 & 255, b3 = (int)((uint32_t)z >> 24);
      const int r0 = u0 + RPP * p;
      if (ts) {
        const unsigned long long c1 = wall_clock64();
        t0 += c1 - c;
        c = c1;
      }
      if (lane == 0) {
        info[2 * s] = z;
        info[2 * s + 1] = wt;
      }
      int m = 0, mt = 0;  // async loads, TDM loads (CX_FWDTL) of this unit
      bool any = false;
      {
        l_u8* const b = rb + s * RPP * PT + lane * 16;
        const uint8_t* const src = (const uint8_t*)(a.Y + wt * 256) + lane * 16;
#pragma unroll
        for (int q = 0; q < RPP; q++) {
          const int ri = RPP * p + q;
          const bool far = ri < nr && (ri >= b1) + (ri >= b2) + (ri >= b3) != a.self;
          any |= far;
          if (!a.tl && (far || (!a.skip && ri < nr)) && !(a.probe & 2)) {
            ald<16>(src + (size_t)(r0 + q) * H * 2, b + q * PT);
            m++;
          }
        }
      }
      if (a.tl && any && !(a.probe & 2)) {  // the pair's rows of the unit in one TDM load, this rank's rows too
        tdm_ldrows<PT / 2, RPP>((uint32_t)(uintptr_t)(rb + s * RPP * PT), a.Y + (size_t)r0 * H + wt * 256,
                                min(nr - RPP * p, RPP));
        mt = 1;
      }
      if (any) {
        if (lane < RPP / 2) ald((const uint8_t*)(a.dst + min(r0 + 2 * lane, a.M - 2)), db + s * RPP * 8 + lane * 16);
        m++;
      }
      if (ts) {
        const unsigned long long c1 = wall_clock64();
        t9 += c1 - c;
        c = c1;
      }
      if (pk >= 0) {  // the previous unit's loads are done once at most this unit's are in flight
        wait_async_le<RPP + 2>(m);
        if (a.tl) {
          if (mt) __builtin_amdgcn_s_wait_tensorcnt(1);
          else __builtin_amdgcn_s_wait_tensorcnt(0);
        }
        asm volatile("" ::: "memory");
        if (lane == 0) full[ps] = pk + 1;
      }
      ps = s;
      pk = k;
      if (ts) t1 += wall_clock64() - c;
    }
    flush();
  } else {  // store wave
    int endc[FD], tot = 0;
#pragma unroll
    for (int s = 0; s < FD; s++) endc[s] = 0;
    for (int k0 = 0; k0 < n; k0 += FD)
      sfor<FD>([&](auto sc) {
        constexpr int s = decltype(sc)::value;
        const int k = k0 + s;
        if (k >= n) return;
        unsigned long long c = ts ? wall_clock64() : 0;
        spin(full + s, k + 1);
        if (ts) {
          const unsigned long long c1 = wall_clock64();
          t0 += c1 - c;
          c = c1;
        }
        const int z = info[2 * s], wt = info[2 * s + 1];
        const int nr = z & 255, b1 = z >> 8 & 255, b2 = z >> 16 & 255, b3 = (int)((uint32_t)z >> 24);
        const int ri = RPP * p + lane;
        int dk = -1, dy = 0;
        if (lane < RPP && ri < nr) {
          dk = (ri >= b1) + (ri >= b2) + (ri >= b3);
          if (dk != a.self) {
            const l_i32* const d = (const l_i32*)(db + s * RPP * 8 + lane * 8);
            dy = d[1];
            if (d[0] != dk) __hip_atomic_store(a.err, 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          }
        }
        if (RPP * p < nr && !(a.probe & 1)) {
          const uint32_t lb = (uint32_t)(uintptr_t)(rb + s * RPP * PT);
#pragma unroll
          for (int h = 0; h < RPP / 8; h++) {
            int ix[8];
#pragma unroll
            for (int q = 0; q < 8; q++) ix[q] = __builtin_amdgcn_readlane(dy, 8 * h + q);
#pragma unroll
            for (int r = 0; r < NR; r++) {
              if (r == a.self) continue;
              const uint32_t mk = __builtin_amdgcn_ballot_w32(dk == r) >> (8 * h) & 255u;
              if (mk == 0) continue;
              const int bd = a.rrows;
              const v4i i0 = {mk & 1 ? ix[0] : bd, mk & 2 ? ix[1] : bd, mk & 4 ? ix[2] : bd, mk & 8 ? ix[3] : bd};
              const v4i i1 = {mk & 16 ? ix[4] : bd, mk & 32 ? ix[5] : bd, mk & 64 ? ix[6] : bd,
                              mk & 128 ? ix[7] : bd};
              const uint16_t* const pr = r == 0 ? a.peer0 : r == 1 ? a.peer1 : r == 2 ? a.peer2 : a.peer3;
              tdm_rows<0, PT / 2>(lb + 8 * h * PT, pr + wt * 256, i0, i1, (uint32_t)bd);
              tot++;
            }
          }
        }
        endc[s] = tot;
        if (ts) {
          const unsigned long long c1 = wall_clock64();
          t8 += c1 - c;
          c = c1;
        }
        constexpr int sf = (s - SA + 1 + FD) % FD;  // the slot of unit k - SA + 1, freed once its stores are done
        if (k - SA + 1 >= 0) {
          wait_tensor_n<32>(tot - endc[sf]);
          asm volatile("" ::: "memory");
          if (lane == 0) fre[sf] = k - SA + 2;
        }
        if (ts) t2 += wall_clock64() - c;
      });
    __builtin_amdgcn_s_wait_tensorcnt(0);
  }
  if (ts && lane == 0) {
    unsigned long long* const o = a.ts + ((size_t)blockIdx.x * 16 + wave) * 10;
    o[0] = t0;
    o[1] = t1;
    o[2] = t2;
    o[3] = wall_clock64() - tb;
    o[4] = (unsigned long long)n;
    o[5] = np;
    o[6] = tlw;
    o[7] = tb;
    o[8] = t8;
    o[9] = t9;
  }
}
template <int FD, int PT, int SA>
static void launch_fwds(const FwdArgs& f, int nwg, hipStream_t s) {
  static bool set[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!set[dev]) {
    CK(hipFuncSetAttribute((const void*)fwds<FD, PT, SA>, hipFuncAttributeMaxDynamicSharedMemorySize,
                           fwds_lds(FD, PT)));
    set[dev] = true;
  }
  fwds<FD, PT, SA><<<nwg, 512, fwds_lds(FD, PT), s>>>(f);
}
template <int NWV, int FD, int F, int PT>
static void launch_fwd(const FwdArgs& f, int nwg, hipStream_t s) {
  static bool set[64] = {};
  int dev = 0;
  CK(hipGetDevice(&dev));
  if (!set[dev]) {
    CK(hipFuncSetAttribute((const void*)fwd<NWV, FD, F, PT>, hipFuncAttributeMaxDynamicSharedMemorySize,
                           fwd_lds(FD, PT)));
    set[dev] = true;
  }
  fwd<NWV, FD, F, PT><<<nwg, NWV * 32, fwd_lds(FD, PT), s>>>(f);
}
// w waves a WG, d LDS buffers a wave, f units asked for ahead, p the LDS pitch of a row (4 buffers: 5 no longer fit)
static bool fwd_cfg_ok(int w, int d, int f, int p) {
  return (w == 8 || w == 16) && d == 4 && f == 2 && (p == 512 || p == 528);
}
static void launch_fwdv(const FwdArgs& a, int nwg, hipStream_t s, int w, int d, int f, int p) {
  (void)d;
  (void)f;
  if (p == 528) {
    if (w == 8) launch_fwd<8, 4, 2, 528>(a, nwg, s);
    else launch_fwd<16, 4, 2, 528>(a, nwg, s);
  } else {
    if (w == 8) launch_fwd<8, 4, 2, 512>(a, nwg, s);
    else launch_fwd<16, 4, 2, 512>(a, nwg, s);
  }
}
static void launch_fwdsv(const FwdArgs& a, int nwg, hipStream_t s, int sa, int p) {
  if (p == 528) {
    if (sa == 3) launch_fwds<4, 528, 3>(a, nwg, s);
    else launch_fwds<4, 528, 4>(a, nwg, s);
  } else {
    if (sa == 3) launch_fwds<4, 512, 3>(a, nwg, s);
    else launch_fwds<4, 512, 4>(a, nwg, s);
  }
}

struct Rank {
  std::vector<int> cnt, row0;
  std::vector<int4> tl[4];  // main, 32-, 64-, 128-token tails
  std::vector<int2> dst;
  std::vector<float> wt;
  int M = 0, real = 0;
  uint8_t *W = nullptr, *WS = nullptr, *X = nullptr, *XS = nullptr;
  float* dwt = nullptr;
  int2* ddst = nullptr;
  int4* dT[4] = {};
  std::vector<int4> units;  // persistent kernel (pol 8)
  std::vector<int> uofs;
  int4* dU = nullptr;
  int *dUofs = nullptr, *dUofs1 = nullptr;
  uint8_t* stg = nullptr;  // deferred remote rows: 128 KB a WG (8 waves x 32 rows x 512 B, the 256x256 config)
  uint16_t *R = nullptr, *out = nullptr, *Y = nullptr, *out0 = nullptr;
  uint16_t* R1 = nullptr;    // CX_DSYNC: the receive buffer of odd epochs
  uint32_t* flg = nullptr;   // CX_DSYNC: slot h = the last epoch rank h's GEMM2 finished
  unsigned long long* dBad = nullptr;
  hipStream_t s[4];
  hipEvent_t ev0, evj[3], gdone, cdone;
  G2Args ga{}, ga1{};  // ga1: GEMM2 into every rank's R1
  hipStream_t sg = nullptr, sf = nullptr;  // CX_FWD: GEMM2's and the forwarder's CUs
  uint32_t* uflag = nullptr;
  int4* dFord = nullptr;
  int nford = 0;
  unsigned long long* fts = nullptr;
  unsigned long long* gts = nullptr;  // CX_G2TS: 8 a GEMM2 WG
};

#ifndef CX_S2_NO_MAIN
int main(int argc, char** argv) {
  const int T = argc > 1 ? atoi(argv[1]) : 4096;  // tokens a rank
  // pol 1: an expert's rest above 128 rows is one partial main tile; pol 4: each tail kernel on its own stream;
  // pol 8 (the default, the path of HANDOFF_CX_STAGE2's table): the persistent kernel (g2p, one WG a CU) instead of
  // main + tail kernels
  const int pol = argc > 2 ? atoi(argv[2]) : 8;
  const bool persist = (pol & 8) != 0;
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
  const std::vector<Var> mains = {mkvar<8, 4, 4, 8, 4, 65536>("w8 256x256 ns4 push"),
                                  mkvar<8, 4, 4, 8, 4, 0>("w8 256x256 ns4 local")};
  const std::vector<Var> tails = tails_of<65536>("push"), tails_loc = tails_of<0>("local");
  const int TRM = mains[0].TR;
  // CX_S2PROBE=1: the persistent GEMM2 issues its loads and stores but no LDS reads or WMMAs (zero y, checks fail)
  const bool probe = getenv("CX_S2PROBE") && atoi(getenv("CX_S2PROBE"));
  // CX_RFLAT=1 (persistent kernel, TDM y): GEMM2 sends each 8-row chunk with one scatter store over a single view of the
  // four receive buffers (cx_gemm2.hip P & 2097152) instead of one store per destination rank present; CX_RFLAT=2: and
  // two y tiles (P & 67108864, pvars_dbuf: one ring stage fewer), the local y arm then with the same ring
  const int rflat = getenv("CX_RFLAT") ? atoi(getenv("CX_RFLAT")) : 0;
  const bool flat = rflat != 0, dbuf = rflat == 2;
  // CX_KST=n (TDM y push): GEMM2 WG b sends a unit's stores at k-step (b / 8) % n of the next unit (G2Args::kst)
  const int kst = getenv("CX_KST") ? atoi(getenv("CX_KST")) : 0;
  if (kst > 0 && (flat || probe)) {
    printf("ABORT: CX_KST goes with neither CX_RFLAT nor CX_S2PROBE\n");
    return 1;
  }
  // CX_XS=1 (with CX_KST): only GEMM2 waves 0-3 issue global loads and only waves 4-7 y stores (pvars_xs)
  const bool xs = getenv("CX_XS") && atoi(getenv("CX_XS")) != 0;
  if (xs && kst <= 0) {
    printf("ABORT: CX_XS needs CX_KST\n");
    return 1;
  }
  // CX_WST=1 (TDM y push): a GEMM2 wave waits for its tile stores right after issuing them (cx_gemm2.hip
  // P & 2147483648), so the next unit's loads never stream in beside remote stores in flight
  const bool wst = getenv("CX_WST") && atoi(getenv("CX_WST")) != 0;
  if (wst && (flat || probe || kst > 0)) {
    printf("ABORT: CX_WST goes with none of CX_RFLAT, CX_S2PROBE, CX_KST\n");
    return 1;
  }
  const std::vector<PVar> ppush =
                              probe ? (dbuf   ? pvars_dbuf<65536 | 2048>("push flat dbuf, loads + stores only")
                                       : flat ? pvars_of<65536 | 2048 | 2097152, 8>("push flat, loads + stores only")
                                              : pvars_of<65536 | 2048, 9>("push, loads + stores only"))
                              : dbuf        ? pvars_dbuf<65536>("push flat dbuf")
                              : flat        ? pvars_of<65536 | 2097152, 8>("push flat")
                              : xs          ? pvars_xs<65536 | 268435456>("push kst xs")
                              : kst > 0     ? pvars_of<65536 | 268435456, 8>("push kst")
                              : wst         ? pvars_of<65536 | 2147483648LL, 8>("push wst")
                                            : pvars_of<65536>("push"),
                          ploc = probe ? (dbuf ? pvars_dbuf<2048>("local, loads + stores only")
                                               : pvars_of<2048, 9>("local, loads + stores only"))
                                 : dbuf ? pvars_dbuf<0>("local")
                                        : pvars_of<0>("local");
  // CX_FWD=n (persistent config 4, CX_DSYNC): GEMM2 on all CUs but n (stream CU masks) writes this rank's rows into
  // its receive buffer and the others into Y, flagging each unit once stored (cx_gemm2.hip P & 1073741824); fwd on the
  // other n CUs sends Y's rows on as their units complete. n: a multiple of 8 up to 32, CU c forwarding if
  // c % 32 % 8 == c / 32 (4 a XCD whether the mask counts CUs XCD by XCD or round-robin over the XCDs). CX_FWDW: waves
  // a forwarder WG (8 or 16), CX_FWDD: LDS buffers a wave (4), CX_FWDF: units it asks for ahead (2),
  // CX_FWDP: LDS pitch of a row (512 or 528). CX_FWDTS=1: one more stage 2 after the checks, timing
  // where the forwarder's waves spend their time. CX_FWDPROBE (wrong results, with CX_SEQPROBE): FwdArgs::probe.
  // CX_FWDSEQ=1: the forwarder starts once GEMM2 is done, alone on its CUs. CX_FWDSKIP=0: it loads this rank's rows of
  // Y too (default 1: only the rows it sends). CX_FWDTL=1: a wave loads its rows of a unit with one TDM load.
  // CX_FWDSPLIT=3 or 4 (CX_FWDW 16, CX_FWDD 4): the split forwarder fwds, its store waves keeping 2 or 3 units' stores
  // in flight
  const int nfw = getenv("CX_FWD") ? atoi(getenv("CX_FWD")) : 0;
  const int fsplit = getenv("CX_FWDSPLIT") ? atoi(getenv("CX_FWDSPLIT")) : 0;
  const bool fseq = getenv("CX_FWDSEQ") && atoi(getenv("CX_FWDSEQ"));
  const int fskip = getenv("CX_FWDSKIP") ? atoi(getenv("CX_FWDSKIP")) : 1;
  const int ftl = getenv("CX_FWDTL") ? atoi(getenv("CX_FWDTL")) : 0;
  const int fwv = getenv("CX_FWDW") ? atoi(getenv("CX_FWDW")) : 16;
  const int fdep = getenv("CX_FWDD") ? atoi(getenv("CX_FWDD")) : 4;
  const int ffa = getenv("CX_FWDF") ? atoi(getenv("CX_FWDF")) : 2;
  const int fpt = getenv("CX_FWDP") ? atoi(getenv("CX_FWDP")) : 512;
  const int fprobe = getenv("CX_FWDPROBE") ? atoi(getenv("CX_FWDPROBE")) : 0;
  const bool fwts = nfw && getenv("CX_FWDTS") && atoi(getenv("CX_FWDTS"));
  const PVar pfl = mkpvar<4, 4, 4, 8, 3, 1048576 | 134217728 | 1073741824>("persistent 256x128 w4 ns3 ry tdm fwd");
  // CX_DSER=1 (persistent config 4, push, CX_RFLAT 0 or 1): GEMM2 + send by the kernel whose chunks each load their
  // destinations just before their stores (cx_gemm2.hip P & 8589934592), not all of them at once before the y writes
  const bool dser = getenv("CX_DSER") && atoi(getenv("CX_DSER"));
  constexpr long long C4P = 65536 | 1048576 | 134217728, DSB = 8589934592LL, TSB = 4294967296LL;
  const PVar pds[2] = {mkpvar<4, 4, 4, 8, 3, C4P | DSB>("persistent 256x128 w4 ns3 ry tdm push dser"),
                       mkpvar<4, 4, 4, 8, 3, C4P | 2097152 | DSB>("persistent 256x128 w4 ns3 ry tdm push flat dser")};
  // CX_G2TS=1 (persistent config 4, push, CX_RFLAT 0 or 1, CX_DSER): after the checks one more GEMM2 + send and one
  // more GEMM2 with local y, of kernels whose WGs time where they spend their time (cx_gemm2.hip P & 4294967296)
  const bool g2ts = getenv("CX_G2TS") && atoi(getenv("CX_G2TS"));
  const PVar ptp[4] = {mkpvar<4, 4, 4, 8, 3, C4P | TSB>("persistent 256x128 w4 ns3 ry tdm push, timed"),
                       mkpvar<4, 4, 4, 8, 3, C4P | DSB | TSB>("persistent 256x128 w4 ns3 ry tdm push dser, timed"),
                       mkpvar<4, 4, 4, 8, 3, C4P | 2097152 | TSB>("persistent 256x128 w4 ns3 ry tdm push flat, timed"),
                       mkpvar<4, 4, 4, 8, 3, C4P | 2097152 | DSB | TSB>(
                           "persistent 256x128 w4 ns3 ry tdm push flat dser, timed")},
             ptl = mkpvar<4, 4, 4, 8, 3, 1048576 | 134217728 | TSB>("persistent 256x128 w4 ns3 ry tdm local, timed");
  // T / 16 = rows an expert gets on average
  const int pc = pcfg_for(T / 16, ppush), nwg = (cu_count() - nfw) * ppush[pc].wpc;
  if (pcfg_for(T / 16, ploc) != pc) return 2;
  if ((g2ts || dser) && (!persist || pc != 3 * NPC + 4 || nfw || dbuf || kst > 0 || probe || wst)) {
    printf("ABORT: CX_G2TS and CX_DSER need the persistent config 4 (CX_PCFG=4, CX_YMODE=3) and none of CX_FWD, "
           "CX_RFLAT=2, CX_KST, CX_S2PROBE, CX_WST\n");
    return 1;
  }
  const PVar& pvp = dser ? pds[flat ? 1 : 0] : ppush[pc];  // GEMM2 + send
  // CX_DSYNC=1 (default, persistent kernel only): stage 2 joins the ranks on the GPUs (combine6s, R / R1 by epoch
  // parity) instead of with events between the streams; CX_DSYNC=0 joins with events
  const bool dsync = persist && (getenv("CX_DSYNC") ? atoi(getenv("CX_DSYNC")) : 1);
  if (nfw && (!dsync || nfw % 8 || nfw > 64 || !fwd_cfg_ok(fwv, fdep, ffa, fpt) || pc != 3 * NPC + 4 || flat ||
              kst > 0 || probe || cu_count() != 256 ||
              (fsplit && ((fsplit != 3 && fsplit != 4) || fwv != 16)))) {
    printf("ABORT: CX_FWD needs CX_DSYNC, CX_PCFG=4 with CX_YMODE=3, 256 CUs, a multiple of 8 up to 64, CX_FWDW 8 or "
           "16, CX_FWDD 4, CX_FWDF 2, CX_FWDP 512 or 528, and no CX_RFLAT / CX_KST / CX_S2PROBE; CX_FWDSPLIT 3 or 4 "
           "with CX_FWDW 16\n");
    return 1;
  }
  uint32_t mfw[8] = {}, mg2[8] = {};
  for (int c = 0; c < 256; c++) {  // past 32: the CUs with c % 32 % 8 == (c / 32 + 4) % 8 as well
    const int j = c % 32 / 8, m = c % 32 % 8, x = c / 32;
    const bool f = (m == x && j < std::min(nfw, 32) / 8) || (m == (x + 4) % 8 && j < std::max(nfw - 32, 0) / 8);
    (f ? mfw : mg2)[c / 32] |= 1u << (c % 32);
  }
  if (nfw && fsplit)
    printf("CX_FWD: GEMM2 %d WGs on %d CUs, split forwarder %d WGs of 8 load + 8 store waves (%d B LDS each, rows %d B "
           "apart), 4 LDS slots a pair, %d units storing at most, probe %d, loading %s%s\n",
           nwg, 256 - nfw, nfw, fwds_lds(fdep, fpt), fpt, fsplit - 1, fprobe,
           ftl     ? "a pair's rows with one TDM load"
           : fskip ? "only the rows it sends"
                   : "every row",
           fseq ? ", starting once GEMM2 is done" : "");
  else if (nfw)
    printf("CX_FWD: GEMM2 %d WGs on %d CUs, forwarder %d WGs of %d waves (%d B LDS each, rows %d B apart), %d LDS "
           "buffers a wave, %d units asked for ahead, probe %d, loading %s%s\n",
           nwg, 256 - nfw, nfw, fwv, fwd_lds(fdep, fpt), fpt, fdep, ffa, fprobe,
           ftl     ? "a wave's rows with one TDM load"
           : fskip ? "only the rows it sends"
                   : "every row",
           fseq ? ", starting once GEMM2 is done" : "");
  const int bar = getenv("CX_BAR") ? atoi(getenv("CX_BAR")) : 1;  // combine6s barrier variant
  // CX_NOEV (CX_DSYNC only): bit 0 = no event after each GEMM2 of stage 2, bit 1 = none after each combine6s either
  // (the timing then records the end event once per rank, after its last combine6s). Default 3: an event between two
  // kernels of a stream costs 3.4 us of gap; CX_NOEV=0 records both
  const int noev = getenv("CX_NOEV") ? atoi(getenv("CX_NOEV")) : 3;

  // routing: token i (rank i / T, token i % T) picks 6 distinct experts of 384, uniform; rank r owns 96r .. 96r + 95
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
  std::vector<Rank> rk(NR);
  std::vector<int2> where(pk.size());  // (rank, dispatch row) of pick i
  for (int r = 0; r < NR; r++) {
    Rank& K = rk[r];
    K.cnt.assign(NE, 0);
    for (size_t i = 0; i < pk.size(); i++)
      if (pk[i] / NE == r) K.cnt[pk[i] % NE]++;
    K.row0.resize(NE);
    for (int e = 0; e < NE; e++) {
      K.row0[e] = K.M;
      int q = 0;
      for (; K.cnt[e] - q >= TRM; q += TRM) K.tl[0].push_back(make_int4(e, K.M + q, TRM, 0));
      if ((pol & 1) && K.cnt[e] - q > 128) {
        K.tl[0].push_back(make_int4(e, K.M + q, K.cnt[e] - q, 0));
        q = K.cnt[e];
      }
      if (K.cnt[e] - q > 128) {
        K.tl[3].push_back(make_int4(e, K.M + q, 128, 0));
        q += 128;
      }
      const int left = K.cnt[e] - q;
      if (left > 0) K.tl[left <= 32 ? 1 : left <= 64 ? 2 : 3].push_back(make_int4(e, K.M + q, left, 0));
      K.M += (K.cnt[e] + 31) / 32 * 32 + 256;
      K.real += K.cnt[e];
    }
    K.dst.assign(K.M, make_int2(0, 0));
    K.wt.assign(K.M, 0.f);
    std::vector<int> used(NE, 0);
    for (size_t i = 0; i < pk.size(); i++) {
      if (pk[i] / NE != r) continue;
      const int e = pk[i] % NE, row = K.row0[e] + used[e]++;
      const int tok = (int)(i / TOPK), k = (int)(i % TOPK);
      K.dst[row] = make_int2(tok / T, (tok % T) * TOPK + k);
      K.wt[row] = pw[i];
      where[i] = make_int2(r, row);
    }
  }
  // CX_S2SEQ=1 (probe, wrong results): a rank numbers the rows it sends each destination rank in its row order, from
  // its own quarter of that rank's receive rows, instead of by the token's slot: the same pieces and stores, with the
  // destination rows contiguous
  if (getenv("CX_S2SEQ") && atoi(getenv("CX_S2SEQ"))) {
    const int q = T * TOPK / NR;
    for (int r = 0; r < NR; r++) {
      std::vector<int> nx(NR, 0);
      for (int e = 0; e < NE; e++)
        for (int row = rk[r].row0[e]; row < rk[r].row0[e] + rk[r].cnt[e]; row++) {
          int2& d = rk[r].dst[row];
          d.y = (r * q + nx[d.x]++) % (T * TOPK);
        }
    }
  }
  const size_t nW = (size_t)NE * NSTEP * N2 * RB, nWS = (size_t)NE * NSTEP * N2 * 8, nR = (size_t)T * TOPK * H,
               nO = (size_t)T * H;
  // CX_RUC=1: the receive buffers R / R1 uncached (hipDeviceMallocUncached, as mori's symmetric heap) instead of
  // hipMalloc's coarse-grained memory
  const bool ruc = getenv("CX_RUC") && atoi(getenv("CX_RUC")) != 0;
  if (ruc) printf("CX_RUC: R and R1 uncached\n");
  // CX_VMM=1: R / R1 from the VMM API instead (hipMemCreate + hipMemMap, hipMemSetAccess for all four GPUs), as the
  // mori cco windows that AITER's GEMM2 scatters into
  const bool vmm = getenv("CX_VMM") && atoi(getenv("CX_VMM")) != 0;
  if (vmm && ruc) {
    printf("ABORT: CX_VMM goes without CX_RUC\n");
    return 1;
  }
  const size_t rbytes = nR * 2 + (flat ? FLAT_PAD : 0);
  auto ralloc = [&](uint16_t** p) {
    if (vmm) {
      int dev = 0;
      CK(hipGetDevice(&dev));
      hipMemAllocationProp prop = {};
      prop.type = hipMemAllocationTypePinned;
      prop.location.type = hipMemLocationTypeDevice;
      prop.location.id = dev;
      size_t gran = 0;
      CK(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended));
      const size_t sz = (rbytes + gran - 1) / gran * gran;
      hipMemGenericAllocationHandle_t h;
      CK(hipMemCreate(&h, sz, &prop, 0));
      void* va = nullptr;
      CK(hipMemAddressReserve(&va, sz, gran, nullptr, 0));
      CK(hipMemMap(va, sz, 0, h, 0));
      hipMemAccessDesc ad[NR];
      for (int d = 0; d < NR; d++) {
        ad[d] = {};
        ad[d].location.type = hipMemLocationTypeDevice;
        ad[d].location.id = d;
        ad[d].flags = hipMemAccessFlagsProtReadWrite;
      }
      CK(hipMemSetAccess(va, sz, ad, NR));
      *p = (uint16_t*)va;
      static bool said = false;
      if (!said) printf("CX_VMM: R and R1 from hipMemCreate, %zu B granularity, %zu B a buffer\n", gran, sz);
      said = true;
    } else if (ruc) {
      CK(hipExtMallocWithFlags((void**)p, rbytes, hipDeviceMallocUncached));
    } else {
      CK(hipMalloc(p, rbytes));
    }
  };
  for (int r = 0; r < NR; r++) {
    CK(hipSetDevice(r));
    Rank& K = rk[r];
    const size_t nX = (size_t)NSTEP * K.M * RB, nXS = (size_t)NSTEP * K.M * 8;
    CK(hipMalloc(&K.W, nW));
    CK(hipMalloc(&K.WS, nWS));
    CK(hipMalloc(&K.X, nX));
    CK(hipMalloc(&K.XS, nXS));
    CK(hipMalloc(&K.dwt, (size_t)K.M * sizeof(float)));
    CK(hipMalloc(&K.ddst, (size_t)K.M * sizeof(int2)));
    ralloc(&K.R);
    if (dsync) {
      ralloc(&K.R1);
      CK(hipMemset(K.R1, 0xff, rbytes));
      CK(hipExtMallocWithFlags((void**)&K.flg, 64, hipDeviceMallocFinegrained));
      CK(hipMemset(K.flg, 0, 64));
    }
    CK(hipMalloc(&K.out, nO * 2));
    CK(hipMalloc(&K.out0, nO * 2));
    CK(hipMalloc(&K.Y, (size_t)K.M * H * 2));
    CK(hipMalloc(&K.dBad, sizeof(unsigned long long)));
    fill<<<8192, 256>>>(K.W, nW, SW + 16 * r, 0, 0);
    fill<<<8192, 256>>>(K.WS, nWS, SWS + 16 * r, WS_LO, WS_SPAN);
    fill<<<8192, 256>>>(K.X, nX, SX + 16 * r, 0, 0);
    fill<<<8192, 256>>>(K.XS, nXS, SXS + 16 * r, XS_LO, XS_SPAN);
    CK(hipMemcpy(K.dwt, K.wt.data(), (size_t)K.M * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(K.ddst, K.dst.data(), (size_t)K.M * sizeof(int2), hipMemcpyHostToDevice));
    CK(hipMemset(K.R, 0xff, rbytes));
    CK(hipMemset(K.out, 0xff, nO * 2));
    for (int k = 0; k < 4; k++) {
      CK(hipMalloc(&K.dT[k], (K.tl[k].size() + 1) * sizeof(int4)));
      CK(hipMemset(K.dT[k], 0, (K.tl[k].size() + 1) * sizeof(int4)));
      if (!K.tl[k].empty())
        CK(hipMemcpy(K.dT[k], K.tl[k].data(), K.tl[k].size() * sizeof(int4), hipMemcpyHostToDevice));
    }
    if (persist) {
      build_units(K.cnt, K.row0, ppush[pc].TR, ppush[pc].WR, nwg, K.units, K.uofs);
      CK(hipMalloc(&K.dU, K.units.size() * sizeof(int4)));
      CK(hipMemcpy(K.dU, K.units.data(), K.units.size() * sizeof(int4), hipMemcpyHostToDevice));
      CK(hipMalloc(&K.dUofs, K.uofs.size() * sizeof(int)));
      CK(hipMemcpy(K.dUofs, K.uofs.data(), K.uofs.size() * sizeof(int), hipMemcpyHostToDevice));
      const int one[2] = {0, 1};  // pre-flight: WG 0's first unit alone
      CK(hipMalloc(&K.dUofs1, sizeof(one)));
      CK(hipMemcpy(K.dUofs1, one, sizeof(one), hipMemcpyHostToDevice));
      CK(hipMalloc(&K.stg, (size_t)nwg * 8 * 32 * 512));
    }
    if (nfw) {  // forwarding order: every GEMM2 WG's first unit, then every WG's second, ...
      std::vector<int4> ford;
      int mx = 0;
      for (int b = 0; b < nwg; b++) mx = std::max(mx, K.uofs[b + 1] - K.uofs[b]);
      for (int j = 0; j < mx; j++)
        for (int b = 0; b < nwg; b++)
          if (K.uofs[b] + j < K.uofs[b + 1]) {
            const int u = K.uofs[b] + j, t0 = K.units[u].y, nr = K.units[u].z;
            int bj[4] = {0, 0, 0, 0};  // bj[j]: the unit's rows from source ranks below j
            for (int q = 0; q < nr; q++) {
              const int dk = K.dst[t0 + q].x;
              if (nr > 255 || dk < 0 || dk >= NR || (q > 0 && dk < K.dst[t0 + q - 1].x)) {
                printf("ABORT: CX_FWD needs at most 255 rows a unit, in source-rank order (unit %d row %d)\n", u, q);
                return 1;
              }
              for (int g = dk + 1; g < 4; g++) bj[g]++;
            }
            const uint32_t z = (uint32_t)nr | (uint32_t)bj[1] << 8 | (uint32_t)bj[2] << 16 | (uint32_t)bj[3] << 24;
            ford.push_back(make_int4(u, t0, (int)z, K.units[u].w));
          }
      K.nford = (int)ford.size();
      CK(hipMalloc(&K.dFord, ford.size() * sizeof(int4)));
      CK(hipMemcpy(K.dFord, ford.data(), ford.size() * sizeof(int4), hipMemcpyHostToDevice));
      if (fwts) CK(hipMalloc(&K.fts, (size_t)nfw * fwv * 10 * sizeof(unsigned long long)));
      CK(hipMalloc(&K.uflag, K.units.size() * sizeof(uint32_t)));
      CK(hipMemset(K.uflag, 0, K.units.size() * sizeof(uint32_t)));
      CK(hipMemset(K.Y, 0xff, (size_t)K.M * H * 2));
      CK(hipExtStreamCreateWithCUMask(&K.sg, 8, mg2));
      CK(hipExtStreamCreateWithCUMask(&K.sf, 8, mfw));
    }
    for (int k = 0; k < 4; k++) CK(hipStreamCreateWithFlags(&K.s[k], hipStreamNonBlocking));
    CK(hipEventCreateWithFlags(&K.ev0, hipEventDisableTiming));
    for (int k = 0; k < 3; k++) CK(hipEventCreateWithFlags(&K.evj[k], hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&K.gdone, hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&K.cdone, hipEventDisableTiming));
  }
  FlatView fv, fv1;
  if (flat) {
    uint16_t* r4[4] = {rk[0].R, rk[1].R, rk[2].R, rk[3].R};
    fv = flat_view(r4, T * TOPK);
    for (int r = 0; r < NR; r++) rk[r].R = r4[r];
    fv1 = fv;
    if (dsync) {
      uint16_t* q4[4] = {rk[0].R1, rk[1].R1, rk[2].R1, rk[3].R1};
      fv1 = flat_view(q4, T * TOPK);
      for (int r = 0; r < NR; r++) rk[r].R1 = q4[r];
    }
    printf("CX_RFLAT: R rows %d %d %d %d (bound %d), R1 rows %d %d %d %d (bound %d)\n", fv.roff[0], fv.roff[1],
           fv.roff[2], fv.roff[3], fv.bound, fv1.roff[0], fv1.roff[1], fv1.roff[2], fv1.roff[3], fv1.bound);
  }
  for (int r = 0; r < NR; r++) {
    Rank& K = rk[r];
    K.ga = G2Args{K.W, K.WS, K.X, K.XS, K.dwt, K.Y, nullptr, K.M, rk[0].R, rk[1].R, rk[2].R, rk[3].R, K.ddst,
                  K.dU, K.dUofs, r, K.stg, T * TOPK};
    K.ga1 = K.ga;
    if (dsync) {
      K.ga1.peer0 = rk[0].R1;
      K.ga1.peer1 = rk[1].R1;
      K.ga1.peer2 = rk[2].R1;
      K.ga1.peer3 = rk[3].R1;
    }
    if (flat) {
      fv.set(K.ga);
      fv1.set(K.ga1);
    }
    K.ga.kst = K.ga1.kst = kst;
    CK(hipSetDevice(r));
    CK(hipEventRecord(K.gdone, K.s[0]));
    CK(hipEventRecord(K.cdone, K.s[0]));
    CK(hipDeviceSynchronize());
  }
  for (int r = 0; r < NR; r++)
    printf("rank %d: rows %d (alloc %d), tiles main %zu tail32 %zu tail64 %zu tail128 %zu\n", r, rk[r].real, rk[r].M,
           rk[r].tl[0].size(), rk[r].tl[1].size(), rk[r].tl[2].size(), rk[r].tl[3].size());
  if (persist)
    for (int r = 0; r < NR; r++) {
      size_t umin = rk[r].units.size(), umax = 0;
      for (int b = 0; b < nwg; b++) {
        umin = std::min<size_t>(umin, rk[r].uofs[b + 1] - rk[r].uofs[b]);
        umax = std::max<size_t>(umax, rk[r].uofs[b + 1] - rk[r].uofs[b]);
      }
      printf("rank %d persistent: %s, %d B LDS, %d WGs, %zu units (%zu..%zu a WG)\n", r, pvp.name, pvp.lds, nwg,
             rk[r].units.size(), umin, umax);
    }

  // GEMM2 of rank r (main kernel on s[0], each tail kernel on its own stream, joined into s[0] -> gdone)
  auto gemm2 = [&](int r, bool push, int par = 0, bool rec = true) {
    CK(hipSetDevice(r));
    Rank& K = rk[r];
    const Var& mv = mains[push ? 0 : 1];
    const std::vector<Var>& tv = push ? tails : tails_loc;
    G2Args g = par ? K.ga1 : K.ga;
    if (persist) {
      (push ? pvp : ploc[pc]).launch(g, nwg, K.s[0]);
      if (rec) CK(hipEventRecord(K.gdone, K.s[0]));
      return;
    }
    CK(hipEventRecord(K.ev0, K.s[0]));
    g.tiles = K.dT[0];
    mv.launch(g, (int)K.tl[0].size(), K.s[0]);
    for (int k = 0; k < 3; k++) {
      hipStream_t s = (pol & 4) ? K.s[k + 1] : K.s[0];
      if (pol & 4) CK(hipStreamWaitEvent(s, K.ev0, 0));
      g.tiles = K.dT[k + 1];
      tv[k].launch(g, (int)K.tl[k + 1].size(), s);
      if (pol & 4) CK(hipEventRecord(K.evj[k], s));
    }
    if (pol & 4)
      for (int k = 0; k < 3; k++) CK(hipStreamWaitEvent(K.s[0], K.evj[k], 0));
    CK(hipEventRecord(K.gdone, K.s[0]));
  };
  const int cgrid = (int)std::min<size_t>(2048, (nO / 8 + 255) / 256);
  auto combine = [&](int r) {
    CK(hipSetDevice(r));
    Rank& K = rk[r];
    combine6<<<cgrid, 256, 0, K.s[0]>>>(K.R, K.out, T);
    CK(hipEventRecord(K.cdone, K.s[0]));
  };
  unsigned int* herr = nullptr;  // CX_DSYNC: raised by a combine6s that gave up waiting
  CK(hipHostMalloc((void**)&herr, sizeof(unsigned int), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
  *herr = 0;
  uint32_t epoch = 0;
  // stage 2: every GEMM2 writes every rank's R, so it waits for every rank's previous combine; every combine waits
  // for every rank's GEMM2. CX_DSYNC: no events; epoch e writes R (e even) or R1 (e odd), and combine6s waits on the
  // GPU until every rank's GEMM2 of epoch e is done. A GEMM2 of e + 1 runs after its own rank's combine of e, which
  // waited for every rank to start its combine of e, so every rank had finished reading that buffer (epoch e - 1).
  // CX_FWD, rank r, epoch ep: GEMM2 (sg) and the forwarder (sf) once s[0] is done with what came before, then on s[0]
  // the combine (comb) or nothing, then gdone. fw = false: GEMM2 alone
  bool fts_on = false;  // CX_FWDTS: the forwarders of this stage 2 time their waits
  auto fstage = [&](int r, uint32_t ep, bool comb, bool fw = true) {
    CK(hipSetDevice(r));
    Rank& K = rk[r];
    const bool odd = ep & 1;
    CK(hipEventRecord(K.ev0, K.s[0]));
    CK(hipStreamWaitEvent(K.sg, K.ev0, 0));
    G2Args g = odd ? K.ga1 : K.ga;
    g.uflag = K.uflag;
    g.fepoch = ep;
    pfl.launch(g, nwg, K.sg);
    CK(hipEventRecord(K.evj[0], K.sg));
    CK(hipStreamWaitEvent(K.s[0], K.evj[0], 0));
    if (fw) {
      CK(hipStreamWaitEvent(K.sf, fseq ? K.evj[0] : K.ev0, 0));
      FwdArgs f{};
      f.Y = K.Y;
      f.dst = K.ddst;
      f.ford = K.dFord;
      f.uflag = K.uflag;
      f.peer0 = odd ? rk[0].R1 : rk[0].R;
      f.peer1 = odd ? rk[1].R1 : rk[1].R;
      f.peer2 = odd ? rk[2].R1 : rk[2].R;
      f.peer3 = odd ? rk[3].R1 : rk[3].R;
      f.err = herr;
      f.ts = fts_on ? K.fts : nullptr;
      f.nford = K.nford;
      f.self = r;
      f.rrows = T * TOPK;
      f.M = K.M;
      f.epoch = ep;
      f.probe = fprobe;
      f.skip = fskip;
      f.tl = ftl;
      if (fsplit) launch_fwdsv(f, nfw, K.sf, fsplit, fpt);
      else launch_fwdv(f, nfw, K.sf, fwv, fdep, ffa, fpt);
      CK(hipEventRecord(K.evj[1], K.sf));
      CK(hipStreamWaitEvent(K.s[0], K.evj[1], 0));
    }
    if (comb)
      combine6s<1><<<cgrid, 256, 0, K.s[0]>>>(odd ? K.R1 : K.R, K.out, T, ep, r, rk[0].flg, rk[1].flg, rk[2].flg,
                                              rk[3].flg, K.flg, herr, bar, nullptr);
    CK(hipEventRecord(comb ? K.cdone : K.gdone, K.s[0]));
  };
  auto stage2 = [&]() {
    if (dsync) {
      const uint32_t ep = ++epoch;
      for (int r = 0; r < NR; r++) {
        if (nfw) {
          fstage(r, ep, true);
          continue;
        }
        gemm2(r, true, (int)(ep & 1), !(noev & 1));
        Rank& K = rk[r];
        combine6s<1><<<cgrid, 256, 0, K.s[0]>>>(ep & 1 ? K.R1 : K.R, K.out, T, ep, r, rk[0].flg, rk[1].flg, rk[2].flg,
                                                rk[3].flg, K.flg, herr, bar, nullptr);
        if (!(noev & 2)) CK(hipEventRecord(K.cdone, K.s[0]));
      }
      return;
    }
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      for (int h = 0; h < NR; h++) CK(hipStreamWaitEvent(rk[r].s[0], rk[h].cdone, 0));
    }
    for (int r = 0; r < NR; r++) gemm2(r, true);
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      for (int h = 0; h < NR; h++) CK(hipStreamWaitEvent(rk[r].s[0], rk[h].gdone, 0));
      combine(r);
    }
  };
  auto push_only = [&]() {
    if (nfw) {
      const uint32_t ep = ++epoch;
      for (int r = 0; r < NR; r++) fstage(r, ep, false);
      return;
    }
    for (int r = 0; r < NR; r++) gemm2(r, true);
  };
  auto local_only = [&]() {
    if (nfw) {
      const uint32_t ep = ++epoch;
      for (int r = 0; r < NR; r++) fstage(r, ep, false, false);
      return;
    }
    for (int r = 0; r < NR; r++) gemm2(r, false);
  };
  auto combine_only = [&]() {
    for (int r = 0; r < NR; r++) combine(r);
  };
  auto sync_all = [&]() {
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipDeviceSynchronize());
    }
  };
  auto fill_r = [&](int r) {  // every receive buffer of rank r back to 0xff (on its first stream)
    CK(hipSetDevice(r));
    fill_ff<<<4096, 256, 0, rk[r].s[0]>>>((uint4*)rk[r].R, nR * 2 / 16);
    if (dsync) fill_ff<<<4096, 256, 0, rk[r].s[0]>>>((uint4*)rk[r].R1, nR * 2 / 16);
    // (CX_FWD: and Y, so that a forwarder reading a row before GEMM2's store of it lands sends NaNs)
    if (nfw) fill_ff<<<4096, 256, 0, rk[r].s[0]>>>((uint4*)rk[r].Y, (size_t)rk[r].M * H * 2 / 16);
  };
  {  // pre-flight: one token tile of rank 0 alone, of the first kernel that has tiles (T 512 has no main tile)
    CK(hipSetDevice(0));
    G2Args g = rk[0].ga;
    if (persist) {
      g.uofs = rk[0].dUofs1;
      pvp.launch(g, 1, rk[0].s[0]);
    } else {
      for (int k = 0; k < 4; k++) {
        if (rk[0].tl[k].empty()) continue;
        g.tiles = rk[0].dT[k];
        (k == 0 ? mains[0] : tails[k - 1]).launch(g, 1, rk[0].s[0]);
        break;
      }
    }
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    for (int r = 0; r < NR; r++) fill_r(r);  // (its rows went to every rank)
    sync_all();
  }
  stage2();
  CK(hipGetLastError());
  sync_all();

  // checks: no receive slot left unwritten (no non-finite sum), sampled (rank, token, 8-dim group) against a
  // double-precision reference built from the generator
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
      const int d = dg * 8 + dl;
      double sum = 0, mag = 0;
      for (int k = 0; k < TOPK; k++) {
        const size_t i = ((size_t)g * T + t) * TOPK + k;
        const int r = where[i].x, row = where[i].y, e = pk[i] % NE, M = rk[r].M;
        double acc = 0;
        for (int kk0 = 0; kk0 < I; kk0++) {
          const int s = kk0 / SK, kk = kk0 % SK;
          const size_t xi = (((size_t)s * (M / 16) + row / 16) * 8 + kk / 32) * 256 + (row % 16) * 16 + (kk % 32) / 2;
          const size_t wi = (((size_t)e * NSTEP + s) * N2 + d) * RB + kk / 2;
          const uint8_t xb = gen(xi, SX + 16 * r, 0, 0), wb = gen(wi, SW + 16 * r, 0, 0);
          const uint8_t xs = gen(((size_t)s * M + row) * 8 + kk / 32, SXS + 16 * r, XS_LO, XS_SPAN);
          const uint8_t ws = gen((((size_t)e * NSTEP + s) * N2 + d) * 8 + kk / 32, SWS + 16 * r, WS_LO, WS_SPAN);
          acc += fp4v(kk & 1 ? wb >> 4 : wb & 15) * ldexp(1.0, ws - 127) * fp4v(kk & 1 ? xb >> 4 : xb & 15) *
                 ldexp(1.0, xs - 127);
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
  for (size_t q = 0; q < refs.size(); q++) {  // each y row and the sum are rounded to bf16 once
    const double err = fabs(outs[q] - refs[q]), tol = ldexp(mags[q] + fabs(refs[q]), -8) + 1e-4 * mref;
    nbad += !(err <= tol);
    maxr = fmax(maxr, err / tol);
  }
  printf("check: %llu non-finite outputs; %d/%zu sampled values within bf16 rounding (max err/tol %.3f, mean|ref| %.3f)\n",
         nonfin, (int)refs.size() - nbad, refs.size(), maxr, mref);
  int* hflag = nullptr;
  CK(hipHostMalloc((void**)&hflag, sizeof(int), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
  // for a kernel trace: 20 back-to-back stage-2 runs, queued behind a blocker on every rank (the traced launches are
  // too slow for the host to keep 512 tokens' GPUs busy), nothing else. CX_PROF=2: 20 times GEMM2 with send, then
  // combine6 (no wait), with no join between the ranks (the outputs are wrong; for the kernel times only)
  const int prof = getenv("CX_PROF") ? atoi(getenv("CX_PROF")) : 0;
  if (prof) {
    sync_all();
    __atomic_store_n(hflag, 0, __ATOMIC_SEQ_CST);
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      blocker<<<1, 32, 0, rk[r].s[0]>>>(hflag);
    }
    const auto q0 = std::chrono::steady_clock::now();
    for (int q = 0; q < 20; q++)
      if (prof == 2) {
        push_only();
        combine_only();
      } else {
        stage2();
      }
    const double qms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
    __atomic_store_n(hflag, 1, __ATOMIC_SEQ_CST);
    sync_all();
    printf("queueing %.2f ms%s\n===PROF_DONE\n", qms, qms > 1500 ? " BLOCKER_TIMEOUT: the GPUs waited for the host" : "");
    return dsync && *herr ? 1 : 0;
  }

  // timing: 10 back-to-back iterations, best of 5; device 0 records start and, after joining every rank, the end.
  // Every rank's first stream is held by a blocker kernel until all launches are queued, so host launch cost is out.
  hipEvent_t e0, e1;
  CK(hipSetDevice(0));
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  double worst_queue_ms = 0;
  auto timeit = [&](auto&& fn, bool comb) {
    float best = 1e30f;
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
      if (comb && dsync && (noev & 2))
        for (int h = 0; h < NR; h++) {
          CK(hipSetDevice(h));
          CK(hipEventRecord(rk[h].cdone, rk[h].s[0]));
        }
      CK(hipSetDevice(0));
      for (int h = 1; h < NR; h++) CK(hipStreamWaitEvent(rk[0].s[0], comb ? rk[h].cdone : rk[h].gdone, 0));
      CK(hipEventRecord(e1, rk[0].s[0]));
      worst_queue_ms = std::max(worst_queue_ms,
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count());
      __atomic_store_n(hflag, 1, __ATOMIC_SEQ_CST);
      CK(hipEventSynchronize(e1));
      float ms;
      CK(hipEventElapsedTime(&ms, e0, e1));
      best = fminf(best, ms / 10);
    }
    return best * 1e3f;
  };
  const float us_st = timeit(stage2, true), us_push = timeit(push_only, false), us_loc = timeit(local_only, false),
              us_comb = timeit(combine_only, true);
  printf("T %d pol %d: stage2 %.1f us | GEMM2+send %.1f us | GEMM2 local y %.1f us | combine %.1f us (GPU time; "
         "slowest queueing %.2f ms%s%s)\n",
         T, pol, us_st, us_push, us_loc, us_comb, worst_queue_ms,
         worst_queue_ms > 1500 ? " BLOCKER_TIMEOUT: numbers include host time" : "",
         dsync ? "; stage2 joins on the GPUs" : "");

  // CX_STRESS=n: n more stage-2 runs from 0xff-filled R and out, each rank's whole output compared with the checked run
  const char* stress_env = getenv("CX_STRESS");
  const int nstress = stress_env ? atoi(stress_env) : 0;
  if (nstress > 0) {
    sync_all();
    stage2();
    sync_all();
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      CK(hipMemcpy(rk[r].out0, rk[r].out, nO * 2, hipMemcpyDeviceToDevice));
    }
    unsigned long long bad = 0;
    int badruns = 0;
    for (int q = 0; q < nstress; q++) {
      sync_all();
      for (int r = 0; r < NR; r++) {
        fill_r(r);
        CK(hipMemset(rk[r].out, 0xff, nO * 2));
      }
      sync_all();
      stage2();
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
  if (fwts) {  // one more stage 2, its forwarders timing their waits (wall clock, 100 MHz)
    sync_all();
    fts_on = true;
    stage2();
    fts_on = false;
    sync_all();
    for (int r = 0; r < NR; r++) {
      CK(hipSetDevice(r));
      std::vector<unsigned long long> h((size_t)nfw * fwv * 10);
      CK(hipMemcpy(h.data(), rk[r].fts, h.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
      // (each XCD has its own wall clock, so only times within a wave compare)
      if (fsplit) {  // load waves (0-7 of a WG) and store waves (8-15) apart
        double sl[10] = {}, ss[10] = {}, mx = 0;
        for (size_t w = 0; w < (size_t)nfw * 16; w++) {
          const unsigned long long* o = &h[w * 10];
          double* const d = w % 16 < 8 ? sl : ss;
          for (int q = 0; q < 10; q++) d[q] += (double)o[q];
          mx = std::max(mx, (double)o[3]);
        }
        const double nw = (double)nfw * 8, us = 1e-2;
        printf("fwd ts rank %d: a wave of %.1f us (slowest %.1f); load waves poll %.1f, wait for a free slot %.1f, "
               "issue loads %.1f, wait for loads %.1f us, %.1f flag loads; store waves wait for a full slot %.1f, "
               "issue stores %.1f, wait for stores %.1f us; %.1f units\n",
               r, (sl[3] + ss[3]) / (2 * nw) * us, mx * us, sl[0] / nw * us, sl[2] / nw * us, sl[9] / nw * us,
               sl[1] / nw * us, sl[5] / nw, ss[0] / nw * us, ss[8] / nw * us, ss[2] / nw * us, ss[4] / nw);
        continue;
      }
      double s[10] = {}, mx = 0, mlw = 0;
      for (size_t w = 0; w < (size_t)nfw * fwv; w++) {
        const unsigned long long* o = &h[w * 10];
        for (int q = 0; q < 10; q++) s[q] += (double)o[q];
        mx = std::max(mx, (double)o[3]);
        mlw = std::max(mlw, (double)o[6]);
      }
      const double nw = (double)nfw * fwv, us = 1e-2;
      printf("fwd ts rank %d: a wave of %.1f us (slowest %.1f) polls %.1f, waits for loads %.1f, for stores %.1f, "
             "issues stores %.1f, loads %.1f us; %.1f units, %.1f flag loads; the latest end of a wait for a flag, "
             "from its wave's start: %.1f us\n",
             r, s[3] / nw * us, mx * us, s[0] / nw * us, s[1] / nw * us, s[2] / nw * us, s[8] / nw * us,
             s[9] / nw * us, s[4] / nw, s[5] / nw, mlw * us);
    }
  }
  if (g2ts) {  // the timed GEMM2s (wall clock, 100 MHz), every rank's held until all four are queued; the second of two
    for (int k = 0; k < 2; k++)
      for (int rep = 0; rep < 2; rep++) {
        sync_all();
        for (int r = 0; r < NR; r++) {
          CK(hipSetDevice(r));
          if (!rk[r].gts) CK(hipMalloc(&rk[r].gts, (size_t)nwg * 8 * sizeof(unsigned long long)));
          CK(hipMemset(rk[r].gts, 0, (size_t)nwg * 8 * sizeof(unsigned long long)));
        }
        sync_all();
        __atomic_store_n(hflag, 0, __ATOMIC_SEQ_CST);
        for (int r = 0; r < NR; r++) {
          CK(hipSetDevice(r));
          blocker<<<1, 32, 0, rk[r].s[0]>>>(hflag);
          G2Args g = rk[r].ga;
          g.gts = rk[r].gts;
          (k ? ptl : ptp[(flat ? 2 : 0) + (dser ? 1 : 0)]).launch(g, nwg, rk[r].s[0]);
        }
        __atomic_store_n(hflag, 1, __ATOMIC_SEQ_CST);
        sync_all();
        if (rep == 0) continue;
        for (int r = 0; r < NR; r++) {
          CK(hipSetDevice(r));
          std::vector<unsigned long long> h((size_t)nwg * 8);
          CK(hipMemcpy(h.data(), rk[r].gts, h.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
          double s[6] = {}, mx = 0;
          int nb = 0;
          for (int b = 0; b < nwg; b++) {
            const unsigned long long* o = &h[(size_t)b * 8];
            if (o[5] == 0) continue;
            nb++;
            for (int q = 0; q < 6; q++) s[q] += (double)o[q];
            mx = std::max(mx, (double)o[4]);
          }
          const double us = 1e-2 / std::max(nb, 1);
          printf("g2 ts %s rank %d: %d WGs, a WG of %.1f us (slowest %.1f), %.1f units: k-loops %.1f, from a k-loop's "
                 "end to its stores' issue %.1f, waiting for the stores %.1f, then to the next k-loop %.1f us\n",
                 k ? "local" : flat ? (dser ? "push flat dser" : "push flat") : (dser ? "push dser" : "push"), r, nb,
                 s[4] * us, mx * 1e-2, s[5] / std::max(nb, 1), s[0] * us, s[1] * us,
                 s[2] * us, s[3] * us);
        }
      }
  }
  if (dsync && *herr) {
    printf("ABORT: error %u (1: a combine6s or forwarder waited more than 2 s for another rank or a unit's flag; 2: a "
           "forwarder's rank boundaries disagree with dst; 3: a split forwarder wave waited more than 4 s for the other "
           "wave of its pair)\n",
           *herr);
    return 1;
  }
  return 0;
}
#endif  // CX_S2_NO_MAIN
