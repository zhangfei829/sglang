// Peer-copy microbenchmark (gfx1250, 4 GPUs, one process, peer access): every GPU at once copies BYTES into each of
// the other 3 GPUs with hipMemcpyPeerAsync on streams of the sending GPU, CX_SDMAS streams a peer (default 1), in
// copies of CX_SDMACH MB (default 0: one copy a stream). CX_SDMABUSY=us: first a kernel on every GPU holds one WG on
// each CU (CU-filling, spinning that long), to see whether the copies need CUs (a blit kernel would have to wait for
// it) and whether they slow it. Timed by the host clock: launch to the last copy stream done, CX_SDMAREPS times
// (default 5), after one warm-up round.
// CX_SDMAPUSH=MB: at the same time a CU kernel on every GPU (3 WGs a CU, WG b to peer b % 3, 16-B stores front to
// back) writes MB into each peer from its own stream, to see whether the copies and the CU stores share one egress
// limit; the copies and the push are then timed separately (host polling of their streams). MB_PER_PEER 0: the push
// alone.
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_sdma cx_sdma.hip ; Run: ./cx_sdma MB_PER_PEER
#include <hip/hip_runtime.h>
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

constexpr int NR = 4;
static int envi(const char* n, int d) { return getenv(n) ? atoi(getenv(n)) : d; }

// each WG spins until `clocks` of the 100-MHz wall clock have passed; WG 0 records how long it took
__global__ void spin(unsigned long long clocks, unsigned long long* out) {
  const unsigned long long t0 = wall_clock64();
  while (wall_clock64() - t0 < clocks) __builtin_amdgcn_s_sleep(2);
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = wall_clock64() - t0;
}

// CX_SDMAPUSH: WG b writes the n 16-B words of peer b % 3's region, its share of them a third of the grid's stride
__global__ void __launch_bounds__(256) push(uint4* p0, uint4* p1, uint4* p2, size_t n) {
  const int k = blockIdx.x % 3;
  uint4* const q = k == 0 ? p0 : k == 1 ? p1 : p2;
  const uint4 v = make_uint4(blockIdx.x, threadIdx.x, 7u, 9u);
  const size_t nb = gridDim.x / 3;
  for (size_t i = (size_t)(blockIdx.x / 3) * 256 + threadIdx.x; i < n; i += nb * 256) q[i] = v;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: %s MB_PER_PEER\n", argv[0]);
    return 1;
  }
  const size_t bytes = (size_t)atoi(argv[1]) << 20;
  const int S = std::max(1, envi("CX_SDMAS", 1)), reps = std::max(1, envi("CX_SDMAREPS", 5));
  const size_t ch = envi("CX_SDMACH", 0) > 0 ? (size_t)envi("CX_SDMACH", 0) << 20 : bytes;
  const int busy = envi("CX_SDMABUSY", 0);
  const size_t pbytes = (size_t)std::max(0, envi("CX_SDMAPUSH", 0)) << 20;
  if (bytes == 0 && pbytes == 0) {
    printf("ABORT: nothing to send (MB_PER_PEER 0 without CX_SDMAPUSH)\n");
    return 1;
  }
  uint8_t *src[NR], *rcv[NR], *prcv[NR] = {};
  unsigned long long* bo[NR];
  hipStream_t st[NR][3][8], sb[NR], sp[NR];
  int ncu = 0;
  for (int d = 0; d < NR; d++) {
    CK(hipSetDevice(d));
    for (int p = 0; p < NR; p++)
      if (p != d) CK(hipDeviceEnablePeerAccess(p, 0));
    CK(hipMalloc(&src[d], 3 * bytes + 16));
    CK(hipMalloc(&rcv[d], 3 * bytes + 16));
    CK(hipMemset(src[d], d + 1, 3 * bytes));
    CK(hipMemset(rcv[d], 0, 3 * bytes));
    if (pbytes) {
      CK(hipMalloc(&prcv[d], 3 * pbytes));
      CK(hipMemset(prcv[d], 0, 3 * pbytes));
    }
    CK(hipMalloc(&bo[d], sizeof(unsigned long long)));
    for (int k = 0; k < 3; k++)
      for (int s = 0; s < S && s < 8; s++) CK(hipStreamCreateWithFlags(&st[d][k][s], hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&sb[d], hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&sp[d], hipStreamNonBlocking));
    hipDeviceProp_t pr;
    CK(hipGetDeviceProperties(&pr, d));
    ncu = pr.multiProcessorCount;
  }
  const int ns = std::min(S, 8);
  const size_t nch = bytes ? (bytes + ch - 1) / ch : 0;
  printf("%zu MB to each peer from every GPU, %d stream(s) a peer, copies of %zu MB (%zu a peer)%s", bytes >> 20, ns,
         ch >> 20, nch, busy ? ", with a CU-filling spin kernel first" : "");
  if (pbytes) printf(", CU push of %zu MB to each peer at the same time (%d WGs)", pbytes >> 20, 3 * ncu);
  printf("\n");
  auto round = [&](bool timed) {
    if (busy)
      for (int d = 0; d < NR; d++) {
        CK(hipSetDevice(d));
        spin<<<ncu, 64, 0, sb[d]>>>((unsigned long long)busy * 100, bo[d]);
        CK(hipGetLastError());
      }
    const auto t0 = std::chrono::steady_clock::now();
    if (pbytes)
      for (int d = 0; d < NR; d++) {
        CK(hipSetDevice(d));
        uint4* pd[3];
        int k = 0;
        for (int p = 0; p < NR; p++) {
          if (p == d) continue;
          pd[k++] = (uint4*)(prcv[p] + (size_t)(d < p ? d : d - 1) * pbytes);
        }
        push<<<3 * ncu, 256, 0, sp[d]>>>(pd[0], pd[1], pd[2], pbytes / 16);
        CK(hipGetLastError());
      }
    for (int d = 0; d < NR; d++) {
      CK(hipSetDevice(d));
      int k = 0;
      for (int p = 0; p < NR; p++) {
        if (p == d) continue;
        const int slot = d < p ? d : d - 1;  // where d's data goes on p
        for (size_t c = 0; c < nch; c++) {
          const size_t off = c * ch, len = std::min(ch, bytes - off);
          CK(hipMemcpyPeerAsync(rcv[p] + slot * bytes + off, p, src[d] + k * bytes + off, d, len,
                                st[d][k][c % ns]));
        }
        k++;
      }
    }
    // when the last GPU's copies (tc) and the last GPU's push (tp) were seen done, polling every stream
    double tc = 0, tp = 0;
    bool cd[NR], pdn[NR];
    int left = 0;
    for (int d = 0; d < NR; d++) {
      cd[d] = nch == 0;
      pdn[d] = pbytes == 0;
      left += !cd[d] + !pdn[d];
    }
    while (left > 0)
      for (int d = 0; d < NR; d++) {
        CK(hipSetDevice(d));
        if (!cd[d]) {
          bool all = true;
          for (int k = 0; k < 3 && all; k++)
            for (int s = 0; s < ns && all; s++) {
              const hipError_t q = hipStreamQuery(st[d][k][s]);
              if (q == hipErrorNotReady)
                all = false;
              else
                CK(q);
            }
          if (all) {
            cd[d] = true;
            left--;
            tc = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
          }
        }
        if (!pdn[d]) {
          const hipError_t q = hipStreamQuery(sp[d]);
          if (q != hipErrorNotReady) {
            CK(q);
            pdn[d] = true;
            left--;
            tp = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
          }
        }
      }
    for (int d = 0; d < NR; d++) CK(hipStreamSynchronize(sb[d]));
    const auto t2 = std::chrono::steady_clock::now();
    if (timed) {
      const double ue = std::chrono::duration<double, std::micro>(t2 - t0).count();
      if (nch) printf("copies %9.1f us -> %7.1f GB/s out per GPU", tc, 3.0 * bytes / tc / 1e3);
      if (pbytes) printf("%spush %9.1f us -> %7.1f GB/s out per GPU", nch ? " | " : "", tp, 3.0 * pbytes / tp / 1e3);
      if (nch && pbytes) {
        const double tm = std::max(tc, tp);
        printf(" | both done %9.1f us -> %7.1f GB/s out per GPU", tm, 3.0 * (bytes + pbytes) / tm / 1e3);
      }
      if (busy) {
        unsigned long long h = 0;
        CK(hipSetDevice(0));
        CK(hipMemcpy(&h, bo[0], sizeof(h), hipMemcpyDeviceToHost));
        printf(" | spin kernel done %9.1f us after the copies were queued (it spins %d us; WG 0 measured %.1f)", ue,
               busy, h * 1e-2);
      }
      printf("\n");
    }
  };
  round(false);
  for (int r = 0; r < reps; r++) round(true);
  // check: GPU p's slot for d holds d's byte pattern (d + 1)
  int bad = 0;
  for (int p = 0; bytes && p < NR; p++) {
    CK(hipSetDevice(p));
    std::vector<uint8_t> h(3 * bytes);
    CK(hipMemcpy(h.data(), rcv[p], 3 * bytes, hipMemcpyDeviceToHost));
    for (int d = 0; d < NR; d++) {
      if (d == p) continue;
      const int slot = d < p ? d : d - 1;
      for (size_t i = 0; i < bytes; i += 4093)
        if (h[slot * bytes + i] != (uint8_t)(d + 1)) {
          bad++;
          break;
        }
    }
  }
  // the push regions: every sampled 16-B word as push() writes it (.z 7, .w 9)
  for (int p = 0; pbytes && p < NR; p++) {
    CK(hipSetDevice(p));
    std::vector<uint4> h(3 * pbytes / 16);
    CK(hipMemcpy(h.data(), prcv[p], 3 * pbytes, hipMemcpyDeviceToHost));
    for (int r = 0; r < 3; r++)
      for (size_t i = 0; i < pbytes / 16; i += 4093)
        if (h[r * (pbytes / 16) + i].z != 7u || h[r * (pbytes / 16) + i].w != 9u) {
          bad++;
          break;
        }
  }
  printf("check: %d of %d regions wrong\n", bad, (nch ? 12 : 0) + (pbytes ? 12 : 0));
  printf("===SDMA_DONE\n");
  return bad ? 1 : 0;
}
