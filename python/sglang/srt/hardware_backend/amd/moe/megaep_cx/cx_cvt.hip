// Probe of gfx1250's packed fp32 -> fp4 conversion against the e2m1() reference of cx_gemm1.hip: does the builtin
// exist, is its scale operand a multiplier or a divisor, and does it round exactly like the reference (RNE, |v| <= 6).
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_cvt cx_cvt.hip ; Run: ./cx_cvt
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define CK(x)                                                                              \
  do {                                                                                     \
    hipError_t e_ = (x);                                                                   \
    if (e_ != hipSuccess) {                                                                \
      printf("HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__);                \
      exit(1);                                                                             \
    }                                                                                      \
  } while (0)

typedef float v8f __attribute__((ext_vector_type(8)));

__host__ __device__ inline int e8_fp4(float amax) {
  uint32_t b;
  float x = amax * (1.f / 6.f);
  memcpy(&b, &x, 4);
  const int e = (int)(b >> 23) + ((b & 0x7fffff) != 0);
  return e < 1 ? 1 : (e > 254 ? 254 : e);
}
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
  const float t = a * m + 12582912.f;
  uint32_t tb;
  memcpy(&tb, &t, 4);
  return ((tb & 7u) + 2u * (uint32_t)E) | ((vb >> 28) & 8u);
}

__global__ void flags(int* f) {
#if defined(__HIP_DEVICE_COMPILE__)
  if (threadIdx.x == 0) {
    f[0] = __has_builtin(__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32);
    f[1] = __has_builtin(__builtin_amdgcn_cvt_scalef32_pk_fp4_f32);
    f[2] = __has_builtin(__builtin_amdgcn_cvt_scalef32_sr_pk8_fp4_f32);
    f[3] = __has_builtin(__builtin_amdgcn_cvt_scalef32_pk8_fp8_f32);
    f[4] = __has_builtin(__builtin_amdgcn_cvt_scale_pk8_f32_fp4);
  }
#endif
}

// group i: 8 floats in[8i..8i+7], scale operand sc[i]; out[i] = the 8 packed nibbles (value j in bits 4j..4j+3)
__global__ void conv(const float* in, const float* sc, uint32_t* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  v8f v;
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = in[(size_t)i * 8 + j];
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32)
  out[i] = __builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(v, sc[i]);
#else
  out[i] = 0xdeadbeefu;
#endif
}

int main() {
  int* df;
  CK(hipMalloc(&df, 8 * sizeof(int)));
  CK(hipMemset(df, 0, 8 * sizeof(int)));
  flags<<<1, 32>>>(df);
  CK(hipDeviceSynchronize());
  int hf[8];
  CK(hipMemcpy(hf, df, sizeof(hf), hipMemcpyDeviceToHost));
  printf("has: pk8_fp4_f32 %d  pk_fp4_f32 %d  sr_pk8_fp4_f32 %d  pk8_fp8_f32 %d  pk8_f32_fp4 %d\n", hf[0], hf[1], hf[2],
         hf[3], hf[4]);

  const int n = 1 << 16;
  std::vector<float> in((size_t)n * 8), sm(n), sd(n);
  std::vector<uint32_t> ref(n);
  uint32_t seed = 12345;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  for (int i = 0; i < n; i++) {
    const int ex = (int)(rnd() % 40) - 20;  // group magnitude 2^-20 .. 2^19
    float amax = 0.f;
    for (int j = 0; j < 8; j++) {
      float v;
      if (i < 64) {  // exact ties and edges at scale 1: 0.25 0.75 1.25 1.75 2.5 3.5 5 and beyond 6
        static const float t[16] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f, 6.f,
                                    0.f,   -0.25f, -2.5f, -5.f, 7.f,  0.1f, 5.9f, -6.f};
        v = t[(i * 8 + j) % 16];
      } else {
        v = ldexpf((float)(rnd() % 100000) / 100000.f * 6.f, ex) * ((rnd() & 1) ? -1.f : 1.f);
      }
      in[(size_t)i * 8 + j] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    const int e8 = i < 64 ? 127 : e8_fp4(amax);
    sm[i] = ldexpf(1.f, e8 - 127);  // the block scale
    sd[i] = ldexpf(1.f, 127 - e8);  // its inverse
    const float inv = ldexpf(1.f, 127 - e8);
    uint32_t pk = 0;
    for (int j = 0; j < 8; j++) pk |= e2m1(in[(size_t)i * 8 + j] * inv) << (4 * j);
    ref[i] = pk;
  }
  float *din, *dsc;
  uint32_t* dout;
  CK(hipMalloc(&din, in.size() * 4));
  CK(hipMalloc(&dsc, (size_t)n * 4));
  CK(hipMalloc(&dout, (size_t)n * 4));
  CK(hipMemcpy(din, in.data(), in.size() * 4, hipMemcpyHostToDevice));
  std::vector<uint32_t> out(n);
  for (int mode = 0; mode < 2; mode++) {
    CK(hipMemcpy(dsc, mode ? sd.data() : sm.data(), (size_t)n * 4, hipMemcpyHostToDevice));
    conv<<<n / 256, 256>>>(din, dsc, dout, n);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(out.data(), dout, (size_t)n * 4, hipMemcpyDeviceToHost));
    int bad = 0, badnib = 0, shown = 0;
    for (int i = 0; i < n; i++) {
      if (out[i] == ref[i]) continue;
      bad++;
      for (int j = 0; j < 8; j++) badnib += ((out[i] >> (4 * j)) & 15) != ((ref[i] >> (4 * j)) & 15);
      if (shown < 6) {
        shown++;
        printf("  mode %d group %d: got %08x ref %08x  v0..3 %g %g %g %g scale %g\n", mode, i, out[i], ref[i],
               in[(size_t)i * 8], in[(size_t)i * 8 + 1], in[(size_t)i * 8 + 2], in[(size_t)i * 8 + 3],
               mode ? sd[i] : sm[i]);
      }
    }
    printf("scale operand = %s: %d / %d groups differ (%d / %d nibbles)\n", mode ? "inverse 2^(127-e8)" : "block 2^(e8-127)",
           bad, n, badnib, n * 8);
  }
  printf("===CVT_DONE\n");
  return 0;
}
