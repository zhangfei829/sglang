// Compile-only probe: which prefetch forms the gfx1250 toolchain accepts and what each lowers to (built by
// _cx_pftest.sh with -DT1 .. -DT5, one at a time; T5: the cache-policy immediates 8, 16, 24)
#include <hip/hip_runtime.h>
#ifdef T1
__global__ void k1(const char* p, int* o) {
  __builtin_prefetch(p + (size_t)threadIdx.x * 128, 0, 0);
  o[threadIdx.x] = 0;
}
#endif
#ifdef T2
__global__ void k2(const char* p, int* o) {
  __builtin_amdgcn_global_prefetch(p + (size_t)threadIdx.x * 128, 0);
  o[threadIdx.x] = 0;
}
#endif
#ifdef T3
__global__ void k3(const char* p, int* o) {
  asm volatile("global_prefetch_b8 %0, off" ::"v"(p + (size_t)threadIdx.x * 128) : "memory");
  o[threadIdx.x] = 0;
}
#endif
#ifdef T4
__global__ void k4(const char* p, int* o) {
  __builtin_amdgcn_s_prefetch_data(p, 31);
  o[threadIdx.x] = 0;
}
#endif
#ifdef T5
__global__ void k5(const char* p, int* o) {
  __builtin_amdgcn_global_prefetch(p + (size_t)threadIdx.x * 128, 8);
  __builtin_amdgcn_global_prefetch(p + (size_t)threadIdx.x * 128 + 64, 16);
  __builtin_amdgcn_global_prefetch(p + (size_t)threadIdx.x * 128 + 96, 24);
  o[threadIdx.x] = 0;
}
#endif
