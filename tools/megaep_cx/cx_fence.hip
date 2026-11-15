// compile-only probe: what agent-scope release / acquire compile to on gfx1250 (cross-WG visibility inside a kernel)
#include <hip/hip_runtime.h>

extern "C" __global__ void rel_fence(int* flag, int* data) {
  data[threadIdx.x] = 1;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(flag, 1);
}

extern "C" __global__ void rel_atomic(int* flag, int* data) {
  data[threadIdx.x] = 1;
  __syncthreads();
  if (threadIdx.x == 0) __hip_atomic_fetch_add(flag, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ void rel_wg_then_agent(int* flag, int* data) {
  data[threadIdx.x] = 1;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __syncthreads();
  if (threadIdx.x == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __hip_atomic_fetch_add(flag, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

extern "C" __global__ void acq(int* flag, int* data, int* out) {
  if (threadIdx.x == 0)
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 1) __builtin_amdgcn_s_sleep(1);
  __syncthreads();
  out[threadIdx.x] = data[threadIdx.x];
}
