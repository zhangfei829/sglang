// Compile-only probe (no GPU): how gfx1250 assembles the cache-policy immediate of the async-to-LDS load and the TDM
// store builtins (hipcc -S; read the scope: / th: of each instruction)
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <cstdint>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) v4i l_v4i;
typedef __attribute__((address_space(1))) v4i g_v4i;

template <int CP>
__device__ __forceinline__ void probe(const uint8_t* src, uint32_t lds, uint16_t* g) {
  extern __shared__ __align__(16) uint8_t smem[];
  __builtin_amdgcn_global_load_async_to_lds_b128((g_v4i*)(src + CP * 64), (l_v4i*)(smem + CP * 16), 0, CP);
  gfx1250_TDM_GROUP0 g0;
  g0.ldsAddr(lds);
  g0.globalAddr((uint64_t)g + CP * 4096);
  g0.gatherMode(1, 1);
  gfx1250_TDM_GROUP1 g1;
  g1.dataSize(1);
  g1.tensorDim0(256);
  g1.tensorDim1(1024);
  g1.tileDim0(264);
  g1.tileDim1(8);
  g1.tensorDim0Stride(7168);
  const v4i i0 = {0, 1, 2, 3}, i1 = {4, 5, 6, 7};
  const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0};
  __builtin_amdgcn_tensor_store_from_lds(g0.m_bitfield, g1.m_bitfield, i0, i1, z8, CP);
}
__global__ void k(const uint8_t* src, uint16_t* g) {
  probe<0>(src, 0, g);
  probe<1>(src, 0, g);
  probe<8>(src, 0, g);
  probe<16>(src, 0, g);
  probe<24>(src, 0, g);
  __builtin_amdgcn_s_wait_tensorcnt(0);
  __builtin_amdgcn_s_wait_asynccnt(0);
}
