#!/bin/bash
# read-only, host: the TDM descriptor fields of the container's amd_gfx1250_TDM.h (widths of the tile / tensor dims)
f=$(docker exec fizhang-cx bash -c 'ls /opt/rocm/include/hip/amd_detail/amd_gfx1250_TDM.h 2>/dev/null || find / -name amd_gfx1250_TDM.h 2>/dev/null | head -n 1')
echo "header: $f"
docker exec fizhang-cx grep -n -E 'tileDim0|tileDim1|tensorDim0\b|tensorDim0\(|tensorDim1\(|dataSize|struct gfx1250_TDM|: *[0-9]+;|uint64_t [a-z_]+ *: *[0-9]+' "$f" | head -n 80
echo "===TDMHDR_DONE"
