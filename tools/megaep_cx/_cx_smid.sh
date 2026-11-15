#!/bin/bash
# HIP's __smid() and the hwreg ids it decodes, from the container's ROCm headers
docker exec fizhang-cx sed -n '730,890p' /opt/rocm/include/hip/amd_detail/amd_device_functions.h
echo "===SMID_DONE"
