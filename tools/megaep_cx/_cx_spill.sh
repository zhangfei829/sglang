#!/bin/bash
# The kernels of a build log (argv[1], clang kernel-resource-usage remarks, each line ending in its [-Rpass...] tag)
# with a nonzero ScratchSize: name, SGPRs, VGPRs, scratch bytes a lane.
sed 's/.*remark: //' "$1" | awk '
  /Function Name:/ { f = $(NF - 1) }
  /TotalSGPRs:/ { s = $(NF - 1) }
  /VGPRs:/ && !/AGPRs/ { v = $(NF - 1) }
  /ScratchSize/ { if ($(NF - 1) + 0 != 0) print f, "sgpr", s, "vgpr", v, "scratch", $(NF - 1) }
'
echo "===SPILL_DONE"
