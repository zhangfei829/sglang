# Read-only: VGPRs / scratch of the kernels in a -Rpass-analysis=kernel-resource-usage build log whose mangled name
# contains one of the '+'-separated P values in PS (default: every kernel that spills)
# usage: PS=a+b bash _cx_res.sh /cx/kg84/build.log
L=${1:-/cx/kg84/build.log}
sed 's/.*remark: //' "$L" | sed 's/ \[-Rpass.*//' > /tmp/_cx_res.txt
if [ -n "$PS" ]; then
  for p in $(echo "$PS" | tr '+' ' '); do
    grep -A 14 -E "Function Name: .*x${p}E" /tmp/_cx_res.txt | grep -E 'Function Name|VGPRs:|ScratchSize' | tr '\n' ' '
    echo
  done
fi
echo "--- spilling kernels"
awk '/Function Name/ {f = $3} /ScratchSize/ && $NF != 0 {print f, "scratch", $NF}' /tmp/_cx_res.txt
echo "===RES_DONE"
