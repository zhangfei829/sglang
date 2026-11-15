# Read-only: the gfx1250 TDM header's descriptor fields (gather / index / mode / group 2-3) in the fizhang-cx container
F=$(find /opt/rocm*/include -name 'amd_gfx1250_TDM.h' 2>/dev/null | head -n 1)
echo "header: $F"
grep -n -i -E 'gather|index|mode|GROUP2|GROUP3|struct|void [a-zA-Z0-9_]+\(' "$F" | head -n 120
echo "===TDMH_DONE"
