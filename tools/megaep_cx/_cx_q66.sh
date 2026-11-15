cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# where a CU-masked stream's WGs land (cx_cumap: one mask bit at a time, no mask, CX_G12PROBE's masks), GPU 0
export FILES=cx_layer.hip:c3ad0b79,cx_cumap.hip:7cccce91,_cx_cumap.sh:36991ab7
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0,XNAME=cumap,ROUNDS=1,XTO=300
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_cumap.sh
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q66_DONE $(date -Is)"
