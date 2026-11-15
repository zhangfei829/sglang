cd /data/fizhang-cx || exit 1
# after q107 (its quietrun moves the logs this one would move): wait for its sentinel, at most 3 h
n=0
until grep -q '===Q107_DONE' q107.log; do
  sleep 10
  n=$((n + 1))
  [ $n -gt 1080 ] && { echo "ABORT: no Q107_DONE after 3 h"; exit 1; }
done
echo "q107 done, q108 starts $(date -Is)"
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# does pulling add to the push cap? every GPU pushes to its peers (waves 0-3) and pulls from them (waves 4-7) at once
# (20), against the stores alone (16), the remote loads alone (21) and stores with local loads (13);
# 64 MB first (new device code), then 1400 MB; then the dispatch split (CX_DPPROBE 2 / 4 / 5, new: 4 and 5)
export FILES=cx_layer.hip:d66290a6,cx_gemm1.hip:1ab8791d,cx_p2p.hip:7b3f2d1b,_cx_p2p.sh:187d7bd0,_cx_p2pg.sh:b8ec04e3
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=900,P2PGS=1:200000
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LPOL=0+0:CX_DPPROBE=2+0:CX_DPPROBE=4+0:CX_DPPROBE=5,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,CELLTRY=1,LT=1024+8192+16384,ROUNDS=3,WAIT=900
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2pg.sh+64+16+21+20
export CHAIN_ENV2=$X,XCMD=bash+/cx/_cx_p2pg.sh+1400+16+21+20+13+16+21+20
export CHAIN_ENV3=$L
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q108_DONE $(date -Is)"
