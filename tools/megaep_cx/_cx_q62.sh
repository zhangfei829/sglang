cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# 1: the forwarders alone, started once GEMM2 is done (CX_FWDSEQ=1): their own rate without GEMM2 beside them;
# 2, 3: peer copies with hipMemcpyPeerAsync (SDMA?): 64 MB, then 512 MB to each peer, alone and beside a CU-filling kernel
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:767dca01,cx_sdma.hip:d18ba40f,_cx_sdma.sh:9d3a684d
C4=8:CX_PCFG=4@CX_YMODE=3
F=$C4@CX_FWDSEQ=1@CX_FWDTS=1@CX_FWD
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=512+4096+16384,S2POL=${F}=64+${F}=48@CX_FWDSPLIT=3+${F}=64@CX_FWDSPLIT=3,ROUNDS=1
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=sdma,ROUNDS=1,XTO=900
export CHAIN_ENV2=$X,SDMAC=1:0:0+3:0:0+3:4:0+1:0:20000,XCMD=bash+/cx/_cx_sdma.sh+64
export CHAIN_ENV3=$X,SDMAC=1:0:0+3:0:0+3:4:0+1:0:30000,XCMD=bash+/cx/_cx_sdma.sh+512
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q62_DONE $(date -Is)"
