#!/bin/bash
# In fizhang-cx: the first GPU runs after a node recovery, one at a time, stopping at the first anomaly:
#   1. GEMM1 regression point (T 4096: 363-370 us before, check exact, stress 0)
#   2. GEMM2 on GPU 0: T 512 alone first, then 4096, 16384 (check n/n, stress 0)
#   3. stage 2 on GPUs 0-3: T 512 alone first, then 4096, 16384 (0 non-finite, check n/n, stress 0)
#   5. LAYER=1: the whole MoE layer (cx_layer, built in /cx/kl) on GPUs 0-3, sizes LT, LPOL entries (:VAR=VALUE only)
#      alternated in each of ROUNDS rounds (dispatch, GEMM1, output checks n/n, stress 0). LAYER_ONLY=1 skips the
#      /cx/k builds and checks that only sections 1-3 need. LPROF=1: also a kernel trace of each (5b); LTIME=0: only it.
# Before a run: wait (up to WAIT s) until the KFD list has stayed empty for 3 s; a holder seen meanwhile voids the try
# (NBGAP=1: keep waiting). During it: sample the list every 0.2 s;
# a second holder is a neighbor, which voids the run and stops the chain. After it: the list must be empty within 10 s.
# BUILD_ONLY=1: build the GEMM2 / stage-2 binaries when their sources changed, touch no GPU, stop.
# SKIP_G1 / SKIP_G2 / SKIP_S2=1 skip a section; G2T / S2T: sizes; G2POL / S2POL: pol values (8 = persistent kernel),
# alternated in each of ROUNDS rounds. An entry POL:VAR=VALUE runs that pol with VAR=VALUE in its environment
# (POL:A=1@B=2 for two).
set -uo pipefail
ulimit -c 0
WAIT=${WAIT:-900}
export CX_STRESS=${CX_STRESS:-3}
cd /cx/k || exit 1

fail() { echo "ABORT: $*"; echo "===CHAIN_ABORT $(date -Is)"; exit 3; }
resources() {
  sed 's/.*remark: //' "$1" | awk '
    /^Function Name:/ { if (f != "") print f, v, s, o; f = $3; v = s = o = ""; next }
    /^ *VGPRs:/ { v = "vgpr=" $2 }
    /^ *ScratchSize/ { s = "scratch=" $(NF - 1) }
    /^ *Occupancy/ { o = "occ=" $(NF - 1) }
    END { if (f != "") print f, v, s, o }'
}
HIPCC="hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage"

if [ "${LAYER_ONLY:-0}" != 1 ]; then
for f in cx_gemm2 cx_stage2; do cp /cx/$f.hip . && sed -i 's/\x0d//' $f.hip || fail "copy $f.hip"; done
md5sum cx_gemm1.hip cx_gemm2.hip cx_stage2.hip
if [ ! -x cx_gemm2 ] || ! cmp -s cx_gemm2.hip cx_gemm2.built.hip; then
  $HIPCC -o cx_gemm2 cx_gemm2.hip > build2.log 2>&1 || { grep -m 20 error build2.log; fail "cx_gemm2 build"; }
  resources build2.log
  cp cx_gemm2.hip cx_gemm2.built.hip
  echo "cx_gemm2 built"
else
  echo "cx_gemm2 up to date"
fi
if [ ! -x cx_stage2 ] || ! cmp -s cx_gemm2.hip s2_gemm2.built.hip || ! cmp -s cx_stage2.hip s2_stage2.built.hip; then
  $HIPCC -o cx_stage2 cx_stage2.hip > build_s2.log 2>&1 || { grep -m 20 error build_s2.log; fail "cx_stage2 build"; }
  resources build_s2.log
  cp cx_gemm2.hip s2_gemm2.built.hip
  cp cx_stage2.hip s2_stage2.built.hip
  echo "cx_stage2 built"
else
  echo "cx_stage2 up to date"
fi
nsc=$(sed 's/.*remark: //' build2.log build_s2.log | grep -cE '^ *ScratchSize')
[ "$nsc" -gt 0 ] || fail "no resource lines in the build logs"
# count, not grep -q: with pipefail an early grep -q exit turns the pipeline into SIGPIPE 141 and the test false
nsp=$(sed 's/.*remark: //' build2.log build_s2.log | grep -E '^ *ScratchSize' | grep -cvE ': 0 \[')
[ "$nsp" = 0 ] || fail "$nsp kernels spill to scratch"
if [ "${BUILD_ONLY:-0}" = 1 ]; then echo "===BUILD_DONE $(date -Is)"; exit 0; fi
test -x cx_gemm1 || fail "no cx_gemm1 binary"
[ cx_gemm1 -nt cx_gemm1.hip ] || fail "cx_gemm1 binary older than its source"
cmp -s cx_gemm2.hip cx_gemm2.built.hip && cmp -s cx_gemm2.hip s2_gemm2.built.hip && cmp -s cx_stage2.hip s2_stage2.built.hip ||
  fail "a binary was not built from the current source"
fi
if [ "${LAYER:-0}" = 1 ]; then
  mkdir -p /cx/kl || fail "mkdir /cx/kl"
  for f in cx_gemm1 cx_gemm2 cx_stage2 cx_layer; do
    cp /cx/$f.hip /cx/kl/$f.hip && sed -i 's/\x0d//' /cx/kl/$f.hip || fail "copy $f.hip to /cx/kl"
  done
  (cd /cx/kl && md5sum cx_gemm1.hip cx_gemm2.hip cx_stage2.hip cx_layer.hip)
  cat /cx/kl/cx_gemm1.hip /cx/kl/cx_gemm2.hip /cx/kl/cx_stage2.hip /cx/kl/cx_layer.hip > /cx/kl/src.cat
  if [ ! -x /cx/kl/cx_layer ] || ! cmp -s /cx/kl/src.cat /cx/kl/layer.built; then
    (cd /cx/kl && $HIPCC -o cx_layer cx_layer.hip > build_l.log 2>&1) ||
      { grep -m 20 error /cx/kl/build_l.log; fail "cx_layer build"; }
    resources /cx/kl/build_l.log
    cp /cx/kl/src.cat /cx/kl/layer.built
    echo "cx_layer built"
  else
    echo "cx_layer up to date"
  fi
  nsc=$(sed 's/.*remark: //' /cx/kl/build_l.log | grep -cE '^ *ScratchSize')
  [ "$nsc" -gt 0 ] || fail "no resource lines in /cx/kl/build_l.log"
  nsp=$(sed 's/.*remark: //' /cx/kl/build_l.log | grep -E '^ *ScratchSize' | grep -cvE ': 0 \[')
  [ "$nsp" = 0 ] || fail "$nsp cx_layer kernels spill to scratch"
  if [ "${BUILD_ONLY:-0}" = 1 ]; then echo "===BUILD_DONE $(date -Is)"; exit 0; fi
fi

RUN=/cx/runs/$(date +%m%d_%H%M%S)
mkdir -p $RUN || fail "mkdir $RUN"
echo "run dir $RUN, CX_STRESS=$CX_STRESS"
kfd_n() { ls /sys/class/kfd/kfd/proc | wc -l; }
# grun NAME TIMEOUT_S DEVICES CMD...: one gated run, output in $RUN/NAME.log. CELLTRY=n (default 1): a run that a
# neighbor overlapped is discarded (its log kept as NAME.voidK, its numbers never printed) and redone, up to n tries;
# a holder seen while waiting to start then extends the wait to NBQ s of empty list (default 20)
grun() {
  local name=$1 att
  for att in $(seq ${CELLTRY:-1}); do
    grun1 "$@" && return 0
    mv $RUN/$name.log $RUN/$name.void$att
    echo "--- $name: a neighbor overlapped try $att, its numbers discarded ($RUN/$name.void$att)"
  done
  fail "$name: a neighbor overlapped all ${CELLTRY:-1} tries, run void"
}
# grun1: one try of grun; returns 9 when a neighbor overlapped it (only with CELLTRY > 1), ends the chain otherwise
grun1() {
  local name=$1 to=$2 vis=$3
  shift 3
  local t0 idle=0 need=15 n mx rc i nb=0
  t0=$(date +%s)
  while :; do
    n=$(kfd_n)
    if [ "$n" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -ge $need ] && break
    # our runs leave the list empty (checked at the end of grun), so a holder here is a neighbor: stop rather than
    # start in a gap between its runs (NBGAP=1: wait for 3 idle seconds instead; CELLTRY > 1: for NBQ)
    if [ "$n" != 0 ]; then
      [ "${CELLTRY:-1}" -gt 1 ] && need=$((${NBQ:-20} * 5))
      [ "${NBGAP:-0}" = 1 ] || [ "${CELLTRY:-1}" -gt 1 ] ||
        fail "$n KFD holders while waiting to start $name (a neighbor), run void"
    fi
    [ $(($(date +%s) - t0)) -ge $WAIT ] && fail "KFD busy for ${WAIT}s before $name"
    sleep 0.2
  done
  echo "--- $name: idle after $(($(date +%s) - t0)) s, start $(date -Is)"
  local nf0
  nf0=$(cat /cx/foreign.log 2>/dev/null | wc -l)
  echo 0 > /tmp/cx_ch.max
  touch /tmp/cx_ch.flag
  (
    while [ -e /tmp/cx_ch.flag ]; do
      n=$(kfd_n)
      [ "$n" -gt "$(cat /tmp/cx_ch.max)" ] && echo "$n" > /tmp/cx_ch.max
      sleep 0.2
    done
  ) &
  local mon=$!
  HIP_VISIBLE_DEVICES=$vis timeout -s KILL $to "$@" > $RUN/$name.log 2>&1
  rc=$?
  rm -f /tmp/cx_ch.flag
  wait $mon
  mx=$(cat /tmp/cx_ch.max)
  for i in $(seq 40); do
    n=$(kfd_n)
    [ "$n" = 0 ] && break
    sleep 0.25
  done
  [ "${CX_HOSTMON:-0}" = 1 ] && [ "$(cat /cx/foreign.log 2>/dev/null | wc -l)" != "$nf0" ] && nb=1
  [ "$mx" -le "${MAXH:-1}" ] || nb=1
  if [ $nb = 1 ] && [ "${CELLTRY:-1}" -gt 1 ]; then
    echo "--- $name: rc=$rc, max KFD holders $mx, holders after $n, end $(date -Is)"
    tail -n 3 /cx/foreign.log 2>/dev/null
    return 9
  fi
  if [ -n "${GSHOW:-}" ]; then bash $GSHOW $RUN/$name.log; else cat $RUN/$name.log; fi
  echo "--- $name: rc=$rc, max KFD holders $mx, holders after $n, end $(date -Is)"
  if [ "${CX_HOSTMON:-0}" = 1 ] && [ "$(cat /cx/foreign.log 2>/dev/null | wc -l)" != "$nf0" ]; then
    tail -n 5 /cx/foreign.log
    fail "$name: a KFD holder outside fizhang-cx appeared during the run, run void"
  fi
  [ "$rc" = 0 ] || fail "$name exited with rc=$rc"
  [ "$n" = 0 ] || fail "$name: $n KFD holders left 10 s after it exited"
  [ "$mx" -le "${MAXH:-1}" ] || fail "$name: $mx KFD holders during the run (a neighbor started), run void"
}
need() { grep -qE "$2" $RUN/$1.log || fail "$1: no line matching: $2"; }
# arm ENTRY: P (the pol), EV (VAR=VALUE or empty), TAG (pol and variable for log names)
arm() {
  P=${1%%:*}
  EV=""
  [ "$1" != "$P" ] && EV=${1#*:}
  EV=${EV//@/ }  # POL:A=1@B=2 sets both
  TAG=p$P
  [ -n "$EV" ] && TAG=${TAG}_$(echo "$EV" | sed 's/-/m/g' | tr -cd 'A-Za-z0-9')  # m: a minus sign
  return 0
}

# TDMPAD=1: the TDM padding / scatter test (one wave, grid 1), GPU 0 alone, then GPUs 0-1 for its peer write
if [ "${TDMPAD:-0}" = 1 ]; then
  echo "=== 0. TDM store padding test"
  cp /cx/cx_tdmpad.hip . && sed -i 's/\x0d//' cx_tdmpad.hip || fail "copy cx_tdmpad.hip"
  md5sum cx_tdmpad.hip
  $HIPCC -o cx_tdmpad cx_tdmpad.hip > build_tp.log 2>&1 || { grep -m 20 error build_tp.log; fail "cx_tdmpad build"; }
  grun tp_1gpu 60 0 ./cx_tdmpad
  need tp_1gpu '^===TDMPAD_DONE'
  ua=$(cat /sys/class/drm/card*/device/ualink/accel_state 2>/dev/null | grep -c '^active$')
  [ "$ua" -ge 4 ] || fail "UALink active on $ua of 4 cards: no peer write"
  grun tp_2gpu 60 0,1 ./cx_tdmpad
  need tp_2gpu '^peer .*rows match'
fi

if [ "${SKIP_G1:-0}" != 1 ]; then
  echo "=== 1. GEMM1 regression point"
  grun g1_4096 300 0 ./cx_gemm1 4096 77 0 7
  need g1_4096 '^check: scales ([1-9][0-9]*)/\1 exact, codes ([1-9][0-9]*)/\2 exact'
  need g1_4096 '^stress: [1-9][0-9]* runs after the timed ones, 0 with differences'
  us=$(sed -nE 's/^T 4096 [^:]*: ([0-9.]+) us .*/\1/p' $RUN/g1_4096.log | head -n 1)
  [ -n "$us" ] || fail "g1_4096: no timing line"
  awk -v u="$us" 'BEGIN { exit !(u > 420) }' && echo "WARN: GEMM1 regression point at $us us, 363-370 before: the node is off, timings not comparable"
fi
# G1GPUS="0 1 2 3": the same standalone GEMM1 point (G1GT tokens, default 16384) on each GPU alone, G1GR rounds;
# G1PAR=1: each round then runs it on GPUs 0-3 at once (_cx_g1par.sh, needs MAXH=4)
if [ -n "${G1GPUS:-}" ]; then
  echo "=== 1b. standalone GEMM1 on each GPU"
  for rd in $(seq ${G1GR:-1}); do
    for g in $G1GPUS; do
      grun g1gpu${g}_r$rd 300 $g ./cx_gemm1 ${G1GT:-16384} 77 0 7
      us=$(sed -nE 's/^T [0-9]+ [^:]*: ([0-9.]+) us .*/\1/p' $RUN/g1gpu${g}_r$rd.log | head -n 1)
      [ -n "$us" ] || fail "g1gpu${g}_r$rd: no timing line"
      echo "g1gpu GPU $g round $rd T ${G1GT:-16384}: $us us"
    done
    if [ "${G1PAR:-0}" = 1 ]; then
      grun g1par_r$rd 300 0,1,2,3 bash /cx/_cx_g1par.sh
      need g1par_r$rd '^===G1PAR_DONE'
      [ "$(grep -cE '^g1par GPU [0-3]: T [0-9]+ w8' $RUN/g1par_r$rd.log)" = 4 ] || fail "g1par_r$rd: not 4 timing lines"
    fi
  done
fi
# G1TS="6 15 16 17": the standalone GEMM1 binary G1BIN (default ./cx_gemm1; G1MD5: the md5 prefix its source next to
# it must have) on GPU 0 at each size of G1TT (default "512 1024") with each tail selection (its argv 5), alternated
# within each of ROUNDS rounds; the probes (selections 11 and up, wrong results) skip the checks
if [ -n "${G1TS:-}" ]; then
  echo "=== 1c. standalone GEMM1 tail selections"
  G1B=${G1BIN:-./cx_gemm1}
  test -x "$G1B" || fail "no $G1B"
  [ "$G1B" -nt "$(dirname "$G1B")/cx_gemm1.hip" ] || fail "$G1B older than its source"
  m=$(md5sum "$(dirname "$G1B")/cx_gemm1.hip" | cut -c1-32)
  echo "G1BIN $G1B, source md5 $m"
  [ -z "${G1MD5:-}" ] || [ "${m#"$G1MD5"}" != "$m" ] || fail "$G1B source md5 $m, want $G1MD5"
  for rd in $(seq ${ROUNDS:-1}); do
    for T in ${G1TT:-512 1024}; do
      for ts in $G1TS; do
        nm=g1t${T}_ts${ts}_r$rd
        grun $nm 300 0 "$G1B" $T 77 0 7 $ts
        if [ "$ts" -lt 11 ]; then
          need $nm '^check: scales ([1-9][0-9]*)/\1 exact, codes ([1-9][0-9]*)/\2 exact'
          need $nm '^stress: [1-9][0-9]* runs after the timed ones, 0 with differences'
        fi
        need $nm '^T [0-9]+ [^:]*: [0-9.]+ us'
      done
    done
  done
fi
# G1VS="66 67": the standalone GEMM1 binary G1BIN on GPU 0 with each main variant (its argv 2) at each size of G1TT
# (default 16384), alternated within each of ROUNDS rounds; variants whose name has a "[" (probes) skip the checks
if [ -n "${G1VS:-}" ]; then
  echo "=== 1d. standalone GEMM1 main variants"
  G1B=${G1BIN:-./cx_gemm1}
  test -x "$G1B" || fail "no $G1B"
  [ "$G1B" -nt "$(dirname "$G1B")/cx_gemm1.hip" ] || fail "$G1B older than its source"
  echo "G1BIN $G1B, source md5 $(md5sum "$(dirname "$G1B")/cx_gemm1.hip" | cut -c1-32)"
  for rd in $(seq ${ROUNDS:-1}); do
    for T in ${G1TT:-16384}; do
      for v in $G1VS; do
        nm=g1v${T}_v${v}_r$rd
        grun $nm 300 0 "$G1B" $T $v 0 7
        need $nm '^T [0-9]+ [^:]*: [0-9.]+ us'
        if ! grep -qE '^T [0-9]+ [^:]*\[' $RUN/$nm.log; then
          need $nm '^check: scales ([1-9][0-9]*)/\1 exact, codes ([1-9][0-9]*)/\2 exact'
          need $nm '^stress: [1-9][0-9]* runs after the timed ones, 0 with differences'
        fi
        grep -hE '^T [0-9]+ |^clk: |^persistent: ' $RUN/$nm.log | sed "s/^/$nm: /"
      done
    done
  done
fi

# G2POL / S2POL: the pol values to run (8 = persistent kernel), alternated within each of ROUNDS rounds
if [ "${SKIP_G2:-0}" != 1 ]; then
  echo "=== 2. GEMM2 on GPU 0"
  for rd in $(seq ${ROUNDS:-1}); do
    for A in ${G2POL:-5}; do
      arm "$A"
      for T in ${G2T:-512 4096 16384}; do
        for V in ${G2V:-0}; do  # G2V: cx_gemm2 variants (0 full; probes 1 no epilogue, 2 loads only, 3 one expert)
          grun g2_${T}_${TAG}_v${V}_r$rd 300 0 env $EV ./cx_gemm2 $T $V $P
          [ "$V" = 0 ] || continue
          case "$EV" in *PROBE*) continue ;; esac
          need g2_${T}_${TAG}_v${V}_r$rd '^check: ([1-9][0-9]*)/\1 values within bf16 rounding'
          need g2_${T}_${TAG}_v${V}_r$rd '^stress: [1-9][0-9]* runs after the timed ones, 0 with differences'
        done
      done
    done
  done
fi

if [ "${SKIP_S2:-0}" != 1 ] || [ -n "${AIT:-}" ] || [ "${PROF:-0}" = 1 ] || [ "${LAYER:-0}" = 1 ] ||
  { [ -n "${XCMD:-}" ] && [ "${XDEV:-0}" != 0 ]; }; then
  # inter-GPU traffic needs UALink up on every card (a C-rack node reset once after card-to-card traffic without it)
  ua=$(cat /sys/class/drm/card*/device/ualink/accel_state 2>/dev/null | grep -c '^active$')
  echo "UALink: $ua cards active ($(cat /sys/class/drm/card*/device/ualink/accel_state 2>/dev/null | tr '\n' ' '))"
  [ "$ua" -ge 4 ] || fail "UALink active on $ua of 4 cards: no inter-GPU run"
fi
if [ "${SKIP_S2:-0}" != 1 ]; then
  echo "=== 3. stage 2 on GPUs 0-3"
  for rd in $(seq ${ROUNDS:-1}); do
    for A in ${S2POL:-5}; do
      arm "$A"
      for T in ${S2T:-512 4096 16384}; do
        grun s2_${T}_${TAG}_r$rd 600 0,1,2,3 env $EV ./cx_stage2 $T $P
        case "$EV" in *PROBE*) continue ;; esac  # probes compute wrong results on purpose
        need s2_${T}_${TAG}_r$rd '^check: 0 non-finite outputs; ([1-9][0-9]*)/\1 sampled values within bf16 rounding'
        need s2_${T}_${TAG}_r$rd '^stress: [1-9][0-9]* runs, 0 with differences'
      done
    done
  done
fi
# PROF=1: rocprofv3 kernel trace of 20 back-to-back stage-2 runs (CX_PROF=1) for each S2POL entry and S2T size, then
# per-GPU kernel times and gaps (_cx_ktrace.py)
if [ "${PROF:-0}" = 1 ]; then
  echo "=== 3b. kernel trace of stage 2"
  for rd in $(seq ${ROUNDS:-1}); do
    for A in ${S2POL:-8}; do
      arm "$A"
      for T in ${S2T:-512}; do
        n=pf_${T}_${TAG}_r$rd
        MAXH=2 grun $n 180 0,1,2,3 rocprofv3 --kernel-trace --output-format csv -d $RUN/$n -o kt \
          -- env CX_PROF=1 $EV ./cx_stage2 $T $P
        need $n '^===PROF_DONE'
        need $n '^check: 0 non-finite outputs; ([1-9][0-9]*)/\1 sampled values within bf16 rounding'
        python3 /cx/_cx_ktrace.py $RUN/$n > $RUN/$n.kt || { cat $RUN/$n.kt; fail "$n: kernel trace"; }
        grep -E '^(mean of 4|GEMM2 end spread|the GPU whose)' $RUN/$n.kt | sed "s/^/$n: /"
      done
    done
  done
fi
if [ "${LAYER:-0}" = 1 ] && [ "${LTIME:-1}" = 1 ]; then
  echo "=== 5. MoE layer on GPUs 0-3"
  for rd in $(seq ${ROUNDS:-1}); do
    for A in ${LPOL:-0}; do
      arm "$A"
      for T in ${LT:-512}; do
        n=ly_${T}_${TAG}_r$rd
        grun $n ${LTO:-600} 0,1,2,3 env $EV /cx/kl/cx_layer $T
        case "$EV" in *PROBE*) continue ;; esac  # probes compute wrong results on purpose
        need $n '^dispatch check: ([1-9][0-9]*)/\1 sampled picks exact'
        need $n '^GEMM1 check: scales ([1-9][0-9]*)/\1, codes ([1-9][0-9]*)/\2'
        need $n '^check: 0 non-finite outputs; ([1-9][0-9]*)/\1 sampled values within bf16 rounding'
        need $n '^stress: [1-9][0-9]* runs, 0 with differences'
      done
    done
  done
fi
# LPROF=1 (with LAYER=1; LTIME=0 skips section 5): rocprofv3 kernel trace of 20 back-to-back layers (CX_PROF=1) for
# each LPOL entry and LT size, then each stage's kernel times per GPU (_cx_lytrace.py)
if [ "${LAYER:-0}" = 1 ] && [ "${LPROF:-0}" = 1 ]; then
  echo "=== 5b. kernel trace of the MoE layer"
  for rd in $(seq ${ROUNDS:-1}); do
    for A in ${LPOL:-0}; do
      arm "$A"
      for T in ${LT:-512}; do
        n=lp_${T}_${TAG}_r$rd
        MAXH=2 grun $n 180 0,1,2,3 rocprofv3 --kernel-trace --output-format csv -d $RUN/$n -o kt \
          -- env CX_PROF=1 $EV /cx/kl/cx_layer $T
        need $n '^===PROF_DONE'
        case "$EV" in
          *PROBE*) ;;
          *) need $n '^check: 0 non-finite outputs; ([1-9][0-9]*)/\1 sampled values within bf16 rounding' ;;
        esac
        python3 /cx/_cx_lytrace.py $RUN/$n > $RUN/$n.kt || { cat $RUN/$n.kt; fail "$n: kernel trace"; }
        grep -E '^(mean of 4|agent [0-9]+ (GEMM1 phase|slowest))' $RUN/$n.kt | sed "s/^/$n: /"
      done
    done
  done
fi
# AIT: sizes for AITER's own Mega bench (4 processes, so up to 4 KFD holders); AIACC=1 adds its fp32 accuracy check
if [ -n "${AIT:-}" ]; then
  echo "=== 4. AITER Mega (bench_mega_moe.py, $(git -C "${AIDIR:-/cx/aiter_main}" rev-parse --short HEAD))"
  for rd in $(seq ${ROUNDS:-1}); do
    for T in $AIT; do
      # the bench restarts every rank in a fresh process for its profiling pass, so a rank can hold the KFD twice;
      # a neighbor is caught by the host-side cgroup check instead
      [ "${CX_HOSTMON:-0}" = 1 ] || fail "AITER runs need the host-side KFD monitor (_cx_run.sh)"
      MAXH=99 GSHOW=/cx/_cx_ailog.sh grun ai_${T}_r$rd ${AITO:-1800} 0,1,2,3 bash ${AISH:-/cx/_cx_aiter.sh} $T ${AIACC:-0}
    done
  done
fi
# XCMD: one more command under the gate (+ for spaces), on devices XDEV (default 0; + between devices), XTO s timeout
# (default 300), in each of ROUNDS rounds; its log is XNAME_r<round>
if [ -n "${XCMD:-}" ]; then
  echo "=== 6. $XCMD"
  xdev=${XDEV:-0}
  xdev=${xdev// /,}
  for rd in $(seq ${ROUNDS:-1}); do
    grun ${XNAME:-x}_r$rd ${XTO:-300} $xdev $XCMD
  done
fi
echo "=== summary ($(md5sum cx_gemm2.hip | cut -c1-8) cx_gemm2.hip, $(md5sum cx_stage2.hip | cut -c1-8) cx_stage2.hip)"
bash /cx/_cx_sum.sh "$RUN"
echo "===CHAIN_DONE $(date -Is)"
