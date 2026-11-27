"""Kernels of the engram peer exchange (`srt/layers/engram_exchange.py`).

Every rank owns one region of a MORI cco symmetric window; rank p's copy of an
offset sits (p - me) * stride bytes from this rank's. A lookup is three launches:

  publish  push this rank's ids of the columns rank p owns into p's `ids` slot
           [me], then set word IDS_SEQ + me of p's control line;
  gather   for every requester p: wait for p's ids, look its rows up in the local
           table shard and store them into p's `rows`, then set word DONE_SEQ +
           me of p's control line;
  finish   wait until every rank has set DONE_SEQ of this line, start the next
           exchange (SEQ + 1).

A control word has one writer, and waiters poll their own line. Within a launch
the last program to arrive at a per-target counter sets the word.
"""

import triton
import triton.language as tl
from mori.ir.triton import cco

from sglang.kernels.ops.embeddings.engram_gather import _E8M0_ZERO, _dequant_rows

# int64 words of a rank's control line
SEQ = 0  # the exchange in flight; starts at 1
ERR = 1  # SEQ of the first exchange whose wait gave up, else 0
IDS_SEQ = 8  # + p: last exchange whose ids rank p has pushed here
DONE_SEQ = 16  # + p: last exchange for which rank p has stored this rank's rows
PUB_CNT = 24  # + p: publish programs done pushing to rank p
GAT_CNT = 32  # + p: gather programs done storing to rank p
CTRL_WORDS = 64  # 512 B; the cco arena aligns regions to 256 B
MAX_WORLD = 8
# Triton kernels can only read module globals declared constexpr.
_SEQ = tl.constexpr(SEQ)
_ERR = tl.constexpr(ERR)
_IDS_SEQ = tl.constexpr(IDS_SEQ)
_DONE_SEQ = tl.constexpr(DONE_SEQ)
_PUB_CNT = tl.constexpr(PUB_CNT)
_GAT_CNT = tl.constexpr(GAT_CNT)

# Tokens a publish program pushes; rows a gather program looks up. Arbitrary.
PUB_TOKENS = 64
GATHER_ROWS = 16


@triton.jit
def _i64_ptr(addr):
    return addr.to(tl.pointer_type(tl.int64))


@triton.jit
def _spin(word_ptr, seq, ctrl, max_spins):
    # Poll a word of this rank's line until it reaches `seq`; on giving up record
    # the exchange in ERR and go on, so a lost rank never hangs the GPU.
    spins = 0
    seen = tl.load(word_ptr, cache_modifier=".cv", volatile=True)
    while (seen < seq) & (spins < max_spins):
        seen = tl.load(word_ptr, cache_modifier=".cv", volatile=True)
        spins += 1
    if spins >= max_spins:
        tl.store(ctrl + _ERR, seq)


@triton.jit
def _arrive(counter, nprog, word_ptr, seq):
    # This program's stores are done; the last of `nprog` programs sets the word.
    tl.debug_barrier()
    cco.system_fence(0)
    tl.debug_barrier()
    old = tl.atomic_add(counter, 1, sem="acq_rel", scope="sys")
    if old == nprog - 1:
        tl.store(counter, 0)
        cco.system_fence(0)
        tl.store(word_ptr, seq)


@triton.jit
def _publish_kernel(
    idx_ptr,
    n,
    mine,
    base,
    stride,
    ids_off,
    ctrl_off,
    ME: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    N_COLS: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # idx [n, N_COLS] int64; rank p's slot [me] gets [mine, K] (padded tokens 0).
    p = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    nprog = tl.maximum(tl.cdiv(mine, CHUNK), 1)
    ctrl = _i64_ptr(base + ctrl_off)
    seq = tl.load(ctrl + _SEQ)
    peer = base + (p - ME) * stride
    tok = c * CHUNK + tl.arange(0, CHUNK)[:, None]
    j = tl.arange(0, KP)[None, :]
    v = tl.load(idx_ptr + tok * N_COLS + p * K + j, mask=(tok < n) & (j < K), other=0)
    dst = _i64_ptr(peer + ids_off) + (ME * MAX_ROWS + tok) * K + j
    tl.store(dst, v, mask=(tok < mine) & (j < K))
    _arrive(ctrl + _PUB_CNT + p, nprog, _i64_ptr(peer + ctrl_off) + _IDS_SEQ + ME, seq)


@triton.jit
def _gather_kernel(
    w_ptr,
    s_ptr,
    row_lo,
    row_hi,
    base,
    stride,
    ids_off,
    rows_off,
    ctrl_off,
    max_spins,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    ME: tl.constexpr,
    K: tl.constexpr,
    N_COLS: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    ROWS: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    MXFP4: tl.constexpr,
):
    # Program (b, p): rows [b * ROWS, (b + 1) * ROWS) of requester p's [size_p, K].
    b = tl.program_id(0)
    p = tl.program_id(1).to(tl.int64)
    size = tl.where(p == 0, s0, tl.where(p == 1, s1, tl.where(p == 2, s2, s3)))
    size = tl.where(p < 4, size, tl.where(p == 4, s4, tl.where(p == 5, s5, tl.where(p == 6, s6, s7))))
    nrow = size * K
    nprog = tl.maximum(tl.cdiv(nrow, ROWS), 1)
    if b < nprog:
        ctrl = _i64_ptr(base + ctrl_off)
        seq = tl.load(ctrl + _SEQ)
        _spin(ctrl + _IDS_SEQ + p, seq, ctrl, max_spins)
        cco.system_fence(0)
        row = b * ROWS + tl.arange(0, ROWS).to(tl.int64)
        valid = row < nrow
        idx = tl.load(_i64_ptr(base + ids_off) + p * MAX_ROWS * K + row, mask=valid, other=0)
        dst = (row // K) * N_COLS + ME * K + row % K
        # Ids outside this shard come out as zeros, as in the collective path.
        owned = valid & (idx >= row_lo) & (idx < row_hi)
        local = tl.where(owned, idx - row_lo, 0)
        offs = tl.arange(0, DIM)
        vals = _dequant_rows(
            w_ptr.to(tl.int64),
            s_ptr.to(tl.int64),
            local[:, None],
            offs[None, :],
            owned[:, None],
            DIM,
            BLK,
            E8M0_ZERO,
            MXFP4,
        )
        out = tl.where(owned[:, None], vals, 0.0)
        peer = base + (p - ME) * stride
        rows = (peer + rows_off).to(tl.pointer_type(tl.bfloat16))
        tl.store(rows + dst[:, None] * DIM + offs[None, :], out.to(tl.bfloat16), mask=valid[:, None])
        _arrive(ctrl + _GAT_CNT + p, nprog, _i64_ptr(peer + ctrl_off) + _DONE_SEQ + ME, seq)


@triton.jit
def _finish_kernel(ctrl_ptr, max_spins, WORLD: tl.constexpr):
    seq = tl.load(ctrl_ptr + _SEQ)
    for p in tl.static_range(WORLD):
        _spin(ctrl_ptr + _DONE_SEQ + p, seq, ctrl_ptr, max_spins)
    # Acquire: the rows peers stored before their words must not come from a stale cache.
    cco.system_fence(0)
    tl.store(ctrl_ptr + _SEQ, seq + 1)


def publish(*, idx, n, mine, base, stride, ids_off, ctrl_off, me, world, k, n_cols, max_rows):
    """Push this rank's ids ([n, n_cols] int64, padded to `mine` tokens) to their
    owners and announce them."""
    _publish_kernel[(world, max(triton.cdiv(mine, PUB_TOKENS), 1))](
        idx,
        n,
        mine,
        base,
        stride,
        ids_off,
        ctrl_off,
        ME=me,
        K=k,
        KP=triton.next_power_of_2(k),
        N_COLS=n_cols,
        MAX_ROWS=max_rows,
        CHUNK=PUB_TOKENS,
        extern_libs=cco.get_extern_libs(),
    )


def gather(
    *,
    table,
    sizes,
    base,
    stride,
    ids_off,
    rows_off,
    ctrl_off,
    max_spins,
    me,
    k,
    n_cols,
    max_rows,
):
    """Look up every requester's ids in this rank's shard and store the rows into
    the requesters' buffers. `table` is (weight_ptr, scale_ptr, row_lo, row_hi,
    dim, block_size, mxfp4)."""
    w_ptr, s_ptr, row_lo, row_hi, dim, blk, mxfp4 = table
    world = len(sizes)
    assert world <= MAX_WORLD, world
    padded = list(sizes) + [0] * (MAX_WORLD - world)
    blocks = max(triton.cdiv(max(sizes) * k, GATHER_ROWS), 1)
    _gather_kernel[(blocks, world)](
        w_ptr,
        s_ptr,
        row_lo,
        row_hi,
        base,
        stride,
        ids_off,
        rows_off,
        ctrl_off,
        max_spins,
        *padded,
        ME=me,
        K=k,
        N_COLS=n_cols,
        MAX_ROWS=max_rows,
        DIM=dim,
        BLK=blk,
        ROWS=GATHER_ROWS,
        E8M0_ZERO=_E8M0_ZERO,
        MXFP4=mxfp4,
        extern_libs=cco.get_extern_libs(),
    )


def finish(ctrl, max_spins: int, world: int):
    """Block the stream until every rank has stored this rank's rows; then start
    the next exchange."""
    _finish_kernel[(1,)](ctrl, max_spins, WORLD=world, extern_libs=cco.get_extern_libs())
