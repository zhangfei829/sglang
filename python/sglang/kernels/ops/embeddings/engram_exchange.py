"""Kernels of the engram peer exchange (`srt/layers/engram_exchange.py`).

Every rank owns one region of a MORI cco symmetric window; rank p's copy of an
offset sits (p - me) * stride bytes from this rank's. Everything that crosses
GPUs is a low-latency (LL) word: an int64 whose high half is the exchange number
and whose low half is the payload, stored in one piece. A reader polls a word
until its high half is the current exchange, so no fence, flag or counter crosses
GPUs (the stores bypass the writer's caches, see `_TO_PEER`); on gfx1250 an
agent- or system-scope fence writes back the whole L2.

A lookup is three launches:

  publish  push this rank's ids of the columns rank p owns into p's `ids` slot [me];
  gather   for every requester p: wait for p's ids, look them up in the local
           table shard and push the rows, two bf16 a word, into p's `rows`;
  unpack   wait for this rank's rows and write them out as plain bf16; the last
           program starts the next exchange.

LL doubles the bytes, so large batches (prefill) push plain bf16 rows into p's
`rows` instead, each program looping over many blocks; a program then fences once
and pushes one LL word into p's `done` [me][program], and `wait` polls those and
fences once before the rows are read where they landed.
"""

import triton
import triton.language as tl
from mori.ir.triton import cco

from sglang.kernels.ops.embeddings.engram_gather import _E8M0_ZERO, _dequant_rows

# int64 words of the local control tensor
SEQ = 0  # the exchange in flight; starts at 1
ERR = 1  # SEQ of the first exchange whose wait gave up, else 0
DONE = 2  # unpack programs done with the current exchange
CTRL_WORDS = 4
MAX_WORLD = 8
# Triton kernels can only read module globals declared constexpr.
_SEQ = tl.constexpr(SEQ)
_ERR = tl.constexpr(ERR)
_DONE = tl.constexpr(DONE)

# Tokens a publish program pushes, rows a gather program looks up, LL words an
# unpack program reads. Arbitrary.
PUB_TOKENS = 64
GATHER_ROWS = 16
UNPACK_WORDS = 2048
# Programs a requester gets from one owner on the plain path; each costs one
# system fence. Arbitrary.
PLAIN_PROGRAMS = 64
LOW_BITS = 0xFFFFFFFF
# Stores that a peer polls for. A plain store is write-back at CU scope and can sit
# in the writer's L2 until evicted (a 20 ms stall, or a hang when both GPUs only
# spin); ".wt" is th:TH_STORE_BYPASS scope:SCOPE_SYS on gfx1250.
_TO_PEER = tl.constexpr(".wt")
# Polls of words a peer stores. Peer stores land in this GPU's L2: ".cv" (th:TH_LOAD_BYPASS
# scope:SCOPE_SYS) reads memory behind it and saw a word seconds late that a plain read saw;
# ".cg" is scope:SCOPE_DEV, which skips the CU caches and reads L2.
_FROM_PEER = tl.constexpr(".cg")
_LOW = tl.constexpr(LOW_BITS)


@triton.jit
def _i64_ptr(addr):
    return addr.to(tl.pointer_type(tl.int64))


@triton.jit
def _poll(ptr, mask, seq, ctrl, max_spins):
    # LL words at `ptr` (this GPU's memory), polled until all carry `seq`; a wait
    # that gives up records the exchange in ERR and goes on with what it has.
    w = tl.load(ptr, mask=mask, other=0, cache_modifier=_FROM_PEER, volatile=True)
    spins = 0
    stale = tl.max((((w >> 32) != seq) & mask).to(tl.int32), axis=None)
    while (stale != 0) & (spins < max_spins):
        w = tl.load(ptr, mask=mask, other=0, cache_modifier=_FROM_PEER, volatile=True)
        stale = tl.max((((w >> 32) != seq) & mask).to(tl.int32), axis=None)
        spins += 1
    if spins >= max_spins:
        tl.store(ctrl + _ERR, seq)
    return w


@triton.jit
def _bf16_bits(
    w_ptr,
    s_ptr,
    local,
    owned,
    offs,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    MXFP4: tl.constexpr,
):
    # bf16 bits (in int64) of table rows `local` at columns `offs`; zeros where not owned.
    vals = _dequant_rows(
        w_ptr.to(tl.int64),
        s_ptr.to(tl.int64),
        local[:, None],
        offs,
        owned[:, None],
        DIM,
        BLK,
        E8M0_ZERO,
        MXFP4,
    )
    vals = tl.where(owned[:, None], vals, 0.0).to(tl.bfloat16)
    return vals.to(tl.uint16, bitcast=True).to(tl.int64)


# Batch sizes vary per call; value specialization would compile a kernel per shape.
@triton.jit(do_not_specialize=["n", "mine"])
def _engram_xchg_publish_kernel(
    idx_ptr,
    ctrl,
    n,
    mine,
    base,
    stride,
    ids_off,
    ME: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    N_COLS: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # idx [n, N_COLS] int64; rank p's slot [me] gets [mine, K] words, padded tokens id 0.
    p = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)[:, None]
    j = tl.arange(0, KP)[None, :]
    seq = tl.load(ctrl + _SEQ)
    v = tl.load(idx_ptr + tok * N_COLS + p * K + j, mask=(tok < n) & (j < K), other=0)
    word = (seq << 32) | (v & _LOW)
    dst = _i64_ptr(base + (p - ME) * stride + ids_off) + (ME * MAX_ROWS + tok) * K + j
    tl.store(dst, word, mask=(tok < mine) & (j < K), cache_modifier=_TO_PEER)


@triton.jit
def _size_of(p, s0, s1, s2, s3, s4, s5, s6, s7):
    size = tl.where(p == 0, s0, tl.where(p == 1, s1, tl.where(p == 2, s2, s3)))
    return tl.where(
        p < 4, size, tl.where(p == 4, s4, tl.where(p == 5, s5, tl.where(p == 6, s6, s7)))
    )


@triton.jit
def _owned_ids(ids, valid, seq, ctrl, max_spins, row_lo, row_hi):
    # Wait for a block of LL ids; ids outside this shard come out as zeros, as in
    # the collective path.
    idx = _poll(ids, valid, seq, ctrl, max_spins) & _LOW
    owned = valid & (idx >= row_lo) & (idx < row_hi)
    return tl.where(owned, idx - row_lo, 0), owned


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"])
def _engram_xchg_gather_kernel(
    w_ptr,
    s_ptr,
    ctrl,
    row_lo,
    row_hi,
    base,
    stride,
    ids_off,
    rows_off,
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
    size = _size_of(p, s0, s1, s2, s3, s4, s5, s6, s7)
    row = b * ROWS + tl.arange(0, ROWS).to(tl.int64)
    valid = row < size * K
    if b * ROWS < size * K:
        seq = tl.load(ctrl + _SEQ)
        ids = _i64_ptr(base + ids_off) + p * MAX_ROWS * K + row
        local, owned = _owned_ids(ids, valid, seq, ctrl, max_spins, row_lo, row_hi)
        half = tl.arange(0, DIM // 2)[None, :]
        even = _bf16_bits(w_ptr, s_ptr, local, owned, 2 * half, DIM, BLK, E8M0_ZERO, MXFP4)
        odd = _bf16_bits(w_ptr, s_ptr, local, owned, 2 * half + 1, DIM, BLK, E8M0_ZERO, MXFP4)
        word = (seq << 32) | (odd << 16) | even
        dst = (row // K) * N_COLS + ME * K + row % K
        rows = _i64_ptr(base + (p - ME) * stride + rows_off)
        tl.store(rows + dst[:, None] * (DIM // 2) + half, word, mask=valid[:, None], cache_modifier=_TO_PEER)


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"])
def _engram_xchg_gather_plain_kernel(
    w_ptr,
    s_ptr,
    ctrl,
    row_lo,
    row_hi,
    base,
    stride,
    ids_off,
    rows_off,
    done_off,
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
    PROGS: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    MXFP4: tl.constexpr,
):
    # Program (b, p) does blocks b, b + PROGS, ... of requester p's [size_p, K] rows.
    b = tl.program_id(0)
    p = tl.program_id(1).to(tl.int64)
    nrow = _size_of(p, s0, s1, s2, s3, s4, s5, s6, s7) * K
    blocks = tl.cdiv(nrow, ROWS)
    if b < tl.maximum(tl.minimum(blocks, PROGS), 1):
        seq = tl.load(ctrl + _SEQ)
        peer = base + (p - ME) * stride
        rows = (peer + rows_off).to(tl.pointer_type(tl.bfloat16))
        offs = tl.arange(0, DIM)[None, :]
        for blk in range(b, blocks, PROGS):
            row = blk * ROWS + tl.arange(0, ROWS).to(tl.int64)
            valid = row < nrow
            ids = _i64_ptr(base + ids_off) + p * MAX_ROWS * K + row
            local, owned = _owned_ids(ids, valid, seq, ctrl, max_spins, row_lo, row_hi)
            vals = _dequant_rows(
                w_ptr.to(tl.int64),
                s_ptr.to(tl.int64),
                local[:, None],
                offs,
                owned[:, None],
                DIM,
                BLK,
                E8M0_ZERO,
                MXFP4,
            )
            vals = tl.where(owned[:, None], vals, 0.0).to(tl.bfloat16)
            dst = (row // K) * N_COLS + ME * K + row % K
            tl.store(rows + dst[:, None] * DIM + offs, vals, mask=valid[:, None])
        # Every lane's row stores must be visible to p before its done word is.
        tl.debug_barrier()
        cco.system_fence(0)
        tl.debug_barrier()
        tl.store(_i64_ptr(peer + done_off) + ME * PROGS + b, seq << 32, cache_modifier=_TO_PEER)


@triton.jit(do_not_specialize=["size"])
def _engram_xchg_wait_kernel(
    ctrl,
    done_ptr,
    size,
    max_spins,
    WORLD: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    PROGS: tl.constexpr,
):
    # Every owner's programs for this rank's `size` tokens have pushed their done word.
    nprog = tl.maximum(tl.minimum(tl.cdiv(size * K, ROWS), PROGS), 1)
    q = tl.arange(0, WORLD)[:, None]
    b = tl.arange(0, PROGS)[None, :]
    seq = tl.load(ctrl + _SEQ)
    _poll(done_ptr + q * PROGS + b, (b < nprog) & (q >= 0), seq, ctrl, max_spins)
    # Acquire: the rows peers stored must not come from a stale cache.
    cco.system_fence(0)
    tl.store(ctrl + _SEQ, seq + 1)


@triton.jit(do_not_specialize=["words"])
def _engram_xchg_unpack_kernel(
    ll_ptr, out_ptr, ctrl, words, max_spins, NPROG: tl.constexpr, BLOCK: tl.constexpr
):
    # LL words [words] of this rank's rows -> out, two bf16 a word.
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < words
    seq = tl.load(ctrl + _SEQ)
    w = _poll(ll_ptr + i, mask, seq, ctrl, max_spins)
    out = out_ptr.to(tl.pointer_type(tl.int32))
    tl.store(out + i, (w & _LOW).to(tl.int32), mask=mask)
    # The last program starts the next exchange; every program has read SEQ by now.
    if tl.atomic_add(ctrl + _DONE, 1, sem="relaxed", scope="gpu") == NPROG - 1:
        tl.store(ctrl + _DONE, 0)
        tl.store(ctrl + _SEQ, seq + 1)


def publish(*, idx, ctrl, n, mine, base, stride, ids_off, me, world, k, n_cols, max_rows):
    """Push this rank's ids ([n, n_cols] int64, padded to `mine` tokens) to their owners."""
    _engram_xchg_publish_kernel[(world, max(triton.cdiv(mine, PUB_TOKENS), 1))](
        idx,
        ctrl,
        n,
        mine,
        base,
        stride,
        ids_off,
        ME=me,
        K=k,
        KP=triton.next_power_of_2(k),
        N_COLS=n_cols,
        MAX_ROWS=max_rows,
        CHUNK=PUB_TOKENS,
    )


def gather(
    *, table, sizes, ctrl, base, stride, ids_off, rows_off, max_spins, me, k, n_cols, max_rows
):
    """Look up every requester's ids in this rank's shard and push the rows into the
    requesters' buffers. `table` is (weight_ptr, scale_ptr, row_lo, row_hi, dim,
    block_size, mxfp4); ids must fit in 32 bits."""
    w_ptr, s_ptr, row_lo, row_hi, dim, blk, mxfp4 = table
    world = len(sizes)
    assert world <= MAX_WORLD and row_hi <= LOW_BITS, (world, row_hi)
    padded = list(sizes) + [0] * (MAX_WORLD - world)
    blocks = triton.cdiv(max(sizes) * k, GATHER_ROWS)
    if blocks:
        _engram_xchg_gather_kernel[(blocks, world)](
            w_ptr,
            s_ptr,
            ctrl,
            row_lo,
            row_hi,
            base,
            stride,
            ids_off,
            rows_off,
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
        )


def gather_plain(
    *, table, sizes, ctrl, base, stride, ids_off, rows_off, done_off, max_spins, me, k, n_cols, max_rows
):
    """`gather` for large batches: plain bf16 rows, one fence and one done word a program."""
    w_ptr, s_ptr, row_lo, row_hi, dim, blk, mxfp4 = table
    world = len(sizes)
    assert world <= MAX_WORLD and row_hi <= LOW_BITS, (world, row_hi)
    padded = list(sizes) + [0] * (MAX_WORLD - world)
    _engram_xchg_gather_plain_kernel[(PLAIN_PROGRAMS, world)](
        w_ptr,
        s_ptr,
        ctrl,
        row_lo,
        row_hi,
        base,
        stride,
        ids_off,
        rows_off,
        done_off,
        max_spins,
        *padded,
        ME=me,
        K=k,
        N_COLS=n_cols,
        MAX_ROWS=max_rows,
        DIM=dim,
        BLK=blk,
        ROWS=GATHER_ROWS,
        PROGS=PLAIN_PROGRAMS,
        E8M0_ZERO=_E8M0_ZERO,
        MXFP4=mxfp4,
        extern_libs=cco.get_extern_libs(),
    )


def wait(*, ctrl, done, size: int, world: int, k: int, max_spins: int):
    """Wait for every owner's done words of this rank's `size` tokens, then start the
    next exchange."""
    _engram_xchg_wait_kernel[(1,)](
        ctrl,
        done,
        size,
        max_spins,
        WORLD=world,
        K=k,
        ROWS=GATHER_ROWS,
        PROGS=PLAIN_PROGRAMS,
        extern_libs=cco.get_extern_libs(),
    )


def unpack(*, ll, out, ctrl, words: int, max_spins: int):
    """Wait for `words` LL words of this rank's rows, write them to `out` (bf16,
    2 * words values), then start the next exchange. Runs one program at least."""
    nprog = max(triton.cdiv(words, UNPACK_WORDS), 1)
    _engram_xchg_unpack_kernel[(nprog,)](ll, out, ctrl, words, max_spins, NPROG=nprog, BLOCK=UNPACK_WORDS)
