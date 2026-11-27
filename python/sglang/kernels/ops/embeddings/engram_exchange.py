"""Hand-shake kernels of the engram peer exchange (`srt/layers/engram_exchange.py`).

Each rank owns one symmetric control line of int64 words; peers reach it through
the MORI cco window (`cco.Window.lsa_ptr`). A word is written by one rank only:
the owner bumps SEQ, and peer p writes IDS_SEQ + p and DONE_SEQ + p, so a waiter
polls its own memory and no word needs an atomic.
"""

import triton
import triton.language as tl
from mori.ir.triton import cco

# int64 words of a rank's control line
SEQ = 0  # exchanges this rank has started
ERR = 1  # SEQ of the first exchange whose wait gave up, else 0
IDS_SEQ = 8  # + p: last exchange whose ids rank p has published
DONE_SEQ = 16  # + p: last exchange for which rank p has written this rank's rows
CTRL_WORDS = 32  # 256 B: the cco arena aligns regions to 256 B
# Triton kernels can only read module globals declared constexpr.
_SEQ_W = tl.constexpr(SEQ)
_ERR_W = tl.constexpr(ERR)


@triton.jit
def _announce_kernel(
    window,
    dev_comm,
    ctrl_off,
    WORD: tl.constexpr,
    BUMP: tl.constexpr,
    WORLD: tl.constexpr,
):
    # Tell every rank that this rank's stores of the current exchange are done.
    me = cco.DevComm.lsa_rank(dev_comm)
    mine = cco.Window.lsa_ptr(window, me, ctrl_off).to(
        tl.pointer_type(tl.int64), bitcast=True
    )
    cur = tl.load(mine + _SEQ_W)
    if BUMP:
        # A plain load and store, not an atomic: only this rank writes SEQ, and a
        # store repeated by every lane of the program writes the same value.
        cur = cur + 1
        tl.store(mine + _SEQ_W, cur)
    # The data stores of earlier kernels must be visible before the word is.
    cco.system_fence(0)
    for p in tl.static_range(WORLD):
        peer = cco.Window.lsa_ptr(window, p, ctrl_off).to(
            tl.pointer_type(tl.int64), bitcast=True
        )
        tl.store(peer + WORD + me, cur)
    cco.system_fence(0)


@triton.jit
def _wait_kernel(
    ctrl_ptr,
    max_spins,
    WORD: tl.constexpr,
    WORLD: tl.constexpr,
):
    # Poll this rank's own line until every rank has announced the current exchange.
    cur = tl.load(ctrl_ptr + _SEQ_W)
    spins = 0
    for p in tl.static_range(WORLD):
        seen = tl.load(ctrl_ptr + WORD + p, cache_modifier=".cv", volatile=True)
        while (seen < cur) & (spins < max_spins):
            seen = tl.load(ctrl_ptr + WORD + p, cache_modifier=".cv", volatile=True)
            spins += 1
    if spins >= max_spins:
        # Never trap in a spin wait; record it and let the host raise.
        tl.store(ctrl_ptr + _ERR_W, cur)
    # Acquire: rows a peer stored before its word must not come from a stale cache.
    cco.system_fence(0)


def announce(
    window: int, dev_comm: int, ctrl_off: int, word: int, bump: bool, world: int
):
    """Write this rank's exchange number into word `word` of every rank's line,
    starting a new exchange first when `bump`."""
    _announce_kernel[(1,)](
        window,
        dev_comm,
        ctrl_off,
        WORD=word,
        BUMP=bump,
        WORLD=world,
        extern_libs=cco.get_extern_libs(),
    )


def wait(ctrl, max_spins: int, word: int, world: int):
    """Block the stream until word `word` + p of `ctrl` ([CTRL_WORDS] int64, this
    rank's line) has reached the current exchange for every rank p."""
    _wait_kernel[(1,)](
        ctrl,
        max_spins,
        WORD=word,
        WORLD=world,
        extern_libs=cco.get_extern_libs(),
    )
