"""Engram lookup across DP-attention ranks without a collective.

With per-rank table shards every rank owns `cols_per_rank` hash columns, and under
DP attention every rank has its own tokens. The collective path gathers all ranks'
ids, lets every rank look up its columns of every token into a zero-filled global
buffer, and reduce-scatters it: two library collectives a layer, and 3/4 of the
bytes are zeros.

Here the ranks exchange through one MORI cco symmetric window instead, in three
launches of LL words, which need no fence (see
`kernels/ops/embeddings/engram_exchange.py`): a rank pushes each owner its ids of
the owner's columns; every owner looks them up with the arithmetic of
`engram_gather` and pushes the rows into the requester's slot; the requester waits
for them and unpacks them. The rows are the bytes the
collective path returns.

Every rank must call `lookup` the same number of times with the same `sizes`.
"""

import logging
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

# One rank's address space in the cco flat mapping; the window is far smaller.
_PER_RANK_VMM = 4 << 30
# A wait gives up after this many polls (seconds at decode sizes), records the
# exchange in the ERR word and lets the stream go on; `check` then raises.
_MAX_SPINS = 1 << 30
# Batches up to this many tokens a rank go as LL words (no fence, twice the bytes);
# larger ones as plain rows. Decode at concurrency 64 over 4 ranks is 16-64 tokens.
_LL_MAX_ROWS = 512
# `check` reads the ERR word (a device sync) once in this many eager lookups.
_CHECK_EVERY = 256


class EngramPeerExchange:
    def __init__(
        self,
        *,
        rank: int,
        world: int,
        broadcast: Callable[[object], object],
        max_rows: int,
        n_cols: int,
        dim: int,
        max_spins: int = _MAX_SPINS,
        ll_max_rows: int = _LL_MAX_ROWS,
    ):
        """Collective. `broadcast(obj)` returns rank 0's `obj` on every rank;
        `max_rows` bounds one rank's tokens in a lookup."""
        import mori.cco.cco as cco_raw
        from mori.cco import Communicator
        from mori.ops.dispatch_combine_v2.symm_arena import SymmArena
        from mori.tensor_utils import from_gpu_ptr

        from sglang.kernels.ops.embeddings import engram_exchange as kernels

        assert n_cols % world == 0, (n_cols, world)
        self._kernels = kernels
        self.rank, self.world, self.max_rows = rank, world, max_rows
        self.n_cols, self.dim, self.cols_per_rank = n_cols, dim, n_cols // world
        self._max_spins = max_spins
        self._lookups = 0

        uid = broadcast(Communicator.get_unique_id() if rank == 0 else None)
        self._comm = Communicator.init(world, rank, uid, per_rank_vmm=_PER_RANK_VMM)
        ll_rows = min(max_rows, ll_max_rows)
        self.ll_max_rows = ll_rows
        # ids: LL words [src rank][max_rows][cols_per_rank]; rows_ll: LL words, two
        # bf16 each, for batches up to ll_rows tokens; rows: plain bf16 for larger
        # ones; done: LL words [owner][program] of the plain path.
        self._arena = SymmArena(
            self._comm,
            [
                ("ids", max_rows * n_cols * 8),
                ("rows_ll", ll_rows * n_cols * dim * 4),
                ("rows", max_rows * n_cols * dim * 2),
                ("done", kernels.MAX_WORLD * kernels.PLAIN_PROGRAMS * 8),
            ],
        )
        requirements = cco_raw.DevCommRequirements()
        requirements.gda_connection_type = cco_raw.GDA_CONNECTION_NONE
        self._dev = self._comm.create_dev_comm(requirements)
        if self._dev.lsa_size != world or self._dev.lsa_rank != rank:
            raise RuntimeError(
                f"engram peer exchange needs all {world} ranks in one load/store team "
                f"in tp order, got rank {self._dev.lsa_rank} of {self._dev.lsa_size}"
            )
        # The kernels address region `name` of rank p at base + (p - rank) * stride + off[name].
        off = {x: self._arena.offset(x) for x in ("ids", "rows_ll", "rows", "done")}
        base = self._arena.local_ptr("ids") - off["ids"]
        assert all(self._arena.local_ptr(x) == base + o for x, o in off.items()), off

        def local(name: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
            return from_gpu_ptr(self._arena.local_ptr(name), shape, dtype)

        self._ll_rows = local("rows_ll", (ll_rows * n_cols * dim // 2,), torch.int64)
        self._rows = local("rows", (max_rows * n_cols, dim), torch.bfloat16)
        self._done = local("done", (kernels.MAX_WORLD * kernels.PLAIN_PROGRAMS,), torch.int64)
        self._out = torch.empty(ll_rows * n_cols, dim, dtype=torch.bfloat16, device="cuda")
        self._ctrl = torch.zeros(kernels.CTRL_WORDS, dtype=torch.int64, device="cuda")
        self._ctrl[kernels.SEQ] = 1
        self._addr = dict(
            ctrl=self._ctrl,
            base=base,
            stride=self._dev.per_rank_size,
            ids_off=off["ids"],
            me=rank,
            k=self.cols_per_rank,
            n_cols=n_cols,
            max_rows=max_rows,
        )
        self._off = off
        self._arena.zero()
        torch.cuda.synchronize()
        self._comm.barrier()
        logger.info(
            "engram peer exchange: rank %d of %d, %d rows a rank, window %.0f MiB",
            rank,
            world,
            max_rows,
            self._arena.total_bytes / 2**20,
        )

    def lookup(
        self,
        indices: torch.Tensor,
        sizes: list[int],
        table: tuple,
    ) -> torch.Tensor:
        """indices [n, n_cols] int64 ids of this rank's tokens (n <= sizes[rank]);
        `table` is (weight_ptr, scale_ptr, row_lo, row_hi, dim, block_size, mxfp4)
        of this rank's shard. Returns [n, n_cols, dim] bf16, valid until the next
        lookup."""
        kernels, addr = self._kernels, self._addr
        n, mine = indices.shape[0], sizes[self.rank]
        assert n <= mine and max(sizes) <= self.max_rows, (n, sizes, self.max_rows)
        assert indices.dtype == torch.int64 and indices.is_contiguous()
        kernels.publish(idx=indices, n=n, mine=mine, world=self.world, **addr)
        if max(sizes) <= self.ll_max_rows:
            kernels.gather(
                table=table,
                sizes=sizes,
                rows_off=self._off["rows_ll"],
                max_spins=self._max_spins,
                **addr,
            )
            out = self._out[: n * self.n_cols]
            kernels.unpack(
                ll=self._ll_rows,
                out=out,
                ctrl=self._ctrl,
                words=out.numel() // 2,
                max_spins=self._max_spins,
            )
        else:
            kernels.gather_plain(
                table=table,
                sizes=sizes,
                rows_off=self._off["rows"],
                done_off=self._off["done"],
                max_spins=self._max_spins,
                **addr,
            )
            kernels.wait(
                ctrl=self._ctrl,
                done=self._done,
                size=mine,
                world=self.world,
                k=self.cols_per_rank,
                max_spins=self._max_spins,
            )
            out = self._rows[: n * self.n_cols]
        self._lookups += 1
        if (
            self._lookups % _CHECK_EVERY == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.check()
        return out.view(n, self.n_cols, self.dim)

    def check(self) -> None:
        """Raise if a wait of this rank has given up. Syncs the device."""
        failed = int(self._ctrl[self._kernels.ERR].item())
        if failed:
            raise RuntimeError(
                f"engram peer exchange: rank {self.rank} gave up waiting in exchange "
                f"{failed} (state {self._ctrl.tolist()}); a rank left the exchange"
            )


_exchange: Optional[EngramPeerExchange] = None


def get_peer_exchange(**kwargs) -> EngramPeerExchange:
    """The process's exchange, created on the first call (collective)."""
    global _exchange
    if _exchange is None:
        _exchange = EngramPeerExchange(**kwargs)
    return _exchange
