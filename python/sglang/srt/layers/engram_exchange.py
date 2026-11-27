"""Engram lookup across DP-attention ranks without a collective.

With per-rank table shards every rank owns `cols_per_rank` hash columns, and under
DP attention every rank has its own tokens. The collective path gathers all ranks'
ids, lets every rank look up its columns of every token into a zero-filled global
buffer, and reduce-scatters it: two library collectives a layer, and 3/4 of the
bytes are zeros.

Here the ranks exchange through one MORI cco symmetric window instead, in three
launches (see `kernels/ops/embeddings/engram_exchange.py`): a rank pushes each
owner its ids of the owner's columns; every owner looks them up with the arithmetic
of `engram_gather` and stores the rows straight into the requester's slot; the
requester waits until all owners have done so. The rows are the bytes the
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
        id_dtype: torch.dtype,
        max_spins: int = _MAX_SPINS,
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
        id_bytes = torch.empty((), dtype=id_dtype).element_size()
        self._arena = SymmArena(
            self._comm,
            [
                ("ctrl", kernels.CTRL_WORDS * 8),
                ("ids", max_rows * n_cols * id_bytes),
                ("rows", max_rows * n_cols * dim * 2),
            ],
        )
        requirements = cco_raw.DevCommRequirements()
        requirements.gda_connection_type = cco_raw.GDA_CONNECTION_NONE
        self._dev = self._comm.create_dev_comm(requirements)
        if self._dev.lsa_size != world:
            raise RuntimeError(
                f"engram peer exchange needs all {world} ranks in one load/store "
                f"team, got {self._dev.lsa_size}"
            )
        # Rank p's copy of a region sits (p - me) strides from this rank's.
        stride, me = self._dev.per_rank_size, self._dev.lsa_rank

        def region(name: str, peer: int, shape: tuple, dtype: torch.dtype):
            ptr = self._arena.local_ptr(name) + (peer - me) * stride
            return from_gpu_ptr(ptr, shape, dtype)

        self._rows = [
            region("rows", p, (max_rows * n_cols, dim), torch.bfloat16)
            for p in range(world)
        ]
        self._ctrl = region("ctrl", me, (kernels.CTRL_WORDS,), torch.int64)
        if me != rank:
            raise RuntimeError(f"cco rank {me} is not tp rank {rank}")
        # The kernels address region `name` of rank p at base + (p - me) * stride + off[name].
        off = {name: self._arena.offset(name) for name in ("ctrl", "ids", "rows")}
        base = self._arena.local_ptr("ctrl") - off["ctrl"]
        assert all(self._arena.local_ptr(x) == base + o for x, o in off.items()), off
        self._rows_off = off["rows"]
        self._addr = dict(
            base=base,
            stride=stride,
            ids_off=off["ids"],
            ctrl_off=off["ctrl"],
            me=me,
            k=self.cols_per_rank,
            n_cols=n_cols,
            max_rows=max_rows,
        )
        self._arena.zero()
        self._ctrl[kernels.SEQ] = 1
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
        kernels.gather(
            table=table,
            sizes=sizes,
            rows_off=self._rows_off,
            max_spins=self._max_spins,
            **addr,
        )
        kernels.finish(self._ctrl, self._max_spins, self.world)
        self._lookups += 1
        if (
            self._lookups % _CHECK_EVERY == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.check()
        return self._rows[self.rank][: n * self.n_cols].view(n, self.n_cols, self.dim)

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
