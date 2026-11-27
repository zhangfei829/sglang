"""Engram lookup across DP-attention ranks without a collective.

With per-rank table shards every rank owns `cols_per_rank` hash columns, and under
DP attention every rank has its own tokens. The collective path gathers all ranks'
ids, lets every rank look up its columns of every token into a zero-filled global
buffer, and reduce-scatters it: two library collectives a layer, and 3/4 of the
bytes are zeros.

Here the ranks exchange through one MORI cco symmetric window instead. A rank
publishes its ids in its own slot; every rank reads them there, gathers its own
columns of those tokens, and stores the rows straight into the token owner's slot;
the owner waits until all ranks have done so. The gather is the unchanged kernel
(`engram_gather_scatter`) running on mapped peer memory, so the rows are the bytes
the collective path returns.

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
        self._dst: dict[int, torch.Tensor] = {}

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

        self._ids = [
            region("ids", p, (max_rows * n_cols,), id_dtype) for p in range(world)
        ]
        self._rows = [
            region("rows", p, (max_rows * n_cols, dim), torch.bfloat16)
            for p in range(world)
        ]
        self._ctrl = region("ctrl", me, (kernels.CTRL_WORDS,), torch.int64)
        self._ctrl_off = self._arena.offset("ctrl")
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

    def _dst_rows(self, tokens: int) -> torch.Tensor:
        """Row of a token owner's buffer for entry (token, own column j) of this
        rank's gather: token * n_cols + rank * cols_per_rank + j."""
        dst = self._dst.get(tokens)
        if dst is None:
            k = self.cols_per_rank
            dst = (
                torch.arange(tokens, device="cuda", dtype=torch.int32)[:, None]
                * self.n_cols
                + self.rank * k
                + torch.arange(k, device="cuda", dtype=torch.int32)
            ).reshape(-1)
            self._dst[tokens] = dst
        return dst

    def lookup(
        self,
        indices: torch.Tensor,
        sizes: list[int],
        gather: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    ) -> torch.Tensor:
        """indices [n, n_cols] ids of this rank's tokens (n <= sizes[rank]);
        `gather(ids, dst, out)` writes this rank's row `ids[i]` to row `dst[i]` of
        `out`. Returns [n, n_cols, dim] bf16, valid until the next lookup."""
        kernels, world, k = self._kernels, self.world, self.cols_per_rank
        me, n = self.rank, indices.shape[0]
        mine = sizes[me]
        assert n <= mine and max(sizes) <= self.max_rows, (n, sizes, self.max_rows)
        if mine:
            # Grouped by owner: [owner][token][its k columns], each block contiguous.
            slot = self._ids[me][: mine * self.n_cols].view(world, mine, k)
            slot[:, :n].copy_(indices.view(n, world, k).transpose(0, 1))
            if n < mine:
                # Padded tokens: any valid id; their rows are never read.
                slot[:, n:].zero_()
        handles = (self._arena.handle, self._dev.ptr, self._ctrl_off)
        kernels.announce(*handles, word=kernels.IDS_SEQ, bump=True, world=world)
        kernels.wait(self._ctrl, self._max_spins, word=kernels.IDS_SEQ, world=world)
        for owner in range(world):
            tokens = sizes[owner]
            if tokens:
                first = me * tokens * k
                gather(
                    self._ids[owner][first : first + tokens * k],
                    self._dst_rows(tokens),
                    self._rows[owner],
                )
        kernels.announce(*handles, word=kernels.DONE_SEQ, bump=False, world=world)
        kernels.wait(self._ctrl, self._max_spins, word=kernels.DONE_SEQ, world=world)
        self._lookups += 1
        if (
            self._lookups % _CHECK_EVERY == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.check()
        return self._rows[me][: n * self.n_cols].view(n, self.n_cols, self.dim)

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
