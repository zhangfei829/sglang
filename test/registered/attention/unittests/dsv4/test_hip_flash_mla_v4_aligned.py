"""KVLayout.V4_ALIGNED, the 640 B KV record of aiter's gfx1250 TDM sparse decode kernel.

Guards: both V4 KV writers store the same nope bytes, scales and rope in the aligned
record as in the V4 trailer layout (scales twice, pad untouched); the aiter_sparse
entry over aligned pools matches a torch reference for decode and prefill batch
sizes, with -1 padded lists, and replays bit-exactly from a CUDA graph.
"""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.mem_cache.deepseek_v4_memory_pool import resolve_compressed_kv_layout
from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

V4, AL = KVLayout.V4, KVLayout.V4_ALIGNED
D = 512
SCALE = D**-0.5
SWA_PAGE, SWA_TOKENS = 256, 8192
EXTRA_PAGE, EXTRA_TOKENS = 128, 16384


def _pool(layout, page, tokens):
    return torch.zeros(
        tokens // page, layout.page_bytes(page), dtype=torch.uint8, device="cuda"
    )


def _split(cache, layout, page):
    """(nope u8 [n, 448], scales u8 [n, 7], rope bf16 [n, 64]) of every slot."""
    pages = cache.shape[0]
    if layout is V4:
        data = cache[:, : page * 576].reshape(pages * page, 576)
        scales = cache[:, page * 576 : page * 584].reshape(pages * page, 8)[:, :7]
        return data[:, :448], scales, data[:, 448:].contiguous().view(torch.bfloat16)
    rec = cache.reshape(pages * page, 640)
    return (
        rec[:, :448],
        rec[:, 448:462:2],
        rec[:, 512:].contiguous().view(torch.bfloat16),
    )


def _dequant(cache, page):
    nope, scales, rope = _split(cache, AL, page)
    s = torch.exp2(scales.float() - 127.0).repeat_interleave(64, dim=1)
    nope = nope.contiguous().view(torch.float8_e4m3fn).float() * s
    return torch.cat([nope, rope.float()], dim=1)


def _as_kv_cache(cache, page):
    """[pages, page, 1, 640], the k_cache shape of the attention entry."""
    return cache.view(cache.shape[0], page, 1, AL.bytes_per_token)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _reference(q, sink, sets, chunk=256):
    """q [T, H, D] fp32; sets of (rows [n, D], indices [T, k] with -1 skipped)."""
    out = torch.empty_like(q)
    for t0 in range(0, q.shape[0], chunk):
        t1 = min(t0 + chunk, q.shape[0])
        keys, valid = [], []
        for rows, idx in sets:
            keys.append(rows[idx[t0:t1].clamp(min=0).long()])
            valid.append(idx[t0:t1] >= 0)
        k, ok = torch.cat(keys, dim=1), torch.cat(valid, dim=1)
        s = torch.einsum("thd,tkd->thk", q[t0:t1], k) * SCALE
        s = s.masked_fill(~ok[:, None, :], float("-inf"))
        m = torch.maximum(s.amax(dim=-1, keepdim=True), sink[None, :, None])
        p = torch.exp(s - m)
        denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink[None, :, None] - m)
        out[t0:t1] = torch.einsum("thk,tkd->thd", p / denom, k)
    return out


class TestV4AlignedLayout(CustomTestCase):
    def test_record_geometry(self):
        self.assertEqual(AL.bytes_per_token, 640)
        self.assertIs(AL.encoding, V4)
        self.assertEqual(AL.page_bytes(256), 256 * 640)
        self.assertEqual(AL.row_addressing(128), (640, 448, 640))

    def test_compressed_caches_follow_the_main_layout(self):
        for ratio in (1, 2, 4, 128):
            self.assertIs(resolve_compressed_kv_layout(AL, ratio), AL)


@unittest.skipUnless(is_gfx1250_supported(), "the aligned record is read on gfx1250")
class TestV4AlignedWriters(CustomTestCase):
    def _assert_same_tokens(self, v4_cache, aligned_cache, page):
        rec = aligned_cache.reshape(-1, 640)
        self.assertTrue(torch.equal(rec[:, 448:462:2], rec[:, 449:462:2]))
        self.assertFalse(rec[:, 462:512].any(), "pad bytes written")
        for a, b in zip(_split(v4_cache, V4, page), _split(aligned_cache, AL, page)):
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    def test_window_writer(self):
        from sglang.kernels.ops.attention.dsv4.norm_rope import (
            fused_k_norm_rope_flashmla,
        )

        torch.manual_seed(0)
        kv = (torch.randn(SWA_TOKENS, D, device="cuda") * 0.7).to(torch.bfloat16)
        weight = (1.0 + 0.1 * torch.randn(D, device="cuda")).to(torch.bfloat16)
        angle = torch.rand(SWA_TOKENS, 32, device="cuda") * 6.28
        freqs = torch.polar(torch.ones_like(angle), angle)
        pos = torch.arange(SWA_TOKENS, device="cuda", dtype=torch.int64)
        loc = torch.randperm(SWA_TOKENS, device="cuda").to(torch.int32)
        loc[::97] = -1  # a token without a slot is skipped
        pools = {}
        for layout in (V4, AL):
            pools[layout] = _pool(layout, SWA_PAGE, SWA_TOKENS)
            fused_k_norm_rope_flashmla(
                kv, weight, 1e-6, freqs, pos, loc, pools[layout], SWA_PAGE, layout
            )
        self.assertTrue(pools[AL].any())
        self._assert_same_tokens(pools[V4], pools[AL], SWA_PAGE)

    def test_store_writer(self):
        from sglang.kernels.ops.kvcache.triton_store_cache import (
            triton_fused_store_flashmla,
        )

        torch.manual_seed(1)
        latent = (torch.randn(EXTRA_TOKENS, D, device="cuda") * 0.4).to(torch.bfloat16)
        loc = torch.randperm(EXTRA_TOKENS, device="cuda").to(torch.int32)
        pools = {}
        for layout in (V4, AL):
            pools[layout] = _pool(layout, EXTRA_PAGE, EXTRA_TOKENS)
            triton_fused_store_flashmla(
                latent, pools[layout], loc, EXTRA_PAGE, layout=layout
            )
        self._assert_same_tokens(pools[V4], pools[AL], EXTRA_PAGE)
        back = _dequant(pools[AL], EXTRA_PAGE)[loc.long()]
        self.assertLess(_rel(back, latent), 3e-2)


@unittest.skipUnless(is_gfx1250_supported(), "aiter's TDM decode kernel is gfx1250")
class TestV4AlignedDecode(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.kvcache.triton_store_cache import (
            triton_fused_store_flashmla,
        )

        torch.manual_seed(2)
        cls.caches, cls.rows = {}, {}
        for name, page, tokens in (
            ("swa", SWA_PAGE, SWA_TOKENS),
            ("extra", EXTRA_PAGE, EXTRA_TOKENS),
        ):
            latent = (torch.randn(tokens, D, device="cuda") * 0.5).to(torch.bfloat16)
            cache = _pool(AL, page, tokens)
            loc = torch.arange(tokens, device="cuda", dtype=torch.int32)
            triton_fused_store_flashmla(latent, cache, loc, page, layout=AL)
            cls.caches[name] = _as_kv_cache(cache, page)
            cls.rows[name] = _dequant(cache, page)

    def _case(self, tokens, heads, *, window=128, topk=512, pad=False, seed=0):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        q = torch.randn(tokens, 1, heads, D, device="cuda", generator=gen) * 0.125
        sink = torch.randn(heads, device="cuda", generator=gen) * 0.1
        swa_idx = torch.randint(
            0, SWA_TOKENS, (tokens, 1, window), device="cuda", generator=gen
        ).to(torch.int32)
        extra_idx = torch.randint(
            0, EXTRA_TOKENS, (tokens, 1, topk), device="cuda", generator=gen
        ).to(torch.int32)
        if pad:
            swa_idx[:, :, window * 3 // 4 :] = -1
            extra_idx[:, :, topk // 2 :] = -1
        return q.to(torch.bfloat16), sink, swa_idx, extra_idx

    def _attend(self, q, sink, swa_idx, extra_idx):
        from sglang.srt.layers.attention.hip_flash_mla import (
            flash_mla_with_kvcache_entrypoint,
        )

        return flash_mla_with_kvcache_entrypoint(
            backend="aiter_sparse",
            q=q,
            k_cache=self.caches["swa"],
            head_dim_v=D,
            block_table=None,
            cache_seqlens=None,
            tile_scheduler_metadata=None,
            softmax_scale=SCALE,
            is_fp8_kvcache=True,
            attn_sink=sink,
            indices=swa_idx,
            extra_k_cache=self.caches["extra"],
            extra_indices_in_kvcache=extra_idx,
        )[0]

    def _assert_matches_reference(self, tokens, heads, **kw):
        q, sink, swa_idx, extra_idx = self._case(tokens, heads, **kw)
        got = self._attend(q, sink, swa_idx, extra_idx)
        self.assertEqual(got.shape, q.shape)
        ref = _reference(
            q[:, 0].float(),
            sink,
            [
                (self.rows["swa"], swa_idx[:, 0]),
                (self.rows["extra"], extra_idx[:, 0]),
            ],
        )
        self.assertTrue(torch.isfinite(got).all())
        # The kernel quantizes Q to fp8 with per-64 ue8m0 scales, like a KV row.
        self.assertLess(_rel(got[:, 0], ref), 2e-2, f"T={tokens} H={heads} {kw}")

    def test_decode_batches(self):
        for tokens, heads in ((4, 16), (24, 16), (96, 64), (128, 64)):
            self._assert_matches_reference(tokens, heads)

    def test_padded_lists(self):
        self._assert_matches_reference(24, 16, pad=True)
        self._assert_matches_reference(96, 64, pad=True)

    def test_prefill_batches(self):
        self._assert_matches_reference(3000, 16)
        self._assert_matches_reference(4096, 64, pad=True)

    def test_graph_replay_matches_eager(self):
        q, sink, swa_idx, extra_idx = self._case(96, 64, seed=3)
        eager = self._attend(q, sink, swa_idx, extra_idx)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._attend(q, sink, swa_idx, extra_idx)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._attend(q, sink, swa_idx, extra_idx)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, eager))
        # A graph reads its inputs in place.
        q.copy_(self._case(96, 64, seed=4)[0])
        graph.replay()
        self.assertTrue(torch.equal(out, self._attend(q, sink, swa_idx, extra_idx)))


if __name__ == "__main__":
    unittest.main()
