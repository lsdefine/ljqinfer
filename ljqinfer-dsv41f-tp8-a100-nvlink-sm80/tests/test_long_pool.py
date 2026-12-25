from types import SimpleNamespace

import pytest
import torch

from model.paging import PAGE_TOKENS, PageTable
from strategy.limits import HEADROOM, MAX_BATCH, MAX_SEQ, MAX_TOTAL_TOKENS, POOL_TOKENS


def test_borrow_and_release():
    from strategy.decode_worker import page_cost
    pt = PageTable(MAX_BATCH, MAX_SEQ, POOL_TOKENS // PAGE_TOKENS)
    assert pt.row_cap == MAX_TOTAL_TOKENS + HEADROOM == 1 << 20
    job = SimpleNamespace(tokens=range(MAX_TOTAL_TOKENS - 16), max_new=16)
    assert page_cost(job, PAGE_TOKENS) * 4 == pt.n_pages
    for slot in range(4):
        pt.ensure(slot, MAX_SEQ)
    with pytest.raises(MemoryError):
        pt.ensure(4, 1)
    pt.release(1)
    pt.ensure(4, MAX_SEQ)
    job.tokens = range(PAGE_TOKENS - HEADROOM - 16)
    assert page_cost(job, PAGE_TOKENS) == 1
    job.max_new += 1
    assert page_cost(job, PAGE_TOKENS) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('ratio', [1, 2])
def test_paged_prefill_matches_flat(ratio):
    from ops.prefill.sparse_workspace import Workspace
    torch.manual_seed(83)
    t, h, dim, start = 47, 8, 512, 195
    def bf(*shape):
        return torch.randn(shape, device='cuda', dtype=torch.bfloat16)
    q, history, kv = bf(t, h, dim), bf(127, dim), bf(t, dim)
    table = torch.tensor([2, 0, 4, 1], device='cuda')
    pages = bf(5, 64 // ratio, dim)
    count = (start + t) // ratio
    flat = pages[table].view(-1, dim)[:count]
    selected = torch.randint(-3, count + 3, (t, 512), device='cuda')
    pos = torch.arange(start, start+t, device='cuda')
    args = dict(start=start, local_start=start-127, sink=bf(h).float(),
                scale=dim**-.5, ratio=ratio)
    ws = Workspace(t, h, dim, 'cuda', 512, global_capacity=512)
    ref = ws(q, history, kv, flat, selected, pos, **args).clone()
    actual = ws(q, history, kv, pages, selected, pos, table=table, **args)
    assert torch.equal(actual, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('tail', [1, 7, 8, 9, 13, 15])
def test_index_shards_with_short_tail(tail):
    from ops.prefill.attention import select
    torch.manual_seed(74)
    t = 32 + tail
    args = (torch.randn(t, 4, 128, device='cuda'), torch.randn(t, 4, device='cuda'),
            torch.randn(102, 128, device='cuda'), torch.arange(60, 60+t, device='cuda'), 1, 16)
    ref = select(*args, query_tile=16, key_tile=64)

    class Partition:
        world = 8
        def __init__(self, rank):
            self.rank = rank
            self.calls = 0

        def scatter_sum(self, scores, out):
            out.copy_(scores.chunk(self.world)[self.rank])

        def gather_rows(self, ids, result):
            result.chunk(self.world)[self.rank].copy_(ids)
            self.calls += 1

        def __call__(self, scores):
            raise AssertionError('unexpected all-reduce')

    for rank in range(8):
        group = Partition(rank)
        got = select(*args, reduce_scores=group, query_tile=16, key_tile=64)
        assert group.calls == 3
        for a, b in zip(got.split(16), ref.split(16)):
            width = (len(a) + 7) // 8
            owned = slice(rank*width, (rank+1)*width)
            assert torch.equal(a[owned], b[owned])


def test_pool_fifo(monkeypatch):
    import queue
    from strategy import decode_worker as worker

    monkeypatch.setattr(worker, 'BOARD_GRACE_S', 0)
    jobs = queue.Queue()
    out = SimpleNamespace(put=lambda msg: None, cancel_handle=SimpleNamespace(flag=None))
    for i in range(6):
        n = MAX_TOTAL_TOKENS - 16 if i < 5 else 1
        jobs.put(SimpleNamespace(tokens=range(n), max_new=16, out=out, temperature=i,
                                 image_payload=None, submitted_at=0))
    batches = []

    class Finished(Exception):
        pass

    def admit(tokens, limit, **kw):
        return worker.Lane(kw['temperature'], None, -1, limit, prompt=len(tokens))

    def roll(lanes):
        batches.append([lane.rid for lane in lanes])
        for lane in lanes:
            lane.done = True

    def dismiss(lane):
        if lane.rid == 5:
            raise Finished

    pt = PageTable(MAX_BATCH, MAX_SEQ, POOL_TOKENS // PAGE_TOKENS)
    eng = SimpleNamespace(past=SimpleNamespace(pt=pt), admit=admit, roll=roll, dismiss=dismiss)
    with pytest.raises(Finished):
        worker.drive(eng, jobs, MAX_BATCH)
    assert batches == [[0, 1, 2, 3], [4, 5]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('rows,width', [(37, 203), (384, 6144)])
def test_four_head_score(rows, width):
    from ops.prefill.index_four import score
    from ops.prefill.quant import fp4_roundtrip
    from ops.prefill.attention import select
    torch.manual_seed(91)

    def q4(*shape):
        x = torch.randn(*shape, 128, device='cuda', dtype=torch.bfloat16)
        return fp4_roundtrip(x, block=32, e4m3_scale=False)

    q, k = q4(rows, 4), q4(width)
    w = torch.randn(rows, 4, device='cuda')
    ref = torch.zeros(rows, width, device='cuda')
    for h in range(4):
        ref.addcmul_((q[:, h].float() @ k.float().T).relu_(), w[:, h:h+1])
    out = torch.empty_like(ref)
    score(q, k, w, out, 1/64)
    assert torch.equal(out, ref/64)
    pos = torch.arange(width-rows, width, device='cuda')
    args = (pos, 1, 32)
    assert torch.equal(select(q, w, k, *args), select(q.float(), w, k.float(), *args))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_quant_before_route():
    from ops.prefill.moe_workspace import modules
    chain = modules()[0]
    torch.manual_seed(834)
    x = torch.randn(257, 4096, device='cuda', dtype=torch.bfloat16)
    indices = torch.arange(len(x), device=x.device)
    routes = indices.repeat(6)[torch.randperm(len(x)*6, device=x.device)]
    ref = x.new_empty(len(routes), x.size(1))
    chain.gather_quant(x, routes, ref)
    quant = torch.empty_like(x)
    chain.gather_quant(x, indices, quant)
    assert torch.equal(ref, quant.index_select(0, routes))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
def test_ordered_radix_matches_generic():
    from ops.prefill.index_merge import extension
    merge = extension().merge
    pos = torch.tensor([0, 511, 4101, 9000], device='cuda')
    best = torch.full((4, 2048), -torch.inf, device='cuda')
    ids = torch.full_like(best, -1, dtype=torch.long)
    values = best.new_tensor([0., -0., 1., 2., torch.inf, -torch.inf, torch.nan])
    for begin, width in [(0, 4096), (4096, 4096), (8192, 17)]:
        scores = values.repeat(4, width // 7 + 1)[:, :width].contiguous()
        def run(fast):
            return merge(best, ids, scores, ids, pos, begin, 8209, 1, True, width == 17,
                         torch.empty_like(best), torch.empty_like(ids), fast)
        s, i = run(False)
        best, ids = run(True)
        assert torch.equal(s.view(torch.int32), best.view(torch.int32))
        assert torch.equal(i, ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('shape', [(11, 2, 13, 160), (11, 27, 144)])
def test_moe_bank_unpack_matches_scalar_and_skips_empty(shape):
    from ops.prefill.moe_workspace import modules
    op = modules()[1]
    w = torch.randint(-128, 128, shape, dtype=torch.int8, device='cuda')
    s = torch.randint(0, 256, (*shape[:-1], shape[-1]//16), dtype=torch.uint8, device='cuda')
    lut = torch.randn(4096, device='cuda', dtype=torch.bfloat16)
    ref = lut.new_empty((len(w), w[0].numel() // shape[-1], shape[-1]*2))
    op.unpack(list(w), list(s), lut, ref)
    counts = torch.arange(len(w), device='cuda') % 3
    out = torch.full_like(ref, 42)
    op.unpack_bank(w, s, lut, counts, out)
    ref[counts == 0] = 42
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
    counts.fill_(1)
    op.unpack_bank(w, s, lut, counts, out)
    op.unpack(list(w), list(s), lut, ref)
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('heads', [3, 8])
def test_sparse_pipeline_skips_empty_tiles(heads):
    from ops.prefill.sparse_attn import extension
    # Zero logits and a zero sink make the exact reference sum(V)/(count+1).
    # Interleave empty tiles with valid ones across both buffer parities.
    t, k, dim = 9, 640, 512
    q = torch.zeros((t, heads, dim), device='cuda', dtype=torch.bfloat16)
    bank = torch.randint(-4, 5, (128, dim), device='cuda').bfloat16()
    pages = torch.randint(-4, 5, (5, 64, dim), device='cuda').bfloat16()
    table = torch.tensor([4, 2, 0, 3, 1], device='cuda')
    ix = torch.randint(0, 320, (t, k), device='cuda')
    ix[:, :128] %= 128
    bad = torch.rand((t, k), device='cuda') < .3
    bad[0] = True
    bad[1, :512] = True
    bad[2, 32:128] = True
    bad[3, 160:192] = True
    bad[4, 192:] = True
    values = torch.cat((bank[ix[:, :128]], pages[table].flatten(0, 1)[ix[:, 128:]]), 1)
    values[bad] = 0
    ref = values.float().sum(1) * (1 + (~bad).sum(1, keepdim=True)).float().reciprocal()
    ix[bad] = -1
    out = torch.empty_like(q)
    extension().sparse_attn_paged(q, bank, ix, bad, torch.zeros(heads, device='cuda'),
                                  out, 0.125, pages, table, 128)
    torch.testing.assert_close(out.float(), ref[:, None].expand_as(out), rtol=.005, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_long_top512_cutoff_ties():
    from ops.prefill.index_rows import top512
    s = torch.zeros(6, 32771, device='cuda')
    s[0, :].fill_(-torch.inf)
    s[1, 71:].fill_(-torch.inf)
    s[2, :9000].fill_(-1)
    s[2, 30000:].fill_(1)
    s[3, 27001::13] = 1
    s[4, 100:612] = 2
    s[5, 32700:] = torch.arange(71, device=s.device)
    v, i = s.sort(dim=1, descending=True, stable=True)
    assert torch.equal(top512(s), i[:, :512].masked_fill(~v[:, :512].isfinite(), -1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_long_scores_with_causal_tail():
    from ops.prefill.index_rows import _score
    torch.manual_seed(861)
    m, n = 37, 1027
    q = torch.randn(m, 32, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(n, 128, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(m, 32, device='cuda')
    pos = torch.arange(2*n-m, 2*n, device='cuda')
    pos[0] = 0
    out = torch.empty(m, n, device='cuda')
    _score[(2, 9)](q, k, w, pos, out, m, n, 2, 32, 128,
                   num_warps=4, num_stages=2, enable_fp_fusion=False)
    dot = (q.float() @ k.float().T).relu_()
    ref = (dot * w.unsqueeze(-1)).sum(1) / 64
    ref.masked_fill_(torch.arange(n, device='cuda') >= (pos[:, None]+1)//2, -torch.inf)
    torch.testing.assert_close(out, ref, rtol=2e-5, atol=3e-6)
