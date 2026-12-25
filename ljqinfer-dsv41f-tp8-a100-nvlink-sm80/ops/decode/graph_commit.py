"""Publish a verify window on device, before advancing any slot cursors."""
import triton
import triton.language as tl


@triton.jit
def _commit(SLOTS, POS, KEEP, TABLE, CK, IK, MAIN, INDEX, VALUES, SCORES, KV, SC,
            STRIDE: tl.constexpr, PAGE: tl.constexpr, WIDTH: tl.constexpr,
            R: tl.constexpr, PER: tl.constexpr, D: tl.constexpr, I: tl.constexpr,
            BLOCK: tl.constexpr):
    b, j = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOTS + b).to(tl.int64)
    start = tl.load(POS + slot).to(tl.int64)
    n = tl.load(KEEP + b).to(tl.int64)
    col = tl.arange(0, BLOCK)
    if R > 1:
        # More accepted rows than ring entries: only the newest write wins.
        if (j < n) & (j + 2 * R >= n):
            dst = slot * (2 * R) + (start + j) % (2 * R)
            src = b * WIDTH + j
            v = tl.load(VALUES + src * D + col, col < D, 0)
            s = tl.load(SCORES + src * D + col, col < D, 0)
            tl.store(KV + dst * D + col, v, col < D)
            tl.store(SC + dst * D + col, s, col < D)
    # A partially accepted group stays in the ring until the next round.
    if j < (start + n) // R - start // R:
        row = start // R + j
        page = tl.load(TABLE + slot * STRIDE + row // PAGE)
        if page >= 0:
            dst = page * PAGE + row % PAGE
            src = b * PER + j
            ck = tl.load(CK + src * D + col, col < D, 0)
            ik = tl.load(IK + src * I + col, col < I, 0)
            tl.store(MAIN + dst * D + col, ck, col < D)
            tl.store(INDEX + dst * I + col, ik, col < I)


def publish(source, slots, positions, keep, width, values, scores, ck, ik):
    """Capture one source layer. All request identity/length data stays live."""
    main, index = source.ckv_pool.data, source.index_pool.data
    table, r, b = source.pt.table, source.ratio, slots.numel()
    d, i = main.size(-1), index.size(-1)
    per = len(ck) // b
    assert per * r >= width and len(ck) == len(ik) == b * per
    assert ck.shape == (b * per, d) and ik.shape == (b * per, i)
    assert ck.dtype == main.dtype and ik.dtype == index.dtype
    assert all(x.is_contiguous() for x in (ck, ik, main, index, table))
    kv = sc = None
    if r > 1:
        kv, sc = source.kv_state, source.score_state
        assert values.shape == scores.shape == (b * width, d)
        assert kv.shape == sc.shape == (table.size(0), 2 * r, d)
        assert all(x.is_contiguous() for x in (values, scores, kv, sc))
    _commit[(b, width)](slots, positions, keep, table, ck, ik, main, index,
                        values, scores, kv, sc, table.size(1), main.size(1),
                        width, r, per, d, i, triton.next_power_of_2(max(d, i)))
