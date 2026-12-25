# TP8 local score: four BF16 heads, FP32 accumulators.
import triton
import triton.language as tl


@triton.jit
def _score(Q, K, W, S, m, n, scale, M: tl.constexpr, N: tl.constexpr):
    r = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.program_id(1) * N + tl.arange(0, N)
    d = tl.arange(0, 128)
    k = tl.load(K + 128*c[None, :] + d[:, None], c[None, :] < n, 0.)
    s = tl.full((M, N), 0., tl.float32)
    for h in tl.static_range(4):
        q = tl.load(Q + (r[:, None]*4+h)*128 + d[None, :], r[:, None] < m, 0.)
        w = tl.load(W + r*4+h, r < m, 0.)
        v = tl.dot(q, k)
        s = s + tl.maximum(v, 0.) * w[:, None]
    tl.store(S + r[:, None]*n + c[None, :], s*scale, (r[:, None]<m) & (c[None, :]<n))


def score(q, k, w, s, scale, M=32, N=128):
    m, n = s.shape
    # Match per-head PyTorch addcmul rounding before TP reduction.
    _score[(triton.cdiv(m, M), triton.cdiv(n, N))](q, k, w, s, m, n, scale, M, N, enable_fp_fusion=False)
