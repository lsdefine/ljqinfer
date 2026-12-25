"""C588: verify pack layout, row scales and lifetime across decode plans."""
import weakref
import torch
from ops.decode.c588_fp8_dense import FP8Dense


def check(k):
    m, n = 17, 5120
    kp = (k + 63) & ~63
    x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
    x[0].zero_()
    x[1, -1] = -65536
    w = torch.randn(n, k, dtype=x.dtype, device=x.device) * .03

    def plan():
        xp = torch.empty(kp // 32, 2, 64, 8, device=x.device, dtype=torch.float16)
        xs = torch.empty(m, device=x.device)
        out = torch.empty(m, n, device=x.device)
        part = torch.empty(8, 32, n, device=x.device)
        return FP8Dense(xp.view(torch.uint8), xs, w, out, part, src_bf16=x)

    a, b = plan(), plan()
    packed = weakref.ref(a._packed)
    assert b._packed is packed()
    y = a().cpu()
    scale = (x.float().cpu().abs().amax(1) / 32768).clamp_min(1)
    assert torch.equal(a.xs.cpu(), scale)
    ref = torch.zeros(32, kp)
    ref[:m, :k] = x.float().cpu() / scale[:, None]
    ref = ref.view(2, 16, kp // 32, 2, 4, 4).permute(2, 0, 4, 1, 3, 5)
    assert torch.equal(a.xp.cpu().view(torch.float16), ref.reshape(kp // 32, 2, 64, 8).half())
    a.close()
    a.close()
    assert packed() is not None and torch.isfinite(y).all()
    assert torch.equal(b().cpu(), y)
    b.close()
    assert packed() is None


if __name__ == '__main__':
    torch.manual_seed(812)
    for width in (144, 496, 512, 528, 1280, 4096, 5120):
        check(width)
    print('FP8Dense pack and lifetime PASS')
