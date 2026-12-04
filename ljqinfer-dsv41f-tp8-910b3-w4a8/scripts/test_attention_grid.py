# Verify ops/kernels/libattention.so executes all AIV lanes with zero skipped elements.
# Catches dav-c220-vec vs dav-c220 grid-expansion mismatches across CANN versions and chips.
import ctypes as C
from pathlib import Path
import torch
import torch_npu  # noqa: F401


def main():
    torch.npu.set_device(0)
    so = Path(__file__).resolve().parents[1] / "ops" / "kernels" / "libattention.so"
    lib = C.CDLL(str(so))
    P, I = C.c_void_p, C.c_int

    pa_init = lib.pa_init; pa_init.argtypes = [P, P, P, I, I]
    pa_fp8 = lib.pa_fp8_batch; pa_fp8.argtypes = [P, P, P, I, I]
    pa_freqs = lib.pa_freqs; pa_freqs.argtypes = [P, P, P, P, I, I, I]
    fused_topk = lib.fused_topk; fused_topk.argtypes = [P, P, P, I, I, I]

    torch.manual_seed(123)
    s1 = torch.full((4096,), 77.0, dtype=torch.float32, device="npu")
    i1 = torch.full((4096,), 77, dtype=torch.int32, device="npu")
    x2 = (torch.randn(131072, dtype=torch.float32, device="npu") * 0.5).to(torch.bfloat16)
    y2 = torch.full_like(x2, -77.0)
    table = torch.randn(2048, 64, 2, dtype=torch.float32, device="npu")
    pos = torch.arange(1024, dtype=torch.int64, device="npu")
    out3 = torch.full((1024, 64, 2), -77.0, dtype=torch.float32, device="npu")
    x4 = torch.randn(128, 512, dtype=torch.float32, device="npu")
    o4 = torch.full((128, 512), -77, dtype=torch.int64, device="npu")
    torch.npu.synchronize()

    st = torch.npu.current_stream().npu_stream
    pa_init(st, s1.data_ptr(), i1.data_ptr(), 4096, 20)
    pa_fp8(st, x2.data_ptr(), y2.data_ptr(), 131072, 20)
    pa_freqs(st, table.data_ptr(), pos.data_ptr(), out3.data_ptr(), 1024, 128, 20)
    fused_topk(st, x4.data_ptr(), o4.data_ptr(), 128, 512, 20)
    torch.npu.synchronize()

    assert torch.isneginf(s1).all(), f"pa_init skipped lanes: {(~torch.isneginf(s1)).sum().item()}/{s1.numel()}"
    assert (i1 == -1).all(), f"pa_init idx skipped lanes: {(i1 != -1).sum().item()}/{i1.numel()}"
    assert (y2 != -77.0).all(), f"pa_fp8_batch skipped lanes: {(y2 == -77.0).sum().item()}/{y2.numel()}"
    ref3 = table.index_select(0, pos)
    assert torch.equal(out3, ref3), f"pa_freqs mismatch: {(out3 != ref3).sum().item()}/{out3.numel()}"
    assert (o4 != -77).all(), f"fused_topk skipped rows: {(o4 == -77).sum().item()}/{o4.numel()}"
    ref4 = torch.argsort(x4.cpu(), dim=-1, descending=True)
    o4_cpu = o4.cpu()
    assert (o4_cpu[:, 0] == ref4[:, 0]).all(), "fused_topk top-1 mismatch"
    assert torch.equal(o4_cpu.sort(dim=-1).values, torch.arange(512).expand(128, 512)), "fused_topk invalid permutation"
    print("PASS: scripts/test_attention_grid.py (pa_init, pa_fp8_batch, pa_freqs, fused_topk — 0 skipped lanes)")


if __name__ == "__main__":
    main()
