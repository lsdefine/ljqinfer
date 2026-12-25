"""Verification of HP <-> standard INT4 FRACTAL_NZ layout and NZ Decode/Prefill GMM."""
import argparse
import sys
import time
from pathlib import Path
import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.routed_layout import hp_to_nz, hp_to_std_int8, pack_projection, routed_gmm_mode
from ops.decode.w4a8 import W4A8GroupedMatmul
from ops.prefill.w4a8 import linear as prefill_w4a8


def _unpack_one(raw_e):
    u = raw_e.view(torch.uint8)
    lo = (u & 15).to(torch.int16)
    hi = (u >> 4).to(torch.int16)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    w = torch.empty((raw_e.shape[0] * 2, raw_e.shape[1]), dtype=torch.float32)
    w[0::2] = lo.float()
    w[1::2] = hi.float()
    return w


def _ref_cpu(x_bf16, raw_int8, scale_f32, counts):
    x = x_bf16.float()
    out = torch.zeros((x.shape[0], scale_f32.shape[1]), dtype=torch.float32)
    off = 0
    for idx, c in enumerate(counts.tolist()):
        if c <= 0:
            continue
        w = _unpack_one(raw_int8[idx]) * scale_f32[idx].unsqueeze(1)
        out[off:off + c] = x[off:off + c] @ w.t()
        off += c
    return out


def _cos(a, b):
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(torch.dot(af, bf) / (af.norm() * bf.norm() + 1e-12))


def _fast_pack(raw, scale):
    # Matches model.routed_layout.pack_projection; verified on first 4 experts directly.
    e, half_n, k = raw.shape
    n, kp = half_n * 2, (k + 63) // 64 * 64
    u = raw.view(torch.uint8)
    nz = torch.zeros((e, kp // 64, n, 32), dtype=torch.uint8)
    blocks = k // 64
    if blocks:
        blk = u[:, :, :blocks * 64].reshape(e, half_n, blocks, 64)
        lo = (blk & 15).reshape(e, half_n, blocks, 32, 2)
        hi = (blk >> 4).reshape(e, half_n, blocks, 32, 2)
        nz[:, :blocks, 0::2, :] = (lo[..., 0] | (lo[..., 1] << 4)).permute(0, 2, 1, 3)
        nz[:, :blocks, 1::2, :] = (hi[..., 0] | (hi[..., 1] << 4)).permute(0, 2, 1, 3)
    rem = k % 64
    if rem:
        tail = torch.zeros((e, half_n, 64), dtype=torch.uint8)
        tail[:, :, :rem] = u[:, :, blocks * 64:]
        lo = (tail & 15).reshape(e, half_n, 32, 2)
        hi = (tail >> 4).reshape(e, half_n, 32, 2)
        nz[:, blocks, 0::2, :] = lo[..., 0] | (lo[..., 1] << 4)
        nz[:, blocks, 1::2, :] = hi[..., 0] | (hi[..., 1] << 4)
    lo_s = (u & 15).to(torch.int32)
    hi_s = (u >> 4).to(torch.int32)
    lo_s = torch.where(lo_s >= 8, lo_s - 16, lo_s).sum(dim=2)
    hi_s = torch.where(hi_s >= 8, hi_s - 16, hi_s).sum(dim=2)
    sums = torch.empty((e, n), dtype=torch.int64)
    sums[:, 0::2] = lo_s
    sums[:, 1::2] = hi_s
    bias = sums.float() * 8.0 * scale
    return nz.view(torch.int32).reshape(e, kp, n // 8).contiguous(), scale.contiguous(), bias


def test_shape(name, e, k, n, ms, device, compare_hp=False):
    t0 = time.time()
    torch.manual_seed(e + k + n)
    raw = torch.randint(-128, 128, (e, n // 2, k), dtype=torch.int8)
    scale_cpu = (torch.rand((e, n), dtype=torch.float32) * 0.04 + 0.01).contiguous()
    # 1. Cross-check pack_projection exact match on 4 experts
    hp4, ws4, b4 = pack_projection(raw[:4], scale_cpu[:4])
    hp_cpu, ws_cpu, bias_cpu = _fast_pack(raw, scale_cpu)
    assert torch.equal(hp_cpu[:4], hp4) and torch.equal(ws_cpu[:4], ws4) and torch.allclose(bias_cpu[:4], b4)

    # 2. CPU exact bitwise HP -> std int8 roundtrip
    kp = hp_cpu.shape[1]
    std_cpu = hp_to_std_int8(hp_cpu)
    expected = torch.zeros((e, kp, n // 2), dtype=torch.uint8)
    expected[:, :k, :] = raw.view(torch.uint8).transpose(1, 2).contiguous()
    assert torch.equal(std_cpu.view(torch.uint8), expected), f'{name}: hp_to_std_int8 mismatch'

    # 3. NPU in-place HP -> FRACTAL_NZ conversion (zero extra resident bytes)
    hp_npu = hp_cpu.to(device)
    slab = hp_npu.clone().view(torch.uint8).reshape(-1)
    slab_ptr = slab.data_ptr()
    nz_npu = hp_to_nz(slab.view(torch.int32).reshape(hp_cpu.shape), out=slab)
    assert nz_npu.data_ptr() == slab_ptr and nz_npu.shape == (e, kp, n // 2) and nz_npu.dtype == torch.int8

    scale_i64 = torch_npu.npu_trans_quant_param(ws_cpu.to(device).reshape(-1)).reshape(e, 1, n).contiguous()
    bias_npu = bias_cpu.to(device)

    for m in ms:
        x_cpu = (torch.randn((m, k), dtype=torch.float32) * 0.5).to(torch.bfloat16)
        counts_cpu = torch.zeros((e,), dtype=torch.int64)
        active = min(e, 16)
        for i in range(m):
            counts_cpu[(i * 7) % active] += 1
        ends_cpu = counts_cpu.cumsum(0)
        ref = _ref_cpu(x_cpu, raw, ws_cpu, counts_cpu)
        x_npu = x_cpu.to(device)
        counts_npu = counts_cpu.to(device)
        ends_npu = ends_cpu.to(device)

        outs = {}
        modes = [('nz', nz_npu)]
        if compare_hp:
            modes.append(('hp', hp_npu))
        for label, w_npu in modes:
            out_dec = torch.empty((m, n), dtype=torch.float16, device=device)
            q_buf = torch.zeros((m, kp), dtype=torch.int8, device=device)
            raw_q = torch.empty((m, k), dtype=torch.int8, device=device)
            ts_buf = torch.empty((m,), dtype=torch.float32, device=device)
            c_buf = torch.empty((e,), dtype=torch.int64, device=device)
            gmm = W4A8GroupedMatmul(
                x_npu, w_npu, scale_i64, bias_npu, ends_npu, out_dec,
                quantized=q_buf, counts=c_buf, raw_quantized=raw_q, token_scale=ts_buf,
            )
            ws_buf = torch.empty((max(gmm.workspace_bytes, 1),), dtype=torch.uint8, device=device)
            gmm(ws_buf)
            torch.npu.synchronize()
            gmm.close()
            cos_dec = _cos(out_dec.cpu(), ref)
            assert cos_dec > 0.9995, f'{name}(m={m}) decode {label} cos={cos_dec}'

            out_pre = prefill_w4a8(x_npu, w_npu, scale_i64, bias_npu, counts_npu)
            torch.npu.synchronize()
            cos_pre = _cos(out_pre.cpu(), ref)
            assert cos_pre > 0.9995, f'{name}(m={m}) prefill {label} cos={cos_pre}'
            outs[label] = (out_dec.cpu(), out_pre.cpu())

        if not compare_hp:
            print(f'[PASS] {name} M={m} nz decode={cos_dec:.6f} prefill={cos_pre:.6f}')
            continue
        cos_d = _cos(outs['hp'][0], outs['nz'][0])
        cos_p = _cos(outs['hp'][1], outs['nz'][1])
        assert cos_d > 0.99999 and cos_p > 0.99999
        print(f'[PASS] {name} (E={e},K={k},N={n},M={m}): '
              f'dec_hp={_cos(outs["hp"][0], ref):.6f} dec_nz={_cos(outs["nz"][0], ref):.6f} hp_vs_nz={cos_d:.7f} | '
              f'pre_hp={_cos(outs["hp"][1], ref):.6f} pre_nz={_cos(outs["nz"][1], ref):.6f} hp_vs_nz={cos_p:.7f} '
              f'({time.time()-t0:.1f}s)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='npu:0')
    ap.add_argument('--experts', type=int, default=384)
    ap.add_argument('--compare-hp', action='store_true', help='also run HP on compatible systems')
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.npu.set_device(device)
    print(f'routed_gmm_mode={routed_gmm_mode()} device={torch.npu.get_device_name(device)} experts={args.experts}')
    test_shape('W13', args.experts, 5120, 576, (48, 384), device, args.compare_hp)
    torch.npu.empty_cache()
    test_shape('W2', args.experts, 288, 5120, (48, 384), device, args.compare_hp)
    print('ALL REQUESTED ROUTED TESTS PASSED')


if __name__ == '__main__':
    main()
