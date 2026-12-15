"""Single-die MACA regression: exact output, hot reuse and repeated eviction across streams."""
import ctypes as C
import os


def main():
    rt = C.CDLL('libmcruntime.so')
    count, pci = C.c_int(), C.create_string_buffer(48)
    assert rt.mcGetDeviceCount(C.byref(count)) == 0 and count.value == 1
    assert rt.mcDeviceGetPCIBusId(pci, 48, 0) == 0
    assert pci.value.decode().lower() == os.environ['EXPECTED_PCI'].lower()
    import torch
    from ops.prefill import gemm
    assert torch.cuda.device_count() == 1
    assert torch.cuda.mem_get_info()[0] > 4 << 30
    streams = [torch.cuda.current_stream(), torch.cuda.Stream()]
    cap = gemm._MAX_PLANS
    assert 4 <= cap <= 256
    assert not gemm._plans
    x = torch.ones((4112, 128), device='cuda', dtype=torch.bfloat16)
    w = torch.ones((64, 128), device='cuda', dtype=torch.bfloat16)
    torch.cuda.synchronize()
    peak = 0
    samples = []
    try:
        for i in range(4096):
            with torch.cuda.stream(streams[i % 2]):
                if i == cap:
                    hot = next(iter(gemm._plans))
                    handle = gemm._plans[hot][0].value
                    gemm.linear(x[:hot[2]], w)
                    assert gemm._plans[hot][0].value == handle
                y = gemm.linear(x[:i+9], w)
                if i == cap:
                    assert hot in gemm._plans and len(gemm._plans) < cap
                peak = max(peak, len(gemm._plans))
                assert peak <= cap
                if i % 127 == 0 or i in (cap, 2039, 4087, 4095):
                    assert (y == 128).all().item(), i
            if (i+1) % 512 == 0:
                torch.cuda.synchronize()
                samples.append(torch.cuda.mem_get_info()[0] >> 20)
                print('shapes', i+1, 'plans', len(gemm._plans), 'free_MiB', samples[-1], flush=True)
        assert peak == cap
    finally:
        gemm.close_plans()
    assert not gemm._plans and not gemm._ws_cache
    assert (gemm.linear(x[:33], w) == 128).all().item()
    gemm.close_plans()
    print('PASS cache peak', peak, 'two streams, hot reuse, eviction, exact BF16 and reopen')


if __name__ == '__main__':
    main()
