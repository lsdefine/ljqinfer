"""C588 checkpoint layout for adjacent dies. Cold functions only; no runtime policy."""
WORLD = 16


def _pair(rank):
    if type(rank) is not int or not 0 <= rank < WORLD:
        raise ValueError("EPTP16 rank must be in [0,16)")
    return divmod(rank, 2)


def experts(rank, *, draft=False):
    _pair(rank)
    width = 8 if draft else 24
    return range(rank * width, (rank + 1) * width)


def output_weights(wo_a, wo_b, rank):
    """Each die owns four heads. Pair sums A partials and scatters 512 lanes.
    B contracts these lanes locally before the single full-world output sum.
    A is grouped in the released file: do not split it as a dense 8192-row GEMM.
    """
    group, half = _pair(rank)
    if tuple(wo_a.shape) != (8192, 4096) or tuple(wo_b.shape) != (5120, 8192):
        raise ValueError("unexpected released Wo geometry")
    return (wo_a.narrow(0, group*1024, 1024).narrow(1, half*2048, 2048).contiguous(),
            wo_b.narrow(1, rank*512, 512).contiguous())


def engram_columns(rank):
    """Three consecutive TP8 hash slots per pair; half of each 256-channel row.
    Each span covers four whole 32-channel quantization-scale groups.
    """
    pair, half = _pair(rank)
    return tuple(slice(slot*256 + half*128, slot*256 + (half+1)*128)
                 for slot in range(pair*3, pair*3+3))
