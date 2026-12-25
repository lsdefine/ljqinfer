"""Contiguous token ownership. Only local projections and collectives see slack.

Live rows form a prefix. Never pass transport padding to KV, carry or experts.
"""


def width(live, world):
    return (live + world - 1) // world


def local_rows(x, comm):
    size = width(len(x), comm.world)
    lo = comm.rank * size
    part = x[lo:lo + size]
    if len(part) == size:
        return part
    padded = x.new_zeros((size, *x.shape[1:]))
    padded[:len(part)].copy_(part)
    return padded


def gather(local, comm, live):
    out = local.new_empty((len(local) * comm.world, *local.shape[1:]))
    return comm.logits(local.contiguous(), out=out)[:live]


def scatter(x, comm):
    # Convert and pad in one copy. Aligned FP32 inputs go directly to MCCL.
    size = width(len(x), comm.world)
    end = size * comm.world
    if end != len(x):
        import torch
        buf = x.new_empty((end, x.size(1)), dtype=torch.float32)
        buf[:len(x)].copy_(x)
        buf[len(x):].zero_()
        x = buf
    x = x.float()
    return comm.scatter(x, out=x.new_empty((size, x.size(1))))


def stripes(x, cap, world):
    """Tile across owners. Keep all slack in the last owner's final stripe.

    Keep at least 256 live rows even after removing slack, borrowing
    columns from the penultimate tile rather than routing a tiny tail.
    """
    size = width(len(x), world)
    limit = cap // world
    minimum = width(256 + world - 1, world)
    if limit < 2 * minimum or size < minimum:
        raise ValueError('invalid encoder stripe geometry')
    slack = world * size - len(x)
    if slack:
        from torch.nn.functional import pad
        x = pad(x, (0, 0, 0, slack))
    owners = x.view(world, size, -1)
    while size > limit:
        cols = min(limit, size - minimum)
        yield owners[:, :cols].contiguous().flatten(0, 1)
        owners = owners[:, cols:]
        size -= cols
    yield owners.contiguous().flatten(0, 1)[:world * size - slack]
