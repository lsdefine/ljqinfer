"""One fused dispatch in place of the decode index score/reduce/top-k chain.

The hand written chain scores the whole index bank on four local heads, sums
the partial scores across the eight ranks, then runs a top-k pass.  The vendor
indexer does selection in a single dispatch over the paged bank, so the chain
collapses to three cheap pieces: gather the four local query heads into the
full thirty two (six kilobytes on the wire, against the four hundred kilobyte
score reduction it replaces), point one block table at the bank, dispatch.

Two invariants shape the code.  The canonical bank is never mutated, yet the
6/ratio uncommitted index rows must take part in selection: the two bank
blocks that the new rows fall into are copied into a reserved scratch page and
the new rows are written there, so the operator sees an exact causal key
sequence of (start+6)//ratio rows while the bank stays untouched.  And the bank and the
pending rows are shared by every index layer, so the per-step preparation runs
once for the canonical source and the reindex layers only dispatch.

Selected ids come back in the convention decode attention already uses: an id
below start//ratio addresses a committed bank row; later ids address
pending row id-start//ratio.  No remapping, no post pass.
"""

from ops.limits import KERNEL_MAX_BATCH
import ctypes as C
from ops.queued import queued

import torch

_HCCL_BF16 = 11  # hccl_types.h, matches the FP32=4 constant used by the source


class VendorSelect:
    """Per-step preparation plus one dispatch with residue classes folded into batch.

    Owns its device buffers: they are allocated here, before capture, and
    their addresses stay fixed for the life of the object, which is what the
    bound operand set and the captured graph both require.
    """

    def __init__(self, *, bank, table, slots, start, pending, batch,
                 heads_local=4, world=8, dim=128, rows=6, block=128,
                 sparse_count=512, hccl_library=None, hccl_comm=0, device=None, ratio=1, scratch_pages=1):
        if ratio not in (1, 2):
            raise ValueError("selection compression ratio must be one or two")
        self.ratio = ratio
        rpp, width = bank.shape[1], bank.shape[2]
        if width != dim or rpp % block:
            raise ValueError('vendor selection needs block aligned pages of index rows')
        if not 0 < batch <= KERNEL_MAX_BATCH or rows != 6 or table.ndim != 2:
            raise ValueError(f'vendor selection needs B1..B{KERNEL_MAX_BATCH} with six query rows')
        # Caller excludes the trailing scratch pages from the live page allocator.
        if (type(scratch_pages) is not int or not 1 <= scratch_pages < bank.shape[0]
                or scratch_pages * (rpp // block) < 2 * batch
                or int(table.max().item()) >= bank.shape[0] - scratch_pages):
            raise ValueError('insufficient or overlapping reserved selector scratch pages')
        dev = device or bank.device
        self.bank, self.table, self.slots, self.start = bank, table, slots, start
        self.pending, self.batch, self.rows, self.block = pending, batch, rows, block
        self.world, self.heads_local, self.dim = world, heads_local, dim
        self.heads = heads_local * world
        self.flat = bank.view(-1, dim)
        self.key = bank.view(-1, block, 1, dim)
        self.bpp = rpp // block
        self.blocks_per_slot = table.shape[1] * self.bpp
        # Reserved pages are at the end; two scratch blocks per sequence.
        self.scratch = (bank.shape[0] - scratch_pages) * self.bpp
        self.total_blocks = bank.shape[0] * self.bpp
        self.bank_pages = bank.shape[0]
        self.block_table = torch.zeros(batch, self.blocks_per_slot,
                                       dtype=torch.int32, device=dev)
        self.seq_q = torch.full((batch,), rows, dtype=torch.int32, device=dev)
        self.seq_k = torch.zeros(batch, dtype=torch.int32, device=dev)
        self.query = torch.zeros(batch, rows, self.heads, dim,
                                 dtype=torch.bfloat16, device=dev)
        self.weight = torch.zeros(batch, rows, self.heads,
                                  dtype=torch.bfloat16, device=dev)
        self.gather_q = torch.zeros(world, batch * rows, heads_local, dim,
                                    dtype=torch.bfloat16, device=dev)
        self.gather_w = torch.zeros(world, batch * rows, heads_local,
                                    dtype=torch.bfloat16, device=dev)
        self.staging = torch.zeros(batch * 2 * block, dim,
                                   dtype=bank.dtype, device=dev)
        self.indices = torch.zeros(batch, rows, 1, sparse_count,
                                   dtype=torch.int32, device=dev)
        self.sparse_count = sparse_count
        self.device = dev
        self._lane = torch.arange(block, device=dev, dtype=torch.int64)
        self._row = torch.arange(rows // ratio, device=dev, dtype=torch.int64)
        self._page_lane = torch.arange(self.bpp, device=dev, dtype=torch.int64)
        self._scratch_pair = (self.scratch
                              + 2 * torch.arange(batch, device=dev, dtype=torch.int64))
        self._dst = ((self._scratch_pair[:, None] * block + self._lane[None, :])[:, None, :]
                     + torch.tensor([0, block], device=dev)[None, :, None]).reshape(-1)
        self.indexer = None
        if hccl_library is not None and hccl_comm:
            gather = hccl_library.HcclAllGather
            gather.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_int,
                               C.c_void_p, C.c_void_p]
            gather.restype = C.c_int
            self._gather = queued(gather, gather.argtypes, check_status=True)
            self._comm = C.c_void_p(hccl_comm)
        else:
            self._gather = self._comm = None

        from ops.decode.vendor_indexer import VendorIndexer
        # Fold query residue classes into batch: one causal staircase per class.
        n = rows // ratio
        if ratio == 1:
            self.pq, self.pw = self.query, self.weight
            self.pk, self.pt, self.pi = self.seq_k, self.block_table, self.indices
        else:
            self.pq = torch.zeros(batch * ratio, n, self.heads, dim,
                                  dtype=self.query.dtype, device=dev)
            self.pw = torch.zeros(batch * ratio, n, self.heads,
                                  dtype=self.weight.dtype, device=dev)
            self.pk = torch.zeros(batch * ratio, dtype=torch.int32, device=dev)
            self.pt = torch.zeros(batch * ratio, self.blocks_per_slot,
                                  dtype=torch.int32, device=dev)
            self.pi = torch.zeros(batch * ratio, n, 1, sparse_count,
                                  dtype=torch.int32, device=dev)
        self.sq = torch.full((batch * ratio,), n, dtype=torch.int32, device=dev)
        self.residues = torch.arange(ratio, dtype=torch.int64, device=dev)
        self.plan = VendorIndexer(self.pq, self.key, self.pw, self.sq,
                                  self.pk, self.pt, self.pi,
                                  sparse_count=self.sparse_count)

    def prepare(self):
        """Rebuild block table, scratch blocks and lengths for this step."""
        batch, block, bpp = self.batch, self.block, self.bpp
        # Inactive sequences carry slot -1 and a meaningless length; clamp so the
        # gathers stay in range. Their rows are never read back.
        slots = self.slots.clamp(min=0)
        pages = self.table.index_select(0, slots)                   # [B,M] int64
        # Unallocated table columns hold junk; the vendor kernel tiles over the
        # whole block table, so keep every entry inside the bank.
        pages = pages.clamp(0, self.bank_pages - 1)
        table = (pages[:, :, None] * bpp + self._page_lane[None, None, :])
        self.block_table.copy_(table.reshape(batch, -1))
        # Table columns and scratch addresses use compressed-row coordinates.
        start = torch.div(self.start, self.ratio, rounding_mode='floor')
        self.seq_k.copy_(start + self.rows // self.ratio)
        first = torch.div(start, block, rounding_mode='floor').clamp_(0, self.blocks_per_slot - 1)
        second = torch.clamp(first + 1, max=self.blocks_per_slot - 1)
        pair = torch.stack((first, second), dim=1)                   # [B,2]
        # A block past the committed rows may sit in a page the slot never
        # got; its table entry is unset, so clamp before reading the bank.
        phys = self.block_table.gather(1, pair).long().clamp_(0, self.total_blocks - 1)
        if batch == 16:
            # Reserved scratch blocks for this batch are consecutive.
            dst = self.flat.narrow(0, self.scratch * block, batch * 2 * block)
            torch.index_select(self.flat.view(-1, block * self.dim), 0, phys.reshape(-1),
                               out=self.staging.view(-1, block * self.dim))
            dst.copy_(self.staging)
        else:
            src = (phys[:, :, None] * block + self._lane[None, None, :]).reshape(-1)
            torch.index_select(self.flat, 0, src, out=self.staging)
            self.flat.index_copy_(0, self._dst, self.staging)
        head = self._scratch_pair * block + (start - first * block)
        self.flat.index_copy_(0, (head[:, None] + self._row[None, :]).reshape(-1),
                              self.pending[:, :self.rows // self.ratio].reshape(-1, self.dim))
        # A sequence whose last block is the slot's last block clamps the pair to
        # one entry; both halves must then name the block that holds the new rows.
        tail = torch.where(second > first, self._scratch_pair + 1, self._scratch_pair)
        scratch = torch.stack((self._scratch_pair, tail), dim=1)
        self.block_table.scatter_(1, pair, scratch.to(torch.int32))
        if self.ratio == 2:
            self.pk.view(batch, self.ratio).copy_(torch.div(
                self.start[:, None] + self.residues[None, :] + self.rows - self.ratio + 1,
                self.ratio, rounding_mode='floor'))
            self.pt.view(batch, self.ratio, -1).copy_(self.block_table[:, None, :])


    def dispatch(self, iq, head_weight, selected):
        """Gather the local heads into the full set, select, publish ids."""
        batch, rows, local = self.batch, self.rows, self.heads_local
        if self._gather is not None:
            stream = C.c_void_p(torch.npu.current_stream(self.device).npu_stream)
            for send, recv in ((iq, self.gather_q), (head_weight, self.gather_w)):
                rc = self._gather(C.c_void_p(send.data_ptr()),
                                  C.c_void_p(recv.data_ptr()), send.numel(),
                                  _HCCL_BF16, self._comm, stream)
                if rc:
                    raise RuntimeError(f'vendor selection HcclAllGather failed: {rc}')
            q = self.gather_q.view(self.world, batch, rows, local, self.dim)
            w = self.gather_w.view(self.world, batch, rows, local)
            if batch >= 8:
                # Write the vendor launch layout directly, without a contiguous reshape temporary.
                if self.ratio == 1:
                    self.pq.view(batch, rows, self.world, local, self.dim).copy_(q.permute(1, 2, 0, 3, 4))
                    self.pw.view(batch, rows, self.world, local).copy_(w.permute(1, 2, 0, 3))
                else:
                    n = rows // self.ratio
                    self.pq.view(batch, self.ratio, n, self.world, local, self.dim).copy_(
                        q.view(self.world, batch, n, self.ratio, local, self.dim).permute(1, 3, 2, 0, 4, 5))
                    self.pw.view(batch, self.ratio, n, self.world, local).copy_(
                        w.view(self.world, batch, n, self.ratio, local).permute(1, 3, 2, 0, 4))
            else:
                self.query.copy_(q.permute(1, 2, 0, 3, 4).reshape(batch, rows, -1, self.dim))
                self.weight.copy_(w.permute(1, 2, 0, 3).reshape(batch, rows, -1))
        else:
            self.query.copy_(iq.view(batch, rows, -1, self.dim))
            self.weight.copy_(head_weight.view(batch, rows, -1))
        if self.ratio == 2 and (batch < 8 or self._gather is None):
            n = rows // self.ratio
            self.pq.view(batch, self.ratio, n, self.heads, self.dim).copy_(
                self.query.view(batch, n, self.ratio, self.heads, self.dim).transpose(1, 2))
            self.pw.view(batch, self.ratio, n, self.heads).copy_(
                self.weight.view(batch, n, self.ratio, self.heads).transpose(1, 2))
        self.plan.run()
        if self.ratio == 2:
            selected.view(batch, rows // self.ratio, self.ratio, self.sparse_count).copy_(
                self.pi.view(batch, self.ratio, rows // self.ratio, self.sparse_count).transpose(1, 2))
        else:
            selected.copy_(self.indices.view(batch, rows, self.sparse_count))
        return selected

    def close(self):
        plan = getattr(self, 'plan', None)
        self.plan = None
        if plan is not None:
            plan.close()
