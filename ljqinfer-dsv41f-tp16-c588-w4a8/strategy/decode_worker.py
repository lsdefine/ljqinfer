"""TP8 generation worker behind server/engine_server.py.

Mirrors the S-side strategy.decode_worker boundary: this module owns Engine
and build(); NativeDecode owns the single target/NativeDSpark execution path.
"""
import os
import queue
import threading
from math import lcm
import time
from dataclasses import dataclass, field
from contextlib import contextmanager
from ops.limits import KERNEL_MAX_BATCH
from model.capacity import allocate_past
from model.thinking import ThinkingBudget, validate_budget


RANKS_PER_NODE = 16

POOL_TOKENS = int(os.getenv('LJQINFER_POOL_TOKENS', str(5 << 20)))  # 15.625 GiB/die; reserve 3.125 GiB more for MCCL and scratch
SLOTS = int(os.getenv('LJQINFER_SLOTS', '32'))  # 32 concurrent slots -> DECODE_BATCHES=(1,2,4,8,12,16,24,32)
MAX_SEQ = int(os.getenv('LJQINFER_MAX_SEQ', str(1 << 20)))  # 1M logical context (aligned with 910B3/A100)
CHUNK = int(os.getenv('LJQINFER_CHUNK', '16384'))
REPLAY, MAX_BATCH = 128, SLOTS
if not (1 <= SLOTS <= KERNEL_MAX_BATCH):
    raise ValueError(f'SLOTS={SLOTS} must be in 1..{KERNEL_MAX_BATCH}')
DECODE_BATCHES = tuple(b for b in (1, 2, 4, 8, 12, 16, 24, 32) if b <= SLOTS)
if (1 not in DECODE_BATCHES or len(set(DECODE_BATCHES)) != len(DECODE_BATCHES)
        or tuple(sorted(DECODE_BATCHES)) != DECODE_BATCHES
        or DECODE_BATCHES[-1] > SLOTS):
    raise ValueError(f'DECODE_BATCHES={DECODE_BATCHES} must be strictly ascending, contain 1, and stay <= SLOTS={SLOTS}')
if DECODE_BATCHES[-1] != SLOTS:
    DECODE_BATCHES = DECODE_BATCHES + (SLOTS,)
COLD_NAMESPACE = 'dsv41f-1017-w4a8-c588-tp16'
COLD_CACHE_BYTES = 200 << 30  # 200 GiB lazy HostArena on 1 TiB host RAM


@dataclass(frozen=True)
class EngineConfig:
    cache_root: str
    rank: int
    pool_tokens: int = POOL_TOKENS
    slots: int = SLOTS
    max_seq: int = MAX_SEQ
    snapshot_root: str | None = None


class Engine:
    def __init__(self, config):
        if config.rank not in range(RANKS_PER_NODE):
            raise ValueError(f'rank must be in 0..{RANKS_PER_NODE - 1}')
        self.config = config
        # Device-side TP group: the torchrun world may span two PD hosts, so
        # every collective names this shard explicitly instead of the world.
        self.tp = None
        self.weights = self.past = None

    def _bound_decode(self, past):
        if past is not self.past:
            raise ValueError('decode must use engine-owned Past')
        compute = getattr(self, 'decode_compute', None)
        if compute is None or compute.state == 'closed':
            raise RuntimeError('bind_decode must succeed before execution')
        return compute

    def close_decode(self):
        compute = getattr(self, 'decode_compute', None)
        if compute is not None:
            compute.close()
            self.decode_compute = None

    def _bound_compute(self, past):
        decode = getattr(self, 'decode_compute', None)
        if decode is not None and decode.state not in ('idle', 'closed'):
            raise RuntimeError('drain and discard decode before mutating shared Past')
        if past is not self.past:
            raise ValueError('execution must use engine-owned Past')
        if self.compute is None:
            raise RuntimeError('initialize prefill before execution')
        return self.compute

    def _prefill(self, tokens, *, slot, start, history_tokens=(), replay=False):
        compute = self._bound_compute(self.past)
        if start < 0 or start + len(tokens) > compute.capacity:
            phase = 'replay' if replay else 'prefill'
            raise ValueError(f'{phase} exceeds bound rotary capacity')
        execute = compute.replay if replay else compute.forward
        return execute(tokens, past=self.past, slot=slot, start=start,
                       history_tokens=history_tokens)

    def bind_cold_cache(self, *, budget_bytes, namespace):
        """Rank zero owns pooled host KV; all ranks restore via TP broadcast."""
        if getattr(self, 'cold', None) is not None:
            raise RuntimeError('cold cache already bound')
        self.cold = None
        self.cold_enabled = budget_bytes > 0
        align = 1
        for source in self.past.sources.values():
            align = lcm(align, int(source.ratio))
        self.cold_align = align
        if self.cold_enabled and self.rank == 0:
            from model.cold import fields_for
            from strategy.cold_kv import ColdCache
            from strategy.host_arena import HostArena
            arena = HostArena(budget_bytes)
            self.cold = ColdCache(fields_for(self.past), budget_bytes,
                                  namespace=namespace, pin_memory=True, shm=arena)
        return self.cold

    def _prefill_spans(self, start, total):
        first = min(start + self.chunk - min(start, self.past.window), total)
        return ((start, first),) + tuple(
            (offset, min(offset + self.chunk, total))
            for offset in range(first, total, self.chunk))

    def _cold_lookup(self, tokens):
        cache = getattr(self, 'cold', None)
        align = getattr(self, 'cold_align', 1)
        limit = max(0, (len(tokens) - 1) // align * align)
        lease = None
        if cache is not None:
            lease = cache.lookup(tokens[:limit], namespace=cache.namespace)
            keep = min(lease.token_count, limit) // align * align
            if keep != lease.token_count:
                lease.close()
                lease = cache.lookup(tokens[:keep], namespace=cache.namespace)
                if lease.token_count != keep:
                    lease.close()
                    lease = cache.lookup((), namespace=cache.namespace)
        return lease

    def uncached_tokens(self, tokens, images=None):
        if not getattr(self, 'cold_enabled', False):
            return len(tokens)
        lease = self._cold_lookup(images.cache_tokens if images else tokens)
        try:
            return len(tokens) - (lease.token_count if lease is not None else 0)
        finally:
            if lease is not None:
                lease.close()

    def _cold_restore(self, row, tokens):
        """Import the longest chunk-aligned cached prefix and replay its window.

        Restore compressed sources; the first append joins the missing sliding
        window replay with the uncached suffix in one encoder call.
        """
        cache = getattr(self, 'cold', None)
        if not getattr(self, 'cold_enabled', False):
            return 0
        from model.cold import restore_prefix_tp
        past = self.past
        t_look = time.perf_counter()
        lease = self._cold_lookup(tokens)
        row.lease = lease
        row.cold_lookup_seconds = time.perf_counter() - t_look
        t_load = time.perf_counter()
        import torch.distributed as dist
        hit = restore_prefix_tp(cache, past, row.slot, lease, rank=self.rank,
                                world=dist.get_world_size(group=self.ctrl),
                                device=self.weights.device, group=self.ctrl,
                                fabric=self.tp,
                                workspace=self.restore_workspace)
        if not hit:
            return 0
        row.cold_load_seconds = time.perf_counter() - t_load
        row.hit = hit
        return hit

    def _cold_store(self, row, tokens, end):
        """Publish one committed chunk; the lease advances to the new endpoint."""
        cache = getattr(self, 'cold', None)
        if cache is None or row.lease is None:
            return
        from model.cold import store_chunk
        align = getattr(self, 'cold_align', 1)
        end = end // align * align
        if end <= row.lease.token_count:
            return
        t_store = time.perf_counter()
        # A prefill only queues its kernels.  store_chunk's first read of the
        # slot blocks until they retire, so without an explicit drain that wait
        # is billed to the store and silently subtracted from model prefill
        # (see the metrics assembly below).  Drain first and split the two.
        self._sync_rows()
        t_drained = time.perf_counter()
        try:
            while row.lease.token_count < end:
                left = row.lease.token_count
                right = min(left + 12288 // align * align, end)
                new = store_chunk(cache, self.past, row.slot, row.lease,
                                  tuple(tokens[left:right]), namespace=cache.namespace)
                old, row.lease = row.lease, new
                old.close()
                row.cold_stored_blocks += 1
                row.cold_stored_tokens += right-left
        except MemoryError:
            self._cold_drop(row)
        finally:
            row.cold_drain_seconds += t_drained - t_store
            row.cold_store_seconds += time.perf_counter() - t_drained

    def _cold_drop(self, row):
        lease, row.lease = getattr(row, 'lease', None), None
        if lease is not None:
            lease.close()

    def bind_scheduler(self, *, eos_id, ctrl, chunk=None):
        """Startup only, after prefill binding and B1..B4 decode capture.

        ctrl is the existing CPU/Gloo rank-0 control group (not an HCCL
        compute owner). No tokenizer, weights or second engine is constructed.
        Temperature is per row: 0 is greedy, >0 samples in the window.
        """
        import torch
        import torch.distributed as dist
        dec = self._bound_decode(self.past)
        if getattr(self, 'rows', None) is not None:
            raise RuntimeError('scheduler already bound')
        if (dec.state != 'idle' or self.past.n_slots < max(dec.plans)
                or any(b not in dec.plans or any(getattr(dec.plans[b], g) is None
                       for g in ('graph', 'seed_graph', 'draft_graph'))
                       for b in dec.plans)):
            raise RuntimeError('capture B1..B4 before attaching the scheduler')
        if (ctrl is None or str(dist.get_backend(ctrl)).lower() != 'gloo'
                or dist.get_world_size(ctrl) != RANKS_PER_NODE
                or dist.get_rank(ctrl) != self.config.rank):
            raise ValueError('ordered TP8 Gloo control group required')
        self._bound_compute(self.past)
        chunk = self.prefill_chunk if chunk is None else chunk
        if type(chunk) is not int or not 1 <= chunk <= self.prefill_chunk:
            raise ValueError('chunk exceeds prefill workspace capacity')
        if type(eos_id) is not int or not 0 <= eos_id < 129280:
            raise ValueError('valid EOS token required')
        self.rank, self.ctrl, self.chunk = self.config.rank, ctrl, chunk
        # Group-local rank zero: a subgroup broadcast still names a global rank.
        self.ctrl_root = dist.get_global_rank(ctrl, 0)
        self.eos_id, self.max_batch = eos_id, max(dec.plans)
        # Per-request logical capacity; physical pages are reserved at admission.
        self.row_cap = min(self.past.max_seq, self.compute.capacity, dec.capacity,
                           self.past.pt.n_pages * self.past.page_tokens)
        self.reservations = {}
        # Hand-offs posted on the fabric but not yet landed.  A row lives here
        # instead of in ``rows`` precisely so that stepping cannot see it.
        self.inflight = {}
        self.outbound = {}
        if self.row_cap <= 7:
            raise ValueError('no Q6 headroom')
        self.hdr = torch.zeros(HEAD + self.max_batch, dtype=torch.int64)
        self.prompt_buf = torch.empty(self.row_cap, dtype=torch.int64)
        self.prefill_logits = torch.empty((1, self.compute.c['vocab_size']),
                                          dtype=torch.float32, device='cpu', pin_memory=True)
        self.rows, self.next_id, self.failed = {}, 0, None
        return self

    def _scheduler_live(self):
        if not hasattr(self, 'rows'):
            raise RuntimeError('bind_scheduler before generation')
        if self.failed is not None:
            raise RuntimeError('worker failed; restart before slot reuse') from self.failed

    def _sync_rows(self):
        import torch
        torch.cuda.synchronize(self.weights.device)

    def _first_token(self, output, temperature):
        # Retain finite validation; draw on device via startup-captured sampler.
        self.prefill_logits.copy_(output.logits, non_blocking=False)
        import torch
        if not bool(torch.isfinite(self.prefill_logits).all()):
            raise RuntimeError('non-finite prefill logits')
        return self._bound_decode(self.past).sample_prefill(
            output.logits, temperature,
            producer_stream=torch.cuda.current_stream(self.weights.device))

    def _seed_row(self, row, output):
        import torch
        self._bound_decode(self.past).seed_prefill(
            slot=row.slot, anchor=row.first, main_hidden=output.main_hidden,
            producer_stream=torch.cuda.current_stream(self.weights.device))

    def validate_request(self, tokens, max_new, temperature=0.0):
        self._scheduler_live()
        if type(temperature) not in (int, float) or temperature not in (0, 1):
            raise ValueError('temperature must be 0 or 1')
        if not isinstance(tokens, (list, tuple)) or not tokens or any(
                type(t) is not int or not 0 <= t < 129280 for t in tokens):
            raise ValueError('nonempty valid token IDs required')
        if type(max_new) is not int or max_new <= 0:
            raise ValueError('positive integer max_new_tokens required')
        room = self.row_cap - len(tokens) - Q
        if room < 1:
            raise RequestTooLong('prompt leaves no Q6 headroom under row_cap=%d' % self.row_cap)
        return min(max_new, room)

    def open_row(self, tokens, temp=0.0, thinking_budget_tokens=None, *, images=None, count=0):
        import torch
        self.validate_request(tokens, 1, temp)
        dec, past = self._bound_decode(self.past), self.past
        if dec.state != 'idle' or not past.free_slots:
            raise RuntimeError('admission requires idle decode and a free slot')
        from model import prefill_trace
        prefill_trace.begin(self.rank, tokens)
        row = Row(tokens=list(tokens), temp=float(temp),
                  thinking=ThinkingBudget.from_prompt(tokens, thinking_budget_tokens))
        # Rank-0 stream spans, read after the existing final synchronization.
        # They include launch starvation, but exclude inter-chunk cold KV work.
        spans = []
        def mark():
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        row.slot = past.alloc()
        try:
            # Only the cache owner sees image keys. TP peers receive ordinary IDs.
            keys = images.cache_tokens if images else tokens
            hit = self._cold_restore(row, keys)
            if count:
                self.exchange_images(row.slot, count, hit - past.window, images)
            for start, end in self._prefill_spans(hit, len(tokens)):
                past.ensure(row.slot, end)
                begin = max(0, start-past.window) if row.slot in past.replay_pending else start
                begin_event = mark() if self.rank == 0 else None
                self._prefill(tuple(tokens[begin:end]), slot=row.slot,
                             start=begin, history_tokens=tuple(tokens[max(0, begin-3):begin]))
                if self.rank == 0:
                    spans.append((begin_event, mark()))
                past.replay_pending.discard(row.slot)
                if past.pos[row.slot] != start:
                    raise RuntimeError('prefill model must not commit position')
                past.set_pos(row.slot, end)
                self._cold_store(row, keys, end)
            ced_begin = mark() if self.rank == 0 else None
            output = self._bound_compute(past).finish_prefill(past=past, slot=row.slot)
            ced_end = mark() if self.rank == 0 else None
            self._sync_rows()  # CED logits belong to the prefill producer lane
            prefill_trace.finish()
            if self.rank == 0:
                row.encoder_seconds = sum(a.elapsed_time(b) for a, b in spans) / 1000
                row.ced_seconds = ced_begin.elapsed_time(ced_end) / 1000
            row.first = row.anchor = self._first_token(output, row.temp)
            row.thinking.accept([row.first])
            self._seed_row(row, output)
            return row
        except BaseException as exc:
            self.failed = exc
            self._cold_drop(row)
            # An uncertain seed/commit is quarantined, never put back on the
            # free list. Idle prefill failures can be drained and wiped safely.
            if dec.state == 'idle':
                self._sync_rows()
                dec.release(row.slot)
                past.release(row.slot)
            raise

    def step_rows(self, rows):
        self._scheduler_live()
        dec, past = self._bound_decode(self.past), self.past
        slots = tuple(row.slot for row in rows)
        if not 1 <= len(rows) <= self.max_batch or len(set(slots)) != len(slots):
            raise ValueError(f'1..{self.max_batch} distinct live rows required')
        if dec.state != 'idle' or any(s < 0 or s in past.free_slots for s in slots):
            raise RuntimeError('step requires idle decode and live slots')
        starts = [past.pos[s] for s in slots]
        if any(n + Q > self.row_cap for n in starts):
            raise RequestTooLong('Q6 exceeds reserved row capacity')
        try:
            for slot, start in zip(slots, starts):
                past.ensure(slot, start + Q)
            # Page-table uploads run on the caller lane, not NativeDecode's
            # private stream. Publish them before proposal/verification reads.
            self._sync_rows()
            plan = dec.begin(slots=slots, temps=[r.temp for r in rows],
                             history_tokens=[tuple(r.tokens[-3:]) for r in rows],
                             thinking=[r.thinking for r in rows])
            # begin has already synchronized NativeDSpark's startup D2H buffer.
            # Token zero is the previously emitted anchor, NOT a new output.
            proposals = plan.host['tokens'][:len(rows)].numpy().tolist()
            dec.verify()
            dec.commit()
            receipts = dec.finish()
            if len(receipts) != len(rows) or len(proposals) != len(rows):
                raise RuntimeError('decode batch receipt width mismatch')
            for row, slot, start, ids, receipt in zip(rows, slots, starts, proposals, receipts):
                if (len(receipt) != 8 or receipt[0:2] != [slot, start]
                        or receipt[4] != 1 or receipt[5] or not 1 <= receipt[2] <= Q
                        or len(ids) != Q or ids[0] != row.anchor
                        or any(type(t) is not int or not 0 <= t < 129280 for t in ids)
                        or not 0 <= receipt[3] < 129280
                        or past.pos[slot] != start + receipt[2]):
                    raise RuntimeError('invalid decode output receipt')
            output = []
            for row, ids, receipt in zip(rows, proposals, receipts):
                n, anchor = receipt[2:4]
                row.tokens.extend(ids[:n])  # committed history excludes new anchor
                row.anchor = anchor
                accepted = ids[1:n] + [anchor]
                row.thinking.accept(accepted)
                output.append(accepted)
            return output
        except BaseException as exc:
            self.failed = exc
            # No discard after commit submission, no cursor rollback, no reuse.
            raise

    def close_row(self, row):
        if row.slot < 0:
            return
        self._scheduler_live()
        dec = self._bound_decode(self.past)
        if dec.state != 'idle':
            raise RuntimeError('cannot release an in-flight or failed decode row')
        try:
            self._sync_rows()
            dec.release(row.slot)
            self.past.release(row.slot)
            self._sync_rows()  # release zeroing must precede a different stream's reuse
            row.slot = -1
            self._cold_drop(row)
        except BaseException as exc:
            self.failed = exc
            raise

    def exchange_images(self, slot, count, replay_start, images):
        """Validated patches only; transport and output storage is preallocated."""
        import torch
        import torch.distributed as dist
        from server.image_input import MAX_IMAGES
        if not 0 < count <= MAX_IMAGES:
            raise RuntimeError('invalid image count')
        vision, spans, offset = self.vision, [], 0
        for i in range(count):
            meta = vision.meta
            if self.rank == 0:
                image = images.records[i]
                meta.numpy()[:] = (image['start'], image['length'], *image['grid'],
                                   *image['llm_grid'], *image['patches'].shape)
            dist.broadcast(meta, self.ctrl_root, group=self.ctrl)
            start, length, gh, gw, lh, lw, rows, cols = meta.tolist()
            if (rows != gh*gw or cols != 588 or rows > vision.max_patches or
                    offset + length > vision.outputs.shape[1]):
                raise RuntimeError('invalid validated vision metadata')
            # All ranks know the restored window and see identical metadata.
            if start + length <= replay_start:
                continue
            patches = vision.patch_host[:rows]
            if self.rank == 0:
                patches.copy_(torch.from_numpy(image['patches']))
            dist.broadcast(patches, self.ctrl_root, group=self.ctrl)
            device_patches = vision.patch_device[:rows]
            device_patches.copy_(patches)
            image = dict(start=start, length=length, grid=(gh,gw), llm_grid=(lh,lw))
            features = vision.encode(device_patches, image,
                                     vision.outputs[slot, offset:offset+length])
            spans.append((start, features))
            offset += length
        if spans:
            self.past.image_spans[slot] = tuple(spans)

    def command(self, op=None, arg=0, ids=(), temp_milli=0, *, tokens=None, images=None, thinking_budget_tokens=0, meta=None):
        """One header collective, followed by the operation's ordered payload/work."""
        import torch.distributed as dist
        ts = time.perf_counter()
        if op is not None:
            if self.rank != 0 or len(ids) > self.max_batch:
                raise ValueError(f'rank zero publishes at most {self.max_batch} rows')
            self.hdr.zero_()
            self.hdr[:HEAD] = self.hdr.new_tensor((op, arg, len(ids), temp_milli,
                                                       thinking_budget_tokens, len(images.records) if images else 0))
            for i, rid in enumerate(ids):
                self.hdr[HEAD+i] = rid
        dist.broadcast(self.hdr, self.ctrl_root, group=self.ctrl)
        te = time.perf_counter()
        op, arg, n, temp_milli, budget, count = self.hdr[:HEAD].tolist()
        if not 0 <= n <= self.max_batch:
            raise RuntimeError('invalid control header')
        ids = self.hdr[HEAD:HEAD+n].tolist()
        self.control_seconds = te-ts
        if op == OP_STOP:
            return False
        self._scheduler_live()
        if op == OP_REOOB:
            # The driver already holds the fresh blobs and rebuilds just
            # after this header; the followers take theirs from it.
            if self.rank != 0:
                self.oob.rebuild()
            return True
        if op == OP_OPEN:
            # A row id can come back round, and the row it names is still
            # here until its closure has finished crossing.
            self.settle_outbound()
            if n != 1 or not 0 < arg < self.row_cap or ids[0] in self.rows:
                raise RuntimeError('invalid OPEN header')
            buf = self.prompt_buf[:arg]
            if tokens is not None:
                buf.numpy()[:] = tokens
            dist.broadcast(buf, self.ctrl_root, group=self.ctrl)
            row = self.open_row(buf.tolist(), temp=temp_milli/1000.0,
                                thinking_budget_tokens=budget, images=images, count=count)
            self.rows[ids[0]] = row
            return row
        if op == OP_RECV:
            if n:
                raise RuntimeError('invalid RECV header')
            return self.receive_row(arg)
        if op == OP_ADOPT:
            if n != 1:
                raise RuntimeError('invalid ADOPT header')
            return self.adopt_row(ids[0], arg, temp=temp_milli/1000.0,
                                  thinking_budget_tokens=budget, meta=meta)
        if op == OP_ARRIVE:
            if len(set(ids)) != len(ids):
                raise RuntimeError('invalid ARRIVE header')
            return self.arrive_rows(ids)
        if len(set(ids)) != len(ids) or any(i not in self.rows for i in ids):
            raise RuntimeError('invalid live row IDs')
        if op == OP_SEND:
            if n != 1:
                raise RuntimeError('invalid SEND header')
            return self.send_row(ids[0], arg)
        if op == OP_STEP:
            self.settle_outbound()
            return self.step_rows([self.rows[rid] for rid in ids])
        if op == OP_MIGRATE:
            if n != 1:
                raise RuntimeError('invalid MIGRATE header')
            return self.migrate_row(self.rows[ids[0]])
        if op != OP_CLOSE:
            raise RuntimeError('unknown control opcode')
        for rid in ids:
            self.close_row(self.rows[rid])
            del self.rows[rid]
            self.reservations.pop(rid, None)

    def migrate_row(self, row):
        """Rehearse PD disaggregation: move one live row through its closure.

        The closure is exported first, then the destination slot is allocated
        while the source slot is still intact -- the way a remote receiver
        would hold both ends -- and only after the closure is installed is the
        source handed back.  Nothing but the closure, the draft receipt and the
        CPU-side Row crosses the gap, so the same call shape survives the split
        into separate prefill and decode processes.
        """
        dec, past = self._bound_decode(self.past), self.past
        closure = past.export_closure(row.slot)
        draft = dec.export_draft(row.slot)
        source, dest = row.slot, past.alloc()
        if dest == source:
            raise RuntimeError('a migration needs a second free slot')
        past.import_closure(dest, closure)
        past.ensure(dest, past.pos[dest]+Q)
        dec.import_draft(dest, draft)
        dec.release(source)
        past.release(source)
        row.slot = dest
        return dest

    def peer_rank(self, node):
        """The rank on another host that mirrors this rank's shard.

        A hand-off names the peer *host*, never a rank: which shard a row's
        tensors belong to is fixed by the weights, so only the machine may
        change.  Every rank therefore derives its own counterpart, and the
        header stays the same on all of them.
        """
        import torch.distributed as dist
        me = dist.get_rank()
        if type(node) is not int or node < 0 or node == self.host_index:
            raise RuntimeError('invalid hand-off peer host %r' % (node,))
        # The counterpart is the same lane on the other machine.  Its number
        # is meaningful inside that machine's own world, so it names a lane
        # here rather than a rank in a world this process shares with it.
        return me % RANKS_PER_NODE

    def send_row(self, rid, node):
        """Hand one live row to the host that decodes it next.

        A receiver needs the closure and the draft receipt and nothing else,
        so both travel as one payload: the fabric call is shaped by the
        tensors it finds and learns nothing of either structure, which is why
        the closure may grow a field without the transfer module noticing.
        The slot is handed back only after the last byte is on the wire.
        """
        from strategy import transfer
        self.settle_outbound()
        peer = self.peer_rank(node)
        row = self.rows[rid]
        payload = {'closure': self.past.export_closure(row.slot),
                   'draft': self._bound_decode(self.past).export_draft(row.slot)}
        marks = transfer.fingerprint(payload)
        wire = time.perf_counter()
        oob = getattr(self, 'oob', None)
        if oob is None:
            skeleton, body = transfer.send_closure(payload, peer)
            self.close_row(row)
            del self.rows[rid]
            self.reservations.pop(rid, None)
        else:
            skeleton, body, event, keep = transfer.post_closure(
                payload, peer, wire=oob.pair)
            self.outbound[rid] = (row, event, keep)
        wire = time.perf_counter()-wire
        return dict(peer=peer, skeleton_bytes=skeleton, tensor_bytes=body,
                    marks=marks, wire_seconds=wire)

    def settle_outbound(self):
        """Give back the slots whose closures have finished crossing.

        Posting a closure returns before its bytes leave, so the slot it came
        from cannot be reused yet -- the fabric still reads those pages.  The
        wait happens here, at the start of the next operation, by which time
        the stream has long since drained and the wait costs nothing.

        Every rank settles the same rows at the same point for the same
        reason: asking the marker whether it fired would answer differently
        on each one, and a slot that is free on one rank and busy on another
        is a worse failure than a slow hand-off.
        """
        if not self.outbound:
            return
        for rid in sorted(self.outbound):
            row, event, keep = self.outbound[rid]
            event.synchronize()
            del keep
            self.close_row(row)
            self.rows.pop(rid, None)
            self.reservations.pop(rid, None)
        self.outbound.clear()

    def receive_row(self, node):
        """Install a row another host handed over, into a slot of our own.

        Installation is the local migration path verbatim -- that is the whole
        claim of the closure: which slot it lands in is this engine's private
        business and no coordinate of the sender survives the trip.  The row's
        CPU-side bookkeeping is the control plane's to deliver, so this half
        returns a receipt and leaves the slot unpublished.
        """
        from strategy import transfer
        dec = self._bound_decode(self.past)
        peer = self.peer_rank(node)
        wire = time.perf_counter()
        oob = getattr(self, 'oob', None)
        payload = transfer.recv_closure(
            peer, self.weights.device, wire=oob.pair if oob else None)
        wire = time.perf_counter()-wire
        install = time.perf_counter()
        slot = self.past.alloc()
        self.past.import_closure(slot, payload['closure'])
        self.past.ensure(slot, self.past.pos[slot]+Q)
        dec.import_draft(slot, payload['draft'])
        install = time.perf_counter()-install
        return dict(peer=peer, slot=slot, pos=int(self.past.pos[slot]),
                    marks=transfer.fingerprint(payload),
                    wire_seconds=wire, install_seconds=install,
                    ctrl_seconds=float(self.control_seconds))

    def begin_receive(self, rid, node):
        """Post a closure's arrival without waiting for it.

        The bytes land on the fabric's own stream, so all this costs the
        decode loop is the enqueue: every rank keeps stepping the rows it
        already holds while this one is still in flight.  Nothing is allocated
        here -- the slot is taken only when the closure lands, so a row on the
        wire cannot disturb a slot that is busy decoding.
        """
        from strategy import transfer
        peer = self.peer_rank(node)
        oob = getattr(self, 'oob', None)
        rx = transfer.ClosureReceiver(peer, self.weights.device,
                                      wire=oob.pair if oob else None)
        self.inflight[rid] = dict(rx=rx, peer=peer, node=node,
                                  started=time.perf_counter())
        return peer

    def landed(self, rid):
        """Has this rank's share of the closure arrived?  Never blocks."""
        state = self.inflight.get(rid)
        return bool(state) and 'pending' in state and state['rx'].poll()

    def arrived(self):
        """Which in-flight rows have landed on this rank.  Rank zero asks."""
        return [rid for rid in list(self.inflight) if self.landed(rid)]

    def flight_pages(self):
        """Pages promised to rows still on the wire.

        They own no slot and no reservation yet, so only this keeps a second
        hand-off from spending the budget the first one is already flying
        towards.
        """
        return sum(state['pending']['pages'] for state in self.inflight.values()
                   if 'pending' in state)

    def finish_receive(self, rid):
        """Install a landed closure into a slot of our own.

        Installation is the local migration path verbatim -- that is the whole
        claim of the closure: which slot it lands in is this engine's private
        business and no coordinate of the sender survives the trip.
        """
        from strategy import transfer
        state = self.inflight[rid]
        rx = state['rx']
        wire = time.perf_counter()
        # Told to harvest, so the fabric is all but done: this waits out the
        # short tail behind whichever rank finished first.
        while not rx.poll():
            pass
        wire = time.perf_counter()-wire
        payload = rx.closure
        dec = self._bound_decode(self.past)
        install = time.perf_counter()
        slot = self.past.alloc()
        self.past.import_closure(slot, payload['closure'])
        self.past.ensure(slot, self.past.pos[slot]+Q)
        dec.import_draft(slot, payload['draft'])
        install = time.perf_counter()-install
        del self.inflight[rid]
        return dict(peer=state['peer'], slot=slot, pos=int(self.past.pos[slot]),
                    marks=transfer.fingerprint(payload),
                    wire_seconds=wire, install_seconds=install,
                    ctrl_seconds=float(self.control_seconds),
                    flight_seconds=time.perf_counter()-state['started'])

    def can_adopt(self, tokens, limit, pages):
        """Boarding check for a handed-over row: ADOPT's half of admit().

        A migrated row competes for slots and KV pages with locally opened
        ones, so the same budget decides both and the decision stays here,
        beside the budget it spends.  The answer must be known before the
        closure moves: once both ends are posted on the fabric there is no
        way back, which is why this is a question and not an exception.
        """
        page = self.past.page_tokens
        want = max(int(pages), (len(tokens)+limit+Q+page-1)//page)
        return (len(self.rows)+len(self.inflight) < self.past.pt.n_slots
                and 0 < len(tokens) and len(tokens)+Q <= self.row_cap
                and sum(self.reservations.values())+self.flight_pages()+want
                <= self.past.pt.n_pages)

    def adopt_row(self, rid, node, *, temp=0.0, thinking_budget_tokens=0, meta=None):
        """Publish a handed-over row: the control-plane half of receive_row.

        A closure carries device state only, and every rank of this host reads
        its own ``rows`` when stepping, so the few CPU scalars and the token
        history must reach all eight of them.  They travel the ctrl group the
        way OPEN's prompt does -- rank zero is the single source and no rank
        reconstructs bookkeeping from the payload it happened to receive.
        """
        import torch.distributed as dist
        if rid in self.rows:
            raise RuntimeError('row id already live')
        vec = self.hdr.new_zeros(ADOPT_FIELDS)
        if meta is not None:
            think = meta['thinking']
            vec.copy_(self.hdr.new_tensor(
                [len(meta['tokens']), meta['first'], meta['anchor'],
                 meta['pages'], meta['hit'], think['budget'],
                 int(think['active']), think['count'], int(think['closed'])]))
        dist.broadcast(vec, self.ctrl_root, group=self.ctrl)
        count, first, anchor, pages, hit = vec[:5].tolist()
        budget, active, produced, closed = vec[5:].tolist()
        if not 0 < count <= self.row_cap or pages <= 0:
            raise RuntimeError('invalid ADOPT bookkeeping')
        history = self.prompt_buf[:count]
        if meta is not None:
            history.numpy()[:] = meta['tokens']
        dist.broadcast(history, self.ctrl_root, group=self.ctrl)
        self.begin_receive(rid, node)
        # The bookkeeping is complete the moment it is broadcast, but the row
        # appears only once its closure has landed -- that gap is what lets the
        # batch keep decoding, and what stops a half-installed row boarding it.
        # The budget travels as live state, not as a fresh allowance: a row
        # that already spent its thinking on the sender must not spend it again.
        self.inflight[rid]['pending'] = dict(
            tokens=history.tolist(), first=first, anchor=anchor, temp=temp,
            hit=hit, pages=pages,
            thinking=dict(budget=budget, active=bool(active),
                          count=produced, closed=bool(closed)))
        return dict(rid=rid, tokens=count, posted=True)

    def arrive_rows(self, ids):
        """Publish the rows whose closures have landed: ADOPT's second half.

        Rank zero decides who is harvested and the header carries that
        decision, because a batch whose members the ranks disagreed about
        would deadlock.  Publication is last, so until this returns the row
        is invisible to step_rows.
        """
        receipts = []
        for rid in ids:
            if rid not in self.inflight or rid in self.rows:
                raise RuntimeError('ARRIVE names a row that is not in flight')
            meta = self.inflight[rid]['pending']
            receipt = self.finish_receive(rid)
            row = Row(tokens=meta['tokens'], slot=receipt['slot'],
                      first=meta['first'], anchor=meta['anchor'],
                      temp=meta['temp'], hit=meta['hit'],
                      thinking=ThinkingBudget(**meta['thinking']))
            self.rows[rid] = row
            self.reservations[rid] = meta['pages']
            receipts.append(dict(receipt, rid=rid, tokens=len(meta['tokens'])))
        return receipts

    def admit(self, tokens, max_new, *, emit=None, cancel=None,
              queue_seconds=0.0, temperature=0.0, images=None, thinking_budget_tokens=None):
        # Only this CPU-only preflight may reject a request and keep serving.
        try:
            limit = self.validate_request(tokens, max_new, temperature)
            thinking_budget_tokens = validate_budget(thinking_budget_tokens)
            images = prepare_images(tokens, images)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise RequestRejected(str(exc)) from exc
        page = self.past.page_tokens
        pages = (len(tokens) + limit + Q + page - 1) // page
        if sum(self.reservations.values()) + pages > self.past.pt.n_pages:
            raise RequestBusy('waiting for KV page capacity')
        t0 = time.perf_counter()
        rid, self.next_id = self.next_id, self.next_id + 1
        self.reservations[rid] = pages
        row = self.command(OP_OPEN, len(tokens), (rid,),
                           int(round(float(temperature)*1000)), tokens=tokens, images=images,
                           thinking_budget_tokens=thinking_budget_tokens)
        lane = Lane(rid, row, self.eos_id, limit, emit=emit, cancel=cancel,
                    queue_seconds=queue_seconds, prompt=len(tokens), t0=t0,
                    t1=time.perf_counter())
        try:
            if emit:
                cold = row.cold_lookup_seconds + row.cold_load_seconds + row.cold_store_seconds
                metrics = {f'cache_{name}': getattr(row, f'cold_{attr}')
                           for name, attr in COLD_METRICS.items()}
                metrics.update(input_tokens=len(tokens), prefill_tokens=len(tokens)-row.hit,
                               cache_hit_tokens=row.hit, cache_hit_rate=row.hit/max(1, len(tokens)),
                               model_prefill_seconds=max(0.0, lane.t1-t0-cold),
                               encoder_seconds=row.encoder_seconds, ced_seconds=row.ced_seconds,
                               prefill_seconds=lane.t1-t0, queue_wait_seconds=queue_seconds,
                               chunks=(len(tokens)-row.hit+self.chunk-1)//self.chunk)
                emit({'type': 'prefill', 'metrics': metrics})
            if not lane.check_cancel():
                lane.take([row.first], initial=True)
            return lane
        except BaseException:
            self.command(OP_CLOSE, ids=[rid])
            raise



class CancelHandle(threading.Event):
    @property
    def flag(self):
        return self

    def cancel(self):
        was = self.is_set()
        self.set()
        return not was

    def stop_at_semantic_eos(self):
        # Generation already terminates on the model EOS; nothing to change.
        return False


class ResultQueue(queue.Queue):
    """Event stream one request; attributes engine_server reads."""

    def __init__(self, request_id, depth):
        super().__init__()
        self.cancel_handle = CancelHandle()
        self.metrics = {}
        self.request_id = request_id
        self.queue_depth_on_submit = depth

    def put(self, event, *args, **kwargs):
        if event.get("type") == "prefill":
            self.metrics.update(event.get("metrics", {}))
        if event.get("type") in ("end", "error"):
            self.cancel_handle.state = "done"
        return super().put(event, *args, **kwargs)


@dataclass
class Job:
    tokens: list
    max_new: int
    out: ResultQueue
    temperature: float = 0.0
    images: object = None
    thinking_budget_tokens: int = 0
    submitted_at: float = field(default_factory=time.perf_counter)


class RequestRejected(ValueError):
    """CPU preflight failed; no device work or collective was published."""


class RequestBusy(Exception):
    """Valid request waits until live rows release reserved physical pages."""


@dataclass(frozen=True)
class PreparedImages:
    records: tuple
    cache_tokens: tuple


def prepare_images(tokens, payload):
    from server.image_input import IMAGE_ID, validate_payload, patchify
    if isinstance(payload, PreparedImages):
        return payload
    if payload is None:
        if IMAGE_ID in tokens:
            raise ValueError('image placeholder without an image')
        return None
    import copy
    images = validate_payload(tokens, copy.deepcopy(payload))['images']
    # Prefix identity = normalized visual input + layout at its first position.
    # Negative keys cannot alias vocabulary IDs; never feed them to the model.
    from hashlib import blake2b
    from struct import pack
    keys = list(tokens)
    for im in images:
        im['patches'] = patchify(im)
        digest = blake2b(digest_size=16, person=b'vision-v1')
        digest.update(pack('>4I', *im['grid'], *im['llm_grid']))
        digest.update(im['patches'])
        keys[im['start']] = -1 - int.from_bytes(digest.digest(), 'big')
    return PreparedImages(tuple(images), tuple(keys))


class RequestTooLong(ValueError):
    """Request exceeds fixed row capacity; reject before publishing OPEN."""


# Same control vocabulary and boarding policy as S:/strategy/decode_worker.py.
VISION_ROOT = '/data/models/DeepSeek-V4.1-Flash-1017-w4a8-Ascend'
OP_STOP, OP_OPEN, OP_STEP, OP_CLOSE, OP_MIGRATE = 0, 1, 2, 3, 5
# A hand-off is two half operations, one per engine instance, named by the
# peer *global* rank: the fabric spans hosts even though a shard does not.
OP_SEND, OP_RECV = 6, 7
# Publish a received row: the CPU half of RECV, so every rank of the host
# agrees on the bookkeeping that step_rows reads.
OP_ADOPT = 8
# Harvest the closures that have landed.  Rank zero names them, because every
# rank's own fabric finishes at a slightly different instant while ``rows``
# must stay identical on all eight of them.
OP_ARRIVE = 9

# A peer that comes back is a new process: it minted new root infos, so the
# pair domains have to be stood up again.  Every rank builds its own domain,
# so the rebuild travels as an opcode instead of happening behind the
# followers' backs.
OP_REOOB = 10
# tokens, first, anchor, pages, hit, budget, active, count, closed
ADOPT_FIELDS = 9
COLD_METRICS = dict(stored_blocks='stored_blocks', stored_tokens='stored_tokens',
                    lookup_seconds='lookup_seconds', load_seconds='load_seconds',
                    store_seconds='store_seconds', store_drain_seconds='drain_seconds')
HEAD, Q = 6, 6
BOARD_EVERY, BOARD_GRACE_S = 4, 0.003


@dataclass
class Row:
    tokens: list
    slot: int = -1
    first: int = -1
    anchor: int = -1
    temp: float = 0.0
    thinking: ThinkingBudget = field(default_factory=ThinkingBudget)
    hit: int = 0
    lease: object = None
    encoder_seconds: float = 0.0
    ced_seconds: float = 0.0
    cold_lookup_seconds: float = 0.0
    cold_load_seconds: float = 0.0
    cold_store_seconds: float = 0.0
    cold_drain_seconds: float = 0.0
    cold_stored_blocks: int = 0
    cold_stored_tokens: int = 0


@dataclass(eq=False)
class Lane:
    rid: int
    row: Row
    eos_id: int
    limit: int
    emit: object = None
    cancel: object = None
    queue_seconds: float = 0.0
    prompt: int = 0
    t0: float = 0.0
    t1: float = 0.0
    produced: int = 0
    rounds: int = 0
    accepted: int = 0
    control_seconds: float = 0.0
    step_seconds: float = 0.0
    stall_seconds: float = 0.0
    done: bool = False
    closed: bool = False
    reason: str = 'length'
    stats: dict = field(default_factory=dict)
    batch_steps: dict = field(default_factory=dict)

    def check_cancel(self):
        if not self.done and self.cancel is not None and self.cancel.is_set():
            self.reason, self.done = 'cancelled', True
        return self.done

    def take(self, ids, *, initial=False):
        self.rounds += not initial
        if self.check_cancel():
            return
        accepted = []
        for token in ids:
            if self.produced < self.limit:
                accepted.append(int(token))
                self.produced += 1
                if token == self.eos_id:
                    self.reason, self.done = 'eos', True
            self.done = self.done or self.produced >= self.limit
            if self.done:
                break
        if not initial:
            self.accepted += max(len(accepted)-1, 0)
        if self.emit and accepted:
            self.emit({'type': 'token', 'token_ids': accepted})


    def finish(self, eng):
        if self.closed:
            return self.stats
        eng.command(OP_CLOSE, ids=[self.rid])
        self.closed = True
        elapsed, r = time.perf_counter()-self.t1, self.rounds
        self.stats = dict(decode_steps=r, accepted_tokens=self.accepted,
                          decode_batch_steps=dict(self.batch_steps),
                          decode_tps=self.produced/elapsed if elapsed > 0 else 0.0,
                          prefill_seconds=self.t1-self.t0,
                          prefill_stall_seconds=self.stall_seconds,
                          wall_ms_per_step=1000*elapsed/r if r else 0.0,
                          control_ms_per_step=1000*self.control_seconds/r if r else 0.0,
                          model_step_host_ms=1000*self.step_seconds/r if r else 0.0,
                          queue_wait_seconds=self.queue_seconds, stop_reason=self.reason)
        if self.emit:
            self.emit(dict(type='end', reason=self.reason, **self.stats))
        return self.stats


class QueueStrategy:
    """Existing engine_server.query -> ResultQueue contract; CPU threads only."""
    def __init__(self, eng, jobs):
        self.eng, self.jobs = eng, jobs
        self.lock, self.failure = threading.Lock(), None

    def query(self, input_ids, max_new_tokens, temperature=1.0, images=None, thinking_budget_tokens=None):
        if not isinstance(input_ids, (list, tuple)):
            raise ValueError('input_ids must be a list')
        ids = list(input_ids)
        thinking_budget_tokens = validate_budget(thinking_budget_tokens)
        self.eng.validate_request(ids, max_new_tokens, temperature)
        images = prepare_images(ids, images)
        with self.lock:
            if self.failure is not None:
                raise RuntimeError('generation worker failed') from self.failure
            out = ResultQueue(None, self.jobs.qsize())
            self.jobs.put(Job(ids, max_new_tokens, out,
                              temperature=temperature, images=images,
                              thinking_budget_tokens=thinking_budget_tokens))
        return out

    def fail(self, exc):
        # Serialize against query so no request can enqueue after the drain.
        with self.lock:
            self.failure = exc
            fail_queued(self.jobs, exc)


def fail_queued(jobs, exc):
    while True:
        try:
            job = jobs.get_nowait()
        except queue.Empty:
            return
        job.out.put({'type': 'error', 'error': repr(exc)})


def serve_rank0(eng, jobs):
    """Attach only a startup-bound Engine; does not load/capture or own weights."""
    import server.engine_server as es
    eng._scheduler_live()
    if eng.rank != 0:
        raise ValueError('only rank zero serves requests')
    backend = QueueStrategy(eng, jobs)
    eng.service = backend
    es.strategy = backend
    es._state['ready'] = True

    def run():
        import uvicorn
        uvicorn.run(es.app, host=es.HOST, port=es.PORT, log_level='warning')

    threading.Thread(target=run, name='rpc', daemon=True).start()
    return backend


def pickup(jobs, room, *, block):
    riders = []
    if room <= 0:
        return riders
    if block:
        riders.append(jobs.get())
        time.sleep(BOARD_GRACE_S)
    while len(riders) < room:
        try:
            riders.append(jobs.get_nowait())
        except queue.Empty:
            break
    return riders


def drive(eng, jobs, max_batch):
    """S-side continuous batching: one main-thread owner for all device work.

    Fatal compute/collective failures propagate to the launch supervisor. There
    is deliberately no rank-local recovery, slot reuse or second decode engine.
    """
    if eng.rank != 0 or not 1 <= max_batch <= eng.max_batch:
        raise ValueError(f'rank-zero batch width must be in 1..{eng.max_batch}')
    lanes, boarding, since_board = [], [], BOARD_EVERY
    try:
        while True:
            if not lanes or (not boarding and since_board >= BOARD_EVERY):
                t0, aboard = time.perf_counter(), list(lanes)
                boarding = boarding or pickup(jobs, max_batch-len(lanes), block=not lanes)
                while boarding:
                    job = boarding[0]
                    if job.out.cancel_handle.flag.is_set():
                        # Maintain prefill -> end ordering without allocating a slot.
                        job.out.put({'type': 'prefill', 'metrics': dict(
                            input_tokens=len(job.tokens), prefill_tokens=0,
                            prefill_seconds=0.0, model_prefill_seconds=0.0,
                            queue_wait_seconds=time.perf_counter()-job.submitted_at,
                            chunks=0)})
                        job.out.put({'type': 'end', 'reason': 'cancelled',
                                     'stop_reason': 'cancelled', 'decode_steps': 0,
                                     'accepted_tokens': 0})
                    else:
                        # Request errors are rejected BEFORE publishing an OPEN.
                        # ValueError during model execution must remain fatal.
                        try:
                            eng.validate_request(job.tokens, job.max_new, job.temperature)
                        except ValueError as exc:
                            job.out.put({'type': 'error', 'error': repr(exc)})
                            print('REJECT %s' % exc, flush=True)
                            boarding.pop(0)
                            continue
                        # Keep FIFO head until active decode drains; no cache DMA yet.
                        if lanes and eng.uncached_tokens(job.tokens, job.images) > 128*1024:
                            break
                        try:
                            lane = eng.admit(job.tokens, job.max_new,
                                temperature=job.temperature, images=job.images,
                                thinking_budget_tokens=job.thinking_budget_tokens,
                                emit=job.out.put, cancel=job.out.cancel_handle.flag,
                                queue_seconds=time.perf_counter()-job.submitted_at)
                        except RequestBusy:
                            break
                        except RequestRejected as exc:
                            job.out.put({'type': 'error', 'error': str(exc)})
                            print('REJECT %s' % exc, flush=True)
                        else:
                            lanes.append(lane)
                    boarding.pop(0)
                if len(lanes) > len(aboard):
                    shut = time.perf_counter()
                    for lane in lanes:
                        lane.stall_seconds += shut-(t0 if lane in aboard else lane.t1)
                    since_board = 0
            riding = [lane for lane in lanes if not lane.check_cancel()]
            if riding:
                ts = time.perf_counter()
                outputs = eng.command(OP_STEP, ids=[lane.rid for lane in riding])
                elapsed = time.perf_counter()-ts
                for lane, ids in zip(riding, outputs):
                    lane.batch_steps[len(riding)] = lane.batch_steps.get(len(riding), 0) + 1
                    lane.control_seconds += eng.control_seconds
                    lane.step_seconds += elapsed-eng.control_seconds
                    lane.take(ids)
                since_board += 1
            for lane in lanes:
                if lane.check_cancel():
                    lane.finish(eng)
                    print('REQ prompt=%d new=%d rounds=%d %.1fms batch=%d' % (
                        lane.prompt, lane.produced, lane.rounds,
                        (time.perf_counter() - lane.t0) * 1e3, max(len(lanes), 1)), flush=True)
            lanes = [lane for lane in lanes if not lane.closed]
    except BaseException as exc:
        eng.failed = exc
        for lane in lanes:
            if not lane.closed and lane.emit:
                lane.emit({'type': 'error', 'error': repr(exc)})
        for job in boarding:
            job.out.put({'type': 'error', 'error': repr(exc)})
        backend = getattr(eng, 'service', None)
        if backend is not None:
            backend.fail(exc)
            import server.engine_server as es
            es._state['ready'] = False
        else:
            fail_queued(jobs, exc)
        raise




def cold_budget_bytes():
    """Total rank-zero host budget for the cold prefix store; 0 disables caching."""
    import os
    return int(os.environ.get('LJQINFER_COLD_BYTES', COLD_CACHE_BYTES))
# NZ TP8 full-geometry decode uses 1933579664 caller-owned tensor bytes.
# Keep 3 GiB outside the ledger for native/graph pools.
DECODE_RESERVE_BYTES = (3 << 30) - (96 << 20)


if __name__ == '__main__':
    from strategy.c588_runtime import serve
    serve()
