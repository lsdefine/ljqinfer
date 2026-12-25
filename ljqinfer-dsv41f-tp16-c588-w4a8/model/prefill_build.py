"""Lightweight eager prefill construction. No warmup, graph or device execution."""
import ctypes as C
import os
from pathlib import Path
import torch
import torch.distributed as dist
from ops.queued import queued
from model.prefill import PrefillModel
from model.prefill_block import PrefillBlock
from model.prefill_config import validate_config


class PrefillParallel:
    """One capture-safe TP8 communicator; caller closes after resetting graphs."""
    expected_world = 8

    def __init__(self, group=None):
        self.group = group
        self.world, self.rank = dist.get_world_size(group), dist.get_rank(group)
        if self.world != self.expected_world:
            raise ValueError(f'layout requires TP{self.expected_world}')
        self.device = torch.device('cuda', torch.cuda.current_device())
        from ops.distributed import bootstrap
        self.lib, self.comm = bootstrap(group,self.device,self.world,self.rank)

    def _call(self, name, *args):
        fn = getattr(self.lib, name)
        rc = fn(*args)
        if rc:
            raise RuntimeError(f'{name} failed: {rc}')

    def _buffer(self, tensor):
        if tensor.device != self.device or not tensor.is_contiguous():
            raise ValueError('HCCL requires a contiguous rank-local device buffer')
        return {torch.int32: 2, torch.float16: 6, torch.float32: 7, torch.int64: 4, torch.bfloat16: 9}[tensor.dtype]

    def index_scores(self, q, bank, weight, positions, valid, dot, scores, keys, ratio, scale, tile):
        """Borrow this communicator for the ordered native index scoring operator."""
        from ops.prefill.native import ops
        return ops.score_tiles(q, bank, weight, positions, valid, dot, scores,
                               keys, ratio, scale, tile,
                               C.cast(self.lib.mcclAllReduce, C.c_void_p).value, self.comm.value)

    def sum(self, tensor):
        dtype = self._buffer(tensor)
        self._call('mcclAllReduce', tensor.data_ptr(), tensor.data_ptr(),
                   tensor.numel(), dtype, 0, self.comm,
                   torch.cuda.current_stream(self.device).cuda_stream)

    def logits(self, tensor, *, out):
        dtype = self._buffer(tensor)
        if self._buffer(out) != dtype or out.numel() != self.world * tensor.numel():
            raise ValueError('rank-major gather output shape/dtype mismatch')
        self._call('mcclAllGather', tensor.data_ptr(), out.data_ptr(),
                   tensor.numel(), dtype, self.comm,
                   torch.cuda.current_stream(self.device).cuda_stream)
        return out

    def all_to_all(self, tensor, *, out):
        dtype = self._buffer(tensor)
        if self._buffer(out) != dtype or out.numel() != tensor.numel() or tensor.numel() % self.world:
            raise ValueError('all_to_all shape/dtype mismatch')
        count = tensor.numel() // self.world
        self._call('mcclAllToAll', tensor.data_ptr(), out.data_ptr(), count, dtype, self.comm,
                   torch.cuda.current_stream(self.device).cuda_stream)
        return out

    def scatter(self, tensor, *, out):
        dtype = self._buffer(tensor)
        if self._buffer(out) != dtype or tensor.numel() != out.numel()*self.world:
            raise ValueError('invalid Engram reduce-scatter geometry')
        self._call('mcclReduceScatter', tensor.data_ptr(), out.data_ptr(),
                   out.numel(), dtype, 0, self.comm,
                   torch.cuda.current_stream(self.device).cuda_stream)
        return out

    def close(self):
        if self.comm:
            torch.cuda.synchronize(self.device)
            self._call('mcclCommDestroy', self.comm)
            self.comm = C.c_void_p()


def build_prefill(config, weights, hasher, host_tables, *, device, length,
                  parallel, past, phase='encoder_append', capacity=None,
                  library=None, shared_from=None):
    validate_config(config)
    capacity = past.max_seq if capacity is None else capacity
    if phase not in ('encoder_append', 'encoder_replay'):
        raise ValueError('invalid prefill phase')
    limit = 128 if phase == 'encoder_replay' else (16384 if getattr(parallel, 'token_shard_encoder', False) and parallel.world == 16 else 12288)
    if type(length) is not int or not 1 <= length <= limit:
        raise ValueError('invalid encoder row limit')
    if not max(length, 2) <= capacity <= past.max_seq:
        raise ValueError('invalid context capacity')
    if shared_from is not None:
        if (shared_from.past is not past or shared_from.weights is not weights
                or shared_from.parallel is not parallel or shared_from.c != config):
            raise ValueError('incompatible prefill sharing')
        if length > shared_from.length:
            raise ValueError('shared prefill exceeds routed workspace capacity')
        blocks = shared_from.blocks
    else:
        from ops.prefill.maca_routed import RoutedWorkspace
        if hasattr(parallel, "ep_rank"):
            from ops.prefill.ep16_routed import RoutedWorkspace
            routed = RoutedWorkspace(device,4096 if length == 16384 else length,max(weights[f'layers.{i}.ffn.w13.weight'].shape[0] for i in range(config['n_layers'])),config["swiglu_limit"],compact=parallel.world==16,
                                     fp4=config.get('routed_format') == 'fp4')
        else:
            routed = RoutedWorkspace(device, length, config['n_routed_experts'], config['swiglu_limit'])
        blocks = tuple(PrefillBlock(i, config, weights, parallel, hasher, host_tables, library, routed_workspace=routed)
                       for i in range(config['n_layers']))
    return PrefillModel(config, weights, blocks, parallel, past=past,
                        phase=phase, length=length, capacity=capacity,
                        device=device, library=library)
