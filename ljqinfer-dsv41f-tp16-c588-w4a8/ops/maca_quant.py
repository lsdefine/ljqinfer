"""Preserve FP32 scale bit fields in the decode descriptor's int64 storage."""
import torch
def encode_scale(scale):
    if scale.dtype!=torch.float32:raise ValueError('FP32 scales required')
    return scale.contiguous().view(torch.int32).long().bitwise_and(0xffffffff)
