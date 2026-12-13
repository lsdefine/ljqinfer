"""Logical Decode operator groups share a single native MACA library."""
from pathlib import Path


def decode_paths(directory):
    path = Path(__file__).resolve().parents[2] / 'build' / 'libdecode_c588.so'
    return dict.fromkeys(('norm', 'attention', 'gemm', 'window', 'source_cube'), path)
