"""Build artifacts have one location; never select an algorithm from the environment."""
import ctypes
from functools import lru_cache
from pathlib import Path

@lru_cache(None)
def library(name):
    return ctypes.CDLL(str(Path(__file__).resolve().parents[1] / 'build' / name))
