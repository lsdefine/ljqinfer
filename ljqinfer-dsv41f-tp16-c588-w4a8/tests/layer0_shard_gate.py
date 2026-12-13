"""Read-only completeness gate. Validates extents, not weight authenticity."""
import json
from pathlib import Path
import struct
import sys


def gate(folder):
    mapping = json.loads((folder / 'quant_model_weights.safetensors.index.json').read_text())['weight_map']
    keys = [k for k in mapping if k.startswith('layers.0.')]
    if not keys:
        raise ValueError('no Layer 0 entries')
    shards = sorted({mapping[k] for k in keys})
    print(f'layer0_keys={len(keys)} shards={len(shards)}')
    ok = True
    for name in shards:
        path = folder / name
        if not path.is_file():
            print(name, 'MISSING'); ok = False; continue
        with path.open('rb') as stream:
            size, = struct.unpack('<Q', stream.read(8))
            if not 0 < size < 100_000_000: raise ValueError(name + ': header size')
            header = json.loads(stream.read(size))
        offsets = [v['data_offsets'] for k,v in header.items() if k != '__metadata__']
        present = all(k in header for k in keys if mapping[k] == name)
        extent = path.stat().st_size == 8 + size + max(end for _,end in offsets)
        ready = present and extent
        print(name, 'HEADER_AND_SIZE_OK' if ready else 'INCOMPLETE')
        ok &= ready
    return ok


if __name__ == '__main__':
    sys.exit(0 if gate(Path(sys.argv[1])) else 2)
