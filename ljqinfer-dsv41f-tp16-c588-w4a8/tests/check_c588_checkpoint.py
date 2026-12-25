"""Check format selection without allocating devices or loading weights."""
from pathlib import Path
from tempfile import TemporaryDirectory

from model import c588_original, c588_release
from model.c588_loader import checkpoint


def reject(root):
    try:
        checkpoint(root)
    except ValueError as error:
        assert 'exactly one index' in str(error)
    else:
        raise AssertionError('missing or conflicting indexes accepted')


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        reject(root)
        for prefix, adapter in [('model.', c588_original), ('quant_model_weights.', c588_release)]:
            index = root / (prefix + 'safetensors.index.json')
            index.write_text('{"weight_map":{"a":"b"}}')
            assert checkpoint(root) == (adapter, {'a': 'b'})
            index.unlink()
        (root / 'model.safetensors.index.json').touch()
        (root / 'quant_model_weights.safetensors.index.json').touch()
        reject(root)
    print('C588 checkpoint selection OK')
