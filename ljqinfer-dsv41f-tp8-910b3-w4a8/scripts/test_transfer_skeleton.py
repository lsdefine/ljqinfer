"""Round-trip the transfer skeleton without a fabric: structure only.

Checks that flatten/unflatten preserve containers, key types and plain
values, and that leaf order is what a receiver would allocate.
"""

import torch

from strategy.transfer import flatten, leaf_specs, unflatten


def main():
    closure = {'version': 3, 'pos': 4211, 'window': None,
               'global': [torch.arange(4, dtype=torch.int32) + i for i in range(8)],
               'windows': {7: torch.zeros(2, 3), 11: torch.ones(1, 5, 2)},
               'carry': {7: (torch.full((2,), 0.5), 'tail', True)},
               'name': 'row'}
    skeleton, leaves = flatten(closure)
    specs = leaf_specs(skeleton)
    assert len(specs) == len(leaves), (len(specs), len(leaves))
    for index, spec in enumerate(specs):
        assert list(leaves[index].shape) == spec['shape']
    back = unflatten(skeleton, leaves)
    assert back['version'] == 3 and back['pos'] == 4211
    assert back['window'] is None and back['name'] == 'row'
    assert list(back['windows']) == [7, 11], list(back['windows'])
    assert isinstance(back['carry'][7], tuple) and back['carry'][7][1] == 'tail'
    assert back['carry'][7][2] is True
    for a, b in zip(closure['global'], back['global']):
        assert torch.equal(a, b)
    assert torch.equal(closure['windows'][11], back['windows'][11])
    print('TRANSFER_SKELETON_OK leaves=%d bytes=%d' % (len(leaves), len(str(skeleton))))


if __name__ == '__main__':
    main()
