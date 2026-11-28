"""Exercise membership against invented nodes: no device, no socket.

Two machines exist, so many-P-many-D can never be run for real here.  What
can be run for real is every line of the code that decides *who* -- against
a cluster of three prefills and five decoders that lives entirely in this
process.  The clock is a variable, so a node going quiet for twenty seconds
costs no wall time to test.
"""

import sys

from registry import Registry


class Clock:
    """A hand-wound clock, so expiry is tested without waiting for it."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def fleet(reg, prefills=3, decoders=5, slots=8):
    for i in range(prefills):
        reg.register('p%d' % i, 'prefill', '10.0.0.%d:62001' % (10 + i), slots)
    for i in range(decoders):
        reg.register('d%d' % i, 'decode', '10.0.1.%d:29681' % (10 + i), slots)


def check(name, got, want):
    if got != want:
        raise AssertionError('%s\n  got  %r\n  want %r' % (name, got, want))
    print('  ok   %s' % name)


def main():
    print('== a cluster of 3 P and 5 D, none of it real ==')
    clk = Clock()
    reg = Registry(ttl=15.0, clock=clk)
    fleet(reg)
    check('all eight are live', len(reg.live()), 8)
    check('three prefills', len(reg.live('prefill')), 3)
    check('five decoders', len(reg.decode_targets()), 5)

    print('== the emptiest decoder is offered first ==')
    for node, free in (('d0', 1), ('d1', 7), ('d2', 0), ('d3', 4), ('d4', 7)):
        check('beat %s' % node, reg.beat(node, free=free), True)
    order = [d['id'] for d in reg.decode_targets()]
    # d1 and d4 tie on 7 free; the id breaks the tie so the order is stable.
    check('order is by free slots, id breaking ties',
          order, ['d1', 'd4', 'd3', 'd0', 'd2'])
    check('a full decoder is still listed, not hidden',
          [d for d in reg.decode_targets() if d['id'] == 'd2'][0]['free'], 0)

    print('== capacity reports are bounded, not trusted ==')
    reg.beat('d0', free=999)
    check('cannot claim more room than it has',
          [d for d in reg.decode_targets() if d['id'] == 'd0'][0]['free'], 8)
    reg.beat('d0', free=-5)
    check('cannot claim negative room',
          [d for d in reg.decode_targets() if d['id'] == 'd0'][0]['free'], 0)

    print('== a node that goes quiet is dropped, and comes back ==')
    clk.advance(10.0)
    for node in ('p0', 'p1', 'p2', 'd0', 'd1', 'd2', 'd3'):
        reg.beat(node)
    check('d4 still inside its ttl at 10s', len(reg.live('decode')), 5)
    clk.advance(10.0)
    for node in ('p0', 'p1', 'p2', 'd0', 'd1', 'd2', 'd3'):
        reg.beat(node)
    check('d4 forgotten after 20s of silence',
          [d['id'] for d in reg.decode_targets()], ['d1', 'd3', 'd0', 'd2'])
    check('the survivors are untouched', len(reg.live('prefill')), 3)
    reg.register('d4', 'decode', '10.0.1.14:29681', 8)
    check('d4 rejoins by saying who it is, needing no operator',
          len([d for d in reg.decode_targets() if d['id'] == 'd4']), 1)

    print('== a beat from a stranger asks it to register ==')
    check('unknown node is told to introduce itself',
          reg.beat('d9', free=3), False)
    check('and is not admitted by a mere beat',
          len(reg.decode_targets()), 5)

    print('== prefill choice spreads load, and survives to one ==')
    reg.beat('p0', free=2)
    reg.beat('p1', free=6)
    reg.beat('p2', free=1)
    check('the emptiest prefill takes the next request',
          reg.prefill_target()['id'], 'p1')
    reg.drop('p1')
    reg.drop('p0')
    check('with one P left the same code returns it',
          reg.prefill_target()['id'], 'p2')
    reg.drop('p2')
    check('with none left it says so instead of guessing',
          reg.prefill_target(), None)

    print('== 1P1D walks the identical path (the shipping case) ==')
    clk2 = Clock()
    one = Registry(ttl=15.0, clock=clk2)
    one.register('a23', 'prefill', '192.168.31.14:62001', 8)
    one.register('a22', 'decode', '192.168.31.20:29681', 8)
    check('one P is chosen by prefill_target',
          one.prefill_target()['id'], 'a23')
    check('one D arrives as a list of one',
          [d['addr'] for d in one.decode_targets()],
          ['192.168.31.20:29681'])
    one.beat('a22', free=0)
    check('a full lone decoder is still handed over, for the hand-off '
          'itself to refuse', len(one.decode_targets()), 1)
    clk2.advance(99.0)
    check('and when it dies the list is empty, not stale',
          one.decode_targets(), [])

    print('== solo leaves no trace: an empty table is lawful ==')
    bare = Registry(clock=Clock())
    check('no nodes, no decoders', bare.decode_targets(), [])
    check('no nodes, no prefill', bare.prefill_target(), None)
    check('snapshot still answers', bare.snapshot()['roles'],
          {'prefill': 0, 'decode': 0})

    print('== bad input is refused at the door ==')
    for args in (('x', 'decoder', 'a:1'), ('x', 'decode', ''),
                 ('', 'decode', 'a:1'), ('x', 'decode', 'a:1', -1)):
        try:
            bare.register(*args)
        except ValueError:
            print('  ok   refused %r' % (args,))
        else:
            raise AssertionError('accepted bad registration %r' % (args,))

    print('\nALL MEMBERSHIP TESTS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
