"""Beacon against a fake front end: no socket, no device, no waiting."""
import sys
import time

from beacon import Beacon

FAILS = 0


class FakeFront:
    """Records what the beacon says; can pretend to restart or to die."""

    def __init__(self):
        self.calls = []
        self.known = set()
        self.dead = False

    def post(self, url, body, timeout=None):
        if self.dead:
            raise OSError('connection refused')
        kind = url.rsplit('/', 1)[-1]
        self.calls.append((kind, dict(body)))
        if kind == 'register':
            self.known.add(body['id'])
            return {'ok': True, 'ttl': 15.0}
        if kind == 'beat':
            return {'ok': body['id'] in self.known}
        return {'ok': True}


def check(name, got, want):
    global FAILS
    if got == want:
        print('  ok   %s' % name)
    else:
        FAILS += 1
        print('  FAIL %s\n    got  %r\n    want %r' % (name, got, want))


def waitfor(predicate, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def main():
    front = FakeFront()
    b = Beacon('http://front:8001', 'd-a22', 'decode', '10.0.0.20:29681',
               slots=8, period=0.02, poster=front.post)

    print('== it announces itself, unasked ==')
    b.start()
    check('registered', waitfor(lambda: b.registered), True)
    kind, body = front.calls[0]
    check('first call is register', kind, 'register')
    check('it reports role', body['role'], 'decode')
    check('it reports where to reach it', body['addr'], '10.0.0.20:29681')
    check('it reports capacity', body['slots'], 8)

    print('== the engine loop only stores an integer ==')
    b.update(3)
    check('free slots travel', waitfor(
        lambda: any(k == 'beat' and v.get('free') == 3
                    for k, v in front.calls)), True)

    print('== a front end that restarted gets re-announced to ==')
    front.known.clear()
    before = sum(1 for k, _ in front.calls if k == 'register')
    check('re-registered without an operator', waitfor(
        lambda: sum(1 for k, _ in front.calls if k == 'register') > before),
        True)

    print('== a front end that dies does not stop decoding ==')
    front.dead = True
    time.sleep(0.1)
    b.update(7)                      # the engine loop keeps working happily
    check('beacon noticed the outage', waitfor(
        lambda: not b.registered), True)
    front.dead = False
    check('and recovers by itself', waitfor(lambda: b.registered), True)

    print('== stopping says goodbye ==')
    b.stop()
    check('unregistered on exit', front.calls[-1][0], 'unregister')

    print('\n%s' % ('ALL BEACON TESTS PASSED' if not FAILS
                    else '%d FAILURES' % FAILS))
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
