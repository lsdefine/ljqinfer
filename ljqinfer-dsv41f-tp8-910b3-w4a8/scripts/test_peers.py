
"""Does a prefill node dial the right decode host?  No engine involved."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from strategy.handoff import decode_peers, hosts_with_role

FILE = hosts_with_role('decode')
print('config says:', FILE)

BOARD = {'nodes': []}

class Hand(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(BOARD).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass

srv = HTTPServer(('127.0.0.1', 0), Hand)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = 'http://127.0.0.1:%d' % port
ok = 0

# 1. board lists two decodes; the emptier one must come first
BOARD['nodes'] = [
    {'id': 'busy', 'role': 'decode', 'addr': '10.0.0.1:29681', 'slots': 8, 'free': 2},
    {'id': 'idle', 'role': 'decode', 'addr': '10.0.0.2:29681', 'slots': 8, 'free': 7},
    {'id': 'p0',   'role': 'prefill', 'addr': '10.0.0.9:29681', 'slots': 0, 'free': 0},
]
got = decode_peers(front=URL)
assert got == ['10.0.0.2', '10.0.0.1'], got
ok += 1; print('1 emptiest-first, prefill ignored ->', got)

# 2. board up but no decode beating yet: fall back to the file
BOARD['nodes'] = [{'id': 'p0', 'role': 'prefill', 'addr': '10.0.0.9:29681'}]
got = decode_peers(front=URL)
assert got == FILE, got
ok += 1; print('2 empty board -> file:', got)

# 3. front end not listening at all: fall back to the file
got = decode_peers(front='http://127.0.0.1:1')
assert got == FILE, got
ok += 1; print('3 front down -> file:', got)

# 4. garbage on the wire must not raise either
BOARD['nodes'] = 'not-a-list'
got = decode_peers(front=URL)
assert got == FILE, got
ok += 1; print('4 garbage -> file:', got)

# 5. single live decode: that is what a 1P1D run must dial
BOARD['nodes'] = [{'id': 'd0', 'role': 'decode',
                   'addr': '192.168.31.20:29681', 'slots': 8, 'free': 8}]
got = decode_peers(front=URL)
assert got == ['192.168.31.20'], got
ok += 1; print('5 one decode ->', got)

srv.shutdown()
print('PEERS_TESTS_OK', ok)
