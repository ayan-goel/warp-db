"""Private, authenticated, ordered request and result frames for host ranks."""

import hmac
import json
import socket
import struct

from cluster.wire import read_exact

HEADER = struct.Struct("<QII")
LIMIT = 1 << 20


class Channel:
    def __init__(self, sock, secret, rank, leader):
        self.sock, self.secret, self.rank = sock, secret, rank
        self.side = int(leader)
        self.sent = self.received = 0
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(150)

    def send(self, payload):
        if len(payload) > LIMIT:
            raise ValueError("oversized host message")
        body = HEADER.pack(self.sent, self.rank * 2 + self.side, len(payload)) + payload
        self.sock.sendall(body + hmac.digest(self.secret, body, "sha256"))
        self.sent += 1

    def receive(self, size=None):
        # A unique key per run plus direction, peer and sequence binds each
        # result to its request. Reject malformed sizes before reading payloads.
        header = read_exact(self.sock, HEADER.size)
        seq, source, length = HEADER.unpack(header)
        if (seq != self.received or source != self.rank * 2 + 1 - self.side
                or length > LIMIT or (size is not None and length != size)):
            raise ValueError("out-of-order or malformed host frame")
        body = read_exact(self.sock, length + 32)
        signature = hmac.digest(self.secret, header + body[:-32], "sha256")
        if not hmac.compare_digest(signature, body[-32:]):
            raise ValueError("unauthenticated host frame")
        self.received += 1
        return body[:-32]

    def publish(self, record):
        self.send(json.dumps(record, allow_nan=False).encode())

    def collect(self):
        return json.loads(self.receive())


def connect(stack, queue, rank, width, secret):
    # The rendezvous queue contains only private endpoints. A queue relay
    # would change the latency being measured, so connection failures abort.
    if rank:
        endpoint = queue.get(partition=f"address-{rank}", timeout=150)
        sock = stack.enter_context(socket.create_connection(endpoint, timeout=15))
        return [Channel(sock, secret, rank, False)]
    address = socket.getaddrinfo("i6pn.modal.local", None, socket.AF_INET6)[0][4][0]
    channels = []
    with socket.create_server((address, 0), family=socket.AF_INET6) as server:
        server.settimeout(150)
        for i in range(1, width):
            queue.put((address, server.getsockname()[1]), partition=f"address-{i}")
            sock = stack.enter_context(server.accept()[0])
            channels.append(Channel(sock, secret, i, True))
    return channels
