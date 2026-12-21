"""Two-rank host-staged messages on a private TCP network."""

import hmac
import json
import os
import socket
import struct
import zlib
from enum import IntEnum

RANKS = range(2)
COORD = 2
ANY = 255
TIMEOUT = 60
CHUNK = 256 * 1024
HEADER = struct.Struct("<BQIBBBBIIQI")
SCHEMAS = ("json-v1", "trades:<qiqqi", "labels:<ii", "groups:<iqQ")
WIDTHS = (0, 32, 8, 20)


class Stage(IntEnum):
    HELLO = 1
    REGISTER = 2
    PLAN = 3
    INPUT_COUNTS = 4
    INPUT = 5
    PARTIAL_COUNTS = 6
    PARTIALS = 7
    ACK = 8
    RESULT = 9
    DROP = 10


def address(value):
    host, port = value.rsplit(":", 1)
    if not host or not 0 <= int(port) <= 65535:
        raise ValueError("expected host:port")
    return host.strip("[]"), int(port)


def session_key():
    # Use a fresh launcher-provided secret per query. Authentication prevents
    # forged control messages. The network must provide confidentiality.
    key = os.environ.get("WARPDB_SESSION_TOKEN", "").encode()
    if len(key) < 32:
        raise ValueError("WARPDB_SESSION_TOKEN must contain at least 32 random characters")
    return key


def read_exact(sock, length):
    data = bytearray()
    while len(data) < length:
        part = sock.recv(length - len(data))
        if not part:
            raise ConnectionError("peer exited before completing exchange")
        data.extend(part)
    return bytes(data)


class Peer:
    def __init__(self, sock, query, attempt):
        self.sock = sock
        self.key = session_key()
        self.query = query
        self.attempt = attempt
        self.sent = self.received = 0
        sock.settimeout(TIMEOUT)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def header(self, stage, src, dst, seq, exchange, rows, length):
        fingerprint = zlib.crc32(SCHEMAS[exchange].encode())
        return HEADER.pack(1, self.query, self.attempt, stage, exchange, src, dst,
                           seq, fingerprint, rows, length)

    def send(self, stage, src, dst, data, exchange=0, rows=0):
        payload = data if exchange else json.dumps(data, separators=(",", ":")).encode()
        if len(payload) > CHUNK or (exchange and len(payload) != rows * WIDTHS[exchange]):
            raise ValueError("invalid outgoing batch length")
        message = self.header(stage, src, dst, self.sent, exchange, rows, len(payload)) + payload
        self.sock.sendall(message + hmac.digest(self.key, message, "sha256"))
        self.sent += 1

    def receive(self, stage, src, dst, exchange=0, rows=0):
        header = read_exact(self.sock, HEADER.size)
        _, query, _, _, _, sender, _, _, _, _, length = HEADER.unpack(header)
        # INVARIANT: the schedule fixes the row count and schema before a
        # payload can be allocated. Never trust the remote byte count alone.
        if length > CHUNK or (exchange and length != rows * WIDTHS[exchange]):
            raise ValueError("invalid incoming batch length")
        if stage == Stage.HELLO:
            self.query = query
        if stage == Stage.REGISTER and sender in RANKS:
            src = sender
        if header != self.header(stage, src, dst, self.received, exchange, rows, length):
            raise ValueError("wrong message identity, schema, attempt or sequence")
        payload = read_exact(self.sock, length)
        signature = read_exact(self.sock, 32)
        if not hmac.compare_digest(signature, hmac.digest(self.key, header + payload, "sha256")):
            raise ValueError("unauthenticated cluster message")
        self.received += 1
        if stage == Stage.REGISTER:
            self.rank = sender
        return payload if exchange else json.loads(payload)
