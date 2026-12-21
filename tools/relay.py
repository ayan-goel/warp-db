"""Carry a rank's authenticated TCP stream over a short-lived private queue."""

from concurrent.futures import ThreadPoolExecutor
import secrets
import socket
import time


def probe(queue):
    address = None
    nonce = secrets.token_bytes(24)
    try:
        address = socket.getaddrinfo("i6pn.modal.local", None, socket.AF_INET6)[0][4][0]
        server = socket.create_server((address, 0), family=socket.AF_INET6)
    except OSError:
        queue.put(None, partition="probe")
        return None
    with server:
        server.settimeout(10)
        queue.put((address, server.getsockname()[1], nonce), partition="probe")
        try:
            conn, _ = server.accept()
            with conn:
                conn.settimeout(5)
                if conn.recv(len(nonce), socket.MSG_WAITALL) == nonce:
                    return address
        except OSError:
            pass
    return None


def respond(queue):
    challenge = queue.get(partition="probe", timeout=180)
    if challenge:
        address, port, nonce = challenge
        try:
            with socket.create_connection((address, port), timeout=6) as conn:
                conn.sendall(nonce)
        except OSError:
            # Only the listener decides which route to use. The normal
            # authenticated registration still runs on either route.
            return


def forward(queue, sock, prefix, side):
    sock.settimeout(65)

    def upload():
        while True:
            data = sock.recv(256 * 1024)
            queue.put(data, partition=f"{prefix}-{side}", timeout=65)
            if not data:
                return

    with ThreadPoolExecutor(max_workers=1) as pool:
        sender = pool.submit(upload)
        try:
            while True:
                data = queue.get(partition=f"{prefix}-{1-side}", timeout=65)
                if not isinstance(data, bytes):
                    raise ValueError("missing relay chunk")
                # Carry EOF in order. The coordinator must see the failed
                # rank disconnect even when no payload batch was sent.
                if not data:
                    sock.shutdown(socket.SHUT_WR)
                    break
                sock.sendall(data)
            sender.result()
        finally:
            sock.close()


def connect(port):
    # The native coordinator process may still be starting during the first dial.
    deadline = time.monotonic() + 10
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=5)
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def run(queue, index, retry, side, execute):
    # Keep all listener sockets local. A separate FIFO per case, attempt and
    # direction prevents leftover chunks from entering a fresh connection.
    port = 7300 + index
    with ThreadPoolExecutor(max_workers=1) as pool:
        server = socket.create_server(("127.0.0.1", 0)) if side else None
        try:
            if server:
                server.settimeout(65)
                port = server.getsockname()[1]
            task = pool.submit(execute, f"127.0.0.1:{port}")
            for attempt in range(1 + int(retry)):
                sock = server.accept()[0] if server else connect(port)
                forward(queue, sock, f"case-{index}-{attempt}", side)
            return task.result()
        finally:
            if server:
                server.close()
