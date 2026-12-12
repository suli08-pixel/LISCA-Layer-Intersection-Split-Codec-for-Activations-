"""transport.py — доставка wire-кадров. Кадр: 4 Б длина (big-endian) + payload.

Loopback — демо на одной машине; TCP — сплит голова/хвост по сети. Интерфейс
одинаковый: замени транспорт, протокол и кодек не трогаем.
"""
from __future__ import annotations

import socket
import struct

from .base import Transport


class LoopbackTransport(Transport):
    def __init__(self):
        self._buf = None

    def send(self, data: bytes) -> None:
        self._buf = struct.pack(">I", len(data)) + data

    def recv(self) -> bytes:
        assert self._buf is not None, "хвост вызвал recv до send"
        ln = struct.unpack(">I", self._buf[:4])[0]
        data = self._buf[4:4 + ln]
        self._buf = None
        return data


class TcpTransport(Transport):
    """mode='head' — connect; mode='tail' — listen-once-accept."""

    def __init__(self, host: str, port: int, mode: str = "head"):
        if mode == "tail":
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((host, port))
            srv.listen(1)
            self._sock, _ = srv.accept()
            srv.close()
        else:
            self._sock = socket.create_connection((host, port), timeout=30)

    def send(self, data: bytes) -> None:
        self._sock.sendall(struct.pack(">I", len(data)) + data)

    def recv(self) -> bytes:
        hdr = self._recvn(4)
        ln = struct.unpack(">I", hdr)[0]
        return self._recvn(ln)

    def _recvn(self, n: int) -> bytes:
        chunks = []
        got = 0
        while got < n:
            c = self._sock.recv(n - got)
            if not c:
                raise ConnectionError("peer closed")
            chunks.append(c)
            got += len(c)
        return b"".join(chunks)

    def close(self) -> None:
        self._sock.close()
