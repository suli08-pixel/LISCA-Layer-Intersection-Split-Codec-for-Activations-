"""wire.py — фиксированный expert-ID провод (T11-формат).

Каждая запись (слой, токен): topk ID по ceil(log2(experts)) бит (порядок —
как у torch.topk: по убыванию лога) + topk softmax-весов по 8 бит (u8 =
round(w*255)). Для dsv2lite: 6*6 + 6*8 = 84 бит = 10.5 байта на пару (слой,токен).

MSB-first бит-поток, конкатенация записей в порядке (слой, токен).
"""
from __future__ import annotations

import math
import numpy as np

from .base import WireBackend, register_backend


def _bits_per_id(experts: int) -> int:
    return int(math.ceil(math.log2(max(experts, 2))))


class IdWire(WireBackend):
    """Эталонный pure-numpy бэкенд. CUDA-версия реализует тот же интерфейс."""

    def __init__(self, experts: int = 64, topk: int = 6):
        self.experts = experts
        self.topk = topk
        self.bid = _bits_per_id(experts)
        self.record_bits = topk * (self.bid + 8)

    # ---- бит-поток ----
    @staticmethod
    def _pack_bits(values: list[tuple[int, int]]) -> bytes:
        acc = 0
        nbits = 0
        out = bytearray()
        for v, b in values:
            acc = (acc << b) | (v & ((1 << b) - 1))
            nbits += b
            while nbits >= 8:
                nbits -= 8
                out.append((acc >> nbits) & 0xFF)
        if nbits:
            out.append((acc << (8 - nbits)) & 0xFF)
        return bytes(out)

    @staticmethod
    def _unpack_bits(data: bytes, spec: list[int]) -> list[int]:
        res = []
        acc = 0
        nbits = 0
        i = 0
        for b in spec:
            while nbits < b:
                acc = (acc << 8) | data[i]
                i += 1
                nbits += 8
            nbits -= b
            res.append((acc >> nbits) & ((1 << b) - 1))
        return res

    def encode(self, ids: np.ndarray, w: np.ndarray) -> bytes:
        L, N, k = ids.shape
        assert k == self.topk and int(ids.max()) < self.experts
        wq = np.clip(np.rint(np.asarray(w, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
        spec = [self.bid] * k + [8] * k
        vals = []
        for li in range(L):
            for ni in range(N):
                vals.extend((int(x), self.bid) for x in ids[li, ni])
                vals.extend((int(x), 8) for x in wq[li, ni])
        return self._pack_bits(vals)

    def decode(self, data: bytes, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        L, N, k = shape
        spec = ([self.bid] * k + [8] * k) * (L * N)
        flat = self._unpack_bits(data, spec)
        ids = np.empty((L, N, k), dtype=np.int64)
        wq = np.empty((L, N, k), dtype=np.uint8)
        step = k * 2
        for li in range(L):
            for ni in range(N):
                base = (li * N + ni) * step
                for j in range(k):
                    ids[li, ni, j] = flat[base + j]
                    wq[li, ni, j] = flat[base + k + j]
        return ids, wq.astype(np.float64) / 255.0

    def raw_bytes(self, L: int, N: int) -> int:
        """Ожидаемый размер провода (для самопроверки бюджета 84 бит/запись)."""
        return (L * N * self.record_bits + 7) // 8


register_backend("idwire_numpy")(IdWire)
