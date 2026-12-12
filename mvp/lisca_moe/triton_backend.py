"""T24 — Triton-ядра expert-ID провода (12.12.2026, «Cuda ядро?» 12:01 МСК).

Два ядра на encode (поля->бит-поток, бит-поток->байты), два на decode. Формат
байт-в-байт IdWire (84 бита/запись dsv2lite). Корректность против numpy-эталона,
скорость против torch-скелета (24.1 M tok/s) — предрегистрировано: вердикт по
M tok/s после прогрева, 20 повторов, cudaEvents/sync.

Запуск на Honor: python t24_triton_kernel.py
"""
from __future__ import annotations

import math
import time

import numpy as np

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:  # triton опционален (Windows/без GPU)
    torch = triton = tl = None

if triton is None:
    class _NoTriton:
        @staticmethod
        def jit(fn):
            return fn
    triton = _NoTriton()


from .base import WireBackend, register_backend


@triton.jit
def fields_to_bits(ids_ptr, wq_ptr, bits_ptr, total,
                   B: tl.constexpr, K: tl.constexpr, BID: tl.constexpr, RB: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * B + tl.arange(0, B)
    mask = idx < total
    rec = idx // RB
    off = idx - rec * RB
    IDW: tl.constexpr = K * BID
    is_id = off < IDW
    j_id = off // BID
    b_id = off - j_id * BID
    j_w = (off - IDW) // 8
    b_w = off - IDW - j_w * 8
    idv = tl.load(ids_ptr + rec * K + j_id, mask=mask & is_id, other=0)
    wv = tl.load(wq_ptr + rec * K + j_w, mask=mask & (~is_id), other=0)
    bit = tl.where(is_id, (idv >> (BID - 1 - b_id)) & 1, (wv >> (7 - b_w)) & 1)
    tl.store(bits_ptr + idx, bit.to(tl.uint8), mask=mask)


@triton.jit
def bits_to_bytes(bits_ptr, out_ptr, nbytes, B: tl.constexpr):
    pid = tl.program_id(0)
    ob = pid * B + tl.arange(0, B)
    mask = ob < nbytes
    base = ob * 8
    v = tl.zeros((B,), dtype=tl.uint16)
    for i in tl.static_range(8):
        b = tl.load(bits_ptr + base + i, mask=mask, other=0).to(tl.uint16)
        v = (v << 1) | b
    tl.store(out_ptr + ob, v.to(tl.uint8), mask=mask)


@triton.jit
def bytes_to_bits(in_ptr, bits_ptr, nbytes, B: tl.constexpr):
    pid = tl.program_id(0)
    ib = pid * B + tl.arange(0, B)
    mask = ib < nbytes
    v = tl.load(in_ptr + ib, mask=mask, other=0).to(tl.uint16)
    for i in tl.static_range(8):
        tl.store(bits_ptr + ib * 8 + i, ((v >> (7 - i)) & 1).to(tl.uint8), mask=mask)


@triton.jit
def bits_to_fields(bits_ptr, ids_ptr, wq_ptr, nslots,
                   B: tl.constexpr, K: tl.constexpr, BID: tl.constexpr, RB: tl.constexpr):
    """Один слот = (rec, j): собирает BID бит ID + 8 бит веса."""
    pid = tl.program_id(0)
    s = pid * B + tl.arange(0, B)
    mask = s < nslots
    rec = s // K
    j = s - rec * K
    base_id = rec * RB + j * BID
    IDW: tl.constexpr = K * BID
    base_w = rec * RB + IDW + j * 8
    idv = tl.zeros((B,), dtype=tl.int32)
    for i in tl.static_range(BID):
        b = tl.load(bits_ptr + base_id + i, mask=mask, other=0).to(tl.int32)
        idv = (idv << 1) | b
    wv = tl.zeros((B,), dtype=tl.int32)
    for i in tl.static_range(8):
        b = tl.load(bits_ptr + base_w + i, mask=mask, other=0).to(tl.int32)
        wv = (wv << 1) | b
    tl.store(ids_ptr + s, idv, mask=mask)
    tl.store(wq_ptr + s, wv.to(tl.uint8), mask=mask)


class TritonIdWire(WireBackend):
    """WireBackend-совместимый бэкенд: 2 ядра encode, 2 ядра decode."""

    def __init__(self, experts: int = 64, topk: int = 6, device: str | None = None):
        self.experts, self.topk = experts, topk
        self.bid = int(math.ceil(math.log2(max(experts, 2))))
        self.record_bits = topk * (self.bid + 8)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def raw_bytes(self, L, N):
        return (L * N * self.record_bits + 7) // 8

    def encode(self, ids, w, ret_tensor: bool = False):
        L, N, k = ids.shape
        ids32 = torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int32)).to(self.dev)
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64)).to(self.dev)
        wq = torch.round(wt * 255.0).clamp_(0, 255).to(torch.uint8)
        recs = L * N
        total = recs * self.record_bits
        nb = (total + 7) // 8
        bits = torch.zeros((nb * 8,), dtype=torch.uint8, device=self.dev)
        B = 1024
        fields_to_bits[(triton.cdiv(total, B),)](ids32, wq, bits, total, B=B, K=k, BID=self.bid,
                                                 RB=self.record_bits, num_warps=4)
        out = torch.empty((nb,), dtype=torch.uint8, device=self.dev)
        bits_to_bytes[(triton.cdiv(nb, B),)](bits, out, nb, B=B, num_warps=4)
        return out if ret_tensor else out.cpu().numpy().tobytes()

    def decode(self, wire, shape):
        L, N, k = shape
        total = L * N * self.record_bits
        nb = (total + 7) // 8
        if isinstance(wire, (bytes, bytearray, memoryview)):
            data = torch.frombuffer(bytearray(wire), dtype=torch.uint8).to(self.dev)
        else:
            data = wire
        bits = torch.empty((nb * 8,), dtype=torch.uint8, device=self.dev)
        B = 1024
        bytes_to_bits[(triton.cdiv(nb, B),)](data, bits, nb, B=B, num_warps=4)
        nslots = L * N * k
        ids = torch.empty((nslots,), dtype=torch.int32, device=self.dev)
        wq = torch.empty((nslots,), dtype=torch.uint8, device=self.dev)
        bits_to_fields[(triton.cdiv(nslots, B),)](bits, ids, wq, nslots, B=B, K=k, BID=self.bid,
                                                  RB=self.record_bits, num_warps=4)
        return (ids.view(L, N, k).to(torch.int64).cpu().numpy(),
                wq.view(L, N, k).cpu().numpy().astype(np.float64) / 255.0)



    def _selftest() -> int:
        from .wire import IdWire
        rng = np.random.default_rng(7)
        L, N, k, E = 26, 128, 6, 64
        ids = np.sort(rng.integers(0, E, size=(L, N, k)), axis=-1).astype(np.int64)
        w = rng.random((L, N, k))
        ref, tw = IdWire(experts=E, topk=k), TritonIdWire(experts=E, topk=k)
        b = tw.encode(ids, w)
        ok1 = b == ref.encode(ids, w)
        i2, w2 = tw.decode(b, (L, N, k))
        ok2 = bool((i2 == ids).all())
        ok3 = bool(np.array_equal(w2, ref.decode(ref.encode(ids, w), (L, N, k))[1]))
        print(f"device={tw.dev} byte-identical={ok1} ids_exact={ok2} weights_exact={ok3}")
        return 0 if (ok1 and ok2 and ok3) else 1


if triton is not None:
    register_backend("idwire_triton")(TritonIdWire)


if __name__ == "__main__":
    import sys
    sys.exit(TritonIdWire._selftest())
