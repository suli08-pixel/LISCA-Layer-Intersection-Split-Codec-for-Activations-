"""cuda_backend.py — CUDA-бэкенд того же 84-битного провода (скелет, 12.12.2026).

Реализует WireBackend поверх torch: векторный pack/unpack бит-потока на GPU,
байт-в-байт совместимый с эталонным IdWire (numpy). Это скелет: functional
parity + самотест против numpy-эталона; кастомное ядро/pinned-async — следующий
шаг, интерфейс выше (transport/demo/entropy) не меняется вообще.

Запуск: python -m lisca_moe.cuda_backend  (самотест на GPU против numpy).
"""
from __future__ import annotations

import time

import numpy as np

from .base import WireBackend, register_backend

try:
    import torch as _torch
except ImportError:  # torch опционален: numpy-путь работает без него
    _torch = None


class CudaIdWire(WireBackend):
    """Тот же формат, что IdWire, но pack/unpack — тензорами (GPU, если есть)."""

    def __init__(self, experts: int = 64, topk: int = 6, device: str | None = None):
        if _torch is None:
            raise RuntimeError("cuda backend requires torch")
        self.experts, self.topk = experts, topk
        import math
        self.bid = int(math.ceil(math.log2(max(experts, 2))))
        self.record_bits = topk * (self.bid + 8)
        self.dev = _torch.device(device or ("cuda" if _torch.cuda.is_available() else "cpu"))
        self._id_shift = _torch.arange(self.bid - 1, -1, -1, dtype=_torch.int64, device=self.dev)
        self._w_shift = _torch.arange(7, -1, -1, dtype=_torch.int64, device=self.dev)
        self._pow2 = _torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=_torch.int16, device=self.dev)
        self._idw = _torch.tensor([1 << (self.bid - 1 - i) for i in range(self.bid)], dtype=_torch.int64, device=self.dev)

    def raw_bytes(self, L: int, N: int) -> int:
        return (L * N * self.record_bits + 7) // 8

    # ---- encode ----
    def encode(self, ids: np.ndarray, w: np.ndarray) -> bytes:
        t = _torch
        L, N, k = ids.shape
        assert k == self.topk and int(ids.max()) < self.experts
        ids_t = t.from_numpy(np.ascontiguousarray(ids, dtype=np.int64)).to(self.dev)
        w_t = t.from_numpy(np.ascontiguousarray(w, dtype=np.float64)).to(self.dev)
        # np.rint = round-half-to-even; torch.round то же
        wq = t.round(w_t * 255.0).clamp_(0, 255).to(t.uint8)

        id_bits = ((ids_t.unsqueeze(-1) >> self._id_shift) & 1).to(t.uint8)   # (L,N,k,bid)
        w_bits = ((wq.unsqueeze(-1).to(t.int16) >> self._w_shift) & 1).to(t.uint8)  # (L,N,k,8)
        rec = t.cat([id_bits.reshape(L, N, -1), w_bits.reshape(L, N, -1)], dim=-1)
        bits = rec.reshape(L * N * self.record_bits)

        total = bits.numel()
        pad = (-total) % 8
        if pad:
            bits = t.cat([bits, t.zeros(pad, dtype=t.uint8, device=self.dev)])
        out = (bits.view(-1, 8).to(t.int16) * self._pow2).sum(dim=1, dtype=t.uint8)
        return out.cpu().numpy().tobytes()

    # ---- decode ----
    def decode(self, data: bytes, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        t = _torch
        L, N, k = shape
        total = L * N * self.record_bits
        assert (total + 7) // 8 == len(data), "wire size mismatch"
        buf = t.frombuffer(bytearray(data), dtype=t.uint8).to(self.dev)
        bits = ((buf.unsqueeze(-1).to(t.int16) >> self._w_shift) & 1).to(t.uint8)
        bits = bits.reshape(-1)[:total].view(L * N, self.record_bits)
        id_part = bits[:, : k * self.bid].view(L, N, k, self.bid).to(t.int64)
        w_part = bits[:, k * self.bid :].view(L, N, k, 8)
        ids = (id_part * self._idw).sum(-1)
        wq = (w_part.to(t.int16) * self._pow2).sum(-1).to(t.uint8)
        return ids.cpu().numpy(), wq.cpu().numpy().astype(np.float64) / 255.0


def _selftest() -> int:
    from .wire import IdWire

    if _torch is None:
        print("torch missing"); return 1
    rng = np.random.default_rng(7)
    L, N, k, E = 26, 128, 6, 64
    ids = np.sort(rng.integers(0, E, size=(L, N, k)), axis=-1).astype(np.int64)
    w = rng.random((L, N, k)).astype(np.float64)

    ref = IdWire(experts=E, topk=k)
    gpu = CudaIdWire(experts=E, topk=k)
    print(f"device={gpu.dev} torch={_torch.__version__}")

    b_ref = ref.encode(ids, w)
    b_gpu = gpu.encode(ids, w)
    ok_bytes = b_ref == b_gpu
    ids_rt, w_rt = gpu.decode(b_gpu, (L, N, k))
    ok_ids = bool((ids_rt == ids).all())
    ok_w = bool(np.array_equal(w_rt, ref.decode(b_ref, (L, N, k))[1]))

    # пропускной способности: скелетная оценка encode на GPU
    if gpu.dev.type == "cuda":
        big = (L, 4096, k)
        ids_b = np.sort(rng.integers(0, E, size=big), axis=-1).astype(np.int64)
        w_b = rng.random(big)
        gpu.encode(ids_b, w_b)  # warmup
        _torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            gpu.encode(ids_b, w_b)
        _torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 20
        tok = big[0] * big[1]
        print(f"enc 26x4096: {dt*1e3:.1f} ms, {tok/dt/1e6:.2f} M tok/s, {tok*273/dt/1e9:.2f} GB wire/s")

    print(f"byte-identical={ok_bytes} ids_exact={ok_ids} weights_exact={ok_w}")
    return 0 if (ok_bytes and ok_ids and ok_w) else 1


if _torch is not None:
    register_backend("idwire_cuda")(CudaIdWire)


if __name__ == "__main__":
    import sys
    sys.exit(_selftest())
