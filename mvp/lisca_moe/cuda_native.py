"""cuda_native.py — настоящий CUDA C++ бэкенд провода (T25, 12.12.2026).

«Ядро нужно на cuda!» (Костя, 12:11). wire_kernel.cu компилируется nvcc в .cubin
(host-линковка/MSVC не нужны) и запускается через CUDA driver API (ctypes) в
контексте torch. Профиль ядра: dsv2lite (experts<=64, topk=6, 84 бита/запись).

Самотест: python -m lisca_moe.cuda_native — против numpy-эталона.
"""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from .base import WireBackend, register_backend

K, BID, RB = 6, 6, 84  # профиль dsv2lite; сверяется в __init__


def _load_driver() -> ctypes.CDLL:
    for name in ("nvcuda.dll", "libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("CUDA driver library not found")


def _check(res: int, what: str) -> None:
    if res != 0:
        raise RuntimeError(f"{what} failed: CUDA error {res}")


class CudaCIdWire(WireBackend):
    """CUDA C++ ядра: 1 поток = 1 байт (encode), 1 поток = 1 запись (decode)."""

    def __init__(self, experts: int = 64, topk: int = 6, device: str | None = None,
                 nvcc: str = "nvcc"):
        if torch is None:
            raise RuntimeError("torch required")
        assert experts <= (1 << BID) and topk == K, "ядро специализирована под dsv2lite (64E, topk=6)"
        self.experts, self.topk = experts, topk
        self.bid = BID
        self.record_bits = RB
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.dev.type != "cuda":
            raise RuntimeError("idwire_cudac requires a CUDA device")
        torch.zeros(1, device=self.dev)  # поднять primary context
        self.drv = _load_driver()
        self._load_module()
        self._get_functions()

    # ---- загрузка модуля: cubin/ptx из кэша, иначе nvcc (cubin → ptx) ----
    def _load_module(self) -> None:
        major, minor = torch.cuda.get_device_capability(self.dev)
        sm = f"{major}{minor}"
        cache = Path(__file__).with_name("cache")
        blob = None
        for name in (f"wire_sm_{sm}.cubin", f"wire_sm_{sm}.ptx"):
            p = cache / name
            if p.exists():
                blob = p.read_bytes()
                break
        if blob is None:
            src = Path(__file__).with_name("wire_kernel.cu")
            cache.mkdir(exist_ok=True)
            cubin = cache / f"wire_sm_{sm}.cubin"
            try:  # cubin требует хост-линковщик (cl на Windows) — пробуем, потом ptx
                subprocess.run(["nvcc", "-cubin", "-arch", f"sm_{sm}", "-O3",
                                "-o", str(cubin), str(src)], check=True, capture_output=True, text=True)
                blob = cubin.read_bytes()
            except Exception:
                ptx = cache / f"wire_sm_{sm}.ptx"
                subprocess.run(["nvcc", "-ptx", "-arch", f"compute_{sm}", "-O3",
                                "-o", str(ptx), str(src)], check=True, capture_output=True, text=True)
                blob = ptx.read_bytes()
        self._mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(blob, len(blob))
        _check(self.drv.cuDevicePrimaryCtxRetain(ctypes.byref(ctx := ctypes.c_void_p()), 0),
               "cuDevicePrimaryCtxRetain")
        _check(self.drv.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        _check(self.drv.cuModuleLoadData(ctypes.byref(self._mod), buf), "cuModuleLoadData")

    def _get_functions(self) -> None:
        d = self.drv
        def getfn(name: str) -> ctypes.c_void_p:
            f = ctypes.c_void_p()
            _check(d.cuModuleGetFunction(ctypes.byref(f), self._mod, name.encode()),
                   f"cuModuleGetFunction({name})")
            return f
        self._f_pack = getfn("pack_kernel")
        self._f_unpack = getfn("unpack_kernel")

    # ---- запуск ----
    def _launch(self, fn, n_threads: int, params_ptrs: list) -> None:
        block = 128
        grid = (n_threads + block - 1) // block
        hold = []  # держать аргументы живыми до cuLaunchKernel
        arr = (ctypes.c_void_p * len(params_ptrs))()
        for i, p in enumerate(params_ptrs):
            if isinstance(p, ctypes.c_void_p) or isinstance(p, ctypes.c_uint32):
                hold.append(p)
                arr[i] = ctypes.cast(ctypes.byref(p), ctypes.c_void_p)
            else:
                cp = ctypes.c_void_p(p)
                hold.append(cp)
                arr[i] = ctypes.cast(ctypes.byref(cp), ctypes.c_void_p)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        _check(self.drv.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0,
                                       ctypes.c_void_p(stream), arr, None),
               "cuLaunchKernel")

    def raw_bytes(self, L: int, N: int) -> int:
        return (L * N * RB + 7) // 8

    def encode(self, ids: np.ndarray, w: np.ndarray, ret_tensor: bool = False):
        L, N, k = ids.shape
        assert k == K and int(ids.max()) < self.experts
        ids32 = torch.from_numpy(np.ascontiguousarray(ids, dtype=np.int32)).to(self.dev)
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64)).to(self.dev)
        wq = torch.round(wt * 255.0).clamp_(0, 255).to(torch.uint8)
        total = L * N * RB
        nb = (total + 7) // 8
        out = torch.empty((nb + 1,), dtype=torch.uint8, device=self.dev)  # +1 слак под get_bits
        self._launch(self._f_pack, nb,
                     [ids32.data_ptr(), wq.data_ptr(), out.data_ptr(),
                      ctypes.c_uint32(total)])
        if ret_tensor:
            return out[:nb]
        return out[:nb].cpu().numpy().tobytes()

    def decode(self, wire, shape):
        L, N, k = shape
        nrec = L * N
        if isinstance(wire, (bytes, bytearray, memoryview)):
            data = torch.frombuffer(bytearray(wire), dtype=torch.uint8).to(self.dev)
        else:
            data = wire
        nb = (nrec * RB + 7) // 8
        assert data.numel() >= nb
        ids = torch.empty((nrec * K,), dtype=torch.int32, device=self.dev)
        wq = torch.empty((nrec * K,), dtype=torch.uint8, device=self.dev)
        # слак: последний get_bits читает +1 байт; копипастаем хвост, если его нет
        if data.numel() == nb:
            padded = torch.empty((nb + 1,), dtype=torch.uint8, device=self.dev)
            padded[:nb] = data
            padded[nb] = 0
            data = padded
        self._launch(self._f_unpack, nrec,
                     [data.data_ptr(), ids.data_ptr(), wq.data_ptr(), ctypes.c_uint32(nrec)])
        return (ids.view(L, N, K).to(torch.int64).cpu().numpy(),
                wq.view(L, N, K).cpu().numpy().astype(np.float64) / 255.0)


def _selftest() -> int:
    from .wire import IdWire
    rng = np.random.default_rng(7)
    L, N, k, E = 26, 128, 6, 64
    ids = np.sort(rng.integers(0, E, size=(L, N, k)), axis=-1).astype(np.int64)
    w = rng.random((L, N, k))
    ref, cw = IdWire(experts=E, topk=k), CudaCIdWire(experts=E, topk=k)
    b = cw.encode(ids, w)
    ok1 = b == ref.encode(ids, w)
    i2, w2 = cw.decode(b, (L, N, k))
    ok2 = bool((i2 == ids).all())
    ok3 = bool(np.array_equal(w2, ref.decode(ref.encode(ids, w), (L, N, k))[1]))
    # decode с tensor-входа (путь без D2H)
    i3, _ = cw.decode(cw.encode(ids, w, ret_tensor=True), (L, N, k))
    ok4 = bool((i3 == ids).all())
    print(f"device={cw.dev} byte-identical={ok1} ids_exact={ok2} weights_exact={ok3} tensor-decode={ok4}")
    return 0 if (ok1 and ok2 and ok3 and ok4) else 1


if torch is not None and torch.cuda.is_available():
    register_backend("idwire_cudac")(CudaCIdWire)


if __name__ == "__main__":
    import sys
    sys.exit(_selftest())
