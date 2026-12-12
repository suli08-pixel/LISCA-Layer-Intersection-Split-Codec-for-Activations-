"""entropy.py — rANS order-0 (перенесён из t16/t17, round-trip верифицирован там же).

Потеря-free надстройка над любым потоком байтов/символов. Таблица order-0
статическая: в MVP стоимость таблицы (256×12 бит ≈ 384 Б) учитывается в
`encode(..., with_table=True)` и репортится в демо честно.
"""
from __future__ import annotations

import numpy as np

M = 1 << 12
MASK = M - 1


def build_model(codes: np.ndarray):
    cnt = np.bincount(np.asarray(codes, dtype=np.int64), minlength=256).astype(np.int64)
    cnt = np.maximum(cnt, 1)
    freq = (cnt * M) // cnt.sum()
    freq = np.maximum(freq, 1)
    diff = M - freq.sum()
    j = int(np.argmax(freq))
    freq[j] += diff
    while freq.min() < 1:
        k = int(np.argmin(freq))
        freq[k] = 1
        freq[j] -= 1
        j = int(np.argmax(freq))
    cum = np.zeros(256, dtype=np.int64)
    cum[1:] = np.cumsum(freq)[:-1]
    return freq.astype(np.uint16), cum.astype(np.uint16)


def rans_encode(codes: np.ndarray, freq, cum) -> bytes:
    state = np.uint64(1) << np.uint64(32)
    out = bytearray()
    freq_l = freq.tolist()
    cum_l = cum.tolist()
    for sym in reversed(np.asarray(codes, dtype=np.int64).tolist()):
        f = freq_l[sym]
        c = cum_l[sym]
        x_max = ((0xFFFFFFFF // M) * f) << 8
        while state >= np.uint64(x_max):
            out.append(int(state & np.uint64(0xFF)))
            state >>= np.uint64(8)
        state = np.uint64(((int(state) // int(f)) * int(M) + (int(state) % int(f)) + int(c)))
    for _ in range(8):
        out.append(int(state & np.uint64(0xFF)))
        state >>= np.uint64(8)
    return bytes(out)


def rans_decode(stream: bytes, n: int, freq, cum) -> np.ndarray:
    pos = len(stream)
    state = 0
    for _ in range(8):
        pos -= 1
        state = (state << 8) | stream[pos]
    slots = np.zeros(M, dtype=np.uint8)
    for s in range(256):
        slots[cum[s]:cum[s] + freq[s]] = s
    freq_l = freq.tolist()
    cum_l = cum.tolist()
    out = np.empty(n, dtype=np.uint8)
    for k in range(n):
        slot = int(state) & MASK
        sym = int(slots[slot])
        out[k] = sym
        f = freq_l[sym]
        c = cum_l[sym]
        state = (f * (int(state) >> 12)) + slot - c
        while state < (np.uint64(1) << np.uint64(32)) and pos > 0:
            pos -= 1
            state = (state << 8) | stream[pos]
    return out


def encode_frame(codes: np.ndarray, with_table: bool = True) -> bytes:
    """Кадрированный поток: [1 Б флаг таблицы][таблица?][rANS-поток]."""
    codes = np.asarray(codes, dtype=np.int64).astype(np.uint8)
    freq, cum = build_model(codes)
    body = rans_encode(codes, freq, cum)
    if not with_table:
        return b"\x00" + body
    tbl = np.empty(512, dtype=np.uint16)
    tbl[0::2] = freq
    tbl[1::2] = cum
    return b"\x01" + tbl.tobytes() + body  # таблица 512×uint16 = 1024 байта


def decode_frame(frame: bytes, n: int) -> np.ndarray:
    has_tbl = frame[0] == 1
    off = 1
    if has_tbl:
        tbl = np.frombuffer(frame[1:1025], dtype=np.uint16)
        freq = tbl[0::2].copy()
        cum = tbl[1::2].copy()
        off = 1025
    else:
        raise ValueError("shared-table mode не зашит в MVP")
    return rans_decode(frame[off:], n, freq, cum)
