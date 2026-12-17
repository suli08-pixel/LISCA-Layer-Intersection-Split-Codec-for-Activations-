"""demo.py — рабочий круг: capture (.pt) → wire → транспорт → decode → метрики T11.

Использование:
  lisca-moe roundtrip --capture capture.pt [--tcp host:port]
  lisca-moe stats     --capture capture.pt        # только метрики маршрутизации
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from .entropy import encode_frame, decode_frame
from .predictor import route_stats
from .transport import LoopbackTransport, TcpTransport
from .base import get_backend
from .wire import IdWire


def _load_capture(path: str):
    try:
        import torch
    except ImportError as e:
        sys.exit("capture loading needs torch: pip install 'lisca-moe[capture]'")
    d = torch.load(path, map_location="cpu")
    ids = d["ids"].numpy().astype(np.int64)
    w = d["w"].numpy().astype(np.float64)
    return ids, w, d["meta"]


def roundtrip(capture: str, tcp: str | None = None, entropy: bool = True, backend: str = "idwire_numpy") -> int:
    ids, w, meta = _load_capture(capture)
    L, N, k = ids.shape
    experts = int(meta["experts"])
    if backend == "idwire_cuda":
        from . import cuda_backend  # noqa: F401 — регистрирует idwire_cuda
    elif backend == "idwire_triton":
        from . import triton_backend  # noqa: F401 — регистрирует idwire_triton
    elif backend == "idwire_cudac":
        from . import cuda_native  # noqa: F401 — регистрирует idwire_cudac
    wire = get_backend(backend, experts=experts, topk=k)

    t0 = time.time()
    payload = wire.encode(ids, w)
    t_enc = time.time() - t0
    assert len(payload) == wire.raw_bytes(L, N), "нарушение бюджета 84 бит/запись"

    ent_frame = ent_ids = None
    if entropy:
        t0 = time.time()
        ent_frame = encode_frame(ids.reshape(-1))
        t_ent = time.time() - t0

    # транспорт
    tx = LoopbackTransport()
    if tcp:
        host, port = tcp.split(":")
        tx = TcpTransport(host, int(port), mode="head")
    tx.send(payload)
    rx_payload = tx.recv()
    assert rx_payload == payload, "транспорт исказил кадр"

    t0 = time.time()
    ids2, w2 = wire.decode(rx_payload, (L, N, k))
    t_dec = time.time() - t0

    ok_ids = bool((ids == ids2).all())
    w_err = float(np.abs(w - w2).max())

    ent_ok = None
    if ent_frame is not None:
        rec = decode_frame(ent_frame, ids.size)
        ent_ok = bool((ids.reshape(-1) == rec).all())

    stats = route_stats(ids)

    bits_rec = wire.record_bits
    report = {
        "model": meta.get("model"), "L": L, "N": N, "k": k, "experts": experts,
        "roundtrip_ids_exact": ok_ids,
        "weights_max_err": round(w_err, 5),
        "wire_bytes": len(payload),
        "wire_bits_per_record": bits_rec,
        "wire_bytes_per_token": round(len(payload) / N, 2),
        "entropy_frame_bytes": len(ent_frame) if ent_frame else None,
        "entropy_ratio": round(len(payload) / len(ent_frame), 3) if ent_frame else None,
        "entropy_lossless": ent_ok,
        "routing_stats": stats,
        "timings_s": {"encode": round(t_enc, 3), "decode": round(t_dec, 3)},
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))
    good = ok_ids and w_err <= 1 / 127.5 + 1e-9 and (ent_ok is not False)
    print("ROUNDTRIP:", "OK" if good else "FAIL", file=sys.stderr)
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(prog="lisca-moe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rt = sub.add_parser("roundtrip", help="wire encode->transport->decode->метрики")
    rt.add_argument("--capture", required=True)
    rt.add_argument("--tcp", default=None, help="host:port, режим головы")
    rt.add_argument("--no-entropy", action="store_true")
    rt.add_argument("--backend", default="idwire_numpy", help="idwire_numpy | idwire_cuda | idwire_triton")
    st = sub.add_parser("stats", help="только метрики маршрутизации")
    st.add_argument("--capture", required=True)
    a = ap.parse_args()
    if a.cmd == "stats":
        ids, _, _ = _load_capture(a.capture)
        print(json.dumps(route_stats(ids), ensure_ascii=False, indent=1))
        return 0
    return roundtrip(a.capture, a.tcp, entropy=not a.no_entropy, backend=a.backend)


if __name__ == "__main__":
    raise SystemExit(main())
