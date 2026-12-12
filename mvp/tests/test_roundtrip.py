"""Синтетические тесты рабочего круга (без модели): pytest projects/lisca-moe/tests."""
import numpy as np

from lisca_moe.wire import IdWire
from lisca_moe.entropy import encode_frame, decode_frame
from lisca_moe.predictor import route_stats


def test_wire_roundtrip_exact():
    rng = np.random.default_rng(7)
    L, N, k, E = 3, 17, 6, 64
    ids = rng.integers(0, E, size=(L, N, k)).astype(np.int64)
    w = rng.dirichlet(np.ones(k), size=(L, N))
    wire = IdWire(experts=E, topk=k)
    data = wire.encode(ids, w)
    assert len(data) == wire.raw_bytes(L, N) == (L * N * 84 + 7) // 8
    ids2, w2 = wire.decode(data, (L, N, k))
    assert (ids == ids2).all()
    assert np.abs(w - w2).max() <= 1 / 255.0 + 1e-12


def test_entropy_lossless():
    rng = np.random.default_rng(11)
    codes = rng.integers(0, 64, size=5000).astype(np.int64)
    frame = encode_frame(codes, with_table=True)
    rec = decode_frame(frame, len(codes))
    assert (codes == rec).all()


def test_route_stats_shape():
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 64, size=(2, 10, 6))
    s = route_stats(ids)
    assert set(s) == {"p_stay_top1_mean", "iou_topk_mean", "coverage_fullk_mean", "samples"}
    assert s["samples"] == 2 * 9
