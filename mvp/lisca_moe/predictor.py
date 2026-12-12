"""predictor.py — хвостовые предикторы маршрута (пассивный baseline T11).

Хвост, считая эксперты, хотел бы не ждать ID-поток, а угадать его. Метрики
идентичны T11: p_stay_top1 (top-1 совпадает с предыдущим токеном), IoU топ-k
множеств соседних токенов, coverage (реальный топ-k ⊆ предсказанного множества).
"""
from __future__ import annotations

import numpy as np

from .base import RoutePredictor


class PersistencePredictor(RoutePredictor):
    """Прогноз на токен t = множество ID токена t-1 (тот же слой)."""

    def predict(self, prev_ids: np.ndarray) -> np.ndarray:
        return prev_ids


def route_stats(ids: np.ndarray) -> dict:
    """ids: (L, N, k) int. Возвращает метрики T11 по всем MoE-слоям."""
    L, N, k = ids.shape
    p_stay = 0
    inter = 0
    cov = 0
    n = 0
    for li in range(L):
        for t in range(1, N):
            a = set(ids[li, t - 1].tolist())
            b = set(ids[li, t].tolist())
            p_stay += int(ids[li, t, 0] == ids[li, t - 1, 0])
            inter += len(a & b) / len(a | b)
            cov += int(b <= a)
            n += 1
    return {"p_stay_top1_mean": round(p_stay / n, 4),
            "iou_topk_mean": round(inter / n, 4),
            "coverage_fullk_mean": round(cov / n, 4),
            "samples": n}
