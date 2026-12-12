"""Interfaces. Единственная точка, где CUDA вставляется, не трогая остальное.

Бэкенды регистрируются по имени; demo/транспорт работают только с интерфейсами.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class WireBackend(ABC):
    """Кодирует/декодирует поток маршрутизации одного профиля (experts, topk).

    encode(ids: (L,N,k) int, w: (L,N,k) float in [0,1]) -> bytes
    decode(data: bytes, L, N, k) -> (ids int64, w float)
    ID должны восстанавливаться точно; веса — в пределах форматного кванта.
    """

    @abstractmethod
    def encode(self, ids: np.ndarray, w: np.ndarray) -> bytes: ...

    @abstractmethod
    def decode(self, data: bytes, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]: ...


class RoutePredictor(ABC):
    """Хвост: предсказывает топ-k множество следующего токена по истории."""

    @abstractmethod
    def predict(self, prev_ids: np.ndarray) -> np.ndarray: ...


class Transport(ABC):
    """Доставка байтов от головы к хвосту. Кадр = длина (4 Б big-endian) + payload."""

    @abstractmethod
    def send(self, data: bytes) -> None: ...

    @abstractmethod
    def recv(self) -> bytes: ...


_REGISTRY: dict[str, type] = {}


def register_backend(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        return cls
    return deco


def get_backend(name: str, **kw):
    return _REGISTRY[name](**kw)


def backends() -> list[str]:
    return sorted(_REGISTRY)
