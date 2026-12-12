# LISCA-MoE — expert-ID wire protocol (MVP)

Реализация протокола Part III статьи LISCA (Zenodo v5.0, тест T11): через границу
сплита MoE-модели гоняем **не fp16-активации, а ID выбранных экспертов + веса роутера**.

Для DeepSeek-V2-Lite это **84 бит на (слой, токен)**: 6 ID × 6 бит + 6 весов × 8 бит,
**273 байта/токен** на весь 26-слойный MoE-стек — ×15 против одной fp16-активации
границы, ×390 против всего fp16-стека (замер; см. evidence T11 в LISCA-репозитории).

## Архитектура (CUDA-ready)

```
capture (.pt) → wire.encode → [entropy.rANS] → transport → wire.decode → метрики
                    │                                        │
              WireBackend (интерфейс)                 RoutePredictor (интерфейс)
              numpy — эталон                            persistence — baseline
              cuda  — будущая замена (тот же контракт)
```

* `lisca_moe/base.py` — интерфейсы `WireBackend` / `RoutePredictor` / `Transport` + реестр бэкендов.
  CUDA-ядро добавляется регистрацией нового `WireBackend` с тем же `encode/decode`; ни wire,
  ни транспорт, ни демо не меняются.
* `wire.py` — фиксированный MSB-first бит-поток 84 бит/запись (ID точны, веса — u8-квант softmax).
* `entropy.py` — rANS order-0 (64-бит состояние, байтовая нормализация; кодер/декодер
  перенесены из T16/T17 с подтверждённым lossless round-trip, порог 2^32).
* `predictor.py` — хвостовой persistence-предиктор и метрики T11: p_stay top-1, IoU топ-k,
  coverage (реальный топ-k ⊆ предсказанного).
* `transport.py` — `LoopbackTransport` (одна машина) и `TcpTransport` (голова/хвост по сети),
  кадр: 4 Б длина + payload.
* `../lisca_moe_capture.py` — head-side продюсер: стриминговый проход dsv2lite (fp32 CPU,
  слои по одному) и дамп реальных top-6 ID/весов/логинов по 128 токенам.

## Быстрый старт

```bash
# 1. захват (нужны torch/transformers; модель: DeepSeek-V2-Lite, fp32 CPU-стриминг)
python3 ../lisca_moe_capture.py /path/dsv2lite /path/corpus.txt capture.pt 128

# 2. рабочий круг: wire -> loopback -> decode -> rANS -> метрики маршрутизации
PYTHONPATH=. python3 -m lisca_moe.demo roundtrip --capture capture.pt

# 3. только метрики (p_stay / IoU / coverage — воспроизведение T11)
PYTHONPATH=. python3 -m lisca_moe.demo stats --capture capture.pt

# тесты (без модели)
pytest tests/ -q
```

## Границы MVP (честно)

* Wire — lossless по ID; веса квантованы 8 битами (|err| ≤ 1/255) — ровно формат T11.
* Хвост **не считает эксперты из ID без активаций** — это задача предиктора: MVP даёт
 Persistence-baseline и покрытие, инженерная часть (агрегация expert-output с fallback) — следующий слой.
* Замер T11: N=128 токенов, один корпус; на Habr/v5 экстраполяции нет и здесь их не добавляем.
* rANS-таблица (1024 Б) в MVP репортится открыто; для потоков от ~10k записей её стоимость — доли процента.
