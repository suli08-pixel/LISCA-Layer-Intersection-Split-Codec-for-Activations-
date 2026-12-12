"""LISCA-MoE — expert-ID wire protocol for split MoE inference.

Пакет реализует протокол Part III (LISCA, Zenodo v5.0, T11): вместо fp16-активаций
через границу сплита гоняем топ-k ID экспертов + 8-битные веса роутера
(84 бит/слой/токен для DeepSeek-V2-Lite: 273 Б/токен на весь стек).

Архитектура (модульная, CUDA-ready):
  wire.py      — pack/unpack фиксированного 84-битного формата (bitstream)
  entropy.py   — rANS order-0 (потеря-free надстройка над wire-символами)
  predictor.py — хвостовой предиктор роута (persistence baseline)
  transport.py — перенос байтов (loopback / TCP; интерфейс одинаковый)
  base.py      — интерфейсы бэкендов; CUDA-ядро вставляется как новый
                 WireBackend с тем же encode/decode, ничего выше не меняется.
"""
__version__ = "0.1.0"
