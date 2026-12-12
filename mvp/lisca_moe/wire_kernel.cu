// wire_kernel.cu — нативные CUDA-ядра expert-ID провода (T25, 12.12.2026).
// Формат идентичен IdWire: запись = K по BID бит (ID) + K по 8 бит (u8-веса),
// MSB-first, записи конкатенированы. Компиляция: nvcc -cubin (host-линковка не
// нужна), запуск через CUDA driver API (ctypes).
//
// encode: один поток = один выходной байт; 8 независимых вычислений бита
//           (бит -> (запись, слот, позиция)) — без промежуточных буферов и атомик.
// decode: один поток = одна запись; читает ≤11 байт провода, достаёт 12 полей
//           get_bits (поле ≤8 бит, ≤2 байта) — один прогон на запись.

#include <cstdint>

#define K   6
#define BID 6
#define RB  (K * (BID + 8))   // 84 бит на запись

__device__ __forceinline__ uint32_t get_bits(const unsigned char* p, uint32_t bitpos, int n) {
    // n <= 8, биты лежат в ≤2 байтах; big-endian бит-нумерация (MSB-first)
    uint32_t by = bitpos >> 3;
    uint32_t sh = bitpos & 7;
    uint32_t v = ((uint32_t)p[by] << 8) | (uint32_t)p[by + 1];
    return (v >> (16 - sh - n)) & ((1u << n) - 1);
}

extern "C" __global__ void pack_kernel(const int32_t* __restrict__ ids,
                            const unsigned char* __restrict__ wq,
                            unsigned char* __restrict__ out,
                            uint32_t total_bits) {
    uint32_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t nbytes = (total_bits + 7) >> 3;
    if (byte_idx >= nbytes) return;

    uint32_t bits = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t idx = byte_idx * 8 + i;
        uint32_t b = 0;
        if (idx < total_bits) {
            uint32_t rec = idx / RB;
            uint32_t off = idx - rec * RB;
            if (off < (uint32_t)(K * BID)) {          // ID-часть
                uint32_t j = off / BID;
                uint32_t bp = off - j * BID;          // бит внутри ID (0=MSB)
                b = (ids[rec * K + j] >> (BID - 1 - bp)) & 1u;
            } else {                                   // весовая часть
                uint32_t o2 = off - (uint32_t)(K * BID);
                uint32_t j = o2 >> 3;
                uint32_t bp = o2 & 7;
                b = (wq[rec * K + j] >> (7 - bp)) & 1u;
            }
        }
        bits = (bits << 1) | b;
    }
    out[byte_idx] = (unsigned char)bits;
}

extern "C" __global__ void unpack_kernel(const unsigned char* __restrict__ wire,
                              int32_t* __restrict__ ids,
                              unsigned char* __restrict__ wq,
                              uint32_t nrec) {
    uint32_t rec = blockIdx.x * blockDim.x + threadIdx.x;
    if (rec >= nrec) return;
    uint32_t base = rec * RB;
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        ids[rec * K + j] = (int32_t)get_bits(wire, base + j * BID, BID);
        wq[rec * K + j]  = (unsigned char)get_bits(wire, base + K * BID + j * 8, 8);
    }
}
