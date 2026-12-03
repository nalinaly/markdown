#pragma once
#include <cstdint>

void LaunchFlashAttention(uint32_t block_dim, void* stream,
                          uint8_t* query, uint8_t* key, uint8_t* value,
                          uint8_t* softmax_max, uint8_t* softmax_sum, uint8_t* output,
                          uint8_t* workspace, uint8_t* tiling);
