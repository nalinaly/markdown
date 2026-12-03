#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct TilingResult {
    std::vector<uint8_t> data;
    uint64_t key;
    uint32_t block_dim;
    size_t workspace_bytes;
    uint32_t aic_count;
    uint32_t aiv_count;
};

// Builds the official GERT context and calls the unchanged upstream entry points.
TilingResult RunOfficialTiling(const std::string& soc);
