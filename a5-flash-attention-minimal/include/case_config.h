#pragma once
#include <cstdint>

namespace fa_case {
inline constexpr int64_t batch = 1;
inline constexpr int64_t heads = 8;
inline constexpr int64_t query_length = 128;
inline constexpr int64_t kv_length = 128;
inline constexpr int64_t head_dim = 128;
inline constexpr const char* layout = "BNSD";
}  // namespace fa_case
