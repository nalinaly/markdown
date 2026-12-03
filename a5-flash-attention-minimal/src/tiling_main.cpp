#include "tiling_adapter.h"
#include "case_config.h"
#include "attention/flash_attention_score/op_kernel/arch35/flash_attention_score_template_tiling_key.h"
#include <filesystem>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: fa_tiling SOC OUTPUT_DIRECTORY");
        const auto result = RunOfficialTiling(argv[1]);
        const std::filesystem::path output(argv[2]);
        std::filesystem::create_directories(output);
        std::ofstream bin(output / "tiling.bin", std::ios::binary);
        bin.write(reinterpret_cast<const char*>(result.data.data()), result.data.size());
        if (!bin) throw std::runtime_error("Cannot write tiling.bin");
        std::ofstream metadata(output / "tiling.json");
        metadata << std::setprecision(17)
                 << "{\n  \"soc\": \"" << argv[1] << "\",\n  \"tiling_key\": " << result.key
                 << ",\n  \"block_dim\": " << result.block_dim
                 << ",\n  \"workspace_bytes\": " << result.workspace_bytes
                 << ",\n  \"tiling_bytes\": " << result.data.size()
                 << ",\n  \"aic_count\": " << result.aic_count
                 << ",\n  \"aiv_count\": " << result.aiv_count
                 << ",\n  \"query_shape\": [" << fa_case::batch << ", " << fa_case::heads << ", "
                 << fa_case::query_length << ", " << fa_case::head_dim << ']'
                 << ",\n  \"kv_shape\": [" << fa_case::batch << ", " << fa_case::heads << ", "
                 << fa_case::kv_length << ", " << fa_case::head_dim << ']'
                 << ",\n  \"scale\": " << static_cast<float>(1.0 / std::sqrt(fa_case::head_dim)) << "\n}\n";
        std::ofstream header(output / "case_tiling.h");
        header << "// Generated from the unchanged official Host tiling.\n#pragma once\n"
               << "#define FA_TILING_KEY " << result.key << "ULL\n";
        const char* names[] = {"KERNEL_TYPE", "IMPL_MODE", "LAYOUT", "S1", "S2", "D", "DV", "PSE",
                               "HAS_ATTEN", "HAS_DROP", "HAS_ROPE", "OUT_DTYPE", "REGBASE", "OPTIONAL_DN"};
        if (g_tilingDeclareParams.size() != 14) throw std::runtime_error("Unexpected upstream template declaration");
        unsigned offset = 0;
        std::vector<uint64_t> decoded;
        for (unsigned i = 0; i < 14; ++i) {
            const auto& parameter = g_tilingDeclareParams[i];
            const auto encoded = (result.key >> offset) & ((1ULL << parameter.bitWidth) - 1);
            const auto value = parameter.paramType == ASCENDC_TPL_UINT ? parameter.vals.at(encoded) : encoded;
            decoded.push_back(value);
            header << "#define FA_" << names[i] << ' ' << value << '\n';
            offset += parameter.bitWidth;
        }
        if (GET_TPL_TILING_KEY(decoded[0], decoded[1], decoded[2], decoded[3], decoded[4], decoded[5], decoded[6],
                               decoded[7], decoded[8], decoded[9], decoded[10], decoded[11], decoded[12], decoded[13])
            != result.key) throw std::runtime_error("Official tiling-key roundtrip failed");
        if (!header || !metadata) throw std::runtime_error("Cannot write tiling metadata");
        std::cout << "Official tiling: key=" << result.key << " block_dim=" << result.block_dim
                  << " workspace=" << result.workspace_bytes << " bytes=" << result.data.size() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
