#include "tiling_adapter.h"
#include "case_config.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include "base/context_builder/op_tiling_context_builder.h"
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "platform/platform_info.h"
#include "attention/flash_attention_score/op_host/flash_attention_score_tiling_common.h"

namespace optiling {
ge::graphStatus TilingFlashAttentionScore(gert::TilingContext*);
ge::graphStatus TilingPrepareForFlashAttentionScore(gert::TilingParseContext*);
}

namespace {
void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

gert::Tensor Tensor(std::initializer_list<int64_t> dimensions, ge::DataType dtype) {
    return gert::Tensor(gert::StorageShape(dimensions, dimensions),
                        gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {}), dtype);
}
}

TilingResult RunOfficialTiling(const std::string& soc) {
    // This reads the installed SoC configuration, without ACL/device initialization.
    auto& manager = fe::PlatformInfoManager::Instance();
    Check(manager.InitializePlatformInfo(soc) == 0, "Cannot load CANN platform configuration");
    fe::PlatFormInfos platform;
    fe::OptionalInfos optional;
    Check(manager.GetPlatformInfos(soc, platform, optional) == 0, "Cannot get platform information");
    optiling::FlashAttentionScoreCompileInfo compile_info{};
    std::vector<uint32_t> input_instances(19, 0);
    input_instances[0] = input_instances[1] = input_instances[2] = 1;
    gert::OpTilingParseContextBuilder parse_builder;
    parse_builder.IOInstanceNum(input_instances, {1, 1, 1, 1});
    for (size_t i = 0; i < 3; ++i)
        parse_builder.InputTensorDesc(i, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    for (size_t i = 0; i < 4; ++i)
        parse_builder.OutputTensorDesc(i, i < 2 ? ge::DT_FLOAT : ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    auto parse = parse_builder.OpName("minimal_flash_attention").OpType("FlashAttentionScore")
        .PlatformInfo(&platform).CompiledInfo(&compile_info).CompiledJson("{}").Build();
    Check(parse.GetContext() != nullptr, "Cannot build official tiling-parse context");
    Check(optiling::TilingPrepareForFlashAttentionScore(parse.GetContext()) == ge::GRAPH_SUCCESS,
          "Official FlashAttentionScore tiling preparation failed");
    Check(compile_info.npuArch == NpuArch::DAV_3510, "This project only supports arch35/dav-3510");

    using namespace fa_case;
    std::array<gert::Tensor, 3> inputs{
        Tensor({batch, heads, query_length, head_dim}, ge::DT_FLOAT16),
        Tensor({batch, heads, kv_length, head_dim}, ge::DT_FLOAT16),
        Tensor({batch, heads, kv_length, head_dim}, ge::DT_FLOAT16)};
    std::array<gert::Tensor, 4> outputs{
        Tensor({batch, heads, query_length, 8}, ge::DT_FLOAT),
        Tensor({batch, heads, query_length, 8}, ge::DT_FLOAT),
        Tensor({0}, ge::DT_FLOAT16),
        Tensor({batch, heads, query_length, head_dim}, ge::DT_FLOAT16)};
    auto workspace_storage = gert::ContinuousVector::Create<size_t>(8);
    Check(workspace_storage != nullptr, "Cannot allocate workspace-size vector");
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspace_storage.get());
    gert::OpTilingContextBuilder builder;
    auto holder = builder.OpName("minimal_flash_attention").OpType("FlashAttentionScore")
        .IOInstanceNum(input_instances, {1, 1, 1, 1})
        .InputTensors({&inputs[0], &inputs[1], &inputs[2]})
        .OutputTensors({&outputs[0], &outputs[1], &outputs[2], &outputs[3]})
        .AppendAttr(static_cast<float>(1.0 / std::sqrt(head_dim)))
        .AppendAttr(1.0F)
        .AppendAttr(int64_t{2147483647}).AppendAttr(int64_t{2147483647})
        .AppendAttr(heads).AppendAttr(ge::AscendString(layout))
        .AppendAttr(int64_t{0}).AppendAttr(int64_t{0}).AppendAttr(int64_t{1})
        .AppendAttr(int64_t{0}).AppendAttr(int64_t{0}).AppendAttr(int64_t{0})
        .AppendAttr(ge::AscendString(""))
        .CompileInfo(&compile_info).PlatformInfo(&platform).Deterministic(0)
        .TilingDataSize(16384).Workspace(workspace).Build();
    auto* context = holder.GetContext();
    Check(context != nullptr, "Cannot build official tiling context");
    Check(optiling::TilingFlashAttentionScore(context) == ge::GRAPH_SUCCESS,
          "Official FlashAttentionScore tiling failed");
    Check(context->GetWorkspaceNum() == 1, "Expected one workspace from official tiling");
    auto* raw = context->GetRawTilingData();
    Check(raw != nullptr && raw->GetDataSize() > 0, "Official tiling returned empty data");
    auto* begin = static_cast<const uint8_t*>(raw->GetData());
    return {{begin, begin + raw->GetDataSize()}, context->GetTilingKey(), context->GetBlockDim(),
            context->GetWorkspaceSizes(1)[0], compile_info.aicNum, compile_info.aivNum};
}
