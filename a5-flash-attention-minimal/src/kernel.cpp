#include "kernel_operator.h"
#include "kernel_launch.h"
#include "case_tiling.h"
using namespace AscendC;

#if defined(__NPU_DEVICE__)
#include "lib/matmul_intf.h"
#include "ascendc/host_api/tiling/template_argument.h"
#include "attention/common/op_kernel/arch35/flash_attention_score_tiling_regbase_arch35.h"
#include "generated_tiling_load.h"
// Operator-package dtype macros are not supplied by the standalone ASC frontend.
// Include SDK enum declarations before exposing the original operator's macros.
#define DT_FLOAT 0
#define DT_FLOAT16 1
#define DT_BF16 27
#define DT_HIFLOAT8 34
// Native ASC accepts this metadata only on __global__ entries. The same MIX
// declaration is applied to our entry below, rather than the upstream inline helper.
#pragma push_macro("KERNEL_TASK_TYPE_DEFAULT")
#undef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(value)
#include "attention/flash_attention_score/op_kernel/flash_attention_score_apt.cpp"
#pragma pop_macro("KERNEL_TASK_TYPE_DEFAULT")
#undef DT_FLOAT
#undef DT_FLOAT16
#undef DT_BF16
#undef DT_HIFLOAT8

using namespace optiling;
#endif

static_assert(FA_KERNEL_TYPE == 0 && FA_REGBASE == 1);
static_assert(!FA_HAS_ATTEN && !FA_HAS_DROP && !FA_HAS_ROPE && FA_PSE == 9);

extern "C" __global__ __aicore__ void flash_attention_minimal(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR softmax_max,
    GM_ADDR softmax_sum, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__NPU_DEVICE__)
    REGISTER_TILING_DEFAULT(optiling::FlashAttentionScoreSimplifiedTilingData);
    // The operator-package launcher normally supplies this workspace context.
    SetSysWorkspaceForce(workspace);
    flash_attention_score_regbase<FA_IMPL_MODE, FA_LAYOUT, FA_S1, FA_S2, FA_D, FA_DV,
                                  FA_PSE, FA_HAS_ATTEN, FA_HAS_DROP, FA_HAS_ROPE,
                                  FA_OUT_DTYPE, FA_REGBASE, FA_OPTIONAL_DN>(
        query, key, value,
        nullptr, nullptr, nullptr, nullptr, nullptr,  // pse, drop, padding, mask, prefix
        nullptr, nullptr, nullptr, nullptr,           // sequence lengths and start indices
        nullptr, nullptr, nullptr, nullptr,           // dequant scales and pScale
        nullptr, nullptr,                            // query/key rope
        softmax_max, softmax_sum, nullptr, output,
        nullptr, workspace, tiling);                  // sink
#endif
}

void LaunchFlashAttention(uint32_t block_dim, void* stream,
                          uint8_t* query, uint8_t* key, uint8_t* value,
                          uint8_t* softmax_max, uint8_t* softmax_sum, uint8_t* output,
                          uint8_t* workspace, uint8_t* tiling) {
    flash_attention_minimal<<<block_dim, nullptr, stream>>>(
        query, key, value, softmax_max, softmax_sum, output, workspace, tiling);
}
