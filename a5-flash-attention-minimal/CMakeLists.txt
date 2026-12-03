cmake_minimum_required(VERSION 3.20)
set(CANN_ROOT "/usr/local/Ascend/cann" CACHE PATH "Installed CANN toolkit")
set(FA_SOC "Ascend950DT_9581" CACHE STRING "Offline tiling platform")
set(ASCEND_CANN_PACKAGE_PATH "${CANN_ROOT}")
set(CMAKE_ASC_ARCHITECTURES dav-3510)
list(APPEND CMAKE_MODULE_PATH "${CANN_ROOT}/compiler/tikcpp/ascendc_kernel_cmake/asc_modules")
find_package(ASC REQUIRED)
project(a5_flash_attention_minimal LANGUAGES CXX ASC)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_BUILD_RPATH "${CANN_ROOT}/lib64")
set(UPSTREAM "${CMAKE_CURRENT_SOURCE_DIR}/vendor/ops-transformer")
set(FA_HOST "${UPSTREAM}/attention/flash_attention_score/op_host")

add_library(official_tiling OBJECT
    ${FA_HOST}/flash_attention_score_tiling.cpp
    ${FA_HOST}/arch35/flash_attention_score_tiling_regbase.cpp
    ${FA_HOST}/arch35/flash_attention_score_tiling_basic.cpp
    ${FA_HOST}/arch35/flash_attention_score_tiling_varlen.cpp
    ${FA_HOST}/arch35/flash_attention_score_tiling_dropmask.cpp
    src/tiling_adapter.cpp)
target_compile_definitions(official_tiling PUBLIC _GLIBCXX_USE_CXX11_ABI=0 __NPU_ARCH__=3510)
target_compile_options(official_tiling PRIVATE -O2 -Wno-deprecated-declarations)
target_include_directories(official_tiling PUBLIC
    include ${UPSTREAM} ${UPSTREAM}/common/include
    ${CANN_ROOT}/include ${CANN_ROOT}/include/op_common ${CANN_ROOT}/include/base)
target_link_directories(official_tiling PUBLIC ${CANN_ROOT}/lib64)
target_link_libraries(official_tiling PUBLIC
    tiling_api platform metadef register opp_registry graph graph_base exe_graph ops_base
    error_manager unified_dlog mmpa c_sec dl)

add_executable(fa_tiling src/tiling_main.cpp)
target_link_libraries(fa_tiling PRIVATE official_tiling)

set(GENERATED "${CMAKE_CURRENT_BINARY_DIR}/tiling")
add_custom_command(OUTPUT ${GENERATED}/case_tiling.h ${GENERATED}/tiling.bin ${GENERATED}/tiling.json
    COMMAND fa_tiling ${FA_SOC} ${GENERATED}
    DEPENDS fa_tiling
    COMMENT "Running original upstream tiling for the selected case")
add_custom_target(generate_tiling DEPENDS ${GENERATED}/case_tiling.h)
ascendc_library(fa_kernel STATIC src/kernel.cpp)
add_dependencies(fa_kernel generate_tiling)
target_include_directories(fa_kernel PRIVATE include ${UPSTREAM} ${GENERATED}
    ${UPSTREAM}/common/include/op_kernel ${UPSTREAM}/attention/common/op_kernel)
target_compile_definitions(fa_kernel PRIVATE
    ORIG_DTYPE_QUERY=DT_FLOAT16 ENABLE_CV_COMM_VIA_SSBUF=true ASCENDC_TPL_KERNEL)
target_compile_options(fa_kernel PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510;-O3;--cce-auto-sync=off;-Wno-deprecated-declarations>)

add_executable(fa_run src/main.cpp)
add_dependencies(fa_run generate_tiling)
target_include_directories(fa_run PRIVATE ${GENERATED})
target_link_libraries(fa_run PRIVATE official_tiling fa_kernel acl_rt)
