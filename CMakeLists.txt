cmake_minimum_required(VERSION 3.21)
project(qwen4_hip_engine LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# Target AMD Radeon RX 9070 XT (RDNA 4 / gfx1201)
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1201")
endif()

# ROCm installation root (supports ROCM_PATH env var or CMake cache, defaults to /opt/rocm)
if(NOT DEFINED ROCM_PATH OR ROCM_PATH STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    else()
        set(ROCM_PATH "/opt/rocm")
    endif()
endif()

list(PREPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)
find_package(hipblaslt REQUIRED)
find_package(rocprim REQUIRED)
find_package(rocjpeg QUIET)
set(CMAKE_BUILD_RPATH "${ROCM_PATH}/lib")
set(CMAKE_INSTALL_RPATH "${ROCM_PATH}/lib")

add_library(qwen4_engine STATIC
    src/loader/safetensors.cpp
    src/loader/checkpoint_loader.cpp
    src/loader/lora_adapter.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/engram/engram_store.cpp
    src/cache/disk_prefix_store.cpp
    src/cache/prefix_cache.cpp
    src/model/qwen4_model.cpp
    src/model/kv_stream.cpp
    src/model/expert_store.cpp
    src/model/continuous_batch.cpp
    src/model/mtp_speculative.cpp
    src/vision/image_decoder.cpp
    src/vision/qwen4_vision.cpp
    src/vision/qwen4_vision_kernels.hip
    src/server/json_utils.cpp
    src/server/output_parser.cpp
    src/server/conversation_store.cpp
    src/server/http_api.cpp
    src/kernels/exl3_gemv.hip
    src/kernels/exl3_wmma.hip
    src/kernels/hyper_conn.hip
    src/kernels/moe_grouped.hip
    src/kernels/mtp_shortlist.hip
    src/kernels/deltanet.hip
    src/kernels/qsa_attention.hip
    src/kernels/kv_ring.hip
    src/kernels/lora.hip
    src/kernels/expert_cache.hip
    src/kernels/sampling.hip
    src/kernels/speculative_state.hip
)

target_include_directories(qwen4_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${ROCM_PATH}/include
)

target_compile_options(qwen4_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -fno-gpu-rdc -ffp-contract=fast -fno-math-errno -fno-trapping-math -Wall>
)

target_link_directories(qwen4_engine PUBLIC
    ${ROCM_PATH}/lib
)

target_link_libraries(qwen4_engine PUBLIC
    hip::host
    roc::rocblas
    roc::hipblaslt
    z
    webpdecoder
)
target_link_libraries(qwen4_engine PRIVATE roc::rocprim)

if(rocjpeg_FOUND)
    message(STATUS "Found rocJPEG ${rocjpeg_VERSION}: enabling hardware VCN JPEG decode support")
    target_link_libraries(qwen4_engine PRIVATE rocjpeg::rocjpeg)
    target_compile_definitions(qwen4_engine PRIVATE QWEN4_HAVE_ROCJPEG=1)
    if(rocjpeg_VERSION VERSION_GREATER_EQUAL "1.13.0")
        target_compile_definitions(qwen4_engine PRIVATE QWEN4_HAVE_ROCJPEG_CAPS=1)
    endif()
endif()

# Phase 1 Parity Test
add_executable(test_exl3_parity tests/test_exl3_parity.cpp)
target_link_libraries(test_exl3_parity PRIVATE qwen4_engine)
target_compile_options(test_exl3_parity PRIVATE -O3 -march=native -Wall -Wextra)

# Expert RAM offload: cache integrity, LRU order, and MoE output vs all experts in VRAM
add_executable(test_expert_cache tests/test_expert_cache.cpp)
target_link_libraries(test_expert_cache PRIVATE qwen4_engine)
target_compile_options(test_expert_cache PRIVATE -O2 -Wall -Wextra)

# LoRA adapters: loaders, kernels vs CPU, and every decode path of the engine
add_executable(test_lora tests/test_lora.cpp)
target_link_libraries(test_lora PRIVATE qwen4_engine)
target_compile_options(test_lora PRIVATE -O2 -march=native -Wall -Wextra)

# KV streaming: resident page ring vs direct host-pool attention
add_executable(test_kv_ring tests/test_kv_ring.cpp)
target_link_libraries(test_kv_ring PRIVATE qwen4_engine)
target_compile_options(test_kv_ring PRIVATE -O2 -Wall -Wextra)

# Phase 1 RX 9070 XT Bandwidth & Latency Benchmark
add_executable(bench_gfx1201 tests/bench_gfx1201.cpp)
target_link_libraries(bench_gfx1201 PRIVATE qwen4_engine)
target_compile_options(bench_gfx1201 PRIVATE -O3 -march=native -Wall -Wextra)

# Phase 2 Core Qwen4 Operator Parity & Benchmarks
add_executable(test_phase2_ops tests/test_phase2_ops.cpp)
target_link_libraries(test_phase2_ops PRIVATE qwen4_engine)
target_compile_options(test_phase2_ops PRIVATE -O3 -march=native -Wall -Wextra)

# Phase 3 Tiered Engram (io_uring) + Full 40-Layer HIP Graph Decode Benchmark
add_executable(test_phase3_engine tests/test_phase3_engine.cpp)
target_link_libraries(test_phase3_engine PRIVATE qwen4_engine)
target_compile_options(test_phase3_engine PRIVATE -O3 -march=native -Wall -Wextra)

# Phase 4 gfx1201 WMMA Prefill + MTP Speculative + PCIe 5.0 Vision Streamer Suite
add_executable(test_phase4_wmma_mtp tests/test_phase4_wmma_mtp.cpp)
target_link_libraries(test_phase4_wmma_mtp PRIVATE qwen4_engine)
target_compile_options(test_phase4_wmma_mtp PRIVATE -O3 -march=native -Wall -Wextra)

# OpenAI-Compatible HTTP Server & CLI Runner
add_executable(qwen4_server src/server/qwen4_server.cpp)
target_link_libraries(qwen4_server PRIVATE qwen4_engine)
target_compile_options(qwen4_server PRIVATE -O3 -march=native -Wall -Wextra)

# Qwen4 BPE Tokenizer & End-to-End Generate Test
add_executable(test_tokenizer_and_loader tests/test_tokenizer_and_loader.cpp)
target_link_libraries(test_tokenizer_and_loader PRIVATE qwen4_engine)
target_compile_options(test_tokenizer_and_loader PRIVATE -O3 -march=native -Wall -Wextra)

# External API Cache Hit Rate & End-to-End Performance Suite
add_executable(test_api_cache_perf tests/test_api_cache_perf.cpp)
target_link_libraries(test_api_cache_perf PRIVATE qwen4_engine)
target_compile_options(test_api_cache_perf PRIVATE -O3 -march=native -Wall -Wextra)

# Tier-2 NVMe SSD Prefix & Recurrent Checkpoint Cache Gate Suite
add_executable(test_disk_prefix_cache tests/test_disk_prefix_cache.cpp)
target_link_libraries(test_disk_prefix_cache PRIVATE qwen4_engine)
target_compile_options(test_disk_prefix_cache PRIVATE -O3 -march=native -Wall -Wextra)

# Qwen4 Vision Multimodal & ViT Pipeline Suite
add_executable(test_vision_multimodal tests/test_vision_multimodal.cpp)
target_link_libraries(test_vision_multimodal PRIVATE qwen4_engine)
target_compile_options(test_vision_multimodal PRIVATE -O3 -march=native -Wall -Wextra)

# Core API Components Suite (JSON DOM, BPE Qwen4 Prompt, Output Parser, ConversationStore)
add_executable(test_api_core_components tests/test_api_core_components.cpp)
target_link_libraries(test_api_core_components PRIVATE qwen4_engine)
target_compile_options(test_api_core_components PRIVATE -O3 -march=native -Wall -Wextra)

# Multi-Protocol HTTP/SSE API Compatibility E2E Suite
add_executable(test_api_compatibility tests/test_api_compatibility.cpp)
target_link_libraries(test_api_compatibility PRIVATE qwen4_engine)
target_compile_options(test_api_compatibility PRIVATE -O3 -march=native -Wall -Wextra)
