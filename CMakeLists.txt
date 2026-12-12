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

find_package(hip REQUIRED PATHS /opt/rocm)
find_package(rocblas REQUIRED PATHS /opt/rocm)
set(CMAKE_BUILD_RPATH "/opt/rocm/lib")

add_library(qwen4_engine STATIC
    src/loader/safetensors.cpp
    src/loader/checkpoint_loader.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/engram/engram_store.cpp
    src/cache/prefix_cache.cpp
    src/model/qwen4_model.cpp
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
    src/kernels/deltanet.hip
    src/kernels/qsa_attention.hip
    src/kernels/sampling.hip
    src/kernels/speculative_state.hip
)

target_include_directories(qwen4_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    /opt/rocm/include
)

target_compile_options(qwen4_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -fno-gpu-rdc -ffp-contract=fast -fno-math-errno -fno-trapping-math -Wall>
)

target_link_directories(qwen4_engine PUBLIC
    /opt/rocm/lib
)

target_link_libraries(qwen4_engine PUBLIC
    hip::host
    roc::rocblas
    z
    webpdecoder
)

# Phase 1 Parity Test
add_executable(test_exl3_parity tests/test_exl3_parity.cpp)
target_link_libraries(test_exl3_parity PRIVATE qwen4_engine)
target_compile_options(test_exl3_parity PRIVATE -O3 -march=native -Wall -Wextra)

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
