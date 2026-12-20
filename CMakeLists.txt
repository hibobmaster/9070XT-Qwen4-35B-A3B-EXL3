cmake_minimum_required(VERSION 3.21)
project(qwen4_hip_engine LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Windows (HIP SDK / MSVC-target clang) portability layer.
# Native Linux build is unaffected: everything is guarded by WIN32.
# ---------------------------------------------------------------------------
if(WIN32)
    set(WINCOMPAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/wincompat")
    # Shadow headers for POSIX headers (sys/mman.h, io_uring, sockets, ...).
    # Must come BEFORE the -isystem ROCm include path so they take precedence.
    include_directories(BEFORE "${WINCOMPAT_DIR}")
    # Global type/macros (ssize_t, sigaction, qw_aligned_free).
    # Plain flag (no genex) because this whole block is WIN32-only.
    add_compile_options("-include" "${WINCOMPAT_DIR}/win_compat.hpp")
    # Winsock2 / Win32 libraries (shell32 for ShellExecuteA in --open-stats).
    link_libraries(ws2_32 shell32)
    # zlib + libwebpdevoder are only used by vision/image_decoder.cpp.
    # Prebuilt MSVC libs are provided in wincompat/lib when available.
    if(EXISTS "${WINCOMPAT_DIR}/lib/zlib.lib")
        link_directories("${WINCOMPAT_DIR}/lib")
        link_libraries(zlib webpdecoder)
        include_directories(BEFORE "${WINCOMPAT_DIR}/include")
    endif()
endif()

# Target AMD Radeon RX 9070 XT (RDNA 4 / gfx1201)
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1201")
endif()

find_package(hip REQUIRED PATHS /opt/rocm)
find_package(rocblas REQUIRED PATHS /opt/rocm)
find_package(rocprim REQUIRED PATHS /opt/rocm)
set(CMAKE_BUILD_RPATH "/opt/rocm/lib")

# Embed the live stats dashboard page into the server binary (GET /stats).
set(QWEN4_DASHBOARD_HTML "${CMAKE_CURRENT_SOURCE_DIR}/src/server/dashboard.html")
if(EXISTS "${QWEN4_DASHBOARD_HTML}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${QWEN4_DASHBOARD_HTML}")
    file(READ "${QWEN4_DASHBOARD_HTML}" QWEN4_DASHBOARD_CONTENT)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dashboard_html.inc"
        "static const char kDashboardHtml[] = R\"QW4DASH(${QWEN4_DASHBOARD_CONTENT})QW4DASH\";\n")
endif()

add_library(qwen4_engine STATIC
    src/loader/safetensors.cpp
    src/loader/checkpoint_loader.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/engram/engram_store.cpp
    src/cache/prefix_cache.cpp
    src/model/qwen4_model.cpp
    src/model/continuous_batch.cpp
    src/model/mtp_speculative.cpp
    src/vision/image_decoder.cpp
    src/vision/qwen4_vision.cpp
    src/vision/qwen4_vision_kernels.hip
    src/server/json_utils.cpp
    src/server/output_parser.cpp
    src/server/conversation_store.cpp
    src/server/http_api.cpp
    src/server/hw_telemetry.cpp
    src/kernels/exl3_gemv.hip
    src/kernels/exl3_wmma.hip
    src/kernels/exl3_wmma_i8.hip
    src/kernels/hyper_conn.hip
    src/kernels/moe_grouped.hip
    src/kernels/mtp_shortlist.hip
    src/kernels/deltanet.hip
    src/kernels/qsa_attention.hip
    src/kernels/sampling.hip
    src/kernels/speculative_state.hip
)

target_include_directories(qwen4_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    /opt/rocm/include
)
target_include_directories(qwen4_engine PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_compile_options(qwen4_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -fno-gpu-rdc -ffp-contract=fast -fno-math-errno -fno-trapping-math -Wall>
)

target_link_directories(qwen4_engine PUBLIC
    /opt/rocm/lib
)

if(WIN32)
    target_link_libraries(qwen4_engine PUBLIC
        hip::host
        roc::rocblas
        zlib
        webpdecoder
    )
else()
    target_link_libraries(qwen4_engine PUBLIC
        hip::host
        roc::rocblas
        z
        webpdecoder
    )
endif()
target_link_libraries(qwen4_engine PRIVATE roc::rocprim)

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
