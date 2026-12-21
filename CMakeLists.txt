cmake_minimum_required(VERSION 3.25)
project(WarpDB LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wconversion;-Wshadow>")

# CPU builds must configure on machines with no NVIDIA toolkit.
option(WARPDB_CUDA "Build the NVIDIA GPU targets" OFF)
if(WARPDB_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# The analytics C ABI reuses the same CPU and CUDA operators in a shared library.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
add_library(market_cpu OBJECT src/cpu/market_once.cpp)
target_include_directories(market_cpu PRIVATE include)
target_link_libraries(market_cpu PRIVATE Threads::Threads)
# Build on the benchmark worker so the vectorized loop uses its local ISA.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(market_cpu PRIVATE "$<$<CONFIG:Release>:-march=native>")
endif()
add_library(warpdb_cpu src/column/tape.cpp src/column/fixtures.cpp src/cpu/execute.cpp src/plan/task_graph.cpp)
target_include_directories(warpdb_cpu PUBLIC include)
target_link_libraries(warpdb_cpu PRIVATE market_cpu Threads::Threads)
add_executable(query apps/query.cpp)
target_link_libraries(query PRIVATE warpdb_cpu)
add_executable(rank_engine apps/rank_engine.cpp)
target_link_libraries(rank_engine PRIVATE warpdb_cpu)

if(WARPDB_CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(warpdb_gpu
        src/cuda/execute.cpp
        src/cuda/stream.cpp
        src/cuda/runtime/schedule.cu
        src/cuda/runtime/task_runtime.cu
        src/cuda/runtime/task_workers.cu
        src/cuda/runtime/hints.cu
        src/cuda/primitives/scan.cu
        src/cuda/operators/partition.cu
        src/cuda/operators/selection.cu
        src/cuda/operators/join.cu
        src/cuda/operators/groups.cu
        src/cuda/operators/expand.cu
    )
    target_include_directories(warpdb_gpu PUBLIC src/cuda/runtime src/cuda/primitives src/cuda/operators)
    target_link_libraries(warpdb_gpu PUBLIC warpdb_cpu CUDA::cudart)
    target_link_libraries(query PRIVATE warpdb_gpu)
    target_compile_definitions(query PRIVATE WARPDB_CUDA)
    target_link_libraries(rank_engine PRIVATE warpdb_gpu)
    target_compile_definitions(rank_engine PRIVATE WARPDB_CUDA)
    find_path(NCCL_INCLUDE_DIR nccl.h)
    find_library(NCCL_LIBRARY nccl)
    if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
        add_executable(nccl_exchange apps/nccl_exchange.cpp)
        target_include_directories(nccl_exchange PRIVATE src/cuda/runtime ${NCCL_INCLUDE_DIR})
        target_link_libraries(nccl_exchange PRIVATE CUDA::cudart ${NCCL_LIBRARY})
    endif()
    add_library(warpdb_analytics SHARED
        src/plan/host_merge.cpp
        src/plan/host_certificate.cpp
        src/cuda/analytics/host_rank.cu
        src/cuda/analytics/host_bank.cu
        src/cuda/analytics/window_tape.cu
        src/cuda/analytics/market_once.cu
        src/cuda/analytics/bridge.cpp
        src/cuda/analytics/fast_tape.cu
        src/cuda/analytics/fast_orders.cu
        src/cuda/analytics/grouped_orders.cu
        src/cuda/analytics/fast_scan.cu
        src/cuda/analytics/q6.cu
        src/cuda/analytics/q3.cu
        src/cuda/analytics/tape.cu
        src/cuda/analytics/tape_api.cpp)
    target_link_libraries(warpdb_analytics PUBLIC warpdb_gpu PRIVATE market_cpu Threads::Threads)
    set_source_files_properties(src/cuda/analytics/market_once.cu PROPERTIES
        COMPILE_OPTIONS "$<$<CONFIG:Release>:-Xcompiler=-march=native>")
    if(TARGET nccl_exchange)
        target_sources(warpdb_analytics PRIVATE src/cuda/analytics/collective.cpp)
        target_compile_definitions(warpdb_analytics PRIVATE WARPDB_NCCL)
        target_include_directories(warpdb_analytics PRIVATE ${NCCL_INCLUDE_DIR})
        target_link_libraries(warpdb_analytics PRIVATE ${NCCL_LIBRARY})
    endif()
    add_executable(dag_bench bench/dag.cpp)
    add_executable(pipeline_bench bench/pipeline.cu)
    add_executable(holdout_bench bench/holdout.cpp)
    add_executable(phase_trace bench/phases.cpp)
    target_link_libraries(phase_trace PRIVATE warpdb_gpu)
    if(TARGET CUDA::cupti AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8 AND CUDAToolkit_VERSION VERSION_LESS 13)
        add_executable(cupti_trace bench/cupti.cpp)
        target_link_libraries(cupti_trace PRIVATE warpdb_gpu CUDA::cupti)
    endif()
    add_executable(expansion_bench bench/expansion.cpp)
    add_executable(latency_bench bench/query_latency.cpp)
    add_executable(tiles_bench bench/tiles.cpp)
    add_executable(worker_bench bench/workers.cu)
    foreach(target IN ITEMS expansion_bench latency_bench tiles_bench worker_bench dag_bench pipeline_bench holdout_bench)
        target_link_libraries(${target} PRIVATE warpdb_gpu)
    endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
    if(WARPDB_CUDA)
        add_executable(gpu_tests tests/cuda/round_trip.cu)
        target_link_libraries(gpu_tests PRIVATE warpdb_gpu)
        add_test(NAME cuda_round_trip COMMAND gpu_tests)
        set_tests_properties(cuda_round_trip PROPERTIES TIMEOUT 60)
        foreach(suite IN ITEMS analytics tape prepared fast_tape fast_orders fast_scan grouped_orders host_rank host_bank window_rank price_rank market_once)
            add_executable(gpu_${suite} tests/cuda/${suite}.cpp)
            target_link_libraries(gpu_${suite} PRIVATE warpdb_analytics)
            add_test(NAME cuda_${suite} COMMAND gpu_${suite})
            set_tests_properties(cuda_${suite} PROPERTIES TIMEOUT 150)
        endforeach()
        add_executable(gpu_market_rank tests/market_pack.cpp)
        target_compile_definitions(gpu_market_rank PRIVATE MARKET_GPU)
        target_link_libraries(gpu_market_rank PRIVATE warpdb_analytics)
        add_test(NAME cuda_market_rank COMMAND gpu_market_rank)
        foreach(suite IN ITEMS dag pipeline)
            add_test(NAME cuda_${suite} COMMAND ${suite}_bench --quick)
            set_tests_properties(cuda_${suite} PROPERTIES TIMEOUT 60)
        endforeach()
        foreach(suite IN ITEMS query stream partition)
            add_executable(gpu_${suite} tests/cuda/${suite}.cpp)
            target_link_libraries(gpu_${suite} PRIVATE warpdb_gpu)
            add_test(NAME cuda_${suite} COMMAND gpu_${suite})
            set_tests_properties(cuda_${suite} PROPERTIES TIMEOUT 150)
        endforeach()
        foreach(suite IN ITEMS arena scan selection replay graph)
            add_executable(gpu_${suite} tests/cuda/${suite}.cu)
            target_link_libraries(gpu_${suite} PRIVATE warpdb_gpu)
            add_test(NAME cuda_${suite} COMMAND gpu_${suite})
            set_tests_properties(cuda_${suite} PROPERTIES TIMEOUT 90)
        endforeach()
    endif()

    foreach(suite IN ITEMS fixtures cpu randomized skew arena_layout task_graph tape symbol_shards market_pack market_once)
        add_executable(test_${suite} tests/${suite}.cpp)
        target_link_libraries(test_${suite} PRIVATE warpdb_cpu)
        add_test(NAME ${suite} COMMAND test_${suite})
    endforeach()

    add_executable(test_price_pack tests/price_pack.cpp)
    target_link_libraries(test_price_pack PRIVATE warpdb_cpu)
    add_test(NAME price_pack COMMAND test_price_pack)

    add_executable(test_window_pack tests/window_pack.cpp)
    target_link_libraries(test_window_pack PRIVATE warpdb_cpu)
    add_test(NAME window_pack COMMAND test_window_pack)

    add_executable(test_host_merge tests/host_merge.cpp src/plan/host_merge.cpp)
    target_link_libraries(test_host_merge PRIVATE warpdb_cpu)
    add_test(NAME host_merge COMMAND test_host_merge)

    add_executable(test_host_certificate tests/host_certificate.cpp
        src/plan/host_certificate.cpp src/plan/host_merge.cpp)
    target_link_libraries(test_host_certificate PRIVATE warpdb_cpu)
    add_test(NAME host_certificate COMMAND test_host_certificate)

    # Prefer the checkout's isolated DuckDB installation. A missing oracle must
    # fail validation instead of silently narrowing coverage to C++ comparisons.
    if(EXISTS "${PROJECT_SOURCE_DIR}/.venv/bin/python" AND NOT Python3_EXECUTABLE)
        set(Python3_EXECUTABLE "${PROJECT_SOURCE_DIR}/.venv/bin/python")
    endif()
    find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
    if(WARPDB_CUDA)
        set(oracle_args --gpu)
    endif()
    add_test(NAME cluster_loopback COMMAND "${Python3_EXECUTABLE}"
             "${PROJECT_SOURCE_DIR}/tests/cluster_test.py" $<TARGET_FILE:rank_engine>)
    add_test(NAME cluster_relay COMMAND "${Python3_EXECUTABLE}"
             "${PROJECT_SOURCE_DIR}/tests/cluster_relay.py" $<TARGET_FILE:rank_engine>)
    set_tests_properties(cluster_loopback cluster_relay PROPERTIES TIMEOUT 150)
    add_test(NAME sql_binding COMMAND "${Python3_EXECUTABLE}"
             "${PROJECT_SOURCE_DIR}/tests/sql.py" $<TARGET_FILE:query> ${oracle_args})
    add_test(NAME duckdb_oracle COMMAND "${Python3_EXECUTABLE}"
             "${PROJECT_SOURCE_DIR}/tests/oracle.py" $<TARGET_FILE:query> ${oracle_args})
endif()
