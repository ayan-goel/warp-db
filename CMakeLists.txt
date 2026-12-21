cmake_minimum_required(VERSION 3.25)
project(WarpDB LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -Wconversion -Wshadow)

add_library(warpdb_cpu src/column/fixtures.cpp src/cpu/execute.cpp)
target_include_directories(warpdb_cpu PUBLIC include)
add_executable(query apps/query.cpp)
target_link_libraries(query PRIVATE warpdb_cpu)

include(CTest)
if(BUILD_TESTING)
    foreach(suite IN ITEMS fixtures cpu randomized skew)
        add_executable(test_${suite} tests/${suite}.cpp)
        target_link_libraries(test_${suite} PRIVATE warpdb_cpu)
        add_test(NAME ${suite} COMMAND test_${suite})
    endforeach()

    # Prefer the checkout's isolated DuckDB installation. A missing oracle must
    # fail validation instead of silently narrowing coverage to C++ comparisons.
    if(EXISTS "${PROJECT_SOURCE_DIR}/.venv/bin/python" AND NOT Python3_EXECUTABLE)
        set(Python3_EXECUTABLE "${PROJECT_SOURCE_DIR}/.venv/bin/python")
    endif()
    find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
    add_test(NAME duckdb_oracle COMMAND "${Python3_EXECUTABLE}"
             "${PROJECT_SOURCE_DIR}/tests/oracle.py" $<TARGET_FILE:query>)
endif()
