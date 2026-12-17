cmake_minimum_required(VERSION 3.16)
project(mikiri LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MIKIRI_ENABLE_NATIVE_ARCH "Enable -march=native for Release server builds" OFF)
option(MIKIRI_USE_ACCELERATE "Use Apple Accelerate BLAS (cblas_sgemm) for matrix multiplication on macOS" ON)
option(MIKIRI_BUILD_SHARED "Build shared C ABI library (libmikiri_c)" ON)
option(MIKIRI_BUILD_CLI "Build standalone mikiri-cli MJAI executable" ON)

set(MIKIRI_HAS_ACCELERATE OFF)
if(APPLE AND NOT EMSCRIPTEN AND MIKIRI_USE_ACCELERATE)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    if(ACCELERATE_FRAMEWORK)
        set(MIKIRI_HAS_ACCELERATE ON)
    else()
        message(WARNING "MIKIRI_USE_ACCELERATE is ON but Apple Accelerate framework was not found; falling back to default GEMM")
    endif()
endif()

set(MIKIRI_ALL_SOURCES
    src/mikiri/core/model.cpp
    src/mikiri/core/sha256.cpp
    src/mikiri/core/runtime.cpp
    src/mikiri/core/c_api.cpp
    src/mikiri/riichi/dp_distance.cpp
    src/mikiri/riichi/projection.cpp
    src/mikiri/riichi/bots.cpp
    src/mikiri/riichi/mjai_session.cpp
    src/mikiri/riichi/session_cache.cpp
    src/mikiri/riichi/session_c_api.cpp
)

# Keep the rest of the program at the baseline ISA. Each object instantiates the
# same matrix interface with the compiler flags for one existing kernel.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$" AND NOT EMSCRIPTEN AND NOT MIKIRI_HAS_ACCELERATE)
    foreach(isa IN ITEMS baseline avx2 avx512)
        add_library(mikiri_gemm_${isa} OBJECT src/mikiri/core/gemm.cpp)
        target_include_directories(mikiri_gemm_${isa} PRIVATE src)
        target_compile_definitions(mikiri_gemm_${isa} PRIVATE MIKIRI_GEMM=linear_f32_${isa})
        list(APPEND MIKIRI_ALL_SOURCES $<TARGET_OBJECTS:mikiri_gemm_${isa}>)
    endforeach()
    target_compile_options(mikiri_gemm_avx2 PRIVATE -mavx2 -mfma)
    target_compile_options(mikiri_gemm_avx512 PRIVATE -mavx512f -mfma)
    list(APPEND MIKIRI_ALL_SOURCES src/mikiri/core/gemm_dispatch.cpp)
else()
    list(APPEND MIKIRI_ALL_SOURCES src/mikiri/core/gemm.cpp)
endif()

function(mikiri_copy_catalog target)
    set(catalog "${CMAKE_CURRENT_SOURCE_DIR}/mikiri.json")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${catalog}")
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${catalog}" "$<TARGET_FILE_DIR:${target}>/mikiri.json"
        VERBATIM)
endfunction()

add_library(mikiri_core STATIC ${MIKIRI_ALL_SOURCES})
target_link_libraries(mikiri_core PRIVATE ${CMAKE_DL_LIBS})
target_include_directories(mikiri_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MIKIRI_HAS_ACCELERATE)
    target_compile_definitions(mikiri_core PUBLIC MIKIRI_USE_ACCELERATE=1)
    target_link_libraries(mikiri_core PUBLIC ${ACCELERATE_FRAMEWORK})
endif()

if(NOT MSVC)
    target_compile_options(mikiri_core PRIVATE -Wall -Wextra -Wpedantic)
    if(MIKIRI_ENABLE_NATIVE_ARCH AND CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT EMSCRIPTEN)
        target_compile_options(mikiri_core PRIVATE -march=native)
    endif()
    if(EMSCRIPTEN)
        target_compile_options(mikiri_core PRIVATE -msimd128)
    endif()
endif()

if(MIKIRI_BUILD_SHARED AND NOT EMSCRIPTEN)
    add_library(mikiri_c SHARED ${MIKIRI_ALL_SOURCES})
    mikiri_copy_catalog(mikiri_c)
    target_link_libraries(mikiri_c PRIVATE ${CMAKE_DL_LIBS})
    target_include_directories(mikiri_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
    if(MIKIRI_HAS_ACCELERATE)
        target_compile_definitions(mikiri_c PRIVATE MIKIRI_USE_ACCELERATE=1)
        target_link_libraries(mikiri_c PRIVATE ${ACCELERATE_FRAMEWORK})
    endif()
    if(NOT MSVC)
        target_compile_options(mikiri_c PRIVATE -Wall -Wextra -Wpedantic)
        if(MIKIRI_ENABLE_NATIVE_ARCH AND CMAKE_BUILD_TYPE STREQUAL "Release")
            target_compile_options(mikiri_c PRIVATE -march=native)
        endif()
    endif()
endif()

if(MIKIRI_BUILD_CLI AND NOT EMSCRIPTEN)
    add_executable(mikiri-cli bindings/cli/main.cpp)
    mikiri_copy_catalog(mikiri-cli)
    target_link_libraries(mikiri-cli PRIVATE mikiri_core)
    if(MINGW)
        target_link_options(mikiri-cli PRIVATE -municode)
    endif()
    if(NOT MSVC)
        target_compile_options(mikiri-cli PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
