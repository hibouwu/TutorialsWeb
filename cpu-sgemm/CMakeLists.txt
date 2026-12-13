cmake_minimum_required(VERSION 3.16)
project(cpu_sgemm LANGUAGES C ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
add_compile_options(-O3 -march=native -ffp-contract=fast -Wall -Wextra)
add_compile_definitions(_POSIX_C_SOURCE=200809L)

option(ENABLE_OPENMP "Enable OpenMP multi-threaded kernels (v10-v13)" ON)
option(USE_OPENBLAS "Benchmark OpenBLAS alongside tutorial kernels" ON)
option(SGEMM_ENABLE_V13_ASM_CTRL "Register omp_ccd_asm control entry" OFF)
file(GLOB kernels CONFIGURE_DEPENDS src/v[0-9]*.c)
if(NOT ENABLE_OPENMP)
    list(FILTER kernels EXCLUDE REGEX "/v1[0-35-8]_")
endif()
file(GLOB scalar_kernels CONFIGURE_DEPENDS src/v[012]_*.c)
set_source_files_properties(${scalar_kernels} PROPERTIES
    COMPILE_OPTIONS "-fno-tree-vectorize;-fno-loop-unroll-and-jam")
file(GLOB avx2_kernels CONFIGURE_DEPENDS src/v[3-7]_*.c)
list(APPEND avx2_kernels src/v2b_blocked_autovec.c)
set_source_files_properties(${avx2_kernels} PROPERTIES
    COMPILE_OPTIONS "-mno-avx512f")
# Keep JIT C host/driver/solver, shared runtime/workspace/reference wrappers, and bench/verify
# binaries at pure baseline x86-64 SSE2 (-march=x86-64 overrides global -march=native so zero
# VEX, EVEX, or BMI1/BMI2 instructions exist outside target-attributed helpers or dedicated
# static v3..v13 kernel translation units before CPUID+XGETBV validation completes).
file(GLOB jit_host_sources CONFIGURE_DEPENDS src/jit_*.c src/v1[4-8]_*.c)
list(APPEND jit_host_sources
    src/workspace.c src/registry.c src/ref_openblas.c
    bench/common.c bench/bench.c bench/verify.c)
set_source_files_properties(${jit_host_sources} PROPERTIES
    COMPILE_OPTIONS "-march=x86-64;-mtune=generic;-mno-avx;-mno-avx2;-mno-fma;-mno-avx512f")

# Optional single-source macro injection for fast candidate sweeps (recompiles only one .c/.S).
set(SGEMM_TUNE_SRC "" CACHE STRING "Kernel source receiving SGEMM_TUNE_DEFS")
set(SGEMM_TUNE_DEFS "" CACHE STRING "Per-candidate -D flags for SGEMM_TUNE_SRC")
if(SGEMM_TUNE_SRC AND SGEMM_TUNE_DEFS)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SGEMM_TUNE_SRC}")
        message(FATAL_ERROR "SGEMM_TUNE_SRC does not exist: ${SGEMM_TUNE_SRC}")
    endif()
    separate_arguments(sgemm_tune_opts NATIVE_COMMAND "${SGEMM_TUNE_DEFS}")
    set_property(SOURCE ${SGEMM_TUNE_SRC} APPEND PROPERTY COMPILE_OPTIONS ${sgemm_tune_opts})
endif()

# The v9 prefetch overrides given in the C flags (search.sh / heatmap_sweep.py) also configure
# the preprocessed ASM tile, which reads the same macros and src/sgemm_tuned.h.
function(forward_prefetch_flags flags condition)
    separate_arguments(options NATIVE_COMMAND "${flags}")
    foreach(opt IN LISTS options)
        if(opt MATCHES "^-D(SGEMM_V9_PREFETCH_[AB]_LINES)(=.*)?$")
            set_property(SOURCE src/v9_avx512_kernel.S APPEND PROPERTY
                         COMPILE_OPTIONS "$<${condition}:${opt}>")
        endif()
    endforeach()
endfunction()
forward_prefetch_flags("${CMAKE_C_FLAGS}" "1")
foreach(config IN ITEMS ${CMAKE_BUILD_TYPE} ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER "${config}" upper)
    forward_prefetch_flags("${CMAKE_C_FLAGS_${upper}}" "$<CONFIG:${config}>")
endforeach()
if(SGEMM_TUNE_SRC STREQUAL "src/v9_avx512_asm.c" AND SGEMM_TUNE_DEFS)
    forward_prefetch_flags("${SGEMM_TUNE_DEFS}" "1")
endif()
# No compiler dependency file for the ASM source: rebuild it when the locked values change.
set_property(SOURCE src/v9_avx512_kernel.S APPEND PROPERTY
             OBJECT_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/sgemm_tuned.h)

find_package(Threads REQUIRED)
add_library(sgemm STATIC
    src/registry.c
    src/ref_openblas.c
    src/workspace.c
    src/jit_x86.c
    src/jit_solver.c
    src/v9_avx512_kernel.S
    ${kernels})
target_include_directories(sgemm PUBLIC include)
target_link_libraries(sgemm PRIVATE Threads::Threads)
add_library(bench_common STATIC bench/common.c)
target_link_libraries(bench_common PUBLIC sgemm m)
# bench/ needs GNU extensions (sched_getcpu, CPU_*_S, gettid); bench and verify inherit them.
target_compile_definitions(bench_common PUBLIC _GNU_SOURCE)
if(ENABLE_OPENMP)
    find_package(OpenMP REQUIRED)
    foreach(target sgemm bench_common)
        target_link_libraries(${target} PUBLIC OpenMP::OpenMP_C)
    endforeach()
    target_compile_definitions(sgemm PRIVATE USE_OPENMP)
    target_compile_definitions(bench_common PUBLIC USE_OPENMP)
    if(SGEMM_ENABLE_V13_ASM_CTRL)
        target_compile_definitions(sgemm PRIVATE SGEMM_ENABLE_V13_ASM_CTRL=1)
    endif()
endif()
if(USE_OPENBLAS)
    include(CheckCSourceRuns)
    find_path(OPENBLAS_CBLAS_DIR cblas.h PATH_SUFFIXES openblas openblas-openmp openblas-pthread)
    foreach(name openblaso openblasp openblas)
        find_library(SGEMM_LIBRARY_${name} NAMES ${name})
        if(OPENBLAS_CBLAS_DIR AND SGEMM_LIBRARY_${name})
            set(CMAKE_REQUIRED_INCLUDES ${OPENBLAS_CBLAS_DIR})
            set(CMAKE_REQUIRED_LIBRARIES ${SGEMM_LIBRARY_${name}})
            check_c_source_runs("#include <cblas.h>
                #include <string.h>
                int main(void) {
                    return sizeof(blasint) != 4 || openblas_get_parallel() == 0 ||
                           strstr(openblas_get_config(), \"USE64BITINT\") != 0;
                }" SGEMM_MT_LP64_${name})
            if(SGEMM_MT_LP64_${name})
                set(blas ${SGEMM_LIBRARY_${name}})
                break()
            endif()
        endif()
    endforeach()
    if(NOT blas)
        message(FATAL_ERROR "Threaded LP64 OpenBLAS required. Install it or set -DUSE_OPENBLAS=OFF.")
    endif()
    target_include_directories(sgemm PRIVATE ${OPENBLAS_CBLAS_DIR})
    target_link_libraries(sgemm PUBLIC ${blas})
    target_compile_definitions(sgemm PRIVATE USE_OPENBLAS)
    message(STATUS "OpenBLAS: ${blas}")

    find_library(SGEMM_LIBRARY_openblas NAMES openblas)
    if(SGEMM_LIBRARY_openblas)
        set(CMAKE_REQUIRED_INCLUDES ${OPENBLAS_CBLAS_DIR})
        set(CMAKE_REQUIRED_LIBRARIES ${SGEMM_LIBRARY_openblas})
        check_c_source_runs("#include <cblas.h>
            #include <string.h>
            int main(void) {
                const char *cfg = openblas_get_config();
                return sizeof(blasint) != 4 || openblas_get_parallel() != 0 ||
                       strstr(cfg, \"USE64BITINT\") != 0 ||
                       strstr(cfg, \"DYNAMIC_ARCH\") == 0;
            }" SGEMM_SERIAL_DYN_LP64_openblas)
        if(SGEMM_SERIAL_DYN_LP64_openblas)
            target_link_libraries(sgemm PRIVATE ${CMAKE_DL_LIBS})
            target_compile_definitions(sgemm PRIVATE
                USE_OPENBLAS_AVX2
                SGEMM_OPENBLAS_AVX2_LIB="${SGEMM_LIBRARY_openblas}")
            message(STATUS "OpenBLAS AVX2 (serial dlmopen): ${SGEMM_LIBRARY_openblas}")
        else()
            message(WARNING "Serial DYNAMIC_ARCH LP64 libopenblas not usable; openblas_avx2 disabled.")
        endif()
    else()
        message(WARNING "Serial libopenblas not found; openblas_avx2 disabled.")
    endif()
endif()
foreach(program bench verify)
    add_executable(${program} bench/${program}.c)
    target_link_libraries(${program} PRIVATE bench_common)
endforeach()
target_link_libraries(verify PRIVATE Threads::Threads)
