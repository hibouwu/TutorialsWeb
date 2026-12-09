#include "sgemm.h"
#include <string.h>

/*
 * X(name, function, params): params is the string the kernel exports from the macro values
 * it was compiled with (src/runtime.h), or no_params for kernels without parameters.
 */
#define TUTORIAL_KERNELS(X) \
    X("naive", naive_sgemm, no_params) \
    X("ikj_scalar", ikj_sgemm, no_params) \
    X("blocked_scalar", blocked_sgemm, sgemm_v2_params) \
    X("blocked_autovec", blocked_autovec_sgemm, sgemm_v2b_params) \
    X("avx2_8x8", avx2_8x8_sgemm, sgemm_v3_params) \
    X("avx2_gotoblas_pack", avx2_gotoblas_pack_sgemm, sgemm_v4_params) \
    X("avx2_unroll", avx2_unroll_sgemm, sgemm_v5_params) \
    X("avx2_prefetch", avx2_prefetch_sgemm, sgemm_v6_params) \
    X("avx2_params_tuned", avx2_params_tuned_sgemm, sgemm_v7_params) \
    X("avx512_params_tuned", avx512_params_tuned_sgemm, sgemm_v8_params) \
    X("avx512_asm", avx512_asm_sgemm, sgemm_v9_params)

#ifdef USE_OPENMP
#ifdef SGEMM_ENABLE_V13_ASM_CTRL
#define V13_ASM_CTRL(X) X("omp_ccd_asm", omp_ccd_asm_sgemm, sgemm_v13_params)
#else
#define V13_ASM_CTRL(X)
#endif
#define PARALLEL_KERNELS(X) \
    X("omp_ic", omp_ic_sgemm, sgemm_v10_params) \
    X("omp_shared_b", omp_shared_b_sgemm, sgemm_v11_params) \
    X("omp_ic_jr", omp_ic_jr_sgemm, sgemm_v12_params) \
    X("omp_ccd", omp_ccd_sgemm, sgemm_v13_params) \
    V13_ASM_CTRL(X)
#else
#define PARALLEL_KERNELS(X)
#endif

#if defined(USE_OPENBLAS) && defined(USE_OPENBLAS_AVX2)
#define REFERENCE_AVX2(X) X("openblas_avx2", openblas_avx2_sgemm, no_params)
#else
#define REFERENCE_AVX2(X)
#endif

#ifdef USE_OPENBLAS
#define REFERENCE(X) X("openblas", openblas_sgemm, no_params)
#else
#define REFERENCE(X)
#endif

static const char no_params[] = "-";

#define DECLARE(name, fn, params) void fn(int, const float *, const float *, float *);
TUTORIAL_KERNELS(DECLARE)
PARALLEL_KERNELS(DECLARE)
REFERENCE_AVX2(DECLARE)
REFERENCE(DECLARE)

extern const char sgemm_v2_params[], sgemm_v2b_params[], sgemm_v3_params[], sgemm_v4_params[],
    sgemm_v5_params[], sgemm_v6_params[], sgemm_v7_params[], sgemm_v8_params[], sgemm_v9_params[];
#ifdef USE_OPENMP
extern const char sgemm_v10_params[], sgemm_v11_params[], sgemm_v12_params[], sgemm_v13_params[];
#endif

#define ENTRY(name, fn, params) {name, fn},
const struct sgemm_impl sgemm_registry[] = {
    TUTORIAL_KERNELS(ENTRY)
    PARALLEL_KERNELS(ENTRY)
    REFERENCE_AVX2(ENTRY)
    REFERENCE(ENTRY)
};
const size_t sgemm_count = sizeof(sgemm_registry) / sizeof(sgemm_registry[0]);

/* Same order as sgemm_registry. */
#define PARAMS(name, fn, params) params,
static const char *const impl_params[] = {
    TUTORIAL_KERNELS(PARAMS)
    PARALLEL_KERNELS(PARAMS)
    REFERENCE_AVX2(PARAMS)
    REFERENCE(PARAMS)
};

const char *sgemm_impl_params(const char *name) {
    for (size_t i = 0; name && i < sgemm_count; ++i) {
        if (!strcmp(name, sgemm_registry[i].name)) {
            return impl_params[i];
        }
    }
    return "-";
}
