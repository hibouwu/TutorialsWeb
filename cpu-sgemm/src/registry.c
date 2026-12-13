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
    X("avx512_asm", avx512_asm_sgemm, sgemm_v9_params) \
    X("jit_1t", jit_1t_sgemm, sgemm_v14_params)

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
    V13_ASM_CTRL(X) \
    X("omp_jit_ccd", omp_jit_ccd_sgemm, sgemm_v15_params) \
    X("omp_worksteal", omp_worksteal_sgemm, sgemm_v16_params) \
    X("omp_brgemm_splitk", omp_brgemm_splitk_sgemm, sgemm_v17_params) \
    X("omp_prepack_nt", omp_prepack_nt_sgemm, sgemm_v18_params)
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
extern char sgemm_v14_params[];
void sgemm_jit_1t_ensure_init(void);
#ifdef USE_OPENMP
extern const char sgemm_v10_params[], sgemm_v11_params[], sgemm_v12_params[], sgemm_v13_params[];
extern char sgemm_v15_params[], sgemm_v16_params[], sgemm_v17_params[], sgemm_v18_params[];
void sgemm_v15_ensure_init(void);
void sgemm_v16_ensure_init(void);
void sgemm_v17_ensure_init(void);
void sgemm_v18_ensure_init(void);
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
    if (name && !strcmp(name, "jit_1t")) {
        sgemm_jit_1t_ensure_init();
    }
#ifdef USE_OPENMP
    if (name && !strcmp(name, "omp_jit_ccd")) {
        sgemm_v15_ensure_init();
    } else if (name && !strcmp(name, "omp_worksteal")) {
        sgemm_v16_ensure_init();
    } else if (name && !strcmp(name, "omp_brgemm_splitk")) {
        sgemm_v17_ensure_init();
    } else if (name && !strcmp(name, "omp_prepack_nt")) {
        sgemm_v18_ensure_init();
    }
#endif
    for (size_t i = 0; name && i < sgemm_count; ++i) {
        if (!strcmp(name, sgemm_registry[i].name)) {
            return impl_params[i];
        }
    }
    return "-";
}

void jit_1t_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                     const struct sgemm_epilogue *);
#ifdef USE_OPENMP
void omp_jit_ccd_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                          const struct sgemm_epilogue *);
void omp_worksteal_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                            const struct sgemm_epilogue *);
void omp_brgemm_splitk_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                                const struct sgemm_epilogue *);
void omp_prepack_nt_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                             const struct sgemm_epilogue *);
void omp_prepack_nt_nont_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                                  const struct sgemm_epilogue *);
#endif
#ifdef USE_OPENBLAS
void openblas_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                       const struct sgemm_epilogue *);
#endif
#if defined(USE_OPENBLAS) && defined(USE_OPENBLAS_AVX2)
void openblas_avx2_sgemm_ex(int, int, int, const float *, int, const float *, int, float *, int,
                            const struct sgemm_epilogue *);
#endif

sgemm_ex_fn sgemm_find_ex(const char *name) {
    if (!name) {
        return NULL;
    }
    if (!strcmp(name, "jit_1t")) {
        return jit_1t_sgemm_ex;
    }
#ifdef USE_OPENMP
    if (!strcmp(name, "omp_jit_ccd")) {
        return omp_jit_ccd_sgemm_ex;
    }
    if (!strcmp(name, "omp_worksteal")) {
        return omp_worksteal_sgemm_ex;
    }
    if (!strcmp(name, "omp_brgemm_splitk")) {
        return omp_brgemm_splitk_sgemm_ex;
    }
    if (!strcmp(name, "omp_prepack_nt")) {
        return omp_prepack_nt_sgemm_ex;
    }
    if (!strcmp(name, "omp_prepack_nt+nont")) {
        return omp_prepack_nt_nont_sgemm_ex;
    }
#endif
#ifdef USE_OPENBLAS
    if (!strcmp(name, "openblas")) {
        return openblas_sgemm_ex;
    }
#endif
#if defined(USE_OPENBLAS) && defined(USE_OPENBLAS_AVX2)
    if (!strcmp(name, "openblas_avx2")) {
        return openblas_avx2_sgemm_ex;
    }
#endif
    return NULL;
}

#ifndef USE_OPENMP
struct sgemm_packed_b *sgemm_prepack_b(int K, int N, const float *B, int ldb, int max_threads) {
    (void)K; (void)N; (void)B; (void)ldb; (void)max_threads;
    return NULL;
}

void sgemm_compute_prepacked(int M, int N, int K,
                             const float *A, int lda,
                             const struct sgemm_packed_b *packed_B,
                             float *C, int ldc,
                             const struct sgemm_epilogue *epilogue) {
    (void)M; (void)N; (void)K; (void)A; (void)lda; (void)packed_B; (void)C; (void)ldc; (void)epilogue;
}

void sgemm_free_packed_b(struct sgemm_packed_b *packed_B) {
    (void)packed_B;
}

unsigned long long sgemm_v18_nt_calls(void) {
    return 0ull;
}
#endif
