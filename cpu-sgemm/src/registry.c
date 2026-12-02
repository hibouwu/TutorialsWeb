#include "sgemm.h"
#include <string.h>

/*
 * Mirror compile-time parameter defaults so sgemm_impl_params() can report
 * active blocking shapes in CSV logs without pulling kernel headers.
 */
#ifndef SGEMM_BS
#define SGEMM_BS 64
#endif

#ifndef SGEMM_PACK_MR
#define SGEMM_PACK_MR 8
#endif
#ifndef SGEMM_PACK_NR
#define SGEMM_PACK_NR 8
#endif
#ifndef SGEMM_PACK_MC
#define SGEMM_PACK_MC 64
#endif
#ifndef SGEMM_PACK_NC
#define SGEMM_PACK_NC 256
#endif
#ifndef SGEMM_PACK_KC
#define SGEMM_PACK_KC 256
#endif

#ifndef SGEMM_V7_MR
#define SGEMM_V7_MR 6
#endif
#ifndef SGEMM_V7_NR
#define SGEMM_V7_NR 16
#endif
#ifndef SGEMM_V7_MC
#define SGEMM_V7_MC 144
#endif
#ifndef SGEMM_V7_NC
#define SGEMM_V7_NC 480
#endif
#ifndef SGEMM_V7_KC
#define SGEMM_V7_KC 256
#endif

#ifndef SGEMM_V8_MR
#define SGEMM_V8_MR 12
#endif
#ifndef SGEMM_V8_NR
#define SGEMM_V8_NR 32
#endif
#ifndef SGEMM_V8_MC
#define SGEMM_V8_MC 144
#endif
#ifndef SGEMM_V8_NC
#define SGEMM_V8_NC 480
#endif
#ifndef SGEMM_V8_KC
#define SGEMM_V8_KC 160
#endif

#ifndef SGEMM_V13_MR
#define SGEMM_V13_MR 8
#endif
#ifndef SGEMM_V13_NR
#define SGEMM_V13_NR 32
#endif
#ifndef SGEMM_V13_MC
#define SGEMM_V13_MC 96
#endif
#ifndef SGEMM_V13_NC
#define SGEMM_V13_NC 512
#endif
#ifndef SGEMM_V13_KC
#define SGEMM_V13_KC 384
#endif

#define SGEMM_STR1(x) #x
#define SGEMM_STR(x) SGEMM_STR1(x)
#define SGEMM_FMT5(mr, nr, mc, nc, kc) \
    SGEMM_STR(mr) "x" SGEMM_STR(nr) "/" SGEMM_STR(mc) "x" SGEMM_STR(nc) "x" SGEMM_STR(kc)

static const char sgemm_bs_str[] = "BS=" SGEMM_STR(SGEMM_BS);
static const char sgemm_pack_str[] =
    SGEMM_FMT5(SGEMM_PACK_MR, SGEMM_PACK_NR, SGEMM_PACK_MC, SGEMM_PACK_NC, SGEMM_PACK_KC);
static const char sgemm_v7_str[] =
    SGEMM_FMT5(SGEMM_V7_MR, SGEMM_V7_NR, SGEMM_V7_MC, SGEMM_V7_NC, SGEMM_V7_KC);
static const char sgemm_v8_str[] =
    SGEMM_FMT5(SGEMM_V8_MR, SGEMM_V8_NR, SGEMM_V8_MC, SGEMM_V8_NC, SGEMM_V8_KC);
static const char sgemm_v13_str[] =
    SGEMM_FMT5(SGEMM_V13_MR, SGEMM_V13_NR, SGEMM_V13_MC, SGEMM_V13_NC, SGEMM_V13_KC);

const char *sgemm_impl_params(const char *name) {
    if (!name) {
        return "-";
    }
    if (!strcmp(name, "blocked") || !strcmp(name, "avx2_8x8")) {
        return sgemm_bs_str;
    }
    if (!strcmp(name, "avx2_gotoblas_pack") ||
        !strcmp(name, "avx2_unroll") ||
        !strcmp(name, "avx2_prefetch")) {
        return sgemm_pack_str;
    }
    if (!strcmp(name, "avx2_params_tuned")) {
        return sgemm_v7_str;
    }
    if (!strcmp(name, "avx512_params_tuned") ||
        !strcmp(name, "avx512_asm") ||
        !strcmp(name, "omp_ic") ||
        !strcmp(name, "omp_shared_b") ||
        !strcmp(name, "omp_ic_jr")) {
        return sgemm_v8_str;
    }
    if (!strcmp(name, "omp_params_tuned")) {
        return sgemm_v13_str;
    }
    return "-";
}

#define TUTORIAL_KERNELS(X) \
    X("naive", naive_sgemm) \
    X("ikj", ikj_sgemm) \
    X("blocked", blocked_sgemm) \
    X("avx2_8x8", avx2_8x8_sgemm) \
    X("avx2_gotoblas_pack", avx2_gotoblas_pack_sgemm) \
    X("avx2_unroll", avx2_unroll_sgemm) \
    X("avx2_prefetch", avx2_prefetch_sgemm) \
    X("avx2_params_tuned", avx2_params_tuned_sgemm) \
    X("avx512_params_tuned", avx512_params_tuned_sgemm) \
    X("avx512_asm", avx512_asm_sgemm)

#ifdef USE_OPENMP
#define PARALLEL_KERNELS(X) \
    X("omp_ic", omp_ic_sgemm) \
    X("omp_shared_b", omp_shared_b_sgemm) \
    X("omp_ic_jr", omp_ic_jr_sgemm) \
    X("omp_params_tuned", omp_params_tuned_sgemm)
#else
#define PARALLEL_KERNELS(X)
#endif

#ifdef USE_OPENBLAS
#define REFERENCE(X) X("openblas", openblas_sgemm)
#else
#define REFERENCE(X)
#endif

#define DECLARE(name, fn) void fn(int, const float *, const float *, float *);
TUTORIAL_KERNELS(DECLARE)
PARALLEL_KERNELS(DECLARE)
REFERENCE(DECLARE)

#define ENTRY(name, fn) {name, fn},
const struct sgemm_impl sgemm_registry[] = {
    TUTORIAL_KERNELS(ENTRY)
    PARALLEL_KERNELS(ENTRY)
    REFERENCE(ENTRY)
};
const size_t sgemm_count = sizeof(sgemm_registry) / sizeof(sgemm_registry[0]);
