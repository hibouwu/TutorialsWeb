#define _GNU_SOURCE
#include "runtime.h"
#include <sched.h>
#include <string.h>

#ifdef USE_OPENMP
#include <omp.h>
#include <stdatomic.h>

static atomic_int team_size = 1;

int sgemm_team_size(void) {
    return atomic_load(&team_size);
}
#endif

#ifdef USE_OPENBLAS
#include <cblas.h>
#include <pthread.h>

static pthread_once_t defaults = PTHREAD_ONCE_INIT;

/* Default OpenBLAS to single-threaded execution until explicitly configured. */
static void default_threads(void) {
    openblas_set_num_threads(1);
}

void openblas_sgemm(int N, const float *A, const float *B, float *C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }
    pthread_once(&defaults, default_threads);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N,
                1.0f, A, N, B, N, 0.0f, C, N);
}

#define DEFINE_OPENBLAS_ROW_EPI(FN_NAME, ATTR_DECL) \
ATTR_DECL \
static void FN_NAME(int N, float *restrict row, const float *restrict bias, \
                    enum sgemm_bias_mode bmode, float rb, bool relu) { \
    if (bmode == SGEMM_BIAS_PER_COL && relu) { \
        for (int j = 0; j < N; ++j) { float v = row[j] + bias[j]; row[j] = (v > 0.0f) ? v : 0.0f; } \
    } else if (bmode == SGEMM_BIAS_PER_COL) { \
        for (int j = 0; j < N; ++j) { row[j] += bias[j]; } \
    } else if (bmode == SGEMM_BIAS_PER_ROW && relu) { \
        for (int j = 0; j < N; ++j) { float v = row[j] + rb; row[j] = (v > 0.0f) ? v : 0.0f; } \
    } else if (bmode == SGEMM_BIAS_PER_ROW) { \
        for (int j = 0; j < N; ++j) { row[j] += rb; } \
    } else if (relu) { \
        for (int j = 0; j < N; ++j) { float v = row[j]; row[j] = (v > 0.0f) ? v : 0.0f; } \
    } \
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
DEFINE_OPENBLAS_ROW_EPI(apply_openblas_row_avx512, __attribute__((noinline, target("avx512f"))))
DEFINE_OPENBLAS_ROW_EPI(apply_openblas_row_avx2, __attribute__((noinline, target("avx2,no-avx512f"))))
#endif
DEFINE_OPENBLAS_ROW_EPI(apply_openblas_row_base, )

static int detect_openblas_epi_isa(void) {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0u), "c"(0u));
    if (eax < 7u) { return 0; }
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1u), "c"(0u));
    if (!((ecx >> 27) & 1u) || !((ecx >> 28) & 1u)) { return 0; }
    unsigned xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    if ((xcr0_lo & 0x6u) != 0x6u) { return 0; }
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7u), "c"(0u));
    if (!((ebx >> 5) & 1u)) { return 0; }
    int isa = 1;
    if ((xcr0_lo & 0xE6u) == 0xE6u && ((ebx >> 16) & 1u)) { isa = 2; }
#ifdef USE_OPENBLAS
    const char *cfg = openblas_get_config();
    if (cfg && (strstr(cfg, "Zen") || strstr(cfg, "Haswell"))) {
        return 1; /* keep two-pass epilogue strictly AVX2 when OpenBLAS uses Zen/Haswell AVX2 */
    }
#endif
    return isa;
#else
    return 0;
#endif
}

static void apply_openblas_epilogue_mt(int M, int N, float *C, int ldc,
                                       const struct sgemm_epilogue *ep) {
    enum sgemm_bias_mode bmode = ep->bias_mode;
    const float *bias = (bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    bool relu = (ep->act == SGEMM_ACT_RELU);
    int isa = detect_openblas_epi_isa();
#ifdef USE_OPENMP
    int nt = sgemm_team_size();
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && (size_t)M * (size_t)N >= 16384u)
#endif
    for (int i = 0; i < M; ++i) {
        float *row = C + (size_t)i * (size_t)ldc;
        float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
        if (isa == 2) {
            apply_openblas_row_avx512(N, row, bias, bmode, rb, relu);
            continue;
        } else if (isa == 1) {
            apply_openblas_row_avx2(N, row, bias, bmode, rb, relu);
            continue;
        }
#else
        (void)isa;
#endif
        apply_openblas_row_base(N, row, bias, bmode, rb, relu);
    }
}

void openblas_sgemm_ex(int M, int N, int K,
                       const float *A, int lda,
                       const float *B, int ldb,
                       float *C, int ldc,
                       const struct sgemm_epilogue *epilogue) {
    if (!sgemm_validate_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue)) {
        return;
    }
    if (K == 0 || (epilogue && epilogue->alpha == 0.0f)) {
        sgemm_apply_zero_k_epilogue(M, N, C, ldc, epilogue);
        return;
    }
    pthread_once(&defaults, default_threads);
    float alpha = epilogue ? epilogue->alpha : 1.0f;
    float beta = epilogue ? epilogue->beta : 0.0f;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                alpha, A, lda, B, ldb, beta, C, ldc);
    if (epilogue && (epilogue->bias_mode != SGEMM_BIAS_NONE || epilogue->act != SGEMM_ACT_NONE)) {
        apply_openblas_epilogue_mt(M, N, C, ldc, epilogue);
    }
}
#endif

#if defined(USE_OPENBLAS) && defined(USE_OPENBLAS_AVX2)
#include <dlfcn.h>
#include <strings.h>

typedef void (*cblas_sgemm_fn)(enum CBLAS_ORDER, enum CBLAS_TRANSPOSE, enum CBLAS_TRANSPOSE,
                               blasint, blasint, blasint, float, const float *, blasint,
                               const float *, blasint, float, float *, blasint);
typedef char *(*openblas_str_fn)(void);
typedef int (*openblas_int_fn)(void);

static pthread_once_t avx2_once = PTHREAD_ONCE_INIT;
static cblas_sgemm_fn avx2_cblas_sgemm = NULL;
static openblas_str_fn avx2_get_config = NULL;

/*
 * Load a private copy of the serial DYNAMIC_ARCH LP64 OpenBLAS in its own linker
 * namespace with OPENBLAS_CORETYPE=Zen so it dispatches to the AVX2 Zen kernel
 * while the primary linked libopenblaso keeps its default AVX-512 Cooperlake kernel.
 */
static void init_openblas_avx2(void) {
    const char *prev = getenv("OPENBLAS_CORETYPE");
    char *saved = prev ? strdup(prev) : NULL;
    if (prev && !saved) {
        fprintf(stderr, "openblas_avx2: out of memory saving OPENBLAS_CORETYPE\n");
        abort();
    }
    if (setenv("OPENBLAS_CORETYPE", "Zen", 1) != 0) {
        fprintf(stderr, "openblas_avx2: setenv(OPENBLAS_CORETYPE=Zen) failed\n");
        free(saved);
        abort();
    }

    void *handle = dlmopen(LM_ID_NEWLM, SGEMM_OPENBLAS_AVX2_LIB, RTLD_NOW | RTLD_LOCAL);

    if (saved) {
        setenv("OPENBLAS_CORETYPE", saved, 1);
        free(saved);
    } else {
        unsetenv("OPENBLAS_CORETYPE");
    }

    if (!handle) {
        fprintf(stderr, "openblas_avx2: dlmopen(%s) failed: %s\n",
                SGEMM_OPENBLAS_AVX2_LIB, dlerror());
        abort();
    }

    cblas_sgemm_fn fn = (cblas_sgemm_fn)dlsym(handle, "cblas_sgemm");
    openblas_str_fn get_core = (openblas_str_fn)dlsym(handle, "openblas_get_corename");
    openblas_str_fn get_cfg = (openblas_str_fn)dlsym(handle, "openblas_get_config");
    openblas_int_fn get_par = (openblas_int_fn)dlsym(handle, "openblas_get_parallel");
    if (!fn || !get_core || !get_cfg || !get_par) {
        fprintf(stderr, "openblas_avx2: missing CBLAS/OpenBLAS symbols in %s\n",
                SGEMM_OPENBLAS_AVX2_LIB);
        abort();
    }

    const char *core = get_core();
    int par = get_par();
    if (!core || strcasecmp(core, "Zen") != 0 || par != 0) {
        fprintf(stderr, "openblas_avx2: expected serial Zen coretype, got core=%s parallel=%d (%s)\n",
                core ? core : "(null)", par, get_cfg());
        abort();
    }

    avx2_get_config = get_cfg;
    avx2_cblas_sgemm = fn;
}

void openblas_avx2_sgemm(int N, const float *A, const float *B, float *C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }
    pthread_once(&avx2_once, init_openblas_avx2);
    avx2_cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N,
                     1.0f, A, N, B, N, 0.0f, C, N);
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((noinline, target("avx2,no-avx512f")))
#endif
static void apply_openblas_epilogue_avx2(int M, int N, float *C, int ldc,
                                         const struct sgemm_epilogue *ep) {
    enum sgemm_bias_mode bmode = ep->bias_mode;
    const float *bias = (bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    bool relu = (ep->act == SGEMM_ACT_RELU);
    for (int i = 0; i < M; ++i) {
        float *row = C + (size_t)i * (size_t)ldc;
        if (bmode == SGEMM_BIAS_PER_COL && relu) {
            for (int j = 0; j < N; ++j) {
                float v = row[j] + bias[j];
                row[j] = (v > 0.0f) ? v : 0.0f;
            }
        } else if (bmode == SGEMM_BIAS_PER_COL) {
            for (int j = 0; j < N; ++j) {
                row[j] += bias[j];
            }
        } else if (bmode == SGEMM_BIAS_PER_ROW && relu) {
            float rb = bias[i];
            for (int j = 0; j < N; ++j) {
                float v = row[j] + rb;
                row[j] = (v > 0.0f) ? v : 0.0f;
            }
        } else if (bmode == SGEMM_BIAS_PER_ROW) {
            float rb = bias[i];
            for (int j = 0; j < N; ++j) {
                row[j] += rb;
            }
        } else if (relu) {
            for (int j = 0; j < N; ++j) {
                float v = row[j];
                row[j] = (v > 0.0f) ? v : 0.0f;
            }
        }
    }
}

void openblas_avx2_sgemm_ex(int M, int N, int K,
                            const float *A, int lda,
                            const float *B, int ldb,
                            float *C, int ldc,
                            const struct sgemm_epilogue *epilogue) {
    if (!sgemm_validate_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue)) {
        return;
    }
    if (K == 0 || (epilogue && epilogue->alpha == 0.0f)) {
        sgemm_apply_zero_k_epilogue(M, N, C, ldc, epilogue);
        return;
    }
    pthread_once(&avx2_once, init_openblas_avx2);
    float alpha = epilogue ? epilogue->alpha : 1.0f;
    float beta = epilogue ? epilogue->beta : 0.0f;
    avx2_cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                     alpha, A, lda, B, ldb, beta, C, ldc);
    if (epilogue && (epilogue->bias_mode != SGEMM_BIAS_NONE || epilogue->act != SGEMM_ACT_NONE)) {
        apply_openblas_epilogue_avx2(M, N, C, ldc, epilogue);
    }
}
#endif

void sgemm_set_num_threads(int n) {
    if (n < 1) {
        n = 1;
    }
#ifdef USE_OPENBLAS
    pthread_once(&defaults, default_threads);
    openblas_set_num_threads(n);
#endif
#ifdef USE_OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(n);
    atomic_store(&team_size, n);
#endif
}

int sgemm_get_num_threads(void) {
#ifdef USE_OPENBLAS
    pthread_once(&defaults, default_threads);
    return openblas_get_num_threads();
#elif defined(USE_OPENMP)
    return sgemm_team_size();
#else
    return 1;
#endif
}

int sgemm_openblas_parallel_mode(void) {
#ifdef USE_OPENBLAS
    return openblas_get_parallel();
#else
    return -1;
#endif
}

const char *sgemm_openblas_config(void) {
#ifdef USE_OPENBLAS
    return openblas_get_config();
#else
    return "-";
#endif
}

const char *sgemm_openblas_avx2_config(void) {
#if defined(USE_OPENBLAS) && defined(USE_OPENBLAS_AVX2)
    return avx2_get_config ? avx2_get_config() : "-";
#else
    return "-";
#endif
}

int sgemm_omp_team_size(void) {
    int actual = 1;
#ifdef USE_OPENMP
    #pragma omp parallel num_threads(sgemm_team_size())
    {
        #pragma omp single
        actual = omp_get_num_threads();
    }
#endif
    return actual;
}

int sgemm_omp_worker_affinity(void *out_mask, size_t mask_bytes) {
    if (!out_mask || !mask_bytes) {
        return -1;
    }
#ifdef USE_OPENMP
    int err = 0;
    #pragma omp parallel num_threads(sgemm_team_size())
    {
        cpu_set_t *local = CPU_ALLOC((int)(mask_bytes * 8));
        if (!local) {
            #pragma omp atomic write
            err = 1;
        } else {
            if (sched_getaffinity(0, mask_bytes, local) != 0) {
                #pragma omp atomic write
                err = 1;
            } else {
                #pragma omp critical
                {
                    CPU_OR_S(mask_bytes, (cpu_set_t *)out_mask, (cpu_set_t *)out_mask, local);
                }
            }
            CPU_FREE(local);
        }
    }
    if (err) {
        return -1;
    }
    return 0;
#else
    if (sched_getaffinity(0, mask_bytes, (cpu_set_t *)out_mask) == 0) {
        return 0;
    }
    return -1;
#endif
}
