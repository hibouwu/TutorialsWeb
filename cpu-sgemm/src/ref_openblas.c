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
