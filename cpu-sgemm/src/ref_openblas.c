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
