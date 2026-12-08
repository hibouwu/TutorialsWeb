#ifndef SGEMM_H
#define SGEMM_H

#include <stddef.h>

/*
 * Maximum supported square matrix dimension.
 * Ensuring N <= 46340 guarantees (size_t)N * N <= INT_MAX (2,147,483,647).
 */
#define SGEMM_MAX_N 46340

/*
 * Compute row-major single-precision matrix multiplication: C = A * B.
 *
 * Contract:
 *   - For 1 <= N <= 46340, A, B, and C must each point to at least (size_t)N * N
 *     valid float elements.
 *   - Writable output C must not alias or overlap A or B. Read-only inputs A
 *     and B may share storage.
 *   - N == 0 is a safe no-op, even when A, B, or C is NULL.
 *   - Invalid N (< 0 or > SGEMM_MAX_N) or any NULL pointer when N > 0 prints a
 *     diagnostic message to stderr and calls abort().
 */
typedef void (*sgemm_fn)(int N, const float *A, const float *B, float *C);

struct sgemm_impl {
    const char *name;
    sgemm_fn fn;
};

extern const struct sgemm_impl sgemm_registry[];
extern const size_t sgemm_count;

/* Configure the thread count for OpenMP kernels and OpenBLAS before running. */
void sgemm_set_num_threads(int n);

/* Read back the OpenBLAS thread setting if linked, otherwise the OpenMP request. */
int sgemm_get_num_threads(void);

/* Query the actual active OpenMP team size (returns 1 when OpenMP is disabled). */
int sgemm_omp_team_size(void);

/*
 * Collect the union of CPU affinity masks across all active OpenMP workers into
 * the caller-allocated, zero-initialized cpu_set_t buffer `out_mask`.
 * Returns 0 on success, or -1 on error.
 */
int sgemm_omp_worker_affinity(void *out_mask, size_t mask_bytes);

/* Return compile-time tile/block parameters for `name`, or "-" if none apply. */
const char *sgemm_impl_params(const char *name);

/* Query OpenBLAS parallel backend: -1 absent, 0 sequential, 1 pthread, 2 OpenMP. */
int sgemm_openblas_parallel_mode(void);

/* Return OpenBLAS's build configuration string, or "-" when OpenBLAS is not linked. */
const char *sgemm_openblas_config(void);

/* Return the AVX2 (Zen coretype) OpenBLAS configuration string once loaded, else "-". */
const char *sgemm_openblas_avx2_config(void);

#endif
