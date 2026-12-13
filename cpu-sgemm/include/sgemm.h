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

/* ---------- Phase P0: Rectangular, Epilogue-Fused & Pre-packed Extensions ---------- */

enum sgemm_act {
    SGEMM_ACT_NONE = 0,
    SGEMM_ACT_RELU = 1
};

enum sgemm_bias_mode {
    SGEMM_BIAS_NONE = 0,
    SGEMM_BIAS_PER_COL = 1, /* C[i, j] += bias[j], length N (standard FC layer bias) */
    SGEMM_BIAS_PER_ROW = 2  /* C[i, j] += bias[i], length M */
};

struct sgemm_epilogue {
    float alpha;                  /* scalar multiplier on A*B (1.0f when epilogue == NULL) */
    float beta;                   /* scalar multiplier on old C (0.0f skips reading old C) */
    const float *bias;            /* optional 1D bias vector, NULL when bias_mode == NONE */
    enum sgemm_bias_mode bias_mode;
    enum sgemm_act act;
};

/*
 * Extended row-major SGEMM (v14-v18 & OpenBLAS references):
 *   C = Act(alpha * A(MxK, lda) * B(KxN, ldb) + beta * C(MxN, ldc) + bias)
 *
 * Contract:
 *   - When `epilogue == NULL`, defaults to C = A * B (alpha=1, beta=0, no bias, no activation).
 *   - Writable output `C` must not alias or overlap read-only `A`, `B`, or `epilogue->bias`.
 *   - M == 0 or N == 0 is a safe no-op. When K == 0 and M, N > 0, computes Act(beta * C + bias).
 *   - When beta == 0, multi-pass K blocking accumulates unscaled partial products and multiplies
 *     by `alpha` once on the final pass (avoiding premature intermediate overflow).
 */
typedef void (*sgemm_ex_fn)(int M, int N, int K,
                            const float *A, int lda,
                            const float *B, int ldb,
                            float *C, int ldc,
                            const struct sgemm_epilogue *epilogue);

/* Look up the extended rectangular/epilogue entry point for `name`, or NULL if square-only. */
sgemm_ex_fn sgemm_find_ex(const char *name);

/*
 * Opaque pre-packed B matrix handle for inference / repeated-RHS workloads (v18):
 *   - `sgemm_prepack_b` returns NULL on allocation failure or when built with ENABLE_OPENMP=OFF.
 *   - Once returned, a non-NULL `packed_B` handle is immutable and thread-safe for concurrent
 *     read-only `sgemm_compute_prepacked` calls writing disjoint `C` buffers.
 *   - Writable `C` must not alias `A`, `packed_B`, or `epilogue->bias`.
 *   - Caller must invoke `sgemm_free_packed_b` only after all concurrent computations complete.
 */
struct sgemm_packed_b;

struct sgemm_packed_b *sgemm_prepack_b(int K, int N, const float *B, int ldb, int max_threads);
void sgemm_compute_prepacked(int M, int N, int K,
                             const float *A, int lda,
                             const struct sgemm_packed_b *packed_B,
                             float *C, int ldc,
                             const struct sgemm_epilogue *epilogue);
void sgemm_free_packed_b(struct sgemm_packed_b *packed_B);
unsigned long long sgemm_v18_nt_calls(void);

#endif
