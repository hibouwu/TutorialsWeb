/*
 * Step v2 (registered as "blocked_scalar"):
 *   Single change from v1: add 3D cache tiling (ii, kk, jj) of block edge SGEMM_V2_BS,
 *   compiled strictly scalar (-O3 -fno-tree-vectorize -fno-loop-unroll-and-jam -ffp-contract=fast).
 *
 * Motivation:
 *   - Isolates cache tiling of the A, B and C sub-blocks in scalar execution (without compiler
 *     auto-vectorization or unroll-and-jam); C is still loaded and stored once per k step.
 *     Its block edge is searched on its own (experiments/search.sh v2).
 *   - Cross-K contract: C is zero-initialized once on entry so all kk blocks
 *     accumulate cleanly via `+=` without reading initial NaN entries.
 */
#include "runtime.h"
#include <string.h>

#ifndef SGEMM_V2_BS
#define SGEMM_V2_BS 64
#endif

_Static_assert(SGEMM_V2_BS > 0 && SGEMM_V2_BS <= SGEMM_MAX_N, "invalid block size");

/* The values above, for the `params` column of the logs (registry.c). */
const char sgemm_v2_params[] = "BS=" SGEMM_STR(SGEMM_V2_BS);

static inline int min_int(int a, int b) {
    if (a < b) {
        return a;
    }
    return b;
}

void blocked_sgemm(int N, const float *restrict A, const float *restrict B, float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    memset(C, 0, (size_t)N * (size_t)N * sizeof(*C));

    for (int ii = 0; ii < N; ii += SGEMM_V2_BS) {
        int i_end = min_int(ii + SGEMM_V2_BS, N);

        for (int kk = 0; kk < N; kk += SGEMM_V2_BS) {
            int k_end = min_int(kk + SGEMM_V2_BS, N);

            for (int jj = 0; jj < N; jj += SGEMM_V2_BS) {
                int j_end = min_int(jj + SGEMM_V2_BS, N);

                for (int i = ii; i < i_end; ++i) {
                    const float *a_row = A + (size_t)i * (size_t)N;
                    float *c_row = C + (size_t)i * (size_t)N;

                    for (int k = kk; k < k_end; ++k) {
                        float a_ik = a_row[k];
                        const float *b_row = B + (size_t)k * (size_t)N;

                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
