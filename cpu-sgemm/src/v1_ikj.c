/*
 * Step v1 (registered as "ikj_scalar"):
 *   Single change from v0: reorder loops from i-j-k to i-k-j with restrict pointers,
 *   compiled strictly scalar (-O3 -fno-tree-vectorize -fno-loop-unroll-and-jam -ffp-contract=fast).
 *
 * Motivation:
 *   - Innermost j-loop now streams contiguously across both B[k, j] and C[i, j],
 *     enabling hardware stream prefetching and isolating pure spatial locality gains.
 */
#include "runtime.h"
#include <string.h>

void ikj_sgemm(int N, const float *restrict A, const float *restrict B, float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    memset(C, 0, (size_t)N * (size_t)N * sizeof(*C));

    for (int i = 0; i < N; ++i) {
        const float *a_row = A + (size_t)i * (size_t)N;
        float *c_row = C + (size_t)i * (size_t)N;

        for (int k = 0; k < N; ++k) {
            float a_ik = a_row[k];
            const float *b_row = B + (size_t)k * (size_t)N;

            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}
