/*
 * Step v2b (registered as "blocked_autovec"):
 *   Single change from v2 ("blocked_scalar"): lift -fno-tree-vectorize and
 *   -fno-loop-unroll-and-jam, compiling the same 3D blocked loop nest with
 *   -O3 -mno-avx512f -ffp-contract=fast. Its block edge SGEMM_V2B_BS is searched on its
 *   own (experiments/search.sh v2b), independently of v2's SGEMM_V2_BS.
 *
 * Motivation:
 *   - Shows what GCC's auto-vectorization and 2x unroll-and-jam achieve with AVX2 + FMA
 *     without hand-written intrinsics. In the generated code C is still loaded and stored
 *     once every two k steps (no register-resident accumulators).
 */
#include "runtime.h"
#include <string.h>

#ifndef SGEMM_V2B_BS
#define SGEMM_V2B_BS 64
#endif

_Static_assert(SGEMM_V2B_BS > 0 && SGEMM_V2B_BS <= SGEMM_MAX_N, "invalid block size");

/* The values above, for the `params` column of the logs (registry.c). */
const char sgemm_v2b_params[] = "BS=" SGEMM_STR(SGEMM_V2B_BS);

static inline int min_int(int a, int b) {
    if (a < b) {
        return a;
    }
    return b;
}

void blocked_autovec_sgemm(int N, const float *restrict A, const float *restrict B, float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    memset(C, 0, (size_t)N * (size_t)N * sizeof(*C));

    for (int ii = 0; ii < N; ii += SGEMM_V2B_BS) {
        int i_end = min_int(ii + SGEMM_V2B_BS, N);

        for (int kk = 0; kk < N; kk += SGEMM_V2B_BS) {
            int k_end = min_int(kk + SGEMM_V2B_BS, N);

            for (int jj = 0; jj < N; jj += SGEMM_V2B_BS) {
                int j_end = min_int(jj + SGEMM_V2B_BS, N);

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
