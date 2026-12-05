/*
 * Step v3 (registered as "avx2_8x8"):
 *   Single change from v2: replace inner scalar/auto-vectorized block loops with an
 *   explicit AVX2 + FMA 8x8 register-blocked microkernel directly on unpacked A/B.
 *
 * Motivation:
 *   - Holds an 8x8 tile of C in 8 YMM registers across the K-block depth, eliminating
 *     repeated L1d stores/loads of C on every k iteration and feeding both FMA pipes.
 *   - Compiled with -mno-avx512f to strictly isolate AVX2 execution.
 */
#include "runtime.h"
#include <immintrin.h>

#ifndef SGEMM_V3_BS
#define SGEMM_V3_BS 64
#endif

_Static_assert(SGEMM_V3_BS > 0 && SGEMM_V3_BS <= SGEMM_MAX_N, "invalid block size");

/* The values above, for the `params` column of the logs (registry.c). */
const char sgemm_v3_params[] = "BS=" SGEMM_STR(SGEMM_V3_BS);

static inline int min_int(int a, int b) {
    if (a < b) {
        return a;
    }
    return b;
}

/*
 * Update one (rows x cols) micro-tile (`rows <= 8`, `cols <= 8`).
 * When `first_k` is true (kk == 0), start from zero accumulators to overwrite C
 * cleanly without reading initial NaN/dirty entries; otherwise load and accumulate.
 */
static void microkernel_8x8_unpacked(int N, int depth, int rows, int cols, int first_k,
                                     const float *a, const float *b, float *c) {
    if (rows == 8 && cols == 8) {
        __m256 acc[8];

        for (int r = 0; r < 8; ++r) {
            if (first_k) {
                acc[r] = _mm256_setzero_ps();
            } else {
                acc[r] = _mm256_loadu_ps(c + (size_t)r * (size_t)N);
            }
        }

        for (int p = 0; p < depth; ++p) {
            __m256 bv = _mm256_loadu_ps(b + (size_t)p * (size_t)N);
            for (int r = 0; r < 8; ++r) {
                __m256 av = _mm256_broadcast_ss(a + (size_t)r * (size_t)N + p);
                acc[r] = _mm256_fmadd_ps(av, bv, acc[r]);
            }
        }

        for (int r = 0; r < 8; ++r) {
            _mm256_storeu_ps(c + (size_t)r * (size_t)N, acc[r]);
        }
    } else {
        /* Scalar fallback for partial edge tiles without out-of-bounds C access. */
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < cols; ++j) {
                float sum = first_k ? 0.0f : c[(size_t)r * (size_t)N + j];
                for (int p = 0; p < depth; ++p) {
                    sum += a[(size_t)r * (size_t)N + p] * b[(size_t)p * (size_t)N + j];
                }
                c[(size_t)r * (size_t)N + j] = sum;
            }
        }
    }
}

void avx2_8x8_sgemm(int N, const float *restrict A, const float *restrict B, float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    for (int ii = 0; ii < N; ii += SGEMM_V3_BS) {
        int i_end = min_int(ii + SGEMM_V3_BS, N);

        for (int kk = 0; kk < N; kk += SGEMM_V3_BS) {
            int depth = min_int(SGEMM_V3_BS, N - kk);
            int first_k = (kk == 0);

            for (int jj = 0; jj < N; jj += SGEMM_V3_BS) {
                int j_end = min_int(jj + SGEMM_V3_BS, N);

                for (int i = ii; i < i_end; i += 8) {
                    int tile_rows = min_int(8, i_end - i);

                    for (int j = jj; j < j_end; j += 8) {
                        int tile_cols = min_int(8, j_end - j);
                        const float *a_tile = A + (size_t)i * (size_t)N + kk;
                        const float *b_tile = B + (size_t)kk * (size_t)N + j;
                        float *c_tile = C + (size_t)i * (size_t)N + j;

                        microkernel_8x8_unpacked(N, depth, tile_rows, tile_cols, first_k,
                                                 a_tile, b_tile, c_tile);
                    }
                }
            }
        }
    }
}
