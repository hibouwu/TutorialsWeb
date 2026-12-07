/*
 * Step v0 (registered as "naive"):
 *   Baseline triple-nested i-j-k loop for row-major FP32 SGEMM (C = A * B),
 *   compiled strictly scalar (-O3 -fno-tree-vectorize -fno-loop-unroll-and-jam -ffp-contract=fast).
 *
 * Characteristics:
 *   - Inner k-loop strides B by N elements per step, causing poor spatial locality
 *     and frequent L1d / dTLB misses on large matrices, alongside a serial reduction chain.
 */
#include "runtime.h"

void naive_sgemm(int N, const float *A, const float *B, float *C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                float a_ik = A[(size_t)i * (size_t)N + k];
                float b_kj = B[(size_t)k * (size_t)N + j];
                sum += a_ik * b_kj;
            }
            C[(size_t)i * (size_t)N + j] = sum;
        }
    }
}
