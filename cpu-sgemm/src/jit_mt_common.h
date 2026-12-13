/*
 * Shared pure-C11 helper routines for multi-core JIT kernels (v15-v18).
 *
 * Host ISA invariant:
 *   Compiled with -mno-avx -mno-avx2 -mno-fma -mno-avx512f (baseline x86-64 SSE2).
 *   Only `jit_pack_b_panel_avx2` uses `__attribute__((target("avx2")))` and is invoked
 *   strictly after `jit_solve_mt_base` confirms OS + CPU support via CPUID + XGETBV.
 */
#ifndef SGEMM_JIT_MT_COMMON_H
#define SGEMM_JIT_MT_COMMON_H

#include "jit_solver.h"
#include "jit_x86.h"
#include "runtime.h"
#include <errno.h>
#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#if defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#include <xmmintrin.h>
#endif

enum {
    JIT_MT_MAX_THREADS = 256
};

static inline int jit_min_int(int a, int b) {
    return (a < b) ? a : b;
}

static inline int jit_max_int(int a, int b) {
    return (a > b) ? a : b;
}

static inline void jit_cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

static inline size_t jit_panel_stride(int depth, int width) {
    size_t raw_floats = (size_t)depth * (size_t)width;
    return (raw_floats + 15u) & ~(size_t)15u;
}

static inline void jit_pack_a_panel_exact(int lda, int valid, int depth,
                                          const float *a_ir, float *dst) {
#if defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64)
    if (valid == 4) {
        int p = 0;
        for (; p + 4 <= depth; p += 4) {
            __m128 r0 = _mm_loadu_ps(a_ir + 0 * (size_t)lda + p);
            __m128 r1 = _mm_loadu_ps(a_ir + 1 * (size_t)lda + p);
            __m128 r2 = _mm_loadu_ps(a_ir + 2 * (size_t)lda + p);
            __m128 r3 = _mm_loadu_ps(a_ir + 3 * (size_t)lda + p);
            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            _mm_storeu_ps(dst + (size_t)(p + 0) * 4, r0);
            _mm_storeu_ps(dst + (size_t)(p + 1) * 4, r1);
            _mm_storeu_ps(dst + (size_t)(p + 2) * 4, r2);
            _mm_storeu_ps(dst + (size_t)(p + 3) * 4, r3);
        }
        for (; p < depth; ++p) {
            for (int r = 0; r < 4; ++r) { dst[(size_t)p * 4 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    }
    if (valid == 6) {
        int p = 0;
        for (; p + 4 <= depth; p += 4) {
            __m128 a0 = _mm_loadu_ps(a_ir + 0 * (size_t)lda + p);
            __m128 a1 = _mm_loadu_ps(a_ir + 1 * (size_t)lda + p);
            __m128 a2 = _mm_loadu_ps(a_ir + 2 * (size_t)lda + p);
            __m128 a3 = _mm_loadu_ps(a_ir + 3 * (size_t)lda + p);
            _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
            __m128 b0 = _mm_loadu_ps(a_ir + 4 * (size_t)lda + p);
            __m128 b1 = _mm_loadu_ps(a_ir + 5 * (size_t)lda + p);
            __m128 lo = _mm_unpacklo_ps(b0, b1);
            __m128 hi = _mm_unpackhi_ps(b0, b1);
            _mm_storeu_ps(dst + (size_t)(p + 0) * 6 + 0, a0);
            _mm_storel_epi64((__m128i_u *)(void *)(dst + (size_t)(p + 0) * 6 + 4), _mm_castps_si128(lo));
            _mm_storeu_ps(dst + (size_t)(p + 1) * 6 + 0, a1);
            _mm_storel_epi64((__m128i_u *)(void *)(dst + (size_t)(p + 1) * 6 + 4),
                             _mm_castps_si128(_mm_movehl_ps(lo, lo)));
            _mm_storeu_ps(dst + (size_t)(p + 2) * 6 + 0, a2);
            _mm_storel_epi64((__m128i_u *)(void *)(dst + (size_t)(p + 2) * 6 + 4), _mm_castps_si128(hi));
            _mm_storeu_ps(dst + (size_t)(p + 3) * 6 + 0, a3);
            _mm_storel_epi64((__m128i_u *)(void *)(dst + (size_t)(p + 3) * 6 + 4),
                             _mm_castps_si128(_mm_movehl_ps(hi, hi)));
        }
        for (; p < depth; ++p) {
            for (int r = 0; r < 6; ++r) { dst[(size_t)p * 6 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    }
    if (valid == 8) {
        int p = 0;
        for (; p + 4 <= depth; p += 4) {
            __m128 a0 = _mm_loadu_ps(a_ir + 0 * (size_t)lda + p);
            __m128 a1 = _mm_loadu_ps(a_ir + 1 * (size_t)lda + p);
            __m128 a2 = _mm_loadu_ps(a_ir + 2 * (size_t)lda + p);
            __m128 a3 = _mm_loadu_ps(a_ir + 3 * (size_t)lda + p);
            _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
            __m128 b0 = _mm_loadu_ps(a_ir + 4 * (size_t)lda + p);
            __m128 b1 = _mm_loadu_ps(a_ir + 5 * (size_t)lda + p);
            __m128 b2 = _mm_loadu_ps(a_ir + 6 * (size_t)lda + p);
            __m128 b3 = _mm_loadu_ps(a_ir + 7 * (size_t)lda + p);
            _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
            _mm_storeu_ps(dst + (size_t)(p + 0) * 8 + 0, a0);
            _mm_storeu_ps(dst + (size_t)(p + 0) * 8 + 4, b0);
            _mm_storeu_ps(dst + (size_t)(p + 1) * 8 + 0, a1);
            _mm_storeu_ps(dst + (size_t)(p + 1) * 8 + 4, b1);
            _mm_storeu_ps(dst + (size_t)(p + 2) * 8 + 0, a2);
            _mm_storeu_ps(dst + (size_t)(p + 2) * 8 + 4, b2);
            _mm_storeu_ps(dst + (size_t)(p + 3) * 8 + 0, a3);
            _mm_storeu_ps(dst + (size_t)(p + 3) * 8 + 4, b3);
        }
        for (; p < depth; ++p) {
            for (int r = 0; r < 8; ++r) { dst[(size_t)p * 8 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    }
#endif
    switch (valid) {
    case 4:
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < 4; ++r) { dst[(size_t)p * 4 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    case 5:
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < 5; ++r) { dst[(size_t)p * 5 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    case 6:
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < 6; ++r) { dst[(size_t)p * 6 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    case 8:
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < 8; ++r) { dst[(size_t)p * 8 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    case 12:
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < 12; ++r) { dst[(size_t)p * 12 + r] = a_ir[(size_t)r * (size_t)lda + p]; }
        }
        return;
    default:
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < valid; ++r) {
                dst[(size_t)p * (size_t)valid + r] = a_ir[(size_t)r * (size_t)lda + p];
            }
        }
        return;
    }
}

static inline void jit_pack_a_exact(int lda, int rows, int depth, int mr,
                                    const float *a, float *packed) {
    size_t step = jit_panel_stride(depth, mr);
    for (int ir = 0; ir < rows; ir += mr) {
        int valid = jit_min_int(mr, rows - ir);
        jit_pack_a_panel_exact(lda, valid, depth, a + (size_t)ir * (size_t)lda, packed);
        packed += step;
    }
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((noinline, target("avx2")))
#endif
static void jit_pack_b_panel_avx2(int ldb, int cols, int depth, int nr,
                                  const float *b, float *packed) {
    if (cols == 32 && nr == 32) {
        for (int p = 0; p < depth; ++p) {
            memcpy(packed + (size_t)p * 32, b + (size_t)p * (size_t)ldb, 32 * sizeof(float));
        }
        return;
    }
    if (cols == 16 && nr == 16) {
        for (int p = 0; p < depth; ++p) {
            memcpy(packed + (size_t)p * 16, b + (size_t)p * (size_t)ldb, 16 * sizeof(float));
        }
        return;
    }
    if (cols == 8 && nr == 8) {
        for (int p = 0; p < depth; ++p) {
            memcpy(packed + (size_t)p * 8, b + (size_t)p * (size_t)ldb, 8 * sizeof(float));
        }
        return;
    }
    for (int p = 0; p < depth; ++p) {
        const float *src_row = b + (size_t)p * (size_t)ldb;
        float *dst_row = packed + (size_t)p * (size_t)nr;
        memcpy(dst_row, src_row, (size_t)cols * sizeof(float));
        if (cols < nr) {
            memset(dst_row + cols, 0, (size_t)(nr - cols) * sizeof(float));
        }
    }
}

static inline void jit_scalar_fallback_ex(int M, int N, int K,
                                          const float *A, int lda,
                                          const float *B, int ldb,
                                          float *C, int ldc,
                                          const struct sgemm_epilogue *ep) {
    float alpha = ep ? ep->alpha : 1.0f;
    float beta = ep ? ep->beta : 0.0f;
    enum sgemm_bias_mode bmode = ep ? ep->bias_mode : SGEMM_BIAS_NONE;
    const float *bias = (ep && bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    bool relu = ep && (ep->act == SGEMM_ACT_RELU);

    for (int i = 0; i < M; ++i) {
        float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f;
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < K; ++p) {
                sum += A[(size_t)i * (size_t)lda + p] * B[(size_t)p * (size_t)ldb + j];
            }
            float v = alpha * sum + ((beta != 0.0f) ? (beta * C[(size_t)i * (size_t)ldc + j]) : 0.0f);
            if (bmode == SGEMM_BIAS_PER_COL) {
                v += bias[j];
            } else if (bmode == SGEMM_BIAS_PER_ROW) {
                v += rb;
            }
            if (relu) {
                v = (v > 0.0f) ? v : 0.0f;
            }
            C[(size_t)i * (size_t)ldc + j] = v;
        }
    }
}

/* Single-thread unpacked SUP direct guard for tiny matrices where OMP fork/join dominates. */
static inline void jit_mt_run_sup_1t(const struct jit_ukernel_set *uk, int kc,
                                     int M, int N, int K,
                                     const float *A, int lda,
                                     const float *B, int ldb,
                                     float *C, int ldc) {
    const int sup_mr = uk->sup_mr;
    const int nr = uk->nr;
    const int lanes = uk->lanes;

    struct jit_sup_aux aux;
    aux.lda_bytes = (size_t)lda * sizeof(float);
    aux.ldb_bytes = (size_t)ldb * sizeof(float);
    aux.ldc_bytes = (size_t)ldc * sizeof(float);
    aux.avx2_mask = NULL;
    aux.k_mask    = 0;

    int num_pc = sgemm_ceil_div_pos(K, kc);
    int num_jr = sgemm_ceil_div_pos(N, nr);
    int num_ir = sgemm_ceil_div_pos(M, sup_mr);

    for (int p_idx = 0; p_idx < num_pc; ++p_idx) {
        int pc = p_idx * kc;
        int depth = jit_min_int(K - pc, kc);
        aux.first_k = (p_idx == 0) ? 1 : 0;

        for (int j_idx = 0; j_idx < num_jr; ++j_idx) {
            int jr = j_idx * nr;
            int tile_cols = jit_min_int(nr, N - jr);
            enum jit_col_mode col_mode;
            if (tile_cols == nr) {
                col_mode = JIT_COL_FULL;
            } else if (tile_cols <= lanes) {
                col_mode = JIT_COL_TAIL_LO;
                aux.k_mask = (uint32_t)((1u << tile_cols) - 1u);
                aux.avx2_mask = jit_avx2_lane_mask(tile_cols);
            } else {
                int rem = tile_cols - lanes;
                col_mode = JIT_COL_TAIL_HI;
                aux.k_mask = (uint32_t)((1u << rem) - 1u);
                aux.avx2_mask = jit_avx2_lane_mask(rem);
            }

            const float *b_panel = B + (size_t)pc * (size_t)ldb + jr;
            for (int i_idx = 0; i_idx < num_ir; ++i_idx) {
                int ir = i_idx * sup_mr;
                int tile_rows = jit_min_int(sup_mr, M - ir);
                const float *a_tile = A + (size_t)ir * (size_t)lda + pc;
                float *c_tile = C + (size_t)ir * (size_t)ldc + jr;
                uk->sup[tile_rows][col_mode](depth, a_tile, b_panel, c_tile, &aux);
            }
        }
    }
}

/*
 * Barrier-free L1-DTLB-tiled Column-Parallel SUP direct kernel for wide-N skinny-M shapes
 * (M <= 3*sup_mr, ceil(N/nr) >= 2*T, alpha == 1, beta == 0, e.g. M=1..16, N=4096, K=4096..8192):
 *   - Eliminates 100% of pack_b writes/RFO on low-reuse 64-128 MiB weight matrices;
 *   - Tiles K by kc_sup=32 so each step touches 32..64 4 KiB pages of B (< 72-entry Zen 4 L1 DTLB)
 *     while the thread's C column band (<= 16-32 KiB) stays resident in private L1d/L2 across K.
 */
static inline bool jit_mt_can_col_sup(const struct jit_ukernel_set *uk,
                                      int M, int N, int requested,
                                      const struct sgemm_epilogue *ep) {
    if (requested <= 1 || M > 3 * uk->sup_mr) {
        return false;
    }
    int tiles_n = sgemm_ceil_div_pos(N, uk->nr);
    if (tiles_n < 2 * requested) {
        return false;
    }
    if (ep && (ep->alpha != 1.0f || ep->beta != 0.0f)) {
        return false;
    }
    return true;
}

static inline int jit_mt_choose_col_sup_kc(int sup_mr, int M, int kc_override) {
    if (kc_override >= 8) {
        return kc_override;
    }
    /*
     * Calibrated by HM19 (J3_v17_col_sup):
     *   - When M <= sup_mr (1 row tile, zero B reuse across rows), kc_sup=32 keeps B page touches
     *     inside the 72-entry L1 DTLB (555 GFLOPS on 4x3072x4096);
     *   - When M > sup_mr (2..3 row tiles reusing each B panel), kc_sup=256 fits inside L2 DTLB &
     *     L1d/L2 while cutting C load/store passes 8x (+38% to 760-850 GFLOPS at M=16).
     */
    return (M <= sup_mr) ? 32 : 256;
}

static inline void jit_mt_apply_band_epilogue(int M, int col_lo, int col_hi,
                                              float *C, int ldc,
                                              const struct sgemm_epilogue *ep) {
    if (!ep || (ep->bias_mode == SGEMM_BIAS_NONE && ep->act == SGEMM_ACT_NONE)) {
        return;
    }
    enum sgemm_bias_mode bmode = ep->bias_mode;
    const float *bias = (bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    bool relu = (ep->act == SGEMM_ACT_RELU);

    for (int i = 0; i < M; ++i) {
        float *row = C + (size_t)i * (size_t)ldc;
        float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f;
        for (int j = col_lo; j < col_hi; ++j) {
            float v = row[j];
            if (bmode == SGEMM_BIAS_PER_COL) {
                v += bias[j];
            } else if (bmode == SGEMM_BIAS_PER_ROW) {
                v += rb;
            }
            if (relu) {
                v = (v > 0.0f) ? v : 0.0f;
            }
            row[j] = v;
        }
    }
}

static inline void jit_mt_run_col_sup_panel(const struct jit_ukernel_set *uk,
                                            int M, int N, int K,
                                            const float *A, int lda,
                                            const float *B, int ldb,
                                            float *C, int ldc,
                                            int p_lo, int p_hi,
                                            int kc_sup_arg,
                                            const struct sgemm_epilogue *ep) {
    if (p_lo >= p_hi) {
        return;
    }
    const int sup_mr = uk->sup_mr;
    const int nr = uk->nr;
    const int lanes = uk->lanes;
    const int kc_sup = jit_mt_choose_col_sup_kc(sup_mr, M, kc_sup_arg);

    struct jit_sup_aux aux;
    aux.lda_bytes = (size_t)lda * sizeof(float);
    aux.ldb_bytes = (size_t)ldb * sizeof(float);
    aux.ldc_bytes = (size_t)ldc * sizeof(float);
    aux.avx2_mask = NULL;
    aux.k_mask    = 0;

    /* Sub-band of <= 8 NR panels (<= 256 cols -> 16 KiB of C at M=16) stays hot in L1d across K. */
    const int sub_panels = 8;
    const int num_pc_sup = sgemm_ceil_div_pos(K, kc_sup);
    const int num_ir_sup = sgemm_ceil_div_pos(M, sup_mr);

    for (int pb = p_lo; pb < p_hi; pb += sub_panels) {
        int pe = jit_min_int(p_hi, pb + sub_panels);
        for (int p_idx = 0; p_idx < num_pc_sup; ++p_idx) {
            int pc = p_idx * kc_sup;
            int depth = jit_min_int(K - pc, kc_sup);
            aux.first_k = (p_idx == 0) ? 1 : 0;

            for (int gp = pb; gp < pe; ++gp) {
                int jr = gp * nr;
                int tile_cols = jit_min_int(nr, N - jr);
                enum jit_col_mode col_mode;
                if (tile_cols == nr) {
                    col_mode = JIT_COL_FULL;
                } else if (tile_cols <= lanes) {
                    col_mode = JIT_COL_TAIL_LO;
                    aux.k_mask = (uint32_t)((1u << tile_cols) - 1u);
                    aux.avx2_mask = jit_avx2_lane_mask(tile_cols);
                } else {
                    int rem = tile_cols - lanes;
                    col_mode = JIT_COL_TAIL_HI;
                    aux.k_mask = (uint32_t)((1u << rem) - 1u);
                    aux.avx2_mask = jit_avx2_lane_mask(rem);
                }

                const float *b_panel = B + (size_t)pc * (size_t)ldb + jr;
                for (int i_idx = 0; i_idx < num_ir_sup; ++i_idx) {
                    int ir = i_idx * sup_mr;
                    int tile_rows = jit_min_int(sup_mr, M - ir);
                    const float *a_tile = A + (size_t)ir * (size_t)lda + pc;
                    float *c_tile = C + (size_t)ir * (size_t)ldc + jr;
                    uk->sup[tile_rows][col_mode](depth, a_tile, b_panel, c_tile, &aux);
                }
            }
        }
        int col_lo = (int)((size_t)pb * (size_t)nr);
        int col_hi = ((size_t)pe * (size_t)nr < (size_t)N) ? (int)((size_t)pe * (size_t)nr) : N;
        jit_mt_apply_band_epilogue(M, col_lo, col_hi, C, ldc, ep);
    }
}

/*
 * Exact fractional CCD panel assignment:
 *   Global panel `gp` (columns [gp*nr, min(N, (gp+1)*nr))) belongs to CCD `g` for rows
 *   `[panel_row_lo(slice, lp), panel_row_hi(slice, lp))`, where `lp = gp - slice.p_first`.
 *   Interior panels cover [0, M); shared boundary panels split [0, M) monotonically on an
 *   MR-aligned boundary so odd panel counts (e.g. N=1025 -> 33 panels -> 16.5 : 16.5) balance
 *   evenly across CCDs with zero overlap and zero missing rows.
 */
struct ccd_panel_slice {
    int p_first;
    int num_panels;
    int first_r_lo;
    int first_r_hi;
    int last_r_lo;
    int last_r_hi;
    int full_m;
};

static inline int jit_row_cut(size_t u, size_t total_t, int M, int align_r) {
    if (u == 0u) {
        return 0;
    }
    if (u >= total_t) {
        return M;
    }
    int raw = (int)(((size_t)M * u) / total_t);
    int q = ((raw + align_r / 2) / align_r) * align_r;
    if (q < 0) { q = 0; }
    if (q > M) { q = M; }
    return q;
}

static inline void jit_partition_ccd_panels(int M, int N, int mc, int mr, int nr,
                                            const int *cum_threads, int nthreads, int grp,
                                            struct ccd_panel_slice *out) {
    memset(out, 0, sizeof(*out));
    out->full_m = M;
    int total_panels = sgemm_ceil_div_pos(N, nr);
    if (total_panels <= 0 || M <= 0 || nthreads <= 0) {
        return;
    }

    int align_r = (mc % mr == 0) ? mr : mc;
    size_t g0 = (size_t)total_panels * (size_t)cum_threads[grp];
    size_t g1 = (size_t)total_panels * (size_t)cum_threads[grp + 1];
    if (g0 >= g1) {
        return;
    }

    int p_first = (int)(g0 / (size_t)nthreads);
    int p_last  = (int)((g1 - 1u) / (size_t)nthreads);

    /* Compute row intervals on boundary panels and trim empty boundary slices (when M < mr). */
    while (p_first <= p_last) {
        size_t p0 = (size_t)p_first * (size_t)nthreads;
        size_t p1 = p0 + (size_t)nthreads;
        size_t lo = (g0 > p0) ? (g0 - p0) : 0u;
        size_t hi = (g1 < p1) ? (g1 - p0) : (size_t)nthreads;
        int r_lo = jit_row_cut(lo, (size_t)nthreads, M, align_r);
        int r_hi = jit_row_cut(hi, (size_t)nthreads, M, align_r);
        if (r_lo < r_hi) {
            out->first_r_lo = r_lo;
            out->first_r_hi = r_hi;
            break;
        }
        ++p_first;
    }
    if (p_first > p_last) {
        return;
    }
    while (p_last >= p_first) {
        size_t p0 = (size_t)p_last * (size_t)nthreads;
        size_t p1 = p0 + (size_t)nthreads;
        size_t lo = (g0 > p0) ? (g0 - p0) : 0u;
        size_t hi = (g1 < p1) ? (g1 - p0) : (size_t)nthreads;
        int r_lo = jit_row_cut(lo, (size_t)nthreads, M, align_r);
        int r_hi = jit_row_cut(hi, (size_t)nthreads, M, align_r);
        if (r_lo < r_hi) {
            out->last_r_lo = r_lo;
            out->last_r_hi = r_hi;
            break;
        }
        --p_last;
    }
    if (p_first > p_last) {
        return;
    }

    out->p_first = p_first;
    out->num_panels = p_last - p_first + 1;
}

static inline void jit_slice_panel_rows(const struct ccd_panel_slice *s, int lp,
                                        int *r_lo, int *r_hi) {
    if (lp == 0) {
        *r_lo = s->first_r_lo;
        *r_hi = s->first_r_hi;
    } else if (lp == s->num_panels - 1) {
        *r_lo = s->last_r_lo;
        *r_hi = s->last_r_hi;
    } else {
        *r_lo = 0;
        *r_hi = s->full_m;
    }
}

/*
 * Compute sub-rows [ir_lo, ir_hi) (relative to `ic_base`, with ir_lo % mr == 0) of one packed
 * B micro-panel `b_panel` (columns [col_base, col_base + tile_cols)) into `C`.
 */
static inline void jit_mt_compute_panel(const struct jit_ukernel_set *uk,
                                        int ldc, int ir_lo, int ir_hi, int tile_cols,
                                        int depth, bool first_p, bool last_p,
                                        int ic_base, int col_base,
                                        const float *a_packed, const float *b_panel,
                                        float *C_base,
                                        bool default_epi, const struct sgemm_epilogue *ep) {
    if (ir_lo >= ir_hi || tile_cols <= 0) {
        return;
    }
    const int mr = uk->mr;
    const int nr = uk->nr;
    const int lanes = uk->lanes;
    const size_t a_step = jit_panel_stride(depth, mr);
    const size_t ldc_bytes = (size_t)ldc * sizeof(float);

    if (default_epi) {
        if (tile_cols == nr) {
            const void *fk = (const void *)(uintptr_t)(first_p ? 1u : 0u);
            for (int ir = ir_lo; ir < ir_hi; ir += mr) {
                int tile_rows = jit_min_int(mr, ir_hi - ir);
                const float *a_panel = a_packed + (size_t)(ir / mr) * a_step;
                float *c_tile = C_base + (size_t)(ic_base + ir) * (size_t)ldc + col_base;
                uk->packed[tile_rows][JIT_COL_FULL](depth, a_panel, b_panel,
                                                    c_tile, ldc_bytes, fk);
            }
        } else {
            struct jit_tail_aux tail;
            enum jit_col_mode col_mode;
            if (tile_cols <= lanes) {
                col_mode = JIT_COL_TAIL_LO;
                tail.k_mask = (uint32_t)((1u << tile_cols) - 1u);
                tail.avx2_mask = jit_avx2_lane_mask(tile_cols);
            } else {
                int rem = tile_cols - lanes;
                col_mode = JIT_COL_TAIL_HI;
                tail.k_mask = (uint32_t)((1u << rem) - 1u);
                tail.avx2_mask = jit_avx2_lane_mask(rem);
            }
            tail.first_k = first_p ? 1 : 0;

            for (int ir = ir_lo; ir < ir_hi; ir += mr) {
                int tile_rows = jit_min_int(mr, ir_hi - ir);
                const float *a_panel = a_packed + (size_t)(ir / mr) * a_step;
                float *c_tile = C_base + (size_t)(ic_base + ir) * (size_t)ldc + col_base;
                uk->packed[tile_rows][col_mode](depth, a_panel, b_panel,
                                                c_tile, ldc_bytes, &tail);
            }
        }
        return;
    }

    uint32_t flags = 0u;
    float alpha = ep ? ep->alpha : 1.0f;
    float beta = 0.0f;
    bool user_has_beta = (ep && ep->beta != 0.0f);

    if (!user_has_beta) {
        if (!first_p) {
            flags |= JIT_EPI_ACCUM_C;
        }
        if (last_p && alpha != 1.0f) {
            flags |= JIT_EPI_ALPHA;
        }
    } else if (first_p) {
        if (alpha != 1.0f) {
            flags |= JIT_EPI_ALPHA;
        }
        flags |= JIT_EPI_BETA;
        beta = ep->beta;
    } else {
        if (alpha == 1.0f) {
            flags |= JIT_EPI_ACCUM_C;
        } else {
            flags |= (JIT_EPI_ALPHA | JIT_EPI_BETA);
            beta = 1.0f;
        }
    }
    if (last_p && ep) {
        if (ep->bias_mode == SGEMM_BIAS_PER_COL) {
            flags |= JIT_EPI_BIAS_COL;
        } else if (ep->bias_mode == SGEMM_BIAS_PER_ROW) {
            flags |= JIT_EPI_BIAS_ROW;
        }
        if (ep->act == SGEMM_ACT_RELU) {
            flags |= JIT_EPI_RELU;
        }
    }

    int32_t depth_arr[1] = {depth};
    const float *a_ptr[1];
    const float *b_ptr[1] = {b_panel};

    struct jit_brgemm_aux aux;
    memset(&aux, 0, sizeof(aux));
    aux.a_batch = a_ptr;
    aux.b_batch = b_ptr;
    aux.depths  = depth_arr;
    aux.flags   = flags;
    aux.alpha   = alpha;
    aux.beta    = beta;

    enum jit_col_mode col_mode;
    if (tile_cols == nr) {
        col_mode = JIT_COL_FULL;
    } else if (tile_cols <= lanes) {
        col_mode = JIT_COL_TAIL_LO;
        aux.k_mask = (uint32_t)((1u << tile_cols) - 1u);
        aux.avx2_mask = jit_avx2_lane_mask(tile_cols);
    } else {
        int rem = tile_cols - lanes;
        col_mode = JIT_COL_TAIL_HI;
        aux.k_mask = (uint32_t)((1u << rem) - 1u);
        aux.avx2_mask = jit_avx2_lane_mask(rem);
    }
    if (last_p && ep && ep->bias_mode == SGEMM_BIAS_PER_COL) {
        aux.bias_ptr = ep->bias + col_base;
    }

    for (int ir = ir_lo; ir < ir_hi; ir += mr) {
        int tile_rows = jit_min_int(mr, ir_hi - ir);
        a_ptr[0] = a_packed + (size_t)(ir / mr) * a_step;
        if (last_p && ep && ep->bias_mode == SGEMM_BIAS_PER_ROW) {
            aux.bias_ptr = ep->bias + ic_base + ir;
        }
        float *c_tile = C_base + (size_t)(ic_base + ir) * (size_t)ldc + col_base;
        uk->brgemm[tile_rows][col_mode](1, c_tile, ldc_bytes, &aux);
    }
}

/*
 * Parallel final epilogue merge (`C = alpha * C_acc + beta * C + bias` [+ ReLU]) used when
 * `beta != 0` and `K` spans multiple outer chunks so unscaled partial sums accumulate in `C_acc`
 * without intermediate `alpha * P_chunk` overflow.
 */
static inline void jit_mt_apply_c_acc_epilogue_team(int tid, int nthreads, int M, int N,
                                                    const float *restrict c_acc,
                                                    float *restrict C, int ldc,
                                                    const struct sgemm_epilogue *ep) {
    const float alpha = ep ? ep->alpha : 1.0f;
    const float beta = ep ? ep->beta : 0.0f;
    const enum sgemm_bias_mode bmode = ep ? ep->bias_mode : SGEMM_BIAS_NONE;
    const float *bias = (ep && bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    const bool relu = ep && (ep->act == SGEMM_ACT_RELU);

    if (M >= nthreads) {
        int r_lo = (int)(((size_t)M * (size_t)tid) / (size_t)nthreads);
        int r_hi = (int)(((size_t)M * (size_t)(tid + 1)) / (size_t)nthreads);
        for (int i = r_lo; i < r_hi; ++i) {
            const float *src = c_acc + (size_t)i * (size_t)N;
            float *dst = C + (size_t)i * (size_t)ldc;
            float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f;
            for (int j = 0; j < N; ++j) {
                float v = alpha * src[j] + beta * dst[j];
                if (bmode == SGEMM_BIAS_PER_COL) {
                    v += bias[j];
                } else if (bmode == SGEMM_BIAS_PER_ROW) {
                    v += rb;
                }
                dst[j] = relu ? ((v > 0.0f) ? v : 0.0f) : v;
            }
        }
    } else {
        int c_lo = (int)(((size_t)N * (size_t)tid) / (size_t)nthreads);
        int c_hi = (int)(((size_t)N * (size_t)(tid + 1)) / (size_t)nthreads);
        for (int i = 0; i < M; ++i) {
            const float *src = c_acc + (size_t)i * (size_t)N;
            float *dst = C + (size_t)i * (size_t)ldc;
            float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f;
            for (int j = c_lo; j < c_hi; ++j) {
                float v = alpha * src[j] + beta * dst[j];
                if (bmode == SGEMM_BIAS_PER_COL) {
                    v += bias[j];
                } else if (bmode == SGEMM_BIAS_PER_ROW) {
                    v += rb;
                }
                dst[j] = relu ? ((v > 0.0f) ? v : 0.0f) : v;
            }
        }
    }
}

/* ---------- Shared Barrier-Free 2-Slot Ring Multi-CCD Work-Stealing 2D Engine ---------- */

enum {
    JIT_WS_MAX_PC_WIN = 64,
    JIT_WS_MAX_CHUNK_PANELS = 256,
    JIT_WS_MAX_TASKS_PER_DOM = 6144
};

struct jit_ws_aligned_atomic {
    _Alignas(CACHE_LINE) atomic_int val;
};

_Static_assert(sizeof(struct jit_ws_aligned_atomic) == CACHE_LINE,
               "jit_ws_aligned_atomic must occupy exactly one 64B cache line");

struct jit_ws_dom_runtime {
    float *b_buf[2];
    struct ccd_panel_slice slice;
    int lp_off;
    int num_jr;
    int num_ic;
    int jr_chunks;
    int num_tasks;
    struct jit_ws_aligned_atomic cursor[JIT_WS_MAX_PC_WIN];
    struct jit_ws_aligned_atomic panel_epoch[2][JIT_WS_MAX_CHUNK_PANELS];
    atomic_int task_done[JIT_WS_MAX_TASKS_PER_DOM];
};

struct jit_ws_sync_arena {
    size_t mmap_bytes;
    struct jit_ws_aligned_atomic step_remaining[JIT_WS_MAX_PC_WIN];
    struct jit_ws_dom_runtime dom[JIT_MAX_DOMAINS];
};

static inline void jit_ws_free_sync_arena(void *ptr) {
    if (!ptr) {
        return;
    }
    struct jit_ws_sync_arena *ar = (struct jit_ws_sync_arena *)ptr;
    munmap(ar, ar->mmap_bytes);
}

static inline struct jit_ws_sync_arena *jit_ws_get_sync_arena(pthread_key_t key, const char *tag) {
    struct jit_ws_sync_arena *ar = (struct jit_ws_sync_arena *)pthread_getspecific(key);
    if (ar) {
        return ar;
    }
    size_t bytes = ((sizeof(*ar) + 4095u) / 4096u) * 4096u;
    void *mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        fprintf(stderr, "%s: mmap sync arena failed\n", tag);
        abort();
    }
    ar = (struct jit_ws_sync_arena *)mem;
    ar->mmap_bytes = bytes;
    if (pthread_setspecific(key, ar) != 0) {
        munmap(mem, bytes);
        abort();
    }
    return ar;
}

static inline int jit_ws_calc_jrc(int num_jr, int num_ic, int tg) {
    if (num_jr <= 0) {
        return 1;
    }
    int jrc = 1;
    if (num_ic < 2 * tg) {
        jrc = jit_min_int(num_jr, (2 * tg + num_ic - 1) / jit_max_int(1, num_ic));
        int cap_jrc = JIT_WS_MAX_TASKS_PER_DOM / jit_max_int(1, num_ic);
        if (jrc > cap_jrc) {
            jrc = jit_max_int(1, cap_jrc);
        }
    }
    return jrc;
}

static inline void jit_ws_pack_one_b_panel(const struct jit_ws_dom_runtime *dr, float *b_slot,
                                           int jp, int pc, int depth, int nr,
                                           int N, const float *B, int ldb, size_t b_step) {
    int gp = dr->slice.p_first + dr->lp_off + jp;
    int col_base = gp * nr;
    int panel_cols = jit_min_int(nr, N - col_base);
    const float *b_src = B + (size_t)pc * (size_t)ldb + col_base;
    float *b_dst = b_slot + (size_t)jp * b_step;
    jit_pack_b_panel_avx2(ldb, panel_cols, depth, nr, b_src, b_dst);
}

static inline void jit_ws_drain_domain_step(const struct jit_ukernel_set *uk,
                                            struct jit_ws_sync_arena *ws, int g, int s,
                                            int pc_win_base, bool reverse_tasks,
                                            int M, int N, int K,
                                            int mc, int mr, int nr, int kc,
                                            const float *A, int lda,
                                            const float *B, int ldb,
                                            float *C, int ldc,
                                            float *a_buf,
                                            bool default_epi, const struct sgemm_epilogue *ep) {
    struct jit_ws_dom_runtime *dr = &ws->dom[g];
    int ntasks = dr->num_tasks;
    if (ntasks <= 0) {
        return;
    }
    if (atomic_load_explicit(&dr->cursor[s].val, memory_order_relaxed) >= ntasks) {
        return;
    }

    const int pc_idx = pc_win_base + s;
    const int pc = pc_idx * kc;
    const int depth = jit_min_int(K - pc, kc);
    const bool first_p = (pc_idx == 0);
    const bool last_p = (depth >= K - pc);
    const size_t b_step = jit_panel_stride(depth, nr);
    const int slot = s & 1;
    float *b_slot = dr->b_buf[slot];
    const int unpacked_max = 2 * s;
    const int packing_val  = 2 * s + 1;
    const int ready_val    = 2 * s + 2;

    for (;;) {
        if (atomic_load_explicit(&dr->cursor[s].val, memory_order_relaxed) >= ntasks) {
            break;
        }
        int raw_u = atomic_fetch_add_explicit(&dr->cursor[s].val, 1, memory_order_relaxed);
        if (raw_u >= ntasks) {
            break;
        }
        /* Canonical spatial task index `u` indexes `task_done[u]` across forward/reverse sweeps. */
        int u = reverse_tasks ? (ntasks - 1 - raw_u) : raw_u;

        int ic_idx = u / dr->jr_chunks;
        int jc_sub = u % dr->jr_chunks;
        int jp_lo = (int)(((size_t)dr->num_jr * (size_t)jc_sub) / (size_t)dr->jr_chunks);
        int jp_hi = (int)(((size_t)dr->num_jr * (size_t)(jc_sub + 1)) / (size_t)dr->jr_chunks);

        int ic = ic_idx * mc;
        int rows = jit_min_int(M - ic, mc);

        bool any_overlap = false;
        for (int jp = jp_lo; jp < jp_hi; ++jp) {
            int p_rlo = 0, p_rhi = M;
            jit_slice_panel_rows(&dr->slice, dr->lp_off + jp, &p_rlo, &p_rhi);
            if (jit_max_int(ic, p_rlo) < jit_min_int(ic + rows, p_rhi)) {
                any_overlap = true;
                break;
            }
        }

        if (!any_overlap) {
            if (s > 0) {
                while (atomic_load_explicit(&dr->task_done[u], memory_order_acquire) < s) {
                    jit_cpu_pause();
                }
            }
            atomic_store_explicit(&dr->task_done[u], s + 1, memory_order_release);
            atomic_fetch_sub_explicit(&ws->step_remaining[s].val, 1, memory_order_acq_rel);
            continue;
        }

        jit_pack_a_exact(lda, rows, depth, mr, A + (size_t)ic * (size_t)lda + pc, a_buf);

        bool c_gate_passed = (s == 0);
        uint64_t done_bits[4] = {0, 0, 0, 0};
        int pending = 0;

        for (int jp = jp_lo; jp < jp_hi; ++jp) {
            int lp = dr->lp_off + jp;
            int p_rlo = 0, p_rhi = M;
            jit_slice_panel_rows(&dr->slice, lp, &p_rlo, &p_rhi);
            int ir_lo = jit_max_int(ic, p_rlo) - ic;
            int ir_hi = jit_min_int(ic + rows, p_rhi) - ic;
            if (ir_lo >= ir_hi) {
                done_bits[jp >> 6] |= (1ull << (jp & 63));
                continue;
            }

            int st = atomic_load_explicit(&dr->panel_epoch[slot][jp].val, memory_order_acquire);
            if (st <= unpacked_max) {
                if (atomic_compare_exchange_strong_explicit(
                        &dr->panel_epoch[slot][jp].val, &st, packing_val,
                        memory_order_acq_rel, memory_order_acquire)) {
                    jit_ws_pack_one_b_panel(dr, b_slot, jp, pc, depth, nr, N, B, ldb, b_step);
                    atomic_store_explicit(&dr->panel_epoch[slot][jp].val, ready_val,
                                          memory_order_release);
                    st = ready_val;
                }
            }

            if (st == ready_val) {
                if (!c_gate_passed) {
                    while (atomic_load_explicit(&dr->task_done[u], memory_order_acquire) < s) {
                        jit_cpu_pause();
                    }
                    c_gate_passed = true;
                }
                int gp = dr->slice.p_first + lp;
                int col_base = gp * nr;
                int tile_cols = jit_min_int(nr, N - col_base);
                const float *b_panel = b_slot + (size_t)jp * b_step;
                jit_mt_compute_panel(uk, ldc, ir_lo, ir_hi, tile_cols,
                                     depth, first_p, last_p, ic, col_base,
                                     a_buf, b_panel, C, default_epi, ep);
                done_bits[jp >> 6] |= (1ull << (jp & 63));
            } else {
                ++pending;
            }
        }

        if (pending > 0) {
            if (!c_gate_passed) {
                while (atomic_load_explicit(&dr->task_done[u], memory_order_acquire) < s) {
                    jit_cpu_pause();
                }
                c_gate_passed = true;
            }
            for (int jp = jp_lo; jp < jp_hi; ++jp) {
                if (done_bits[jp >> 6] & (1ull << (jp & 63))) {
                    continue;
                }
                while (atomic_load_explicit(&dr->panel_epoch[slot][jp].val,
                                            memory_order_acquire) != ready_val) {
                    jit_cpu_pause();
                }
                int lp = dr->lp_off + jp;
                int p_rlo = 0, p_rhi = M;
                jit_slice_panel_rows(&dr->slice, lp, &p_rlo, &p_rhi);
                int ir_lo = jit_max_int(ic, p_rlo) - ic;
                int ir_hi = jit_min_int(ic + rows, p_rhi) - ic;
                int gp = dr->slice.p_first + lp;
                int col_base = gp * nr;
                int tile_cols = jit_min_int(nr, N - col_base);
                const float *b_panel = b_slot + (size_t)jp * b_step;
                jit_mt_compute_panel(uk, ldc, ir_lo, ir_hi, tile_cols,
                                     depth, first_p, last_p, ic, col_base,
                                     a_buf, b_panel, C, default_epi, ep);
            }
        }

        if (!c_gate_passed) {
            while (atomic_load_explicit(&dr->task_done[u], memory_order_acquire) < s) {
                jit_cpu_pause();
            }
        }
        atomic_store_explicit(&dr->task_done[u], s + 1, memory_order_release);
        atomic_fetch_sub_explicit(&ws->step_remaining[s].val, 1, memory_order_acq_rel);
    }
}

static inline void jit_mt_run_worksteal_2d(const struct jit_solved_plan *plan,
                                           const struct jit_ukernel_set *uk,
                                           struct jit_ws_sync_arena *ws,
                                           int requested, bool use_snake,
                                           int M, int N, int K,
                                           const float *A, int lda,
                                           const float *B, int ldb,
                                           float *C, int ldc,
                                           bool default_epi,
                                           const struct sgemm_epilogue *epilogue) {
    const int mr = plan->mr;
    const int nr = plan->nr;
    const bool use_c_acc = (epilogue && epilogue->beta != 0.0f && K > plan->kc);
    float *c_acc = use_c_acc ? sgemm_workspace(SPLITK_C, (size_t)M * (size_t)N) : NULL;
    int raw_dom[JIT_MT_MAX_THREADS];

    #pragma omp parallel num_threads(requested)
    {
        int nthreads = omp_get_num_threads();
        int tid = omp_get_thread_num();
        if (nthreads > JIT_MT_MAX_THREADS) {
            abort();
        }

        raw_dom[tid] = jit_current_l3_domain();
        #pragma omp barrier

        int active_dom_to_grp[JIT_MAX_DOMAINS];
        int grp_size[JIT_MAX_DOMAINS];
        int cum_threads[JIT_MAX_DOMAINS + 1];
        for (int d = 0; d < JIT_MAX_DOMAINS; ++d) {
            active_dom_to_grp[d] = -1;
            grp_size[d] = 0;
        }
        int ngroups = 0;
        for (int t = 0; t < nthreads; ++t) {
            int d = raw_dom[t];
            if (active_dom_to_grp[d] < 0) {
                active_dom_to_grp[d] = ngroups++;
            }
            grp_size[active_dom_to_grp[d]]++;
        }
        cum_threads[0] = 0;
        for (int g = 0; g < ngroups; ++g) {
            cum_threads[g + 1] = cum_threads[g] + grp_size[g];
        }

        int my_grp = active_dom_to_grp[raw_dom[tid]];
        int local_tid = 0;
        for (int t = 0; t < tid; ++t) {
            if (raw_dom[t] == raw_dom[tid]) {
                local_tid++;
            }
        }

        int mc = 0, nc = 0, kc = 0;
        jit_choose_mt_blocking(plan, M, N, K, nthreads, ngroups, &mc, &nc, &kc);
        while (sgemm_ceil_div_pos(M, mc) > JIT_WS_MAX_TASKS_PER_DOM / 2) {
            mc *= 2;
        }
        int nc_panels = jit_min_int(JIT_WS_MAX_CHUNK_PANELS, jit_max_int(1, nc / nr));

        /* Deterministically compute all domain slices locally so setup needs only 1 barrier. */
        struct ccd_panel_slice slices[JIT_MAX_DOMAINS];
        int max_jc_steps = 0;
        for (int g = 0; g < ngroups; ++g) {
            jit_partition_ccd_panels(M, N, mc, mr, nr, cum_threads, nthreads, g, &slices[g]);
            int steps_g = sgemm_ceil_div_pos(slices[g].num_panels, nc_panels);
            if (steps_g > max_jc_steps) {
                max_jc_steps = steps_g;
            }
        }

        int depth_max = jit_min_int(K, kc);
        int rows_max = jit_min_int(M, mc);
        size_t a_panels = ((size_t)rows_max + (size_t)mr - 1u) / (size_t)mr;
        size_t a_floats = a_panels * jit_panel_stride(depth_max, mr);
        float *a_buf = sgemm_workspace(PRIVATE_A, a_floats);

        if (local_tid == 0) {
            struct jit_ws_dom_runtime *dr = &ws->dom[my_grp];
            dr->slice = slices[my_grp];
            if (dr->slice.num_panels > 0) {
                int max_p = jit_min_int(dr->slice.num_panels, nc_panels);
                size_t b_floats = (size_t)max_p * jit_panel_stride(depth_max, nr);
                dr->b_buf[0] = sgemm_workspace(TEAM_B, b_floats);
                dr->b_buf[1] = sgemm_workspace(TEAM_B_ALT, b_floats);
            } else {
                dr->b_buf[0] = NULL;
                dr->b_buf[1] = NULL;
            }
        }

        int num_ic = sgemm_ceil_div_pos(M, mc);
        int total_pc_steps = sgemm_ceil_div_pos(K, kc);
        bool local_c_acc = (use_c_acc && total_pc_steps > 1);
        float *dst_C = local_c_acc ? c_acc : C;
        int dst_ldc = local_c_acc ? N : ldc;
        bool dst_def = local_c_acc ? true : default_epi;
        const struct sgemm_epilogue *dst_ep = local_c_acc ? NULL : epilogue;
        int sweep_idx = 0;

        for (int jc_step = 0; jc_step < max_jc_steps; ++jc_step) {
            int lp_off = jc_step * nc_panels;
            int sum_tasks = 0;
            for (int g = 0; g < ngroups; ++g) {
                int njr_g = jit_max_int(0, jit_min_int(nc_panels, slices[g].num_panels - lp_off));
                if (njr_g > 0) {
                    sum_tasks += num_ic * jit_ws_calc_jrc(njr_g, num_ic, grp_size[g]);
                }
            }

            for (int pc_win_step = 0; pc_win_step < total_pc_steps; pc_win_step += JIT_WS_MAX_PC_WIN) {
                int win_steps = jit_min_int(JIT_WS_MAX_PC_WIN, total_pc_steps - pc_win_step);
                int pc_win_base = pc_win_step;
                bool is_last_win = (jc_step + 1 == max_jc_steps) &&
                                   (pc_win_step + JIT_WS_MAX_PC_WIN >= total_pc_steps);

                if (local_tid == 0) {
                    struct jit_ws_dom_runtime *dr = &ws->dom[my_grp];
                    int num_jr = jit_max_int(0, jit_min_int(nc_panels, slices[my_grp].num_panels - lp_off));
                    int jrc = jit_ws_calc_jrc(num_jr, num_ic, grp_size[my_grp]);
                    dr->lp_off = lp_off;
                    dr->num_jr = num_jr;
                    dr->num_ic = num_ic;
                    dr->jr_chunks = jrc;
                    dr->num_tasks = (num_jr > 0) ? (num_ic * jrc) : 0;

                    for (int s = 0; s < win_steps; ++s) {
                        atomic_store_explicit(&dr->cursor[s].val, 0, memory_order_relaxed);
                    }
                    for (int jp = 0; jp < num_jr; ++jp) {
                        atomic_store_explicit(&dr->panel_epoch[0][jp].val, 0, memory_order_relaxed);
                        atomic_store_explicit(&dr->panel_epoch[1][jp].val, 0, memory_order_relaxed);
                    }
                    for (int u = 0; u < dr->num_tasks; ++u) {
                        atomic_store_explicit(&dr->task_done[u], 0, memory_order_relaxed);
                    }
                }
                if (tid == 0) {
                    for (int s = 0; s < win_steps; ++s) {
                        atomic_store_explicit(&ws->step_remaining[s].val, sum_tasks,
                                              memory_order_relaxed);
                    }
                }
                #pragma omp barrier

                for (int s = 0; s < win_steps; ++s) {
                    bool rev = use_snake && (((sweep_idx + s) & 1) != 0);
                    if (s >= 2) {
                        while (atomic_load_explicit(&ws->step_remaining[s - 2].val,
                                                    memory_order_acquire) > 0) {
                            jit_cpu_pause();
                        }
                    }

                    jit_ws_drain_domain_step(uk, ws, my_grp, s, pc_win_base, rev,
                                             M, N, K, mc, mr, nr, kc,
                                             A, lda, B, ldb, dst_C, dst_ldc, a_buf, dst_def, dst_ep);

                    for (int off = 1; off < ngroups; ++off) {
                        int victim = (my_grp + off) % ngroups;
                        jit_ws_drain_domain_step(uk, ws, victim, s, pc_win_base, rev,
                                                 M, N, K, mc, mr, nr, kc,
                                                 A, lda, B, ldb, dst_C, dst_ldc, a_buf, dst_def, dst_ep);
                    }
                }
                sweep_idx += win_steps;

                if (!is_last_win || local_c_acc) {
                    #pragma omp barrier
                }
            }
        }

        if (local_c_acc) {
            jit_mt_apply_c_acc_epilogue_team(tid, nthreads, M, N, c_acc, C, ldc, epilogue);
        }
    }
}

#endif
