/*
 * Step v14 (registered as "jit_1t", plus extended entry jit_1t_sgemm_ex):
 *   Pure-C11 runtime hardware introspection (CPUID + XGETBV + cache topology),
 *   docs/BLOCKING_MODEL.md analytical blocking solver + one-time hot-cache micro-calibration,
 *   and W^X x86-64 VEX/EVEX machine-code JIT microkernels (src/jit_x86.c, src/jit_solver.c):
 *     1. Dynamic register tile & blocking selection (AVX-512 EVEX with AVX2 VEX fallback guard);
 *     2. Exact row-tail (1..mr) & tri-state single-mask column-tail JIT kernels (zero dummy row
 *        zero-padding in pack_a, zero wasted FMAs on padded rows, zero SCHEDULE_FENCE hacks);
 *     3. Unpacked SUP (Small/Skinny Unpacked) direct JIT fast path for small matrices and
 *        zero-reuse skinny shapes (M <= sup_mr or N <= nr), eliminating workspace & packing cost;
 *     4. Single-pass in-register Epilogue fusion (alpha * A*B + beta * C + bias + ReLU) via
 *        JIT BRGEMM/epilogue microkernels.
 */
#include "jit_solver.h"
#include "jit_x86.h"
#include "runtime.h"
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#ifndef SGEMM_EXP_SIMD_PACK_A
#define SGEMM_EXP_SIMD_PACK_A 1
#endif
#if SGEMM_EXP_SIMD_PACK_A && (defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64))
#include <emmintrin.h>
#include <xmmintrin.h>
#endif

char sgemm_v14_params[128] = "jit-auto";

static pthread_once_t g_jit_1t_once = PTHREAD_ONCE_INIT;
static struct jit_solved_plan g_plan;
static struct jit_ukernel_set g_ukernels;
static int g_jit_ready = 0;

static void jit_1t_init_once(void) {
    if (jit_solve_1t(&g_plan) != 0) {
        snprintf(sgemm_v14_params, sizeof(sgemm_v14_params), "jit-fallback-scalar");
        return;
    }
    if (jit_compile_ukernel_set(&g_ukernels, g_plan.isa, g_plan.mr, g_plan.nr, g_plan.sup_mr,
                                g_plan.pfa_lines, g_plan.pfb_lines) != 0) {
        snprintf(sgemm_v14_params, sizeof(sgemm_v14_params), "jit-fallback-scalar");
        return;
    }
    snprintf(sgemm_v14_params, sizeof(sgemm_v14_params), "%s", g_plan.params_str);
    g_jit_ready = 1;
}

void sgemm_jit_1t_ensure_init(void) {
    pthread_once(&g_jit_1t_once, jit_1t_init_once);
}

static inline int min_int(int a, int b) {
    return (a < b) ? a : b;
}

static inline size_t panel_stride(int depth, int width) {
    size_t raw_floats = (size_t)depth * (size_t)width;
    size_t aligned = (raw_floats + 15u) & ~(size_t)15u;
#if defined(SGEMM_EXP_PANEL_PAD64) && SGEMM_EXP_PANEL_PAD64
    aligned += 16u; /* +64B inter-panel offset breaking power-of-two 4K set aliasing */
#endif
    return aligned;
}

/*
 * Exact-width A packing: interior panels pack `mr` rows per k-step; a partial bottom strip
 * (`valid < mr`) packs `valid` rows tightly with ZERO dummy 0.0f padding writes because
 * `g_ukernels.packed[valid][...]` / `brgemm[valid][...]` is JIT-compiled specifically for `valid`.
 */
#if defined(__GNUC__) && !SGEMM_EXP_SIMD_PACK_A
__attribute__((noinline, optimize("no-tree-vectorize")))
#endif
static void pack_a_panel_exact(int lda, int valid, int depth, const float *a_ir, float *dst) {
#if SGEMM_EXP_SIMD_PACK_A && (defined(__SSE2__) || defined(__x86_64__) || defined(_M_X64))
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

static inline void pack_a_exact(int lda, int rows, int depth, int mr,
                                const float *a, float *packed) {
    size_t step = panel_stride(depth, mr);
    for (int ir = 0; ir < rows; ir += mr) {
        int valid = min_int(mr, rows - ir);
        pack_a_panel_exact(lda, valid, depth, a + (size_t)ir * (size_t)lda, packed);
        packed += step;
    }
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((noinline, target("avx2")))
#endif
static void pack_b_panel_avx2(int ldb, int cols, int depth, int nr,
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

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((noinline, target("avx2")))
#endif
static void pack_b_4panels_avx2(int ldb, int depth, int nr,
                                const float *b, float *packed, size_t step) {
    float *d0 = packed;
    float *d1 = packed + step;
    float *d2 = packed + 2u * step;
    float *d3 = packed + 3u * step;
    if (nr == 32) {
        for (int p = 0; p < depth; ++p) {
            const float *s = b + (size_t)p * (size_t)ldb;
            memcpy(d0 + (size_t)p * 32, s + 0,  32 * sizeof(float));
            memcpy(d1 + (size_t)p * 32, s + 32, 32 * sizeof(float));
            memcpy(d2 + (size_t)p * 32, s + 64, 32 * sizeof(float));
            memcpy(d3 + (size_t)p * 32, s + 96, 32 * sizeof(float));
        }
        return;
    }
    if (nr == 16) {
        for (int p = 0; p < depth; ++p) {
            const float *s = b + (size_t)p * (size_t)ldb;
            memcpy(d0 + (size_t)p * 16, s + 0,  16 * sizeof(float));
            memcpy(d1 + (size_t)p * 16, s + 16, 16 * sizeof(float));
            memcpy(d2 + (size_t)p * 16, s + 32, 16 * sizeof(float));
            memcpy(d3 + (size_t)p * 16, s + 48, 16 * sizeof(float));
        }
        return;
    }
    for (int k = 0; k < 4; ++k) {
        pack_b_panel_avx2(ldb, nr, depth, nr, b + k * nr, packed + (size_t)k * step);
    }
}

static inline void pack_b_fast(int ldb, int cols, int depth, int nr,
                               const float *b, float *packed) {
    size_t step = panel_stride(depth, nr);
    int jr = 0;
    for (; jr + 4 * nr <= cols; jr += 4 * nr) {
        pack_b_4panels_avx2(ldb, depth, nr, b + jr, packed, step);
        packed += 4u * step;
    }
    for (; jr < cols; jr += nr) {
        int panel_cols = min_int(nr, cols - jr);
        /* Called only after jit_1t_init_once verified g_plan.isa >= JIT_ISA_AVX2 via CPUID+XGETBV. */
        pack_b_panel_avx2(ldb, panel_cols, depth, nr, b + jr, packed);
        packed += step;
    }
}

/* Unpacked SUP direct fast path for small or zero-reuse skinny matrices (zero packing). */
static void run_sup_direct_ex(int M, int N, int K,
                              const float *A, int lda,
                              const float *B, int ldb,
                              float *C, int ldc) {
    const int sup_mr = g_ukernels.sup_mr;
    const int nr = g_ukernels.nr;
    const int lanes = g_ukernels.lanes;
    const int kc = g_plan.kc;
    const int num_pc_sup = sgemm_ceil_div_pos(K, kc);
    const int num_jr_sup = sgemm_ceil_div_pos(N, nr);
    const int num_ir_sup = sgemm_ceil_div_pos(M, sup_mr);

    struct jit_sup_aux aux;
    aux.lda_bytes = (size_t)lda * sizeof(float);
    aux.ldb_bytes = (size_t)ldb * sizeof(float);
    aux.ldc_bytes = (size_t)ldc * sizeof(float);
    aux.avx2_mask = NULL;
    aux.k_mask    = 0;

    for (int p_idx = 0; p_idx < num_pc_sup; ++p_idx) {
        int pc = p_idx * kc;
        int depth = min_int(K - pc, kc);
        aux.first_k = (p_idx == 0) ? 1 : 0;

        for (int j_idx = 0; j_idx < num_jr_sup; ++j_idx) {
            int jr = j_idx * nr;
            int tile_cols = min_int(nr, N - jr);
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
                int tile_rows = min_int(sup_mr, M - ir);
                const float *a_tile = A + (size_t)ir * (size_t)lda + pc;
                float *c_tile = C + (size_t)ir * (size_t)ldc + jr;
                g_ukernels.sup[tile_rows][col_mode](depth, a_tile, b_panel, c_tile, &aux);
            }
        }
    }
}

static inline void compute_macro_jit(int ldc, int rows, int cols, int depth, int first_k,
                                     int mr, const float *a, const float *b, float *c) {
    const int nr = g_ukernels.nr;
    const int lanes = g_ukernels.lanes;
    const size_t a_step = panel_stride(depth, mr);
    const size_t b_step = panel_stride(depth, nr);
    const size_t ldc_bytes = (size_t)ldc * sizeof(float);

    for (int jr = 0; jr < cols; jr += nr) {
        int tile_cols = min_int(nr, cols - jr);
        const float *b_panel = b + (size_t)(jr / nr) * b_step;

        if (tile_cols == nr) {
            const void *fk = (const void *)(uintptr_t)(first_k != 0);
            for (int ir = 0; ir < rows; ir += mr) {
                int tile_rows = min_int(mr, rows - ir);
                const float *a_panel = a + (size_t)(ir / mr) * a_step;
                float *c_tile = c + (size_t)ir * (size_t)ldc + jr;
                g_ukernels.packed[tile_rows][JIT_COL_FULL](depth, a_panel, b_panel,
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
            tail.first_k = (first_k != 0);

            for (int ir = 0; ir < rows; ir += mr) {
                int tile_rows = min_int(mr, rows - ir);
                const float *a_panel = a + (size_t)(ir / mr) * a_step;
                float *c_tile = c + (size_t)ir * (size_t)ldc + jr;
                g_ukernels.packed[tile_rows][col_mode](depth, a_panel, b_panel,
                                                       c_tile, ldc_bytes, &tail);
            }
        }
    }
}

static void compute_macro_jit_epi(int ldc, int rows, int cols, int depth,
                                  bool first_p, bool last_p, int ic_base, int jc_base,
                                  int mr, const float *a, const float *b, float *c,
                                  const struct sgemm_epilogue *ep) {
    const int nr = g_ukernels.nr;
    const int lanes = g_ukernels.lanes;
    const size_t a_step = panel_stride(depth, mr);
    const size_t b_step = panel_stride(depth, nr);
    const size_t ldc_bytes = (size_t)ldc * sizeof(float);

    uint32_t base_flags = 0u;
    float alpha = ep->alpha;
    float beta = 0.0f;

    if (ep->beta == 0.0f) {
        if (!first_p) {
            base_flags |= JIT_EPI_ACCUM_C;
        }
        if (last_p && alpha != 1.0f) {
            base_flags |= JIT_EPI_ALPHA;
        }
    } else if (first_p) {
        if (alpha != 1.0f) {
            base_flags |= JIT_EPI_ALPHA;
        }
        base_flags |= JIT_EPI_BETA;
        beta = ep->beta;
    } else {
        if (alpha == 1.0f) {
            base_flags |= JIT_EPI_ACCUM_C;
        } else {
            base_flags |= (JIT_EPI_ALPHA | JIT_EPI_BETA);
            beta = 1.0f;
        }
    }
    if (last_p) {
        if (ep->bias_mode == SGEMM_BIAS_PER_COL) {
            base_flags |= JIT_EPI_BIAS_COL;
        } else if (ep->bias_mode == SGEMM_BIAS_PER_ROW) {
            base_flags |= JIT_EPI_BIAS_ROW;
        }
        if (ep->act == SGEMM_ACT_RELU) {
            base_flags |= JIT_EPI_RELU;
        }
    }

    int32_t depth_arr[1] = {depth};
    const float *a_ptr[1];
    const float *b_ptr[1];

    struct jit_brgemm_aux aux;
    memset(&aux, 0, sizeof(aux));
    aux.a_batch = a_ptr;
    aux.b_batch = b_ptr;
    aux.depths  = depth_arr;
    aux.flags   = base_flags;
    aux.alpha   = alpha;
    aux.beta    = beta;

    for (int jr = 0; jr < cols; jr += nr) {
        int tile_cols = min_int(nr, cols - jr);
        enum jit_col_mode col_mode;
        if (tile_cols == nr) {
            col_mode = JIT_COL_FULL;
            aux.k_mask = 0;
            aux.avx2_mask = NULL;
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

        b_ptr[0] = b + (size_t)(jr / nr) * b_step;
        if (last_p && ep->bias_mode == SGEMM_BIAS_PER_COL) {
            aux.bias_ptr = ep->bias + jc_base + jr;
        }

        for (int ir = 0; ir < rows; ir += mr) {
            int tile_rows = min_int(mr, rows - ir);
            a_ptr[0] = a + (size_t)(ir / mr) * a_step;
            if (last_p && ep->bias_mode == SGEMM_BIAS_PER_ROW) {
                aux.bias_ptr = ep->bias + ic_base + ir;
            }
            float *c_tile = c + (size_t)ir * (size_t)ldc + jr;
            g_ukernels.brgemm[tile_rows][col_mode](1, c_tile, ldc_bytes, &aux);
        }
    }
}

static void apply_c_acc_epilogue_1t(int rows, int cols,
                                    const float *restrict c_acc, int acc_ldc,
                                    float *restrict C_sub, int ldc,
                                    int ic_base, int jc_base,
                                    const struct sgemm_epilogue *ep) {
    const float alpha = ep ? ep->alpha : 1.0f;
    const float beta = ep ? ep->beta : 0.0f;
    const enum sgemm_bias_mode bmode = ep ? ep->bias_mode : SGEMM_BIAS_NONE;
    const float *bias = (ep && bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    const bool relu = ep && (ep->act == SGEMM_ACT_RELU);

    for (int i = 0; i < rows; ++i) {
        const float *src = c_acc + (size_t)i * (size_t)acc_ldc;
        float *dst = C_sub + (size_t)i * (size_t)ldc;
        float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[ic_base + i] : 0.0f;
        for (int j = 0; j < cols; ++j) {
            float v = alpha * src[j] + beta * dst[j];
            if (bmode == SGEMM_BIAS_PER_COL) {
                v += bias[jc_base + j];
            } else if (bmode == SGEMM_BIAS_PER_ROW) {
                v += rb;
            }
            dst[j] = relu ? ((v > 0.0f) ? v : 0.0f) : v;
        }
    }
}

static void scalar_fallback_sgemm_ex(int M, int N, int K,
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

void jit_1t_sgemm_ex(int M, int N, int K,
                     const float *A, int lda,
                     const float *B, int ldb,
                     float *C, int ldc,
                     const struct sgemm_epilogue *epilogue) {
    if (!sgemm_validate_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue)) {
        return;
    }
    if (K == 0 || (epilogue && epilogue->alpha == 0.0f)) {
        sgemm_apply_zero_k_epilogue(M, N, C, ldc, epilogue);
        return;
    }

    pthread_once(&g_jit_1t_once, jit_1t_init_once);
    if (!g_jit_ready) {
        scalar_fallback_sgemm_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue);
        return;
    }

    bool default_epi = sgemm_epilogue_is_default(epilogue);
    if (default_epi && g_plan.sup_max_n > 0) {
        size_t way_floats = (g_plan.hw.l1d_bytes / (size_t)g_plan.hw.l1d_ways) / sizeof(float);
        bool small_all = (M <= g_plan.sup_max_n && N <= g_plan.sup_max_n && K <= g_plan.sup_max_n);
        bool skinny_no_reuse = (M <= g_plan.sup_mr || N <= g_plan.nr);
        bool no_4k_alias = (way_floats == 0u) || ((size_t)lda < way_floats) ||
                           (((size_t)lda % way_floats) != 0u);
        if ((small_all || skinny_no_reuse) && no_4k_alias) {
            run_sup_direct_ex(M, N, K, A, lda, B, ldb, C, ldc);
            return;
        }
    }

    /* When M=7..8 under auto-solved AVX2 6x16, split 4+4 (8+8 YMMs) instead of 6+2 (12+4 YMMs)
     * to avoid 4-accumulator FMA latency bubbles on the 2-row remainder tile (preserve exact
     * user-frozen tile when SGEMM_JIT_PLAN sets fixed_mc != 0). */
    const int mr = (!g_plan.fixed_mc && g_plan.isa == JIT_ISA_AVX2 &&
                    g_plan.mr == 6 && (M == 7 || M == 8)) ? 4 : g_plan.mr;
    const int nr = g_plan.nr;
    const int mc = g_plan.mc;

    /*
     * Single-M-block wide-N regime (`!fixed_mc && M <= mc && N > 8 * nr`, e.g. 8x2048x256,
     * 16x4096x512): keep `pc` OUTER (`kc_eff <= 256`) so `A_c` (`<= 128 KiB`) is packed ONCE per
     * K-slab, and tile `jc` INNER with `nc_eff = 8 * nr` (`128..256` cols -> `B_c <= 256 KiB`
     * bounded inside the 1 MiB L2 capacity target instead of a 4 MiB B_c) while `pack_b_4panels_avx2`
     * packs 4 full panels per source-matrix row sweep.
     */
    if (!g_plan.fixed_mc && M <= mc && N > 8 * nr) {
        const int kc_eff = min_int(g_plan.kc, 256);
        const int nc_eff = 8 * nr;
        int depth_max = min_int(K, kc_eff);
        int cols_max  = min_int(N, nc_eff);
        size_t a_panels = ((size_t)M + (size_t)mr - 1u) / (size_t)mr;
        size_t b_panels = ((size_t)cols_max + (size_t)nr - 1u) / (size_t)nr;
        float *a = sgemm_workspace(PRIVATE_A, a_panels * panel_stride(depth_max, mr));
        float *b = sgemm_workspace(PRIVATE_B, b_panels * panel_stride(depth_max, nr));

        int num_pc = sgemm_ceil_div_pos(K, kc_eff);
        int num_jc = sgemm_ceil_div_pos(N, nc_eff);
        bool use_c_acc = (num_pc > 1 && epilogue && epilogue->beta != 0.0f);
        float *c_acc = use_c_acc ? sgemm_workspace(SPLITK_C, (size_t)M * (size_t)N) : NULL;

        for (int pc_idx = 0; pc_idx < num_pc; ++pc_idx) {
            int pc = pc_idx * kc_eff;
            int depth = min_int(K - pc, kc_eff);
            bool first_p = (pc_idx == 0);
            bool last_p = (pc_idx + 1 == num_pc);
            pack_a_exact(lda, M, depth, mr, A + pc, a);

            for (int jc_idx = 0; jc_idx < num_jc; ++jc_idx) {
                int jc = jc_idx * nc_eff;
                int cols = min_int(N - jc, nc_eff);
                const float *b_src = B + (size_t)pc * (size_t)ldb + jc;
                pack_b_fast(ldb, cols, depth, nr, b_src, b);
                if (use_c_acc) {
                    compute_macro_jit(N, M, cols, depth, first_p, mr, a, b, c_acc + jc);
                } else if (default_epi) {
                    compute_macro_jit(ldc, M, cols, depth, first_p, mr, a, b, C + jc);
                } else {
                    compute_macro_jit_epi(ldc, M, cols, depth, first_p, last_p, 0, jc,
                                          mr, a, b, C + jc, epilogue);
                }
            }
        }
        if (use_c_acc) {
            apply_c_acc_epilogue_1t(M, N, c_acc, N, C, ldc, 0, 0, epilogue);
        }
        return;
    }

    const int nc = g_plan.nc;
    const int kc = g_plan.kc;

    int depth_max = min_int(K, kc);
    int rows_max  = min_int(M, mc);
    int cols_max  = min_int(N, nc);

    size_t a_panels = ((size_t)rows_max + (size_t)mr - 1u) / (size_t)mr;
    size_t b_panels = ((size_t)cols_max + (size_t)nr - 1u) / (size_t)nr;
    float *a = sgemm_workspace(PRIVATE_A, a_panels * panel_stride(depth_max, mr));
    float *b = sgemm_workspace(PRIVATE_B, b_panels * panel_stride(depth_max, nr));

    int num_jc = sgemm_ceil_div_pos(N, nc);
    int num_pc = sgemm_ceil_div_pos(K, kc);
    int num_ic = sgemm_ceil_div_pos(M, mc);
    bool use_c_acc = (num_pc > 1 && epilogue && epilogue->beta != 0.0f);
    float *c_acc = use_c_acc ? sgemm_workspace(SPLITK_C, (size_t)M * (size_t)cols_max) : NULL;

    for (int jc_idx = 0; jc_idx < num_jc; ++jc_idx) {
        int jc = jc_idx * nc;
        int cols = min_int(N - jc, nc);

        for (int pc_idx = 0; pc_idx < num_pc; ++pc_idx) {
            int pc = pc_idx * kc;
            int depth = min_int(K - pc, kc);
            bool first_p = (pc_idx == 0);
            bool last_p = (pc_idx + 1 == num_pc);
            const float *b_src = B + (size_t)pc * (size_t)ldb + jc;
            pack_b_fast(ldb, cols, depth, nr, b_src, b);

            for (int ic_idx = 0; ic_idx < num_ic; ++ic_idx) {
                int ic = ic_idx * mc;
                int rows = min_int(M - ic, mc);
                const float *a_src = A + (size_t)ic * (size_t)lda + pc;
                float *c_dst = C + (size_t)ic * (size_t)ldc + jc;

                pack_a_exact(lda, rows, depth, mr, a_src, a);
                if (use_c_acc) {
                    compute_macro_jit(cols, rows, cols, depth, first_p, mr, a, b,
                                      c_acc + (size_t)ic * (size_t)cols);
                } else if (default_epi) {
                    compute_macro_jit(ldc, rows, cols, depth, first_p, mr, a, b, c_dst);
                } else {
                    compute_macro_jit_epi(ldc, rows, cols, depth, first_p, last_p, ic, jc,
                                          mr, a, b, c_dst, epilogue);
                }
            }
        }
        if (use_c_acc) {
            apply_c_acc_epilogue_1t(M, cols, c_acc, cols, C + jc, ldc, 0, jc, epilogue);
        }
    }
}

void jit_1t_sgemm(int N, const float *restrict A, const float *restrict B, float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }
    jit_1t_sgemm_ex(N, N, N, A, N, B, N, C, N, NULL);
}
