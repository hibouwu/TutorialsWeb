/*
 * Step v4 (registered as "avx2_gotoblas_pack"):
 *   Single change from v3: adopt the 5-loop GotoBLAS/BLIS hierarchy (jc -> pc -> ic -> jr -> ir)
 *   with 64-byte aligned micro-panel packing of A and B into persistent workspace buffers.
 *
 * Characteristics:
 *   - Uses conservative baseline BLIS parameters: (MR=8, NR=8, MC=64, NC=256, KC=256).
 *   - Microkernel uses a plain single-step depth loop (no manual 4x unroll, no prefetch).
 *   - Cross-K contract: on first_k (pc == 0), accumulators start at zero and overwrite C;
 *     partial edge tiles use a stack scratch buffer to protect surrounding C elements.
 *   - Compiled with -mno-avx512f to strictly isolate AVX2 execution.
 */
#include "runtime.h"
#include <immintrin.h>
#include <string.h>

#ifndef SGEMM_V4_MR
#define SGEMM_V4_MR 8
#endif
#define MR SGEMM_V4_MR

#ifndef SGEMM_V4_NR
#define SGEMM_V4_NR 8
#endif
#define NR SGEMM_V4_NR

#ifndef SGEMM_V4_MC
#define SGEMM_V4_MC 64
#endif
#define MC SGEMM_V4_MC

#ifndef SGEMM_V4_NC
#define SGEMM_V4_NC 256
#endif
#define NC SGEMM_V4_NC

#ifndef SGEMM_V4_KC
#define SGEMM_V4_KC 256
#endif
#define KC SGEMM_V4_KC

#define LANES 8
#define GROUPS (NR / LANES)

_Static_assert(MC > 0 && MC <= SGEMM_MAX_N && NC > 0 && NC <= SGEMM_MAX_N &&
               KC > 0 && KC <= SGEMM_MAX_N, "invalid macro block size");
_Static_assert(MR > 0 && MR <= 32 && (NR == LANES || NR == 2 * LANES),
               "unsupported AVX2 register tile");

/* The values above, for the `params` column of the logs (registry.c). */
const char sgemm_v4_params[] = SGEMM_BLOCK_STR(MR, NR, MC, NC, KC);

static inline int min_int(int a, int b) {
    if (a < b) {
        return a;
    }
    return b;
}

/* Round each packed micro-panel stride (in floats) up to a 64-byte (16-float) boundary. */
static inline size_t panel_stride(int depth, int width) {
    size_t raw_floats = (size_t)depth * (size_t)width;
    return (raw_floats + 15) & ~(size_t)15;
}

/* Pack `rows x depth` A block into MR-wide micro-panels: P_A[p * MR + r] = A[r, p]. */
static inline void pack_a(int lda, int rows, int depth, const float *a, float *packed) {
    size_t step = panel_stride(depth, MR);

    for (int ir = 0; ir < rows; ir += MR) {
        int valid = min_int(MR, rows - ir);
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < valid; ++r) {
                const float *row = a + (size_t)(ir + r) * (size_t)lda;
                packed[(size_t)p * MR + r] = row[p];
            }
            for (int r = valid; r < MR; ++r) {
                packed[(size_t)p * MR + r] = 0.0f;
            }
        }
        packed += step;
    }
}

/* Pack one `depth x cols` micro-panel of B (`cols <= NR`): P_B[p * NR + j] = B[p, j]. */
static inline void pack_b_panel(int lda, int cols, int depth, const float *b, float *packed) {
    for (int p = 0; p < depth; ++p) {
        const float *src_row = b + (size_t)p * (size_t)lda;
        float *dst_row = packed + (size_t)p * NR;
        memcpy(dst_row, src_row, (size_t)cols * sizeof(float));
        if (cols < NR) {
            memset(dst_row + cols, 0, (size_t)(NR - cols) * sizeof(float));
        }
    }
}

/* Pack all NR-wide micro-panels of a `depth x cols` macro-panel of B. */
static inline void pack_b(int lda, int cols, int depth, const float *b, float *packed) {
    size_t step = panel_stride(depth, NR);

    for (int jr = 0; jr < cols; jr += NR) {
        int panel_cols = min_int(NR, cols - jr);
        pack_b_panel(lda, panel_cols, depth, b + jr, packed);
        packed += step;
    }
}

/* Rank-1 outer product update for one p-step using AVX2 + FMA. */
static inline __attribute__((always_inline)) void outer_product(
        __m256 acc[MR][GROUPS], const float *a, const float *b) {
    __m256 bv[GROUPS];

    for (int g = 0; g < GROUPS; ++g) {
        bv[g] = _mm256_load_ps(b + (size_t)g * LANES);
    }

    #pragma GCC unroll 32
    for (int r = 0; r < MR; ++r) {
        __m256 av = _mm256_broadcast_ss(a + r);
        for (int g = 0; g < GROUPS; ++g) {
            acc[r][g] = _mm256_fmadd_ps(av, bv[g], acc[r][g]);
        }
#if GROUPS == 2
        __asm__ volatile ("" : "+v"(acc[r][0]), "+v"(acc[r][1]) : : "memory");
#endif
    }
}

/* Microkernel for one `rows x cols` tile of C (`rows <= MR`, `cols <= NR`). */
static __attribute__((noinline)) void microkernel(int depth, const float *a, const float *b,
                                                  float *c, int ldc, int rows, int cols,
                                                  int first_k) {
    __m256 acc[MR][GROUPS];
    float edge[MR * NR];
    float *out = c;
    int stride = ldc;

    /* Partial edge tiles compute into a stack scratch buffer to avoid touching out-of-bounds C. */
    if (rows < MR || cols < NR) {
        if (!first_k) {
            memset(edge, 0, sizeof(edge));
            for (int r = 0; r < rows; ++r) {
                memcpy(edge + (size_t)r * NR,
                       c + (size_t)r * (size_t)ldc,
                       (size_t)cols * sizeof(float));
            }
        }
        out = edge;
        stride = NR;
    }

    #pragma GCC unroll 32
    for (int r = 0; r < MR; ++r) {
        for (int g = 0; g < GROUPS; ++g) {
            const float *src = out + (size_t)r * (size_t)stride + (size_t)g * LANES;
            acc[r][g] = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(src);
        }
    }

    for (size_t p = 0; p < (size_t)depth; ++p) {
        outer_product(acc, a + p * MR, b + p * NR);
    }

    #pragma GCC unroll 32
    for (int r = 0; r < MR; ++r) {
        for (int g = 0; g < GROUPS; ++g) {
            float *dst = out + (size_t)r * (size_t)stride + (size_t)g * LANES;
            _mm256_storeu_ps(dst, acc[r][g]);
        }
    }

    if (out != c) {
        for (int r = 0; r < rows; ++r) {
            memcpy(c + (size_t)r * (size_t)ldc,
                   edge + (size_t)r * NR,
                   (size_t)cols * sizeof(float));
        }
    }
}

/* Macrokernel: sweep jr (outer) and ir (inner) over the packed A_c and B_c panels. */
static inline void compute_macro_kernel(int ldc, int rows, int cols, int depth, int first_k,
                                        const float *a, const float *b, float *c) {
    size_t a_step = panel_stride(depth, MR);
    size_t b_step = panel_stride(depth, NR);

    for (int jr = 0; jr < cols; jr += NR) {
        int tile_cols = min_int(NR, cols - jr);
        const float *b_panel = b + (size_t)(jr / NR) * b_step;

        for (int ir = 0; ir < rows; ir += MR) {
            int tile_rows = min_int(MR, rows - ir);
            const float *a_panel = a + (size_t)(ir / MR) * a_step;
            float *c_tile = c + (size_t)ir * (size_t)ldc + jr;

            microkernel(depth, a_panel, b_panel, c_tile, ldc, tile_rows, tile_cols, first_k);
        }
    }
}

void avx2_gotoblas_pack_sgemm(int N, const float *restrict A, const float *restrict B,
                              float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    int depth_max = min_int(N, KC);
    int rows_max = min_int(N, MC);
    int cols_max = min_int(N, NC);

    size_t a_panels = ((size_t)rows_max + MR - 1) / MR;
    size_t b_panels = ((size_t)cols_max + NR - 1) / NR;
    float *a = sgemm_workspace(PRIVATE_A, a_panels * panel_stride(depth_max, MR));
    float *b = sgemm_workspace(PRIVATE_B, b_panels * panel_stride(depth_max, NR));

    /* Outer 3 cache-blocking loops: jc (L3) -> pc (L1/L2 depth) -> ic (L2). */
    for (int jc = 0; jc < N; jc += NC) {
        int cols = min_int(N - jc, NC);

        for (int pc = 0; pc < N; pc += KC) {
            int depth = min_int(N - pc, KC);
            const float *b_src = B + (size_t)pc * (size_t)N + jc;
            pack_b(N, cols, depth, b_src, b);

            for (int ic = 0; ic < N; ic += MC) {
                int rows = min_int(N - ic, MC);
                const float *a_src = A + (size_t)ic * (size_t)N + pc;
                float *c_dst = C + (size_t)ic * (size_t)N + jc;

                pack_a(N, rows, depth, a_src, a);
                compute_macro_kernel(N, rows, cols, depth, pc == 0, a, b, c_dst);
            }
        }
    }
}
