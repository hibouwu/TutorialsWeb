/*
 * Step v11 (registered as "omp_shared_b"):
 *   Single change from v10: allocate a single TEAM_B packed_B workspace owned by the calling
 *   thread and cooperatively pack B_c in parallel by NR-wide micro-panels inside each pc step.
 *
 * Two-way synchronization contract:
 *   1. RAW (PACK -> COMPUTE): the implicit barrier at the end of the `jr` pack_b_panel loop
 *      ensures all B micro-panels are complete before any consumer starts reading `b`.
 *   2. WAR (COMPUTE -> NEXT PACK): the implicit barrier at the end of the `ic` compute loop
 *      ensures all consumers finish reading `b` before the next pc iteration overwrites it.
 *   Neither `#pragma omp for` may carry `nowait`.
 */
#include "runtime.h"
#include <immintrin.h>
#include <string.h>

#ifndef SGEMM_V11_MR
#define SGEMM_V11_MR 12
#endif
#define MR SGEMM_V11_MR

#ifndef SGEMM_V11_NR
#define SGEMM_V11_NR 32
#endif
#define NR SGEMM_V11_NR

#ifndef SGEMM_V11_MC
#define SGEMM_V11_MC 144
#endif
#define MC SGEMM_V11_MC

#ifndef SGEMM_V11_NC
#define SGEMM_V11_NC 480
#endif
#define NC SGEMM_V11_NC

#ifndef SGEMM_V11_KC
#define SGEMM_V11_KC 160
#endif
#define KC SGEMM_V11_KC

#ifndef SGEMM_V11_PREFETCH_A_LINES
#define SGEMM_V11_PREFETCH_A_LINES 2
#endif
#ifndef SGEMM_V11_PREFETCH_B_LINES
#define SGEMM_V11_PREFETCH_B_LINES 2
#endif
#ifndef SGEMM_V11_PACK_A_LINES
#define SGEMM_V11_PACK_A_LINES 1
#endif
#ifndef SGEMM_V11_PACK_B_ROWS
#define SGEMM_V11_PACK_B_ROWS 1
#endif
#ifndef SGEMM_V11_PREFETCH_C
#define SGEMM_V11_PREFETCH_C 0
#endif
#ifndef SGEMM_V11_SCHEDULE_FENCE
#define SGEMM_V11_SCHEDULE_FENCE 1
#endif

#define LANES 16
#define GROUPS (NR / LANES)

_Static_assert(MC > 0 && MC <= SGEMM_MAX_N && NC > 0 && NC <= SGEMM_MAX_N &&
               KC > 0 && KC <= SGEMM_MAX_N, "invalid macro block size");
_Static_assert(MR > 0 && MR <= 32 && (NR == LANES || NR == 2 * LANES),
               "unsupported AVX-512 register tile");
_Static_assert(SGEMM_V11_PREFETCH_A_LINES >= 0 && SGEMM_V11_PREFETCH_B_LINES >= 0 &&
               SGEMM_V11_PREFETCH_A_LINES <= PREFETCH_PADDING / CACHE_LINE &&
               SGEMM_V11_PREFETCH_B_LINES <= PREFETCH_PADDING / CACHE_LINE,
               "prefetch exceeds 256B workspace padding");
_Static_assert(SGEMM_V11_PACK_A_LINES >= 0 && SGEMM_V11_PACK_B_ROWS >= 0,
               "invalid packing prefetch distance");

/* The values above, for the `params` column of the logs (registry.c). */
const char sgemm_v11_params[] = SGEMM_BLOCK_STR(MR, NR, MC, NC, KC)
    SGEMM_PF_STR(SGEMM_V11_PREFETCH_A_LINES, SGEMM_V11_PREFETCH_B_LINES,
                 SGEMM_V11_PACK_A_LINES, SGEMM_V11_PACK_B_ROWS, SGEMM_V11_PREFETCH_C)
    SGEMM_FENCE_STR(SGEMM_V11_SCHEDULE_FENCE);

static inline int min_int(int a, int b) {
    if (a < b) {
        return a;
    }
    return b;
}

static inline size_t panel_stride(int depth, int width) {
    size_t raw_floats = (size_t)depth * (size_t)width;
    return (raw_floats + 15) & ~(size_t)15;
}

static inline __mmask16 column_mask(int cols) {
    return (__mmask16)((1u << min_int(cols, 16)) - 1);
}

static inline void pack_a(int lda, int rows, int depth, const float *a, float *packed) {
    size_t step = panel_stride(depth, MR);

    for (int ir = 0; ir < rows; ir += MR) {
        int valid = min_int(MR, rows - ir);
        for (int p = 0; p < depth; ++p) {
            for (int r = 0; r < valid; ++r) {
                const float *row = a + (size_t)(ir + r) * (size_t)lda;
                if (SGEMM_V11_PACK_A_LINES > 0 &&
                    p % 16 == 0 &&
                    SGEMM_V11_PACK_A_LINES <= (depth - 1 - p) / 16) {
                    const float *pf = row + p + (size_t)16 * SGEMM_V11_PACK_A_LINES;
                    _mm_prefetch((const char *)pf, _MM_HINT_T0);
                }
                packed[(size_t)p * MR + r] = row[p];
            }
            for (int r = valid; r < MR; ++r) {
                packed[(size_t)p * MR + r] = 0.0f;
            }
        }
        packed += step;
    }
}

static inline void pack_b_panel(int lda, int cols, int depth, const float *b, float *packed) {
    for (int p = 0; p < depth; ++p) {
        if (SGEMM_V11_PACK_B_ROWS > 0 && SGEMM_V11_PACK_B_ROWS < depth - p) {
            const float *pf = b + ((size_t)p + SGEMM_V11_PACK_B_ROWS) * (size_t)lda;
            _mm_prefetch((const char *)pf, _MM_HINT_T0);
        }
        const float *src_row = b + (size_t)p * (size_t)lda;
        float *dst_row = packed + (size_t)p * NR;
        memcpy(dst_row, src_row, (size_t)cols * sizeof(float));
        if (cols < NR) {
            memset(dst_row + cols, 0, (size_t)(NR - cols) * sizeof(float));
        }
    }
}

static inline void prefetch_group(const float *panel, size_t p, int width, int lines) {
    if (lines == 0) {
        return;
    }
    #pragma GCC unroll 32
    for (int offset = 0; offset < 4 * width; offset += 16) {
        const float *pf = panel + p * (size_t)width + offset + (size_t)lines * 16;
        _mm_prefetch((const char *)pf, _MM_HINT_T0);
    }
}

static inline __attribute__((always_inline)) void outer_product(
        __m512 acc[MR][GROUPS], const float *a, const float *b) {
    __m512 bv[GROUPS];

    for (int g = 0; g < GROUPS; ++g) {
        bv[g] = _mm512_load_ps(b + (size_t)g * LANES);
    }

    #pragma GCC unroll 32
    for (int r = 0; r < MR; ++r) {
        __m512 av = _mm512_set1_ps(a[r]);
        for (int g = 0; g < GROUPS; ++g) {
            acc[r][g] = _mm512_fmadd_ps(av, bv[g], acc[r][g]);
        }
#if SGEMM_V11_SCHEDULE_FENCE && GROUPS == 2
        __asm__ volatile ("" : "+v"(acc[r][0]), "+v"(acc[r][1]) : : "memory");
#endif
    }
}

static __attribute__((noinline)) void microkernel(int depth, const float *a, const float *b,
                                                  float *c, int ldc, int rows, int cols,
                                                  int first_k) {
    if (SGEMM_V11_PREFETCH_C) {
        for (int r = 0; r < rows; ++r) {
            for (int col = 0; col < cols; col += 16) {
                _mm_prefetch((const char *)(c + (size_t)r * (size_t)ldc + col), _MM_HINT_T0);
            }
        }
    }

    __m512 acc[MR][GROUPS];
    __mmask16 lo = column_mask(cols);
    __mmask16 hi = cols > 16 ? column_mask(cols - 16) : 0;

    #pragma GCC unroll 32
    for (int r = 0; r < MR; ++r) {
        acc[r][0] = !first_k && r < rows
            ? _mm512_maskz_loadu_ps(lo, c + (size_t)r * (size_t)ldc)
            : _mm512_setzero_ps();
        if (GROUPS == 2) {
            acc[r][GROUPS - 1] = !first_k && r < rows && hi
                ? _mm512_maskz_loadu_ps(hi, c + (size_t)r * (size_t)ldc + 16)
                : _mm512_setzero_ps();
        }
    }

    size_t p = 0;
    for (; p + 4 <= (size_t)depth; p += 4) {
        prefetch_group(a, p, MR, SGEMM_V11_PREFETCH_A_LINES);
        prefetch_group(b, p, NR, SGEMM_V11_PREFETCH_B_LINES);
        outer_product(acc, a + (p + 0) * MR, b + (p + 0) * NR);
        outer_product(acc, a + (p + 1) * MR, b + (p + 1) * NR);
        outer_product(acc, a + (p + 2) * MR, b + (p + 2) * NR);
        outer_product(acc, a + (p + 3) * MR, b + (p + 3) * NR);
    }
    for (; p < (size_t)depth; ++p) {
        outer_product(acc, a + p * MR, b + p * NR);
    }

    #pragma GCC unroll 32
    for (int r = 0; r < MR; ++r) {
        if (r < rows) {
            _mm512_mask_storeu_ps(c + (size_t)r * (size_t)ldc, lo, acc[r][0]);
            if (GROUPS == 2 && hi) {
                _mm512_mask_storeu_ps(c + (size_t)r * (size_t)ldc + 16, hi, acc[r][GROUPS - 1]);
            }
        }
    }
}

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

void omp_shared_b_sgemm(int N, const float *restrict A, const float *restrict B,
                        float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    int depth_max = min_int(N, KC);
    int rows_max = min_int(N, MC);
    int cols_max = min_int(N, NC);

    size_t a_panels = ((size_t)rows_max + MR - 1) / MR;
    size_t b_panels = ((size_t)cols_max + NR - 1) / NR;
    size_t a_floats = a_panels * panel_stride(depth_max, MR);
    size_t b_floats = b_panels * panel_stride(depth_max, NR);

    /* Calling thread owns TEAM_B and shares it across the team for this call. */
    float *b = sgemm_workspace(TEAM_B, b_floats);

    #pragma omp parallel num_threads(sgemm_team_size())
    {
        float *a = sgemm_workspace(PRIVATE_A, a_floats);

        for (int jc = 0; jc < N; jc += NC) {
            int cols = min_int(N - jc, NC);

            for (int pc = 0; pc < N; pc += KC) {
                int depth = min_int(N - pc, KC);
                size_t b_step = panel_stride(depth, NR);
                const float *b_src = B + (size_t)pc * (size_t)N + jc;

                /* Cooperative pack of shared B_c; implicit barrier completes RAW sync. */
                #pragma omp for schedule(static)
                for (int jr = 0; jr < cols; jr += NR) {
                    int panel_cols = min_int(NR, cols - jr);
                    float *b_dst = b + (size_t)(jr / NR) * b_step;
                    pack_b_panel(N, panel_cols, depth, b_src + jr, b_dst);
                }

                /* Compute over `ic`; implicit barrier completes WAR sync before next pc. */
                #pragma omp for schedule(static)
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
}
