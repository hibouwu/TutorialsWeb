#ifndef SGEMM_RUNTIME_H
#define SGEMM_RUNTIME_H

#include "sgemm.h"
#include "sgemm_tuned.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Each parameterised kernel exports `const char sgemm_vK_params[]`, built from the macro
 * values it was compiled with, for the `params` column of the CSV and meta logs
 * (registry.c). Fields: MRxNR/MCxNCxKC, then the prefetch distances (pfa/pfb: A/B lines
 * ahead in the microkernel; pka: A lines, pkb: B rows ahead while packing; pfc: C tile)
 * and the schedule fence, where the kernel has them.
 */
#define SGEMM_STR1(x) #x
#define SGEMM_STR(x) SGEMM_STR1(x)
#define SGEMM_BLOCK_STR(mr, nr, mc, nc, kc) \
    SGEMM_STR(mr) "x" SGEMM_STR(nr) "/" SGEMM_STR(mc) "x" SGEMM_STR(nc) "x" SGEMM_STR(kc)
#define SGEMM_PF_STR(a, b, pa, pb, c) \
    " pfa=" SGEMM_STR(a) " pfb=" SGEMM_STR(b) " pka=" SGEMM_STR(pa) " pkb=" SGEMM_STR(pb) \
    " pfc=" SGEMM_STR(c)
#define SGEMM_FENCE_STR(f) " fence=" SGEMM_STR(f)

/*
 * Persistent packing buffer slots managed per OS thread via pthread TLS:
 *   - PRIVATE_A: thread-local packed A macro-panel (MC x KC).
 *   - PRIVATE_B: thread-local packed B macro-panel (KC x NC) for single-core or v10.
 *   - TEAM_B:    shared packed B macro-panel allocated by the calling thread for v11-v13.
 */
enum buffer_kind {
    PRIVATE_A,
    PRIVATE_B,
    TEAM_B,
    TEAM_B_ALT,
    SPLITK_C,
    BUFFER_COUNT
};

enum {
    CACHE_LINE = 64,
    /* Extra zero-initialized padding at buffer tail so unguarded prefetches never fault. */
    PREFETCH_PADDING = 256
};

/* Return a 64-byte aligned persistent workspace buffer of at least `floats` elements. */
float *sgemm_workspace(enum buffer_kind kind, size_t floats);

/* Return the requested OpenMP team size stored by sgemm_set_num_threads(). */
int sgemm_team_size(void);

/*
 * Validate public entry arguments at every kernel boundary.
 * Returns false if N == 0 (caller must return immediately as a no-op),
 * returns true if computation should proceed, and aborts on invalid arguments.
 * Diagnostic message formats are verified by bench/verify.c.
 */
static inline bool sgemm_validate(int n, const float *a, const float *b, float *c) {
    if (n == 0) {
        return false;
    }
    if (n < 0 || n > SGEMM_MAX_N) {
        fprintf(stderr, "sgemm: invalid N=%d (expected 0..%d)\n", n, SGEMM_MAX_N);
        abort();
    }
    if (!a || !b || !c) {
        const char *which = !a ? "A" : (!b ? "B" : "C");
        fprintf(stderr, "sgemm: null matrix %s for N=%d\n", which, n);
        abort();
    }
    return true;
}

static inline bool sgemm_ranges_overlap(uintptr_t a_lo, size_t a_bytes,
                                        uintptr_t b_lo, size_t b_bytes) {
    if (a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    uintptr_t a_hi = (a_bytes <= UINTPTR_MAX - a_lo) ? (a_lo + a_bytes) : UINTPTR_MAX;
    uintptr_t b_hi = (b_bytes <= UINTPTR_MAX - b_lo) ? (b_lo + b_bytes) : UINTPTR_MAX;
    return (a_lo < b_hi) && (b_lo < a_hi);
}

/*
 * Validate extended rectangular entry arguments excluding B (shared by sgemm_validate_ex and
 * sgemm_compute_prepacked). Returns false when M == 0 or N == 0 (safe no-op), true when
 * computation should proceed, and aborts on invalid input or A/bias aliasing C.
 */
static inline bool sgemm_validate_a_c_ex(int m, int n, int k,
                                         const float *a, int lda,
                                         float *c, int ldc,
                                         const struct sgemm_epilogue *ep) {
    if (m < 0 || n < 0 || k < 0) {
        fprintf(stderr, "sgemm_ex: negative dimension M=%d N=%d K=%d\n", m, n, k);
        abort();
    }
    if (ep) {
        if (ep->bias_mode != SGEMM_BIAS_NONE &&
            ep->bias_mode != SGEMM_BIAS_PER_COL &&
            ep->bias_mode != SGEMM_BIAS_PER_ROW) {
            fprintf(stderr, "sgemm_ex: invalid bias_mode=%d\n", (int)ep->bias_mode);
            abort();
        }
        if (ep->act != SGEMM_ACT_NONE && ep->act != SGEMM_ACT_RELU) {
            fprintf(stderr, "sgemm_ex: invalid act=%d\n", (int)ep->act);
            abort();
        }
    }
    if (m == 0 || n == 0) {
        return false;
    }
    if (!c || ldc < n) {
        fprintf(stderr, "sgemm_ex: invalid C=%p or ldc=%d < N=%d\n", (const void *)c, ldc, n);
        abort();
    }
    if ((size_t)(m - 1) > (SIZE_MAX / sizeof(float) - (size_t)n) / (size_t)ldc) {
        fprintf(stderr, "sgemm_ex: C stride overflow M=%d ldc=%d\n", m, ldc);
        abort();
    }
    size_t c_bytes = ((size_t)(m - 1) * (size_t)ldc + (size_t)n) * sizeof(float);
    if (ep && ep->bias_mode != SGEMM_BIAS_NONE && !ep->bias) {
        fprintf(stderr, "sgemm_ex: null bias vector for bias_mode=%d\n", (int)ep->bias_mode);
        abort();
    }
    if (ep && ep->bias_mode != SGEMM_BIAS_NONE) {
        size_t bias_len = (ep->bias_mode == SGEMM_BIAS_PER_COL) ? (size_t)n : (size_t)m;
        if (bias_len > SIZE_MAX / sizeof(float) ||
            sgemm_ranges_overlap((uintptr_t)ep->bias, bias_len * sizeof(float),
                                 (uintptr_t)c, c_bytes)) {
            fprintf(stderr, "sgemm_ex: bias vector overlaps writable C\n");
            abort();
        }
    }
    if (k > 0) {
        if (!a || lda < k) {
            fprintf(stderr, "sgemm_ex: invalid A=%p or lda=%d < K=%d\n", (const void *)a, lda, k);
            abort();
        }
        if ((size_t)(m - 1) > (SIZE_MAX / sizeof(float) - (size_t)k) / (size_t)lda) {
            fprintf(stderr, "sgemm_ex: A stride overflow\n");
            abort();
        }
        size_t a_bytes = ((size_t)(m - 1) * (size_t)lda + (size_t)k) * sizeof(float);
        if (sgemm_ranges_overlap((uintptr_t)a, a_bytes, (uintptr_t)c, c_bytes)) {
            fprintf(stderr, "sgemm_ex: A overlaps writable C\n");
            abort();
        }
    }
    return true;
}

static inline bool sgemm_validate_ex(int m, int n, int k,
                                     const float *a, int lda,
                                     const float *b, int ldb,
                                     float *c, int ldc,
                                     const struct sgemm_epilogue *ep) {
    if (!sgemm_validate_a_c_ex(m, n, k, a, lda, c, ldc, ep)) {
        return false;
    }
    if (k > 0) {
        if (!b || ldb < n) {
            fprintf(stderr, "sgemm_ex: invalid B=%p or ldb=%d < N=%d\n", (const void *)b, ldb, n);
            abort();
        }
        if ((size_t)(k - 1) > (SIZE_MAX / sizeof(float) - (size_t)n) / (size_t)ldb) {
            fprintf(stderr, "sgemm_ex: B stride overflow\n");
            abort();
        }
        size_t c_bytes = ((size_t)(m - 1) * (size_t)ldc + (size_t)n) * sizeof(float);
        size_t b_bytes = ((size_t)(k - 1) * (size_t)ldb + (size_t)n) * sizeof(float);
        if (sgemm_ranges_overlap((uintptr_t)b, b_bytes, (uintptr_t)c, c_bytes)) {
            fprintf(stderr, "sgemm_ex: B overlaps writable C\n");
            abort();
        }
    }
    return true;
}

/* Overflow-safe positive integer ceiling division: ceil(v / blk) for v >= 0, blk > 0. */
static inline int sgemm_ceil_div_pos(int v, int blk) {
    return (v <= 0) ? 0 : (1 + (v - 1) / blk);
}

static inline bool sgemm_epilogue_is_default(const struct sgemm_epilogue *ep) {
    return !ep || (ep->alpha == 1.0f && ep->beta == 0.0f &&
                   ep->bias_mode == SGEMM_BIAS_NONE && ep->act == SGEMM_ACT_NONE);
}

static inline void sgemm_apply_zero_k_epilogue(int m, int n, float *c, int ldc,
                                               const struct sgemm_epilogue *ep) {
    float beta = ep ? ep->beta : 0.0f;
    enum sgemm_bias_mode bmode = ep ? ep->bias_mode : SGEMM_BIAS_NONE;
    const float *bias = (ep && bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    bool relu = ep && (ep->act == SGEMM_ACT_RELU);

    for (int i = 0; i < m; ++i) {
        float *row = c + (size_t)i * (size_t)ldc;
        float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f;
        for (int j = 0; j < n; ++j) {
            float v = (beta != 0.0f) ? (beta * row[j]) : 0.0f;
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

#endif
