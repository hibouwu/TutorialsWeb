/*
 * Step v17 (registered as "omp_brgemm_splitk", plus extended entry omp_brgemm_splitk_sgemm_ex):
 *   Builds on v16's barrier-free 2-slot work-stealing runtime with three skinny/LLM & epilogue paths:
 *     1. Adaptive Column-Parallel SUP direct kernel (`jit_mt_run_col_sup_panel`): for wide-N
 *        low-reuse skinny shapes (M <= 3*sup_mr, ceil(N/nr) >= 2*T), eliminates 100% of pack_b
 *        RFO writes with row-reuse-adaptive K-slice depth (kc_sup=32 at M<=sup_mr, 256 at M>sup_mr);
 *     2. Adaptive Split-K parallel BRGEMM reduction: when output parallelism cannot saturate the
 *        team (`tiles_mn < 2*T` or row-starved `tiles_m < T` with `|C| <= 256 KiB, K >= 4*KC`),
 *        groups `(s, tn)` column-band tasks to eliminate redundant `pack_b` across row tiles,
 *        reduces multi-KC batches in registers via JIT BRGEMM, and runs vectorized epilogue reduction;
 *     3. Barrier-free 2-slot ring work-stealing (`jit_mt_run_worksteal_2d`) for general 2D
 *        medium/large matrices (with single-pass in-register fused bias/ReLU epilogue on last K).
 */
#define _GNU_SOURCE
#include "jit_mt_common.h"

char sgemm_v17_params[256] = "jit-brgemm-splitk-auto";

static pthread_once_t g_v17_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_v17_sync_key;
static struct jit_solved_plan g_v17_plan;
static struct jit_ukernel_set g_v17_uk;
static int g_v17_ready = 0;
static int g_v17_force_splitk = 0; /* 0: auto, 1: force off, 2..16: force sk */
static int g_v17_col_sup_kc = 0;   /* 0: adaptive (32 if M<=sup_mr else 256), >0: SGEMM_COL_SUP_KC */

enum {
    V17_MAX_SPLITK = 16,
    V17_SPLITK_BATCH_MAX = 8
};

static int v17_parse_env_int(const char *name, int lo, int hi, int *out_val) {
    const char *s = getenv(name);
    if (!s || s[0] == '\0') {
        return 0;
    }
    if (s[0] < '0' || s[0] > '9') {
        fprintf(stderr, "omp_brgemm_splitk: invalid %s=%s (expected integer in [%d, %d])\n",
                name, s, lo, hi);
        abort();
    }
    char *endp = NULL;
    errno = 0;
    long v = strtol(s, &endp, 10);
    if (errno != 0 || endp == s || *endp != '\0' || v < (long)lo || v > (long)hi) {
        fprintf(stderr, "omp_brgemm_splitk: invalid %s=%s (expected integer in [%d, %d])\n",
                name, s, lo, hi);
        abort();
    }
    *out_val = (int)v;
    return 1;
}

static void v17_init_once(void) {
    if (pthread_key_create(&g_v17_sync_key, jit_ws_free_sync_arena) != 0) {
        abort();
    }
    if (jit_solve_mt_base(&g_v17_plan) != 0) {
        snprintf(sgemm_v17_params, sizeof(sgemm_v17_params), "jit-brgemm-fallback-scalar");
        return;
    }
    if (jit_compile_ukernel_set(&g_v17_uk, g_v17_plan.isa, g_v17_plan.mr, g_v17_plan.nr,
                                g_v17_plan.sup_mr, g_v17_plan.pfa_lines, g_v17_plan.pfb_lines) != 0) {
        snprintf(sgemm_v17_params, sizeof(sgemm_v17_params), "jit-brgemm-fallback-scalar");
        return;
    }
    int has_sk = v17_parse_env_int("SGEMM_SPLITK_FACTOR", 1, V17_MAX_SPLITK, &g_v17_force_splitk);
    int has_ckc = v17_parse_env_int("SGEMM_COL_SUP_KC", 8, 1024, &g_v17_col_sup_kc);
    if (has_sk || has_ckc) {
        snprintf(sgemm_v17_params, sizeof(sgemm_v17_params),
                 "%s brgemm+splitk(sk=%d,colkc=%d)",
                 g_v17_plan.params_str, g_v17_force_splitk, g_v17_col_sup_kc);
    } else {
        snprintf(sgemm_v17_params, sizeof(sgemm_v17_params), "%s brgemm+splitk", g_v17_plan.params_str);
    }
    g_v17_ready = 1;
}

void sgemm_v17_ensure_init(void) {
    pthread_once(&g_v17_once, v17_init_once);
}

/* ---------- Target-guarded SIMD Split-K Reduction + Fused Epilogue ---------- */

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
#define V17_TARGET_ATTR(T) __attribute__((noinline, target(T)))
#else
#define V17_TARGET_ATTR(T)
#endif

#define DEFINE_V17_SPLITK_REDUCER(FN_NAME, T_ATTR) \
V17_TARGET_ATTR(T_ATTR) \
static void FN_NAME(int r_lo, int r_hi, int N, int sk, \
                    const float *restrict c_parts, size_t slice_stride, \
                    float *restrict C, int ldc, \
                    const struct sgemm_epilogue *ep) { \
    const float alpha = ep ? ep->alpha : 1.0f; \
    const float beta = ep ? ep->beta : 0.0f; \
    const enum sgemm_bias_mode bmode = ep ? ep->bias_mode : SGEMM_BIAS_NONE; \
    const float *restrict bias = (ep && bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL; \
    const bool relu = ep && (ep->act == SGEMM_ACT_RELU); \
    const bool has_beta = (beta != 0.0f); \
    for (int i = r_lo; i < r_hi; ++i) { \
        float *restrict c_row = C + (size_t)i * (size_t)ldc; \
        const float *restrict p0 = c_parts + (size_t)i * (size_t)N; \
        float row_bias = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f; \
        int j = 0; \
        for (; j + 64 <= N; j += 64) { \
            _Alignas(64) float acc[64]; \
            const float *restrict p0_s = p0 + j; \
            for (int k = 0; k < 64; ++k) { acc[k] = p0_s[k]; } \
            for (int s = 1; s < sk; ++s) { \
                const float *restrict ps = c_parts + (size_t)s * slice_stride + (size_t)i * (size_t)N + j; \
                for (int k = 0; k < 64; ++k) { acc[k] += ps[k]; } \
            } \
            float *restrict dst = c_row + j; \
            if (bmode == SGEMM_BIAS_PER_COL) { \
                const float *restrict bcol = bias + j; \
                for (int k = 0; k < 64; ++k) { \
                    float v = alpha * acc[k] + (has_beta ? beta * dst[k] : 0.0f) + bcol[k]; \
                    dst[k] = relu ? ((v > 0.0f) ? v : 0.0f) : v; \
                } \
            } else { \
                const float bscalar = (bmode == SGEMM_BIAS_PER_ROW) ? row_bias : 0.0f; \
                for (int k = 0; k < 64; ++k) { \
                    float v = alpha * acc[k] + (has_beta ? beta * dst[k] : 0.0f) + bscalar; \
                    dst[k] = relu ? ((v > 0.0f) ? v : 0.0f) : v; \
                } \
            } \
        } \
        for (; j + 16 <= N; j += 16) { \
            _Alignas(64) float acc[16]; \
            const float *restrict p0_s = p0 + j; \
            for (int k = 0; k < 16; ++k) { acc[k] = p0_s[k]; } \
            for (int s = 1; s < sk; ++s) { \
                const float *restrict ps = c_parts + (size_t)s * slice_stride + (size_t)i * (size_t)N + j; \
                for (int k = 0; k < 16; ++k) { acc[k] += ps[k]; } \
            } \
            float *restrict dst = c_row + j; \
            if (bmode == SGEMM_BIAS_PER_COL) { \
                const float *restrict bcol = bias + j; \
                for (int k = 0; k < 16; ++k) { \
                    float v = alpha * acc[k] + (has_beta ? beta * dst[k] : 0.0f) + bcol[k]; \
                    dst[k] = relu ? ((v > 0.0f) ? v : 0.0f) : v; \
                } \
            } else { \
                const float bscalar = (bmode == SGEMM_BIAS_PER_ROW) ? row_bias : 0.0f; \
                for (int k = 0; k < 16; ++k) { \
                    float v = alpha * acc[k] + (has_beta ? beta * dst[k] : 0.0f) + bscalar; \
                    dst[k] = relu ? ((v > 0.0f) ? v : 0.0f) : v; \
                } \
            } \
        } \
        for (; j < N; ++j) { \
            float sum = p0[j]; \
            for (int s = 1; s < sk; ++s) { \
                sum += c_parts[(size_t)s * slice_stride + (size_t)i * (size_t)N + j]; \
            } \
            float v = alpha * sum; \
            if (has_beta) { v += beta * c_row[j]; } \
            if (bmode == SGEMM_BIAS_PER_COL) { v += bias[j]; } \
            else if (bmode == SGEMM_BIAS_PER_ROW) { v += row_bias; } \
            if (relu) { v = (v > 0.0f) ? v : 0.0f; } \
            c_row[j] = v; \
        } \
    } \
}

DEFINE_V17_SPLITK_REDUCER(v17_reduce_splitk_avx512, "avx512f")
DEFINE_V17_SPLITK_REDUCER(v17_reduce_splitk_avx2, "avx2,no-avx512f")

/* ---------- Split-K Parallel BRGEMM Path for Skinny-MN / Deep-K ---------- */

static void v17_run_splitk(int M, int N, int K,
                           const float *A, int lda,
                           const float *B, int ldb,
                           float *C, int ldc,
                           const struct sgemm_epilogue *epilogue,
                           int requested, int sk) {
    const int mr = g_v17_plan.mr;
    const int nr = g_v17_plan.nr;
    const int lanes = g_v17_uk.lanes;
    const int kc = g_v17_plan.kc;

    const int tiles_m = sgemm_ceil_div_pos(M, mr);
    const int tiles_n = sgemm_ceil_div_pos(N, nr);
    const int total_k_chunks = sgemm_ceil_div_pos(K, kc);

    size_t mn_elems = (size_t)M * (size_t)N;
    size_t slice_stride = (mn_elems + 15u) & ~(size_t)15u;
    float *c_parts = sgemm_workspace(SPLITK_C, (size_t)sk * slice_stride);

    size_t a_one_stride = jit_panel_stride(kc, mr);
    size_t b_one_stride = jit_panel_stride(kc, nr);

    /*
     * Group all `tiles_m` row tiles of column `(s, tn)` into one task whenever `(s, tn)` has
     * >= 2*T tasks and `tiles_m <= 16`: packs each B column panel ONCE (1.00x, zero redundant
     * pack_b across row tiles) and reuses A slice `s` in private L2 across consecutive `tn`.
     */
    const bool group_col_tasks = (tiles_m <= 16 && (size_t)sk * (size_t)tiles_n >= (size_t)(2 * requested));
    size_t per_k_bytes = ((size_t)(group_col_tasks ? tiles_m : 1) * a_one_stride + b_one_stride) * sizeof(float);
    int batch_cap = (per_k_bytes > 0u) ? (int)((512u * 1024u) / per_k_bytes) : V17_SPLITK_BATCH_MAX;
    batch_cap = jit_max_int(1, jit_min_int(V17_SPLITK_BATCH_MAX, batch_cap));

    atomic_int task_cursor;
    atomic_init(&task_cursor, 0);
    const int total_tasks = group_col_tasks ? (sk * tiles_n) : (sk * tiles_m * tiles_n);
    const size_t part_ldc_bytes = (size_t)N * sizeof(float);

    #pragma omp parallel num_threads(requested)
    {
        int nthreads = omp_get_num_threads();
        int tid = omp_get_thread_num();

        size_t a_slots = (size_t)(group_col_tasks ? tiles_m : 1) * (size_t)batch_cap;
        float *a_batch_buf = sgemm_workspace(PRIVATE_A, a_slots * a_one_stride);
        float *b_batch_buf = sgemm_workspace(PRIVATE_B, (size_t)batch_cap * b_one_stride);

        const float *a_ptrs[V17_SPLITK_BATCH_MAX];
        const float *b_ptrs[V17_SPLITK_BATCH_MAX];
        int32_t depths[V17_SPLITK_BATCH_MAX];
        int cached_a_s = -1;

        for (;;) {
            int t = atomic_fetch_add_explicit(&task_cursor, 1, memory_order_relaxed);
            if (t >= total_tasks) {
                break;
            }

            if (group_col_tasks) {
                int s = t / tiles_n;
                int tn = t % tiles_n;
                int kc_lo = (int)(((size_t)total_k_chunks * (size_t)s) / (size_t)sk);
                int kc_hi = (int)(((size_t)total_k_chunks * (size_t)(s + 1)) / (size_t)sk);
                int jr = tn * nr;
                int tile_cols = jit_min_int(nr, N - jr);

                enum jit_col_mode col_mode;
                struct jit_brgemm_aux aux;
                memset(&aux, 0, sizeof(aux));
                aux.a_batch = a_ptrs;
                aux.b_batch = b_ptrs;
                aux.depths  = depths;

                if (tile_cols == nr) {
                    col_mode = JIT_COL_FULL;
                } else if (tile_cols <= lanes) {
                    col_mode = JIT_COL_TAIL_LO;
                    aux.k_mask = (uint32_t)((1u << tile_cols) - 1u);
                    aux.avx2_mask = jit_avx2_lane_mask(tile_cols);
                } else {
                    int rcols = tile_cols - lanes;
                    col_mode = JIT_COL_TAIL_HI;
                    aux.k_mask = (uint32_t)((1u << rcols) - 1u);
                    aux.avx2_mask = jit_avx2_lane_mask(rcols);
                }

                if (kc_lo >= kc_hi) {
                    aux.flags = 0u;
                    for (int tm = 0; tm < tiles_m; ++tm) {
                        int ir = tm * mr;
                        int tile_rows = jit_min_int(mr, M - ir);
                        float *c_part_tile = c_parts + (size_t)s * slice_stride + (size_t)ir * (size_t)N + jr;
                        g_v17_uk.brgemm[tile_rows][col_mode](0, c_part_tile, part_ldc_bytes, &aux);
                    }
                    continue;
                }

                bool single_batch_slice = ((kc_hi - kc_lo) <= batch_cap);
                for (int kb = kc_lo; kb < kc_hi; kb += batch_cap) {
                    int blen = jit_min_int(batch_cap, kc_hi - kb);
                    bool reuse_a = single_batch_slice && (cached_a_s == s);
                    for (int b = 0; b < blen; ++b) {
                        int pc = (kb + b) * kc;
                        int depth = jit_min_int(K - pc, kc);
                        float *bp = b_batch_buf + (size_t)b * b_one_stride;
                        jit_pack_b_panel_avx2(ldb, tile_cols, depth, nr,
                                              B + (size_t)pc * (size_t)ldb + jr, bp);
                        b_ptrs[b] = bp;
                        depths[b] = depth;
                        if (!reuse_a) {
                            for (int tm = 0; tm < tiles_m; ++tm) {
                                int ir = tm * mr;
                                int tile_rows = jit_min_int(mr, M - ir);
                                float *ap = a_batch_buf + ((size_t)tm * (size_t)batch_cap + (size_t)b) * a_one_stride;
                                jit_pack_a_panel_exact(lda, tile_rows, depth,
                                                       A + (size_t)ir * (size_t)lda + pc, ap);
                            }
                        }
                    }
                    cached_a_s = single_batch_slice ? s : -1;
                    aux.flags = (kb == kc_lo) ? 0u : JIT_EPI_ACCUM_C;
                    for (int tm = 0; tm < tiles_m; ++tm) {
                        int ir = tm * mr;
                        int tile_rows = jit_min_int(mr, M - ir);
                        for (int b = 0; b < blen; ++b) {
                            a_ptrs[b] = a_batch_buf + ((size_t)tm * (size_t)batch_cap + (size_t)b) * a_one_stride;
                        }
                        float *c_part_tile = c_parts + (size_t)s * slice_stride + (size_t)ir * (size_t)N + jr;
                        g_v17_uk.brgemm[tile_rows][col_mode](blen, c_part_tile, part_ldc_bytes, &aux);
                    }
                }
            } else {
                int s = t / (tiles_m * tiles_n);
                int rem = t % (tiles_m * tiles_n);
                int tm = rem / tiles_n;
                int tn = rem % tiles_n;

                int kc_lo = (int)(((size_t)total_k_chunks * (size_t)s) / (size_t)sk);
                int kc_hi = (int)(((size_t)total_k_chunks * (size_t)(s + 1)) / (size_t)sk);

                int ir = tm * mr;
                int tile_rows = jit_min_int(mr, M - ir);
                int jr = tn * nr;
                int tile_cols = jit_min_int(nr, N - jr);

                enum jit_col_mode col_mode;
                struct jit_brgemm_aux aux;
                memset(&aux, 0, sizeof(aux));
                aux.a_batch = a_ptrs;
                aux.b_batch = b_ptrs;
                aux.depths  = depths;

                if (tile_cols == nr) {
                    col_mode = JIT_COL_FULL;
                } else if (tile_cols <= lanes) {
                    col_mode = JIT_COL_TAIL_LO;
                    aux.k_mask = (uint32_t)((1u << tile_cols) - 1u);
                    aux.avx2_mask = jit_avx2_lane_mask(tile_cols);
                } else {
                    int rcols = tile_cols - lanes;
                    col_mode = JIT_COL_TAIL_HI;
                    aux.k_mask = (uint32_t)((1u << rcols) - 1u);
                    aux.avx2_mask = jit_avx2_lane_mask(rcols);
                }

                float *c_part_tile = c_parts + (size_t)s * slice_stride + (size_t)ir * (size_t)N + jr;

                if (kc_lo >= kc_hi) {
                    aux.flags = 0u;
                    g_v17_uk.brgemm[tile_rows][col_mode](0, c_part_tile, part_ldc_bytes, &aux);
                    continue;
                }

                for (int kb = kc_lo; kb < kc_hi; kb += batch_cap) {
                    int blen = jit_min_int(batch_cap, kc_hi - kb);
                    for (int b = 0; b < blen; ++b) {
                        int pc = (kb + b) * kc;
                        int depth = jit_min_int(K - pc, kc);
                        float *ap = a_batch_buf + (size_t)b * a_one_stride;
                        float *bp = b_batch_buf + (size_t)b * b_one_stride;
                        jit_pack_a_panel_exact(lda, tile_rows, depth,
                                               A + (size_t)ir * (size_t)lda + pc, ap);
                        jit_pack_b_panel_avx2(ldb, tile_cols, depth, nr,
                                              B + (size_t)pc * (size_t)ldb + jr, bp);
                        a_ptrs[b] = ap;
                        b_ptrs[b] = bp;
                        depths[b] = depth;
                    }
                    aux.flags = (kb == kc_lo) ? 0u : JIT_EPI_ACCUM_C;
                    g_v17_uk.brgemm[tile_rows][col_mode](blen, c_part_tile, part_ldc_bytes, &aux);
                }
            }
        }

        #pragma omp barrier

        if (M >= nthreads) {
            int r_lo = (int)(((size_t)M * (size_t)tid) / (size_t)nthreads);
            int r_hi = (int)(((size_t)M * (size_t)(tid + 1)) / (size_t)nthreads);
            if (r_lo < r_hi) {
                if (g_v17_plan.isa == JIT_ISA_AVX512) {
                    v17_reduce_splitk_avx512(r_lo, r_hi, N, sk, c_parts, slice_stride,
                                             C, ldc, epilogue);
                } else {
                    v17_reduce_splitk_avx2(r_lo, r_hi, N, sk, c_parts, slice_stride,
                                           C, ldc, epilogue);
                }
            }
        } else {
            int c_lo = (int)(((size_t)N * (size_t)tid) / (size_t)nthreads);
            int c_hi = (int)(((size_t)N * (size_t)(tid + 1)) / (size_t)nthreads);
            int sub_n = c_hi - c_lo;
            if (sub_n > 0) {
                struct sgemm_epilogue sub_ep;
                const struct sgemm_epilogue *ep_arg = epilogue;
                if (epilogue && epilogue->bias_mode == SGEMM_BIAS_PER_COL) {
                    sub_ep = *epilogue;
                    sub_ep.bias = epilogue->bias + c_lo;
                    ep_arg = &sub_ep;
                }
                for (int i = 0; i < M; ++i) {
                    const float *parts_shifted = c_parts + (size_t)i * (size_t)N + c_lo;
                    float *c_shifted = C + (size_t)i * (size_t)ldc + c_lo;
                    struct sgemm_epilogue row_ep;
                    const struct sgemm_epilogue *row_ep_arg = ep_arg;
                    if (epilogue && epilogue->bias_mode == SGEMM_BIAS_PER_ROW) {
                        row_ep = *epilogue;
                        row_ep.bias = epilogue->bias + i;
                        row_ep_arg = &row_ep;
                    }
                    if (g_v17_plan.isa == JIT_ISA_AVX512) {
                        v17_reduce_splitk_avx512(0, 1, sub_n, sk, parts_shifted, slice_stride,
                                                 c_shifted, ldc, row_ep_arg);
                    } else {
                        v17_reduce_splitk_avx2(0, 1, sub_n, sk, parts_shifted, slice_stride,
                                               c_shifted, ldc, row_ep_arg);
                    }
                }
            }
        }
    }
}

void omp_brgemm_splitk_sgemm_ex(int M, int N, int K,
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

    pthread_once(&g_v17_once, v17_init_once);
    if (!g_v17_ready) {
        jit_scalar_fallback_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue);
        return;
    }

    int requested = sgemm_team_size();
    if (requested < 1) {
        requested = 1;
    }
    if (requested > JIT_MT_MAX_THREADS) {
        fprintf(stderr, "omp_brgemm_splitk: team size %d exceeds %d\n",
                requested, JIT_MT_MAX_THREADS);
        abort();
    }

    bool default_epi = sgemm_epilogue_is_default(epilogue);
    size_t mt_sup = (size_t)(g_v17_plan.mt_sup_max_n > 0 ? g_v17_plan.mt_sup_max_n : 0);
    if (default_epi &&
        M <= g_v17_plan.sup_max_n && N <= g_v17_plan.sup_max_n && K <= g_v17_plan.sup_max_n &&
        (requested <= 1 || (mt_sup > 0u && (size_t)M * (size_t)N * (size_t)K <= mt_sup * mt_sup * mt_sup))) {
        size_t way_floats = (g_v17_plan.hw.l1d_bytes / (size_t)g_v17_plan.hw.l1d_ways) / sizeof(float);
        if (way_floats == 0u || (size_t)lda < way_floats || ((size_t)lda % way_floats) != 0u) {
            jit_mt_run_sup_1t(&g_v17_uk, g_v17_plan.kc, M, N, K, A, lda, B, ldb, C, ldc);
            return;
        }
    }

    const int mr = g_v17_plan.mr;
    const int nr = g_v17_plan.nr;
    const int kc_base = g_v17_plan.kc;

    /* 1. Wide-N skinny-M (M <= 3*sup_mr, ceil(N/nr) >= 2*T): barrier-free SUP direct (unless Split-K forced). */
    if (g_v17_force_splitk <= 1 && jit_mt_can_col_sup(&g_v17_uk, M, N, requested, epilogue)) {
        int total_panels = sgemm_ceil_div_pos(N, nr);
        int ckc = jit_mt_choose_col_sup_kc(g_v17_uk.sup_mr, M, g_v17_col_sup_kc);
        #pragma omp parallel num_threads(requested)
        {
            int nt = omp_get_num_threads();
            int tid = omp_get_thread_num();
            int p_lo = (int)(((size_t)total_panels * (size_t)tid) / (size_t)nt);
            int p_hi = (int)(((size_t)total_panels * (size_t)(tid + 1)) / (size_t)nt);
            jit_mt_run_col_sup_panel(&g_v17_uk, M, N, K, A, lda, B, ldb, C, ldc,
                                     p_lo, p_hi, ckc, epilogue);
        }
        return;
    }

    /* 2. Adaptive Split-K BRGEMM trigger (or explicit SGEMM_SPLITK_FACTOR override). */
    size_t tiles_m = (size_t)sgemm_ceil_div_pos(M, mr);
    size_t tiles_n = (size_t)sgemm_ceil_div_pos(N, nr);
    size_t tiles_mn = tiles_m * tiles_n;
    size_t mn_elems = (size_t)M * (size_t)N;
    int k_chunks = sgemm_ceil_div_pos(K, kc_base);
    bool skinny_starved_m = (tiles_m < (size_t)requested && k_chunks >= 4 && mn_elems <= 65536u);
    bool want_splitk = (g_v17_force_splitk >= 2)
        ? (requested > 1 && k_chunks >= 2)
        : (g_v17_force_splitk == 0 && requested > 1 && k_chunks >= 2 &&
           (tiles_mn < (size_t)(2 * requested) || skinny_starved_m));
    if (want_splitk) {
        size_t slice_stride = (mn_elems + 15u) & ~(size_t)15u;
        int max_mem_sk = (slice_stride > 0u)
            ? (int)((16u * 1024u * 1024u / sizeof(float)) / slice_stride)
            : V17_MAX_SPLITK;
        if (max_mem_sk >= 2) {
            int target_sk;
            if (g_v17_force_splitk >= 2) {
                target_sk = g_v17_force_splitk;
            } else if (tiles_mn < (size_t)(2 * requested)) {
                target_sk = (2 * requested + (int)tiles_mn - 1) / jit_max_int(1, (int)tiles_mn);
            } else {
                target_sk = jit_min_int(4, jit_max_int(2, k_chunks / 2));
            }
            int sk = jit_min_int(k_chunks, jit_min_int(requested,
                     jit_min_int(V17_MAX_SPLITK, jit_max_int(2, target_sk))));
            sk = jit_min_int(sk, max_mem_sk);
            if (sk >= 2) {
                v17_run_splitk(M, N, K, A, lda, B, ldb, C, ldc, epilogue, requested, sk);
                return;
            }
        }
    }

    /* 3. General 2D matrices: reuse v16's barrier-free 2-slot ring work-stealing runtime. */
    struct jit_ws_sync_arena *ws = jit_ws_get_sync_arena(g_v17_sync_key, "omp_brgemm_splitk");
    jit_mt_run_worksteal_2d(&g_v17_plan, &g_v17_uk, ws, requested, false,
                            M, N, K, A, lda, B, ldb, C, ldc, default_epi, epilogue);
}

void omp_brgemm_splitk_sgemm(int N, const float *restrict A, const float *restrict B,
                             float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }
    omp_brgemm_splitk_sgemm_ex(N, N, N, A, N, B, N, C, N, NULL);
}
