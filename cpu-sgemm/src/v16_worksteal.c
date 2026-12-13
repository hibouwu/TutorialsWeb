/*
 * Step v16 (registered as "omp_worksteal", plus extended entry omp_worksteal_sgemm_ex):
 *   Replaces v15's two synchronous per-CCD barriers per (jc, pc) step with a barrier-free
 *   lock-free multi-CCD dynamic runtime (shared implementation in src/jit_mt_common.h):
 *     1. Dual-slot ring B_c[2] (TEAM_B & TEAM_B_ALT) per CCD + per-step active task counters,
 *        eliminating the COMPUTE -> NEXT_PC WAR barrier across adjacent K-chunks;
 *     2. Cache-line-isolated tri-state epoch atomic on-demand B micro-panel packing
 *        (UNPACKED <= 2*s -> PACKING 2*s+1 -> READY 2*s+2) with non-blocking two-pass
 *        lookahead, eliminating the PACK_B -> COMPUTE RAW barrier;
 *     3. Per-CCD row-block-first atomic work queues (pack_a executed once per ic) with
 *        per-tile C happens-before ordering across K-steps and cross-CCD tail work stealing
 *        reading partner CCD's READY B_c panels under asymmetric affinity or OS jitter.
 */
#define _GNU_SOURCE
#include "jit_mt_common.h"

char sgemm_v16_params[160] = "jit-ws-auto";

static pthread_once_t g_v16_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_v16_sync_key;
static struct jit_solved_plan g_v16_plan;
static struct jit_ukernel_set g_v16_uk;
static int g_v16_ready = 0;

static void v16_init_once(void) {
    if (pthread_key_create(&g_v16_sync_key, jit_ws_free_sync_arena) != 0) {
        abort();
    }
    if (jit_solve_mt_base(&g_v16_plan) != 0) {
        snprintf(sgemm_v16_params, sizeof(sgemm_v16_params), "jit-ws-fallback-scalar");
        return;
    }
    if (jit_compile_ukernel_set(&g_v16_uk, g_v16_plan.isa, g_v16_plan.mr, g_v16_plan.nr,
                                g_v16_plan.sup_mr, g_v16_plan.pfa_lines, g_v16_plan.pfb_lines) != 0) {
        snprintf(sgemm_v16_params, sizeof(sgemm_v16_params), "jit-ws-fallback-scalar");
        return;
    }
    snprintf(sgemm_v16_params, sizeof(sgemm_v16_params), "%s ws=2slot", g_v16_plan.params_str);
    g_v16_ready = 1;
}

void sgemm_v16_ensure_init(void) {
    pthread_once(&g_v16_once, v16_init_once);
}

void omp_worksteal_sgemm_ex(int M, int N, int K,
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

    pthread_once(&g_v16_once, v16_init_once);
    if (!g_v16_ready) {
        jit_scalar_fallback_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue);
        return;
    }

    int requested = sgemm_team_size();
    if (requested < 1) {
        requested = 1;
    }

    bool default_epi = sgemm_epilogue_is_default(epilogue);
    size_t mt_sup = (size_t)(g_v16_plan.mt_sup_max_n > 0 ? g_v16_plan.mt_sup_max_n : 0);
    if (default_epi &&
        M <= g_v16_plan.sup_max_n && N <= g_v16_plan.sup_max_n && K <= g_v16_plan.sup_max_n &&
        (requested <= 1 || (mt_sup > 0u && (size_t)M * (size_t)N * (size_t)K <= mt_sup * mt_sup * mt_sup))) {
        size_t way_floats = (g_v16_plan.hw.l1d_bytes / (size_t)g_v16_plan.hw.l1d_ways) / sizeof(float);
        if (way_floats == 0u || (size_t)lda < way_floats || ((size_t)lda % way_floats) != 0u) {
            jit_mt_run_sup_1t(&g_v16_uk, g_v16_plan.kc, M, N, K, A, lda, B, ldb, C, ldc);
            return;
        }
    }
    if (requested > JIT_MT_MAX_THREADS) {
        fprintf(stderr, "omp_worksteal: team size %d exceeds %d\n", requested, JIT_MT_MAX_THREADS);
        abort();
    }

    struct jit_ws_sync_arena *ws = jit_ws_get_sync_arena(g_v16_sync_key, "omp_worksteal");
    jit_mt_run_worksteal_2d(&g_v16_plan, &g_v16_uk, ws, requested, false,
                            M, N, K, A, lda, B, ldb, C, ldc, default_epi, epilogue);
}

void omp_worksteal_sgemm(int N, const float *restrict A, const float *restrict B,
                         float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }
    omp_worksteal_sgemm_ex(N, N, N, A, N, B, N, C, N, NULL);
}
