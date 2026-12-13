/*
 * Step v15 (registered as "omp_jit_ccd", plus extended entry omp_jit_ccd_sgemm_ex):
 *   Upgrades static compile-time v13 ("omp_ccd") to runtime topology + JIT:
 *     1. Zero-malloc physical core / SMT / L3 (CCD) topology introspection (src/jit_solver.c);
 *     2. Dynamic (M, N, K, T, G) analytical multi-core blocking (adaptive MC in {1,2,4}*MR,
 *        moderate MR <= 8 avoiding 24-ZMM scheduler stalls, per-CCD L3-scaled NC & KC=256);
 *     3. Pure-C11 W^X VEX/EVEX JIT microkernels (exact row-tails, single-mask col-tails,
 *        in-register Epilogue fusion, and 1T unpacked SUP small-matrix guard);
 *     4. Fine-grained cross-CCD boundary panel row-splitting when total_panels % ngroups != 0
 *        (eliminating v13's 16:17 panel quantization imbalance at N=1025).
 */
#define _GNU_SOURCE
#include "jit_mt_common.h"
#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

char sgemm_v15_params[128] = "jit-mt-auto";

static pthread_once_t g_v15_once = PTHREAD_ONCE_INIT;
static struct jit_solved_plan g_v15_plan;
static struct jit_ukernel_set g_v15_uk;
static int g_v15_ready = 0;

static void v15_init_once(void) {
    if (jit_solve_mt_base(&g_v15_plan) != 0) {
        snprintf(sgemm_v15_params, sizeof(sgemm_v15_params), "jit-mt-fallback-scalar");
        return;
    }
#ifdef SGEMM_V15_MR
    g_v15_plan.mr = SGEMM_V15_MR;
#endif
#ifdef SGEMM_V15_NR
    g_v15_plan.nr = SGEMM_V15_NR;
#endif
#ifdef SGEMM_V15_KC
    g_v15_plan.kc = SGEMM_V15_KC;
#endif
#ifdef SGEMM_V15_NC
    g_v15_plan.nc = SGEMM_V15_NC;
#endif
    int check_mc =
#ifdef SGEMM_V15_MC
        SGEMM_V15_MC;
#else
        2 * g_v15_plan.mr;
#endif
    if (g_v15_plan.mr <= 0 || g_v15_plan.nr <= 0 || g_v15_plan.kc <= 0 ||
        g_v15_plan.nc <= 0 || check_mc <= 0) {
        snprintf(sgemm_v15_params, sizeof(sgemm_v15_params), "jit-mt-fallback-scalar");
        return;
    }
    if (jit_compile_ukernel_set(&g_v15_uk, g_v15_plan.isa, g_v15_plan.mr, g_v15_plan.nr,
                                g_v15_plan.sup_mr, g_v15_plan.pfa_lines, g_v15_plan.pfb_lines) != 0) {
        snprintf(sgemm_v15_params, sizeof(sgemm_v15_params), "jit-mt-fallback-scalar");
        return;
    }
#if defined(SGEMM_V15_MR) || defined(SGEMM_V15_MC) || defined(SGEMM_V15_NC) || defined(SGEMM_V15_KC)
    int disp_mc =
#ifdef SGEMM_V15_MC
        SGEMM_V15_MC;
#else
        2 * g_v15_plan.mr;
#endif
    snprintf(sgemm_v15_params, sizeof(sgemm_v15_params), "%s %dx%d/%dx%dx%d",
             (g_v15_plan.isa == JIT_ISA_AVX512) ? "jit-avx512-probe" : "jit-avx2-probe",
             g_v15_plan.mr, g_v15_plan.nr, disp_mc, g_v15_plan.nc, g_v15_plan.kc);
#else
    snprintf(sgemm_v15_params, sizeof(sgemm_v15_params), "%s", g_v15_plan.params_str);
#endif
    g_v15_ready = 1;
}

void sgemm_v15_ensure_init(void) {
    pthread_once(&g_v15_once, v15_init_once);
}

struct v15_ccd_group {
    _Alignas(CACHE_LINE) atomic_int count;
    atomic_int sense;
    float *b_buf;
    int size;
};

_Static_assert(sizeof(struct v15_ccd_group) % CACHE_LINE == 0,
               "v15_ccd_group must stay cache-line isolated");

static inline void v15_ccd_barrier(struct v15_ccd_group *grp, int *local_sense) {
    if (grp->size <= 1) {
        return;
    }
    int next_sense = !(*local_sense);
    *local_sense = next_sense;
    if (atomic_fetch_sub_explicit(&grp->count, 1, memory_order_acq_rel) == 1) {
        atomic_store_explicit(&grp->count, grp->size, memory_order_relaxed);
        atomic_store_explicit(&grp->sense, next_sense, memory_order_release);
    } else {
        while (atomic_load_explicit(&grp->sense, memory_order_acquire) != next_sense) {
            jit_cpu_pause();
        }
    }
}

void omp_jit_ccd_sgemm_ex(int M, int N, int K,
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

    pthread_once(&g_v15_once, v15_init_once);
    if (!g_v15_ready) {
        jit_scalar_fallback_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue);
        return;
    }

    int requested = sgemm_team_size();
    if (requested < 1) {
        requested = 1;
    }
    if (requested > JIT_MT_MAX_THREADS) {
        fprintf(stderr, "omp_jit_ccd: team size %d exceeds %d\n", requested, JIT_MT_MAX_THREADS);
        abort();
    }

    bool default_epi = sgemm_epilogue_is_default(epilogue);

    /*
     * Small-matrix thread-downscaling SUP guard: when single-threaded (<= sup_max_n) or when
     * total work M*N*K <= 64^3 cannot amortize multi-core team wakeup/barriers, execute directly
     * on the calling thread (fixing v10-v13's 51 GFLOPS regression at N=64, 16T while keeping
     * N=128 on all 16 cores).
     */
    size_t mt_sup = (size_t)(g_v15_plan.mt_sup_max_n > 0 ? g_v15_plan.mt_sup_max_n : 0);
    if (default_epi &&
        M <= g_v15_plan.sup_max_n && N <= g_v15_plan.sup_max_n && K <= g_v15_plan.sup_max_n &&
        (requested <= 1 || (mt_sup > 0u && (size_t)M * (size_t)N * (size_t)K <= mt_sup * mt_sup * mt_sup))) {
        size_t way_floats = (g_v15_plan.hw.l1d_bytes / (size_t)g_v15_plan.hw.l1d_ways) / sizeof(float);
        if (way_floats == 0u || (size_t)lda < way_floats || ((size_t)lda % way_floats) != 0u) {
            jit_mt_run_sup_1t(&g_v15_uk, g_v15_plan.kc, M, N, K, A, lda, B, ldb, C, ldc);
            return;
        }
    }

    const int mr = g_v15_plan.mr;
    const int nr = g_v15_plan.nr;
    int kc_init = g_v15_plan.kc;
#ifdef SGEMM_V15_KC
    kc_init = SGEMM_V15_KC;
#endif
    const bool use_c_acc = (epilogue && epilogue->beta != 0.0f && K > kc_init);
    float *c_acc = use_c_acc ? sgemm_workspace(SPLITK_C, (size_t)M * (size_t)N) : NULL;

    int raw_dom[JIT_MT_MAX_THREADS];
    struct v15_ccd_group groups[JIT_MAX_DOMAINS];
    for (int g = 0; g < JIT_MAX_DOMAINS; ++g) {
        atomic_init(&groups[g].count, 0);
        atomic_init(&groups[g].sense, 0);
        groups[g].b_buf = NULL;
        groups[g].size = 0;
    }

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
        jit_choose_mt_blocking(&g_v15_plan, M, N, K, nthreads, ngroups, &mc, &nc, &kc);
#ifdef SGEMM_V15_MC
        mc = SGEMM_V15_MC;
#endif
#ifdef SGEMM_V15_NC
        nc = SGEMM_V15_NC;
#endif
#ifdef SGEMM_V15_KC
        kc = SGEMM_V15_KC;
#endif

        struct ccd_panel_slice my_slice;
        jit_partition_ccd_panels(M, N, mc, mr, nr, cum_threads, nthreads, my_grp, &my_slice);

        int depth_max = jit_min_int(K, kc);
        int rows_max = jit_min_int(M, mc);
        size_t a_panels = ((size_t)rows_max + (size_t)mr - 1u) / (size_t)mr;
        size_t a_floats = a_panels * jit_panel_stride(depth_max, mr);
        int nc_panels = jit_max_int(1, nc / nr);

        if (local_tid == 0) {
            groups[my_grp].size = grp_size[my_grp];
            atomic_store_explicit(&groups[my_grp].count, grp_size[my_grp], memory_order_relaxed);
            atomic_store_explicit(&groups[my_grp].sense, 0, memory_order_relaxed);
            if (my_slice.num_panels > 0) {
                int max_chunk_p = jit_min_int(my_slice.num_panels, nc_panels);
                size_t b_floats = (size_t)max_chunk_p * jit_panel_stride(depth_max, nr);
                groups[my_grp].b_buf = sgemm_workspace(TEAM_B, b_floats);
            }
        }
        #pragma omp barrier

        if (my_slice.num_panels > 0) {
            float *a_buf = sgemm_workspace(PRIVATE_A, a_floats);
            float *my_b = groups[my_grp].b_buf;
            struct v15_ccd_group *grp = &groups[my_grp];
            int my_grp_size = grp_size[my_grp];
            int local_sense = 0;
            int num_ic = sgemm_ceil_div_pos(M, mc);
            int num_pc = sgemm_ceil_div_pos(K, kc);
            bool local_c_acc = (use_c_acc && num_pc > 1);
            float *dst_C = local_c_acc ? c_acc : C;
            int dst_ldc = local_c_acc ? N : ldc;
            bool dst_def = local_c_acc ? true : default_epi;
            const struct sgemm_epilogue *dst_ep = local_c_acc ? NULL : epilogue;
            int num_lp_chunks = sgemm_ceil_div_pos(my_slice.num_panels, nc_panels);

            for (int lpc = 0; lpc < num_lp_chunks; ++lpc) {
                int lp_off = lpc * nc_panels;
                int num_jr = jit_min_int(nc_panels, my_slice.num_panels - lp_off);
                int jr_lo = (int)(((size_t)num_jr * (size_t)local_tid) / (size_t)my_grp_size);
                int jr_hi = (int)(((size_t)num_jr * (size_t)(local_tid + 1)) / (size_t)my_grp_size);

                /*
                 * Row-major task decomposition: when num_ic >= 2 * my_grp_size, partition row-blocks
                 * directly across threads so each thread packs each A_c panel once and sweeps all
                 * num_jr local B panels; only fold (ic, jr) 2D tasks when num_ic < 2 * my_grp_size.
                 */
                bool row_only_sched = (num_ic >= 2 * my_grp_size);
                int ic_lo = 0, ic_hi = 0;
                size_t task_lo = 0, task_hi = 0;
                if (row_only_sched) {
                    ic_lo = (int)(((size_t)num_ic * (size_t)local_tid) / (size_t)my_grp_size);
                    ic_hi = (int)(((size_t)num_ic * (size_t)(local_tid + 1)) / (size_t)my_grp_size);
                } else {
                    size_t total_tasks = (size_t)num_ic * (size_t)num_jr;
                    task_lo = (total_tasks * (size_t)local_tid) / (size_t)my_grp_size;
                    task_hi = (total_tasks * (size_t)(local_tid + 1)) / (size_t)my_grp_size;
                }

                for (int pc_idx = 0; pc_idx < num_pc; ++pc_idx) {
                    int pc = pc_idx * kc;
                    int depth = jit_min_int(K - pc, kc);
                    bool first_p = (pc_idx == 0);
                    bool last_p = (pc_idx + 1 == num_pc);
                    size_t b_step = jit_panel_stride(depth, nr);

                    for (int jp = jr_lo; jp < jr_hi; ++jp) {
                        int gp = my_slice.p_first + lp_off + jp;
                        int col_base = gp * nr;
                        int panel_cols = jit_min_int(nr, N - col_base);
                        const float *b_src = B + (size_t)pc * (size_t)ldb + col_base;
                        float *b_dst = my_b + (size_t)jp * b_step;
                        jit_pack_b_panel_avx2(ldb, panel_cols, depth, nr, b_src, b_dst);
                    }
                    v15_ccd_barrier(grp, &local_sense);

                    if (row_only_sched) {
                        for (int ic_idx = ic_lo; ic_idx < ic_hi; ++ic_idx) {
                            int ic = ic_idx * mc;
                            int rows = jit_min_int(M - ic, mc);
                            jit_pack_a_exact(lda, rows, depth, mr,
                                             A + (size_t)ic * (size_t)lda + pc, a_buf);
                            for (int jp = 0; jp < num_jr; ++jp) {
                                int lp = lp_off + jp;
                                int p_rlo = 0, p_rhi = M;
                                jit_slice_panel_rows(&my_slice, lp, &p_rlo, &p_rhi);
                                int ir_lo = jit_max_int(ic, p_rlo) - ic;
                                int ir_hi = jit_min_int(ic + rows, p_rhi) - ic;
                                if (ir_lo >= ir_hi) {
                                    continue;
                                }
                                int gp = my_slice.p_first + lp;
                                int col_base = gp * nr;
                                int tile_cols = jit_min_int(nr, N - col_base);
                                const float *b_panel = my_b + (size_t)jp * b_step;
                                jit_mt_compute_panel(&g_v15_uk, dst_ldc, ir_lo, ir_hi, tile_cols,
                                                     depth, first_p, last_p, ic, col_base,
                                                     a_buf, b_panel, dst_C, dst_def, dst_ep);
                            }
                        }
                    } else {
                        int packed_ic = -1;
                        for (size_t task = task_lo; task < task_hi; ++task) {
                            int ic_idx = (int)(task / (size_t)num_jr);
                            int jp = (int)(task % (size_t)num_jr);
                            int ic = ic_idx * mc;
                            int rows = jit_min_int(M - ic, mc);
                            int lp = lp_off + jp;
                            int p_rlo = 0, p_rhi = M;
                            jit_slice_panel_rows(&my_slice, lp, &p_rlo, &p_rhi);
                            int ir_lo = jit_max_int(ic, p_rlo) - ic;
                            int ir_hi = jit_min_int(ic + rows, p_rhi) - ic;
                            if (ir_lo >= ir_hi) {
                                continue;
                            }
                            if (packed_ic != ic) {
                                jit_pack_a_exact(lda, rows, depth, mr,
                                                 A + (size_t)ic * (size_t)lda + pc, a_buf);
                                packed_ic = ic;
                            }
                            int gp = my_slice.p_first + lp;
                            int col_base = gp * nr;
                            int tile_cols = jit_min_int(nr, N - col_base);
                            const float *b_panel = my_b + (size_t)jp * b_step;
                            jit_mt_compute_panel(&g_v15_uk, dst_ldc, ir_lo, ir_hi, tile_cols,
                                                 depth, first_p, last_p, ic, col_base,
                                                 a_buf, b_panel, dst_C, dst_def, dst_ep);
                        }
                    }
                    v15_ccd_barrier(grp, &local_sense);
                }
            }
        }
        if (use_c_acc) {
            #pragma omp barrier
            jit_mt_apply_c_acc_epilogue_team(tid, nthreads, M, N, c_acc, C, ldc, epilogue);
        }
    }
}

void omp_jit_ccd_sgemm(int N, const float *restrict A, const float *restrict B,
                       float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }
    omp_jit_ccd_sgemm_ex(N, N, N, A, N, B, N, C, N, NULL);
}
