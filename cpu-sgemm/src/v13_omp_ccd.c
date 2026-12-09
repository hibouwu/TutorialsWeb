/*
 * Step v13 (registered as "omp_ccd"):
 *   Single change from v12: hierarchical CCD-local B_c sharing with lock-free per-CCD
 *   two-phase barriers. Column domain [0, N) is partitioned by NR-aligned micro-panels across
 *   active L3 cache domains (CCDs) in proportion to each CCD's active threads; within each
 *   CCD, worker threads cooperatively pack and share a CCD-local B_c buffer (allocated and
 *   first-touched by that CCD's local leader) and schedule 2D (ic, jr) compute tasks.
 *
 * Concurrency & topology invariants:
 *   - Physical L3 topology is discovered once from sysfs (/sys/.../cache/index3/id).
 *   - Each worker samples sched_getcpu() exactly once upon entering the parallel region,
 *     then passes an entry barrier to fix its CCD group and local rank for the whole call
 *     (deadlock-free even if OS scheduler migrates threads in unpinned verify runs).
 *   - When all active threads reside on a single CCD (e.g., 1T or 8T 8+0), ngroups == 1 and
 *     the entire [0, N) matrix forms one domain, reducing cleanly to v12 behavior.
 *   - Each active CCD group uses a cache-line-isolated sense-reversing atomic barrier with
 *     acq_rel / release-acquire ordering to enforce RAW (PACK_B -> COMPUTE) and WAR
 *     (COMPUTE -> NEXT PACK_B) within that CCD without cross-CCD barrier stalls.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "runtime.h"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#ifndef SGEMM_V13_MR
#define SGEMM_V13_MR 12
#endif
#define MR SGEMM_V13_MR

#ifndef SGEMM_V13_NR
#define SGEMM_V13_NR 32
#endif
#define NR SGEMM_V13_NR

#ifndef SGEMM_V13_MC
#define SGEMM_V13_MC 72
#endif
#define MC SGEMM_V13_MC

#ifndef SGEMM_V13_NC
#define SGEMM_V13_NC 512
#endif
#define NC SGEMM_V13_NC

#ifndef SGEMM_V13_KC
#define SGEMM_V13_KC 160
#endif
#define KC SGEMM_V13_KC

#ifndef SGEMM_V13_PREFETCH_A_LINES
#define SGEMM_V13_PREFETCH_A_LINES 2
#endif
#ifndef SGEMM_V13_PREFETCH_B_LINES
#define SGEMM_V13_PREFETCH_B_LINES 2
#endif
#ifndef SGEMM_V13_PACK_A_LINES
#define SGEMM_V13_PACK_A_LINES 1
#endif
#ifndef SGEMM_V13_PACK_B_ROWS
#define SGEMM_V13_PACK_B_ROWS 1
#endif
#ifndef SGEMM_V13_PREFETCH_C
#define SGEMM_V13_PREFETCH_C 0
#endif
#ifndef SGEMM_V13_SCHEDULE_FENCE
#define SGEMM_V13_SCHEDULE_FENCE 1
#endif

#define LANES 16
#define GROUPS (NR / LANES)

_Static_assert(MC > 0 && MC <= SGEMM_MAX_N && NC > 0 && NC <= SGEMM_MAX_N &&
               KC > 0 && KC <= SGEMM_MAX_N, "invalid macro block size");
_Static_assert(MR > 0 && MR <= 32 && (NR == LANES || NR == 2 * LANES),
               "unsupported AVX-512 register tile");
_Static_assert(SGEMM_V13_PREFETCH_A_LINES >= 0 && SGEMM_V13_PREFETCH_B_LINES >= 0 &&
               SGEMM_V13_PREFETCH_A_LINES <= PREFETCH_PADDING / CACHE_LINE &&
               SGEMM_V13_PREFETCH_B_LINES <= PREFETCH_PADDING / CACHE_LINE,
               "prefetch exceeds 256B workspace padding");
_Static_assert(SGEMM_V13_PACK_A_LINES >= 0 && SGEMM_V13_PACK_B_ROWS >= 0,
               "invalid packing prefetch distance");

/* The values above, for the `params` column of the logs (registry.c). */
const char sgemm_v13_params[] = SGEMM_BLOCK_STR(MR, NR, MC, NC, KC)
    SGEMM_PF_STR(SGEMM_V13_PREFETCH_A_LINES, SGEMM_V13_PREFETCH_B_LINES,
                 SGEMM_V13_PACK_A_LINES, SGEMM_V13_PACK_B_ROWS, SGEMM_V13_PREFETCH_C)
    SGEMM_FENCE_STR(SGEMM_V13_SCHEDULE_FENCE);

enum {
    V13_MAX_CPUS = 256,
    V13_MAX_THREADS = 256,
    V13_MAX_DOMAINS = 8
};

#ifdef SGEMM_ENABLE_V13_ASM_CTRL
_Static_assert(MR == 12 && NR == 32, "SGEMM_ENABLE_V13_ASM_CTRL requires 12x32 tile");
void sgemm_asm_12x32(int depth, const float *a, const float *b, float *c,
                     size_t row_bytes, int first_k);
#endif

struct ccd_group_state {
    _Alignas(CACHE_LINE) atomic_int count;
    atomic_int sense;
    float *b_buf;
    int size;
};

_Static_assert(sizeof(struct ccd_group_state) % CACHE_LINE == 0,
               "ccd_group_state must stay cache-line isolated");

static pthread_once_t l3_once = PTHREAD_ONCE_INIT;
static int cpu_l3_domain[V13_MAX_CPUS];

/* Discover L3 cache (CCD) membership from sysfs once per process; fallback is domain 0. */
static void init_l3_topology(void) {
    int seen_ids[V13_MAX_CPUS];
    int n_seen = 0;
    int any_read = 0;

    for (int cpu = 0; cpu < V13_MAX_CPUS; ++cpu) {
        cpu_l3_domain[cpu] = 0;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/id", cpu);
        FILE *fp = fopen(path, "r");
        if (!fp) {
            continue;
        }
        int raw_id = -1;
        if (fscanf(fp, "%d", &raw_id) == 1 && raw_id >= 0) {
            any_read = 1;
            int mapped = -1;
            for (int k = 0; k < n_seen; ++k) {
                if (seen_ids[k] == raw_id) {
                    mapped = k;
                    break;
                }
            }
            if (mapped < 0 && n_seen < V13_MAX_CPUS) {
                mapped = n_seen;
                seen_ids[n_seen++] = raw_id;
            }
            if (mapped >= 0) {
                cpu_l3_domain[cpu] = mapped % V13_MAX_DOMAINS;
            }
        }
        fclose(fp);
    }
    if (!any_read) {
        fprintf(stderr, "warning: omp_ccd could not read sysfs L3 topology; falling back to single domain\n");
    }
}

static inline int current_l3_domain(void) {
    pthread_once(&l3_once, init_l3_topology);
    int cpu = sched_getcpu();
    if (cpu < 0 || cpu >= V13_MAX_CPUS) {
        return 0;
    }
    return cpu_l3_domain[cpu];
}

/* Sense-reversing intra-CCD atomic barrier with acq_rel / release-acquire ordering. */
static inline void ccd_barrier(struct ccd_group_state *grp, int *local_sense) {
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
            _mm_pause();
        }
    }
}

static inline int min_int(int a, int b) {
    return a < b ? a : b;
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
                if (SGEMM_V13_PACK_A_LINES > 0 &&
                    p % 16 == 0 &&
                    SGEMM_V13_PACK_A_LINES <= (depth - 1 - p) / 16) {
                    const float *pf = row + p + (size_t)16 * SGEMM_V13_PACK_A_LINES;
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
        if (SGEMM_V13_PACK_B_ROWS > 0 && SGEMM_V13_PACK_B_ROWS < depth - p) {
            const float *pf = b + ((size_t)p + SGEMM_V13_PACK_B_ROWS) * (size_t)lda;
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
#if SGEMM_V13_SCHEDULE_FENCE && GROUPS == 2
        __asm__ volatile ("" : "+v"(acc[r][0]), "+v"(acc[r][1]) : : "memory");
#endif
    }
}

static __attribute__((noinline)) void microkernel(int depth, const float *a, const float *b,
                                                  float *c, int ldc, int rows, int cols,
                                                  int first_k) {
    if (SGEMM_V13_PREFETCH_C) {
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
        prefetch_group(a, p, MR, SGEMM_V13_PREFETCH_A_LINES);
        prefetch_group(b, p, NR, SGEMM_V13_PREFETCH_B_LINES);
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

static inline void compute_macro_tile(int ldc, int rows, int cols, int depth, int first_k,
                                      const float *a, const float *b, float *c,
                                      int ic_idx, int jr_idx, bool use_asm) {
    (void)use_asm;
    size_t a_step = panel_stride(depth, MR);
    size_t b_step = panel_stride(depth, NR);
    int jr = jr_idx * NR;
    int tile_cols = min_int(NR, cols - jr);
    const float *b_panel = b + (size_t)jr_idx * b_step;
    int ic = ic_idx * MC;
    (void)ic;

    for (int ir = 0; ir < rows; ir += MR) {
        int tile_rows = min_int(MR, rows - ir);
        const float *a_panel = a + (size_t)(ir / MR) * a_step;
        float *c_tile = c + (size_t)ir * (size_t)ldc + jr;

#ifdef SGEMM_ENABLE_V13_ASM_CTRL
        if (use_asm && MR == 12 && NR == 32 && tile_rows == 12 && tile_cols == 32) {
            if (SGEMM_V13_PREFETCH_C) {
                for (int r = 0; r < tile_rows; ++r) {
                    for (int col = 0; col < tile_cols; col += 16) {
                        _mm_prefetch((const char *)(c_tile + (size_t)r * (size_t)ldc + col),
                                     _MM_HINT_T0);
                    }
                }
            }
            sgemm_asm_12x32(depth, a_panel, b_panel, c_tile,
                            (size_t)ldc * sizeof(float), first_k);
            continue;
        }
#endif
        microkernel(depth, a_panel, b_panel, c_tile, ldc, tile_rows, tile_cols, first_k);
    }
}

static inline void omp_ccd_run(int N, const float *restrict A, const float *restrict B,
                               float *restrict C, bool use_asm) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }

    int requested = sgemm_team_size();
    if (requested < 1) {
        requested = 1;
    }
    if (requested > V13_MAX_THREADS) {
        fprintf(stderr, "omp_ccd: team size %d exceeds V13_MAX_THREADS (%d)\n",
                requested, V13_MAX_THREADS);
        abort();
    }

    int depth_max = min_int(N, KC);
    int rows_max = min_int(N, MC);
    size_t a_panels = ((size_t)rows_max + MR - 1) / MR;
    size_t a_floats = a_panels * panel_stride(depth_max, MR);
    int total_panels = (N + NR - 1) / NR;

    int raw_dom[V13_MAX_THREADS];
    struct ccd_group_state groups[V13_MAX_DOMAINS];
    for (int g = 0; g < V13_MAX_DOMAINS; ++g) {
        atomic_init(&groups[g].count, 0);
        atomic_init(&groups[g].sense, 0);
        groups[g].b_buf = NULL;
        groups[g].size = 0;
    }

    #pragma omp parallel num_threads(requested)
    {
        int nthreads = omp_get_num_threads();
        int tid = omp_get_thread_num();
        if (nthreads > V13_MAX_THREADS) {
            abort();
        }

        /* Sample physical L3 domain exactly once at region entry to prevent migration deadlocks. */
        raw_dom[tid] = current_l3_domain();
        #pragma omp barrier

        /* Deterministically map active domains to compact groups g = 0 .. ngroups - 1. */
        int active_dom_to_grp[V13_MAX_DOMAINS];
        int grp_size[V13_MAX_DOMAINS];
        int cum_threads[V13_MAX_DOMAINS + 1];
        for (int d = 0; d < V13_MAX_DOMAINS; ++d) {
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

        int p_begin = (int)(((size_t)total_panels * (size_t)cum_threads[my_grp]) / (size_t)nthreads);
        int p_end = (int)(((size_t)total_panels * (size_t)cum_threads[my_grp + 1]) / (size_t)nthreads);
        int col_begin = min_int(N, p_begin * NR);
        int col_end = min_int(N, p_end * NR);
        int dom_cols = col_end - col_begin;

        /* Each CCD leader allocates and first-touches its own CCD-local B_c buffer. */
        if (local_tid == 0) {
            groups[my_grp].size = grp_size[my_grp];
            atomic_store_explicit(&groups[my_grp].count, grp_size[my_grp], memory_order_relaxed);
            atomic_store_explicit(&groups[my_grp].sense, 0, memory_order_relaxed);
            if (dom_cols > 0) {
                int cols_max_ccd = min_int(dom_cols, NC);
                size_t b_panels = ((size_t)cols_max_ccd + NR - 1) / NR;
                size_t b_floats = b_panels * panel_stride(depth_max, NR);
                groups[my_grp].b_buf = sgemm_workspace(TEAM_B, b_floats);
            }
        }
        #pragma omp barrier

        if (dom_cols > 0) {
            float *a = sgemm_workspace(PRIVATE_A, a_floats);
            float *my_b = groups[my_grp].b_buf;
            struct ccd_group_state *grp = &groups[my_grp];
            int my_grp_size = grp_size[my_grp];
            int local_sense = 0;
            int num_ic = (N + MC - 1) / MC;

            for (int jc_off = 0; jc_off < dom_cols; jc_off += NC) {
                int jc = col_begin + jc_off;
                int cols = min_int(dom_cols - jc_off, NC);
                int num_jr = (cols + NR - 1) / NR;
                int jr_lo = (int)(((size_t)num_jr * (size_t)local_tid) / (size_t)my_grp_size);
                int jr_hi = (int)(((size_t)num_jr * (size_t)(local_tid + 1)) / (size_t)my_grp_size);
                size_t total_tasks = (size_t)num_ic * (size_t)num_jr;
                size_t task_lo = (total_tasks * (size_t)local_tid) / (size_t)my_grp_size;
                size_t task_hi = (total_tasks * (size_t)(local_tid + 1)) / (size_t)my_grp_size;

                for (int pc = 0; pc < N; pc += KC) {
                    int depth = min_int(N - pc, KC);
                    size_t b_step = panel_stride(depth, NR);
                    const float *b_src = B + (size_t)pc * (size_t)N + jc;

                    for (int jp = jr_lo; jp < jr_hi; ++jp) {
                        int jr = jp * NR;
                        int panel_cols = min_int(NR, cols - jr);
                        float *b_dst = my_b + (size_t)jp * b_step;
                        pack_b_panel(N, panel_cols, depth, b_src + jr, b_dst);
                    }
                    ccd_barrier(grp, &local_sense);

                    int packed_ic = -1;
                    for (size_t task = task_lo; task < task_hi; ++task) {
                        int ic_idx = (int)(task / (size_t)num_jr);
                        int jr_idx = (int)(task % (size_t)num_jr);
                        int ic = ic_idx * MC;
                        int rows = min_int(N - ic, MC);
                        if (packed_ic != ic) {
                            const float *a_src = A + (size_t)ic * (size_t)N + pc;
                            pack_a(N, rows, depth, a_src, a);
                            packed_ic = ic;
                        }
                        float *c_dst = C + (size_t)ic * (size_t)N + jc;
                        compute_macro_tile(N, rows, cols, depth, pc == 0,
                                           a, my_b, c_dst, ic_idx, jr_idx, use_asm);
                    }
                    ccd_barrier(grp, &local_sense);
                }
            }
        }
    }
}

void omp_ccd_sgemm(int N, const float *restrict A, const float *restrict B, float *restrict C) {
    omp_ccd_run(N, A, B, C, false);
}

#ifdef SGEMM_ENABLE_V13_ASM_CTRL
void omp_ccd_asm_sgemm(int N, const float *restrict A, const float *restrict B, float *restrict C) {
    omp_ccd_run(N, A, B, C, true);
}
#endif
