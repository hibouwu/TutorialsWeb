/*
 * Step v18 (registered as "omp_prepack_nt", plus sgemm_prepack_b / sgemm_compute_prepacked /
 * sgemm_free_packed_b and controlled ablation entry "omp_prepack_nt+nont"):
 *   Completes the modern pure-C11 SGEMM runtime with three production inference & large-matrix
 *   capabilities on top of v17:
 *     1. Persistent Pre-packed B API (`sgemm_prepack_b` / `sgemm_compute_prepacked`):
 *        packs static weights once into an anonymous mmap 64B-aligned micro-panel handle,
 *        eliminating runtime B reads, packing, and panel synchronization;
 *     2. Serpentine (Zig-Zag) outer traversal when |A|+|B|+|C| exceeds total Victim L3 capacity
 *        (64 MiB on dual-CCD Zen 4), reversing row-block sweep direction across passes to reuse
 *        warm L2/L3 victim lines at pass boundaries;
 *     3. Strictly 4-gate conditional non-temporal streaming stores (`vmovntps` + `sfence`):
 *        when |C| >= S_L3_total (overridable via SGEMM_NT_THRESHOLD_BYTES), beta == 0, full-K
 *        single-pass BRGEMM reduction (`C` never loaded into L1d), full `NR` column width, and
 *        every row address of `C` is 64B/32B vector-aligned, streams `C` directly via WC buffers
 *        to bypass DRAM Read-For-Ownership (RFO) traffic.
 */
#define _GNU_SOURCE
#include "jit_mt_common.h"
#include <errno.h>
#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

char sgemm_v18_params[256] = "jit-prepack-nt-auto";

static pthread_once_t g_v18_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_v18_sync_key;
static pthread_key_t g_v18_ws_key;
static struct jit_solved_plan g_v18_plan;
static struct jit_ukernel_set g_v18_uk;
static size_t g_v18_nt_threshold_bytes = 64u * 1024u * 1024u;
static size_t g_v18_total_l3_bytes = 64u * 1024u * 1024u;
static int g_v18_nc_nt_override = 0;
static int g_v18_force_splitk = 0; /* 0: auto, 1: force off, 2..16: force sk */
static int g_v18_col_sup_kc = 0;   /* 0: adaptive (32 if M<=sup_mr else 256), >0: SGEMM_COL_SUP_KC */
static atomic_ullong g_v18_nt_calls = 0ull;
static int g_v18_ready = 0;

enum {
    V18_MAX_K_CHUNKS = 256,
    V18_MAX_CHUNK_PANELS = 256,
    V18_MAX_TASKS_PER_DOM = 6144,
    V18_MAX_SPLITK = 16,
    V18_SPLITK_BATCH_MAX = 8
};

struct sgemm_packed_b {
    uint64_t magic;
    size_t mmap_bytes;
    int K;
    int N;
    int nr;
    int kc;
    int num_pc;
    int total_panels;
    enum jit_isa isa;
    size_t *pc_offsets; /* array[num_pc] of float offsets into `data` */
    float *data;        /* 64B-aligned packed micro-panels [pc_idx][gp] */
};

#define V18_PACKED_MAGIC 0x5347454d4d504b42ull /* "SGEMMPKB" */

struct v18_aligned_atomic {
    _Alignas(CACHE_LINE) atomic_int val;
};

struct v18_dom_runtime {
    float *b_buf[2];
    struct ccd_panel_slice slice;
    int lp_off;
    int num_jr;
    int num_ic;
    int jr_chunks;
    int num_tasks;
    struct v18_aligned_atomic cursor;
    struct v18_aligned_atomic panel_state[V18_MAX_K_CHUNKS][V18_MAX_CHUNK_PANELS];
};

struct v18_sync_arena {
    size_t mmap_bytes;
    struct v18_dom_runtime dom[JIT_MAX_DOMAINS];
};

static void v18_free_sync_arena(void *ptr) {
    if (!ptr) {
        return;
    }
    struct v18_sync_arena *ar = (struct v18_sync_arena *)ptr;
    munmap(ar, ar->mmap_bytes);
}

static inline void v18_sfence(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("sfence" ::: "memory");
#endif
}

static int v18_parse_env_int(const char *name, int lo, int hi, int *out_val) {
    const char *s = getenv(name);
    if (!s || s[0] == '\0') {
        return 0;
    }
    if (s[0] < '0' || s[0] > '9') {
        fprintf(stderr, "omp_prepack_nt: invalid %s=%s (expected integer in [%d, %d])\n",
                name, s, lo, hi);
        abort();
    }
    char *endp = NULL;
    errno = 0;
    long v = strtol(s, &endp, 10);
    if (errno != 0 || endp == s || *endp != '\0' || v < (long)lo || v > (long)hi) {
        fprintf(stderr, "omp_prepack_nt: invalid %s=%s (expected integer in [%d, %d])\n",
                name, s, lo, hi);
        abort();
    }
    *out_val = (int)v;
    return 1;
}

static void v18_init_once(void) {
    if (pthread_key_create(&g_v18_sync_key, v18_free_sync_arena) != 0) {
        abort();
    }
    if (pthread_key_create(&g_v18_ws_key, jit_ws_free_sync_arena) != 0) {
        abort();
    }
    if (jit_solve_mt_base(&g_v18_plan) != 0) {
        snprintf(sgemm_v18_params, sizeof(sgemm_v18_params), "jit-prepack-fallback-scalar");
        return;
    }
    if (jit_compile_ukernel_set(&g_v18_uk, g_v18_plan.isa, g_v18_plan.mr, g_v18_plan.nr,
                                g_v18_plan.sup_mr, g_v18_plan.pfa_lines, g_v18_plan.pfb_lines) != 0) {
        snprintf(sgemm_v18_params, sizeof(sgemm_v18_params), "jit-prepack-fallback-scalar");
        return;
    }

    const struct jit_cpu_topo *topo = jit_get_topology();
    g_v18_total_l3_bytes = g_v18_plan.hw.l3_bytes * (size_t)jit_max_int(1, topo->num_domains);
    g_v18_nt_threshold_bytes = g_v18_total_l3_bytes;

    const char *env_nt = getenv("SGEMM_NT_THRESHOLD_BYTES");
    if (env_nt && env_nt[0] != '\0') {
        if (env_nt[0] < '0' || env_nt[0] > '9') {
            fprintf(stderr, "omp_prepack_nt: invalid SGEMM_NT_THRESHOLD_BYTES=%s\n", env_nt);
            abort();
        }
        char *endp = NULL;
        errno = 0;
        unsigned long long v = strtoull(env_nt, &endp, 10);
        if (errno != 0 || endp == env_nt || *endp != '\0' || v == 0ull || v > (unsigned long long)SIZE_MAX) {
            fprintf(stderr, "omp_prepack_nt: invalid SGEMM_NT_THRESHOLD_BYTES=%s\n", env_nt);
            abort();
        }
        g_v18_nt_threshold_bytes = (size_t)v;
    }

    const char *env_ncnt = getenv("SGEMM_V18_NC_NT");
    if (env_ncnt && env_ncnt[0] != '\0') {
        if (env_ncnt[0] < '0' || env_ncnt[0] > '9') {
            fprintf(stderr, "omp_prepack_nt: invalid SGEMM_V18_NC_NT=%s (expected [32, 4096])\n", env_ncnt);
            abort();
        }
        char *endp = NULL;
        errno = 0;
        long v = strtol(env_ncnt, &endp, 10);
        if (errno != 0 || endp == env_ncnt || *endp != '\0' || v < 32 || v > 4096) {
            fprintf(stderr, "omp_prepack_nt: invalid SGEMM_V18_NC_NT=%s (expected [32, 4096])\n", env_ncnt);
            abort();
        }
        int ov_panels = jit_max_int(1, jit_min_int(V18_MAX_CHUNK_PANELS, (int)v / g_v18_plan.nr));
        g_v18_nc_nt_override = ov_panels * g_v18_plan.nr;
    }

    int has_sk = v18_parse_env_int("SGEMM_SPLITK_FACTOR", 1, V18_MAX_SPLITK, &g_v18_force_splitk);
    int has_ckc = v18_parse_env_int("SGEMM_COL_SUP_KC", 8, 1024, &g_v18_col_sup_kc);
    char sk_buf[48] = "";
    if (has_sk || has_ckc) {
        snprintf(sk_buf, sizeof(sk_buf), "(sk=%d,colkc=%d)", g_v18_force_splitk, g_v18_col_sup_kc);
    }

    char nt_buf[48];
    if (g_v18_nt_threshold_bytes >= 1024u * 1024u &&
        (g_v18_nt_threshold_bytes % (1024u * 1024u)) == 0u) {
        snprintf(nt_buf, sizeof(nt_buf), "%zuM", g_v18_nt_threshold_bytes / (1024u * 1024u));
    } else if (g_v18_nt_threshold_bytes >= 1024u &&
               (g_v18_nt_threshold_bytes % 1024u) == 0u) {
        snprintf(nt_buf, sizeof(nt_buf), "%zuK", g_v18_nt_threshold_bytes / 1024u);
    } else {
        snprintf(nt_buf, sizeof(nt_buf), "%zuB", g_v18_nt_threshold_bytes);
    }
    if (g_v18_nc_nt_override > 0) {
        snprintf(sgemm_v18_params, sizeof(sgemm_v18_params), "%s prepack+snake+nt>=%s+ncnt=%d%s",
                 g_v18_plan.params_str, nt_buf, g_v18_nc_nt_override, sk_buf);
    } else {
        snprintf(sgemm_v18_params, sizeof(sgemm_v18_params), "%s prepack+snake+nt>=%s%s",
                 g_v18_plan.params_str, nt_buf, sk_buf);
    }
    g_v18_ready = 1;
}

void sgemm_v18_ensure_init(void) {
    pthread_once(&g_v18_once, v18_init_once);
}

static struct v18_sync_arena *v18_get_sync_arena(void) {
    struct v18_sync_arena *ar = (struct v18_sync_arena *)pthread_getspecific(g_v18_sync_key);
    if (ar) {
        return ar;
    }
    size_t bytes = ((sizeof(*ar) + 4095u) / 4096u) * 4096u;
    void *mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        fprintf(stderr, "omp_prepack_nt: mmap sync arena failed\n");
        abort();
    }
    ar = (struct v18_sync_arena *)mem;
    ar->mmap_bytes = bytes;
    if (pthread_setspecific(g_v18_sync_key, ar) != 0) {
        munmap(mem, bytes);
        abort();
    }
    return ar;
}

/* ---------- Persistent Pre-packed B Lifecycle ---------- */

struct sgemm_packed_b *sgemm_prepack_b(int K, int N, const float *B, int ldb, int max_threads) {
    if (K < 0 || N < 0) {
        fprintf(stderr, "sgemm_prepack_b: negative dimension K=%d N=%d\n", K, N);
        abort();
    }
    if (K > 0 && N > 0) {
        if (!B || ldb < N) {
            fprintf(stderr, "sgemm_prepack_b: invalid B=%p or ldb=%d < N=%d\n",
                    (const void *)B, ldb, N);
            abort();
        }
        if ((size_t)(K - 1) > (SIZE_MAX - (size_t)N) / (size_t)ldb) {
            fprintf(stderr, "sgemm_prepack_b: B stride overflow\n");
            abort();
        }
    }

    pthread_once(&g_v18_once, v18_init_once);
    const int nr = g_v18_ready ? g_v18_plan.nr : 16;
    const int kc = g_v18_ready ? g_v18_plan.kc : 256;
    const int num_pc = (K > 0 && N > 0) ? sgemm_ceil_div_pos(K, kc) : 0;
    const int total_panels = (K > 0 && N > 0) ? sgemm_ceil_div_pos(N, nr) : 0;

    size_t header_bytes = ((sizeof(struct sgemm_packed_b) + 63u) & ~(size_t)63u);
    size_t num_off_slots = (size_t)jit_max_int(1, num_pc);
    if (num_off_slots > (SIZE_MAX - 4096u) / sizeof(size_t)) {
        return NULL;
    }
    size_t offsets_bytes = ((num_off_slots * sizeof(size_t)) + 63u) & ~(size_t)63u;

    size_t total_floats = 0u;
    for (int p = 0; p < num_pc; ++p) {
        int depth = jit_min_int(K - p * kc, kc);
        size_t p_stride = jit_panel_stride(depth, nr);
        if ((size_t)total_panels > (SIZE_MAX / jit_max_int(1, (int)p_stride))) {
            return NULL;
        }
        size_t chunk_floats = (size_t)total_panels * p_stride;
        if (total_floats > SIZE_MAX - chunk_floats) {
            return NULL;
        }
        total_floats += chunk_floats;
    }
    size_t pad_floats = (size_t)(PREFETCH_PADDING / sizeof(float));
    if (total_floats > (SIZE_MAX - header_bytes - offsets_bytes - 4096u) / sizeof(float) - pad_floats) {
        return NULL;
    }
    size_t data_bytes = (total_floats + pad_floats) * sizeof(float);
    size_t mmap_bytes = ((header_bytes + offsets_bytes + data_bytes + 4095u) / 4096u) * 4096u;

    void *mem = mmap(NULL, mmap_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        return NULL;
    }

    uint8_t *base = (uint8_t *)mem;
    struct sgemm_packed_b *pb = (struct sgemm_packed_b *)base;
    pb->magic = V18_PACKED_MAGIC;
    pb->mmap_bytes = mmap_bytes;
    pb->K = K;
    pb->N = N;
    pb->nr = nr;
    pb->kc = kc;
    pb->num_pc = num_pc;
    pb->total_panels = total_panels;
    pb->isa = g_v18_ready ? g_v18_plan.isa : JIT_ISA_NONE;
    pb->pc_offsets = (size_t *)(base + header_bytes);
    pb->data = (float *)(base + header_bytes + offsets_bytes);

    size_t off = 0u;
    for (int p = 0; p < num_pc; ++p) {
        pb->pc_offsets[p] = off;
        int depth = jit_min_int(K - p * kc, kc);
        off += (size_t)total_panels * jit_panel_stride(depth, nr);
    }

    if (K > 0 && N > 0) {
        int nt = (max_threads > 0) ? max_threads : sgemm_team_size();
        if (nt < 1) { nt = 1; }
        if (nt > JIT_MT_MAX_THREADS) { nt = JIT_MT_MAX_THREADS; }

        #pragma omp parallel for collapse(2) schedule(static) num_threads(nt) \
            if(nt > 1 && (size_t)num_pc * (size_t)total_panels >= 8u)
        for (int p = 0; p < num_pc; ++p) {
            for (int gp = 0; gp < total_panels; ++gp) {
                int pc = p * kc;
                int depth = jit_min_int(K - pc, kc);
                size_t b_step = jit_panel_stride(depth, nr);
                int col_base = gp * nr;
                int cols = jit_min_int(nr, N - col_base);
                const float *src = B + (size_t)pc * (size_t)ldb + col_base;
                float *dst = pb->data + pb->pc_offsets[p] + (size_t)gp * b_step;
                if (g_v18_ready) {
                    jit_pack_b_panel_avx2(ldb, cols, depth, nr, src, dst);
                } else {
                    for (int r = 0; r < depth; ++r) {
                        memcpy(dst + (size_t)r * (size_t)nr, src + (size_t)r * (size_t)ldb,
                               (size_t)cols * sizeof(float));
                        if (cols < nr) {
                            memset(dst + (size_t)r * (size_t)nr + cols, 0,
                                   (size_t)(nr - cols) * sizeof(float));
                        }
                    }
                }
            }
        }
    }

    return pb;
}

void sgemm_free_packed_b(struct sgemm_packed_b *packed_B) {
    if (!packed_B) {
        return;
    }
    if (packed_B->magic != V18_PACKED_MAGIC) {
        fprintf(stderr, "sgemm_free_packed_b: corrupt handle\n");
        abort();
    }
    size_t bytes = packed_B->mmap_bytes;
    packed_B->magic = 0u;
    munmap(packed_B, bytes);
}

/* ---------- Target-guarded SIMD Split-K Reduction ---------- */

#if defined(__GNUC__) && (defined(__x86_64__) || defined(_M_X64))
#define V18_TARGET_ATTR(T) __attribute__((noinline, target(T)))
#else
#define V18_TARGET_ATTR(T)
#endif

#define DEFINE_V18_SPLITK_REDUCER(FN_NAME, T_ATTR) \
V18_TARGET_ATTR(T_ATTR) \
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

DEFINE_V18_SPLITK_REDUCER(v18_reduce_splitk_avx512, "avx512f")
DEFINE_V18_SPLITK_REDUCER(v18_reduce_splitk_avx2, "avx2,no-avx512f")

static void v18_run_splitk(int M, int N, int K,
                           const float *A, int lda,
                           const float *B, int ldb,
                           const struct sgemm_packed_b *packed_B,
                           float *C, int ldc,
                           const struct sgemm_epilogue *epilogue,
                           int requested, int sk) {
    const int mr = g_v18_plan.mr;
    const int nr = g_v18_plan.nr;
    const int lanes = g_v18_uk.lanes;
    const int kc = g_v18_plan.kc;

    const int tiles_m = sgemm_ceil_div_pos(M, mr);
    const int tiles_n = sgemm_ceil_div_pos(N, nr);
    const int total_k_chunks = sgemm_ceil_div_pos(K, kc);

    size_t mn_elems = (size_t)M * (size_t)N;
    size_t slice_stride = (mn_elems + 15u) & ~(size_t)15u;
    float *c_parts = sgemm_workspace(SPLITK_C, (size_t)sk * slice_stride);

    size_t a_one_stride = jit_panel_stride(kc, mr);
    size_t b_one_stride = jit_panel_stride(kc, nr);

    const bool group_col_tasks = (tiles_m <= 16 && (size_t)sk * (size_t)tiles_n >= (size_t)(2 * requested));
    size_t per_k_bytes = ((size_t)(group_col_tasks ? tiles_m : 1) * a_one_stride + b_one_stride) * sizeof(float);
    int batch_cap = (per_k_bytes > 0u) ? (int)((512u * 1024u) / per_k_bytes) : V18_SPLITK_BATCH_MAX;
    batch_cap = jit_max_int(1, jit_min_int(V18_SPLITK_BATCH_MAX, batch_cap));

    atomic_int task_cursor;
    atomic_init(&task_cursor, 0);
    const int total_tasks = group_col_tasks ? (sk * tiles_n) : (sk * tiles_m * tiles_n);
    const size_t part_ldc_bytes = (size_t)N * sizeof(float);

    #pragma omp parallel num_threads(requested) if(requested > 1)
    {
        int nthreads = omp_get_num_threads();
        int tid = omp_get_thread_num();

        size_t a_slots = (size_t)(group_col_tasks ? tiles_m : 1) * (size_t)batch_cap;
        float *a_batch_buf = sgemm_workspace(PRIVATE_A, a_slots * a_one_stride);
        float *b_batch_buf = packed_B
            ? NULL
            : sgemm_workspace(PRIVATE_B, (size_t)batch_cap * b_one_stride);

        const float *a_ptrs[V18_SPLITK_BATCH_MAX];
        const float *b_ptrs[V18_SPLITK_BATCH_MAX];
        int32_t depths[V18_SPLITK_BATCH_MAX];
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
                        g_v18_uk.brgemm[tile_rows][col_mode](0, c_part_tile, part_ldc_bytes, &aux);
                    }
                    continue;
                }

                bool single_batch_slice = ((kc_hi - kc_lo) <= batch_cap);
                for (int kb = kc_lo; kb < kc_hi; kb += batch_cap) {
                    int blen = jit_min_int(batch_cap, kc_hi - kb);
                    bool reuse_a = single_batch_slice && (cached_a_s == s);
                    for (int b = 0; b < blen; ++b) {
                        int p_idx = kb + b;
                        int pc = p_idx * kc;
                        int depth = jit_min_int(K - pc, kc);
                        if (packed_B) {
                            size_t p_step = jit_panel_stride(depth, nr);
                            b_ptrs[b] = packed_B->data + packed_B->pc_offsets[p_idx] +
                                        (size_t)tn * p_step;
                        } else {
                            float *bp = b_batch_buf + (size_t)b * b_one_stride;
                            jit_pack_b_panel_avx2(ldb, tile_cols, depth, nr,
                                                  B + (size_t)pc * (size_t)ldb + jr, bp);
                            b_ptrs[b] = bp;
                        }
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
                        g_v18_uk.brgemm[tile_rows][col_mode](blen, c_part_tile, part_ldc_bytes, &aux);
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
                    g_v18_uk.brgemm[tile_rows][col_mode](0, c_part_tile, part_ldc_bytes, &aux);
                    continue;
                }

                for (int kb = kc_lo; kb < kc_hi; kb += batch_cap) {
                    int blen = jit_min_int(batch_cap, kc_hi - kb);
                    for (int b = 0; b < blen; ++b) {
                        int p_idx = kb + b;
                        int pc = p_idx * kc;
                        int depth = jit_min_int(K - pc, kc);
                        float *ap = a_batch_buf + (size_t)b * a_one_stride;
                        jit_pack_a_panel_exact(lda, tile_rows, depth,
                                               A + (size_t)ir * (size_t)lda + pc, ap);
                        a_ptrs[b] = ap;
                        if (packed_B) {
                            size_t p_step = jit_panel_stride(depth, nr);
                            b_ptrs[b] = packed_B->data + packed_B->pc_offsets[p_idx] +
                                        (size_t)tn * p_step;
                        } else {
                            float *bp = b_batch_buf + (size_t)b * b_one_stride;
                            jit_pack_b_panel_avx2(ldb, tile_cols, depth, nr,
                                                  B + (size_t)pc * (size_t)ldb + jr, bp);
                            b_ptrs[b] = bp;
                        }
                        depths[b] = depth;
                    }
                    aux.flags = (kb == kc_lo) ? 0u : JIT_EPI_ACCUM_C;
                    g_v18_uk.brgemm[tile_rows][col_mode](blen, c_part_tile, part_ldc_bytes, &aux);
                }
            }
        }

        #pragma omp barrier

        if (M >= nthreads) {
            int r_lo = (int)(((size_t)M * (size_t)tid) / (size_t)nthreads);
            int r_hi = (int)(((size_t)M * (size_t)(tid + 1)) / (size_t)nthreads);
            if (r_lo < r_hi) {
                if (g_v18_plan.isa == JIT_ISA_AVX512) {
                    v18_reduce_splitk_avx512(r_lo, r_hi, N, sk, c_parts, slice_stride,
                                             C, ldc, epilogue);
                } else {
                    v18_reduce_splitk_avx2(r_lo, r_hi, N, sk, c_parts, slice_stride,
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
                    if (g_v18_plan.isa == JIT_ISA_AVX512) {
                        v18_reduce_splitk_avx512(0, 1, sub_n, sk, parts_shifted, slice_stride,
                                                 c_shifted, ldc, row_ep_arg);
                    } else {
                        v18_reduce_splitk_avx2(0, 1, sub_n, sk, parts_shifted, slice_stride,
                                               c_shifted, ldc, row_ep_arg);
                    }
                }
            }
        }
    }
}

/* ---------- General Multi-CCD BRGEMM + Prepack + Serpentine + 4-Gate vmovntps ---------- */

static void v18_compute_multi_brgemm(int ldc, int ir_lo, int ir_hi, int tile_cols,
                                     int blen, const int32_t *depths,
                                     bool first_p, bool last_p,
                                     int ic_base, int col_base,
                                     const float *const *a_bases, const size_t *a_steps,
                                     const float *const *b_panels,
                                     float *C_base, const struct sgemm_epilogue *ep,
                                     bool want_nt, int *issued_nt) {
    if (ir_lo >= ir_hi || tile_cols <= 0) {
        return;
    }
    const int mr = g_v18_uk.mr;
    const int nr = g_v18_uk.nr;
    const int lanes = g_v18_uk.lanes;
    /* Require full 64B cache-line alignment on vmovntps across both AVX-512 and AVX2 so a
     * streaming store never shares a 64B cache line with an adjacent normal tail store. */
    const size_t nt_align_mask = (size_t)CACHE_LINE - 1u;
    const size_t ldc_bytes = (size_t)ldc * sizeof(float);

    uint32_t base_flags = 0u;
    float alpha = ep ? ep->alpha : 1.0f;
    float beta = 0.0f;
    bool user_has_beta = (ep && ep->beta != 0.0f);
    if (!user_has_beta) {
        if (!first_p) { base_flags |= JIT_EPI_ACCUM_C; }
        if (last_p && alpha != 1.0f) { base_flags |= JIT_EPI_ALPHA; }
    } else if (first_p) {
        if (alpha != 1.0f) { base_flags |= JIT_EPI_ALPHA; }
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
    if (last_p && ep) {
        if (ep->bias_mode == SGEMM_BIAS_PER_COL) {
            base_flags |= JIT_EPI_BIAS_COL;
        } else if (ep->bias_mode == SGEMM_BIAS_PER_ROW) {
            base_flags |= JIT_EPI_BIAS_ROW;
        }
        if (ep->act == SGEMM_ACT_RELU) {
            base_flags |= JIT_EPI_RELU;
        }
    }

    /*
     * Gate 2 & Gate 3 of vmovntps:
     *   - Gate 2: strictly single-pass write-only (first_p && last_p && beta == 0.0f);
     *   - Gate 3: full NR column width covering >= 1 complete 64B cache line (nr*4 % 64 == 0).
     */
    const bool tile_can_nt = want_nt && first_p && last_p && (tile_cols == nr) &&
                             (((size_t)nr * sizeof(float)) % 64u == 0u) &&
                             !(base_flags & (JIT_EPI_ACCUM_C | JIT_EPI_BETA));

    const float *a_ptrs[V18_MAX_K_CHUNKS];
    struct jit_brgemm_aux aux;
    memset(&aux, 0, sizeof(aux));
    aux.a_batch = a_ptrs;
    aux.b_batch = b_panels;
    aux.depths  = depths;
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
        size_t p_idx = (size_t)(ir / mr);
        for (int b = 0; b < blen; ++b) {
            a_ptrs[b] = a_bases[b] + p_idx * a_steps[b];
        }
        if (last_p && ep && ep->bias_mode == SGEMM_BIAS_PER_ROW) {
            aux.bias_ptr = ep->bias + ic_base + ir;
        }
        float *c_tile = C_base + (size_t)(ic_base + ir) * (size_t)ldc + col_base;

        /* Gate 4 of vmovntps: every target row address of C must be 64B cache-line aligned. */
        uint32_t flags = base_flags;
        if (tile_can_nt) {
            uintptr_t addr_bits = (uintptr_t)c_tile | ((tile_rows > 1) ? ldc_bytes : 0u);
            if ((addr_bits & nt_align_mask) == 0u) {
                flags |= JIT_EPI_NT_STORE;
                *issued_nt = 1;
            }
        }
        aux.flags = flags;
        g_v18_uk.brgemm[tile_rows][col_mode](blen, c_tile, ldc_bytes, &aux);
    }
}

static void v18_drain_batch_domain(struct v18_sync_arena *ws, int g,
                                   int kb_lo, int blen, bool reverse_ic,
                                   int M, int N, int K,
                                   int mc, int mr, int nr, int kc,
                                   const float *A, int lda,
                                   const float *B, int ldb,
                                   const struct sgemm_packed_b *packed_B,
                                   float *C, int ldc,
                                   float *a_buf_all,
                                   const struct sgemm_epilogue *ep,
                                   bool want_nt, int *issued_nt) {
    struct v18_dom_runtime *dr = &ws->dom[g];
    int ntasks = dr->num_tasks;
    if (ntasks <= 0 || dr->num_jr <= 0) {
        return;
    }
    if (atomic_load_explicit(&dr->cursor.val, memory_order_relaxed) >= ntasks) {
        return;
    }

    int32_t depths[V18_MAX_K_CHUNKS];
    size_t a_steps[V18_MAX_K_CHUNKS];
    size_t b_steps[V18_MAX_K_CHUNKS];
    size_t b_chunk_offsets[V18_MAX_K_CHUNKS];
    const float *a_bases[V18_MAX_K_CHUNKS];
    const float *b_panels[V18_MAX_K_CHUNKS];

    int rows_max = jit_min_int(M, mc);
    size_t a_panels_max = ((size_t)rows_max + (size_t)mr - 1u) / (size_t)mr;
    size_t a_off = 0u;
    size_t b_off = 0u;
    for (int b = 0; b < blen; ++b) {
        int pc = (kb_lo + b) * kc;
        int dep = jit_min_int(K - pc, kc);
        depths[b] = dep;
        a_steps[b] = jit_panel_stride(dep, mr);
        b_steps[b] = jit_panel_stride(dep, nr);
        b_chunk_offsets[b] = b_off;
        a_bases[b] = a_buf_all + a_off;
        a_off += a_panels_max * a_steps[b];
        b_off += (size_t)dr->num_jr * b_steps[b];
    }

    const bool first_p = (kb_lo == 0);
    const bool last_p = ((kb_lo + blen - 1) * kc + depths[blen - 1] >= K);

    for (;;) {
        if (atomic_load_explicit(&dr->cursor.val, memory_order_relaxed) >= ntasks) {
            break;
        }
        int u = atomic_fetch_add_explicit(&dr->cursor.val, 1, memory_order_relaxed);
        if (u >= ntasks) {
            break;
        }

        int raw_ic = u / dr->jr_chunks;
        int ic_idx = reverse_ic ? (dr->num_ic - 1 - raw_ic) : raw_ic;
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
            continue;
        }

        for (int b = 0; b < blen; ++b) {
            int pc = (kb_lo + b) * kc;
            jit_pack_a_exact(lda, rows, depths[b], mr,
                             A + (size_t)ic * (size_t)lda + pc, (float *)a_bases[b]);
        }

        for (int jp = jp_lo; jp < jp_hi; ++jp) {
            int lp = dr->lp_off + jp;
            int p_rlo = 0, p_rhi = M;
            jit_slice_panel_rows(&dr->slice, lp, &p_rlo, &p_rhi);
            int ir_lo = jit_max_int(ic, p_rlo) - ic;
            int ir_hi = jit_min_int(ic + rows, p_rhi) - ic;
            if (ir_lo >= ir_hi) {
                continue;
            }
            int gp = dr->slice.p_first + lp;
            int col_base = gp * nr;
            int tile_cols = jit_min_int(nr, N - col_base);

            if (packed_B) {
                for (int b = 0; b < blen; ++b) {
                    int p_idx = kb_lo + b;
                    b_panels[b] = packed_B->data + packed_B->pc_offsets[p_idx] +
                                  (size_t)gp * b_steps[b];
                }
            } else {
                for (int b = 0; b < blen; ++b) {
                    float *chunk_base = dr->b_buf[0] + b_chunk_offsets[b];
                    int st = atomic_load_explicit(&dr->panel_state[b][jp].val,
                                                  memory_order_acquire);
                    if (st == 0) {
                        if (atomic_compare_exchange_strong_explicit(
                                &dr->panel_state[b][jp].val, &st, 1,
                                memory_order_acq_rel, memory_order_acquire)) {
                            int pc = (kb_lo + b) * kc;
                            jit_pack_b_panel_avx2(ldb, tile_cols, depths[b], nr,
                                                  B + (size_t)pc * (size_t)ldb + col_base,
                                                  chunk_base + (size_t)jp * b_steps[b]);
                            atomic_store_explicit(&dr->panel_state[b][jp].val, 2,
                                                  memory_order_release);
                            st = 2;
                        }
                    }
                    while (st != 2) {
                        jit_cpu_pause();
                        st = atomic_load_explicit(&dr->panel_state[b][jp].val,
                                                  memory_order_acquire);
                    }
                    b_panels[b] = chunk_base + (size_t)jp * b_steps[b];
                }
            }

            v18_compute_multi_brgemm(ldc, ir_lo, ir_hi, tile_cols, blen, depths,
                                     first_p, last_p, ic, col_base,
                                     a_bases, a_steps, b_panels, C, ep, want_nt, issued_nt);
        }
    }
}

static void v18_run_prepacked_skinny_m(int M, int N, int K,
                                       const float *A, int lda,
                                       const struct sgemm_packed_b *packed_B,
                                       float *C, int ldc,
                                       const struct sgemm_epilogue *ep,
                                       int requested) {
    const int mr = g_v18_uk.mr;
    const int nr = packed_B->nr;
    const int kc = packed_B->kc;
    const int num_pc = packed_B->num_pc;
    const int total_panels = packed_B->total_panels;

    int32_t depths[V18_MAX_K_CHUNKS];
    size_t a_steps[V18_MAX_K_CHUNKS];
    size_t b_steps[V18_MAX_K_CHUNKS];
    size_t a_chunk_offs[V18_MAX_K_CHUNKS];

    size_t m_panels = ((size_t)M + (size_t)mr - 1u) / (size_t)mr;
    size_t total_a_floats = 0u;
    for (int p = 0; p < num_pc; ++p) {
        int dep = jit_min_int(K - p * kc, kc);
        depths[p] = dep;
        a_steps[p] = jit_panel_stride(dep, mr);
        b_steps[p] = jit_panel_stride(dep, nr);
        a_chunk_offs[p] = total_a_floats;
        total_a_floats += m_panels * a_steps[p];
    }

    /*
     * When `m_panels == 1` (M <= MR, e.g. 8x4096x4096) or `beta != 0` (requiring single-pass
     * unscaled register accumulation before `alpha*sum + beta*C`), run full-K BRGEMM
     * (`kb_step = num_pc`). When `m_panels > 1` and `beta == 0` (e.g. 16x4096x8192 or
     * 32x4096x4096), bound `kb_step` so `A_batch + B_batch <= 512 KiB` fits inside the 1 MiB L2
     * capacity target across row tiles `ir = 0..M`, shortening reuse distance on `packed_B`.
     */
    int kb_step = (num_pc > 0) ? num_pc : 1;
    if (m_panels > 1u && num_pc > 1 && (!ep || ep->beta == 0.0f)) {
        size_t per_k_bytes = (m_panels * (size_t)mr + (size_t)nr) * (size_t)kc * sizeof(float);
        int l2_chunks = (per_k_bytes > 0u) ? (int)((512u * 1024u) / per_k_bytes) : num_pc;
        kb_step = jit_max_int(1, jit_min_int(num_pc, l2_chunks));
    }

    #pragma omp parallel num_threads(requested) if(requested > 1)
    {
        int nt = omp_get_num_threads();
        int tid = omp_get_thread_num();
        int p_lo = (int)(((size_t)total_panels * (size_t)tid) / (size_t)nt);
        int p_hi = (int)(((size_t)total_panels * (size_t)(tid + 1)) / (size_t)nt);

        if (p_lo < p_hi) {
            float *a_buf = sgemm_workspace(PRIVATE_A, total_a_floats);
            const float *a_bases[V18_MAX_K_CHUNKS];
            const float *b_panels[V18_MAX_K_CHUNKS];
            for (int p = 0; p < num_pc; ++p) {
                float *dst = a_buf + a_chunk_offs[p];
                jit_pack_a_exact(lda, M, depths[p], mr, A + (size_t)p * (size_t)kc, dst);
                a_bases[p] = dst;
            }

            int dummy_nt = 0;
            for (int gp = p_lo; gp < p_hi; ++gp) {
                int col_base = gp * nr;
                int tile_cols = jit_min_int(nr, N - col_base);
                for (int kb = 0; kb < num_pc; kb += kb_step) {
                    int blen = jit_min_int(kb_step, num_pc - kb);
                    bool first_p = (kb == 0);
                    bool last_p = (kb + blen >= num_pc);
                    for (int b = 0; b < blen; ++b) {
                        int p = kb + b;
                        b_panels[b] = packed_B->data + packed_B->pc_offsets[p] +
                                      (size_t)gp * b_steps[p];
                    }
                    v18_compute_multi_brgemm(ldc, 0, M, tile_cols, blen, depths + kb,
                                             first_p, last_p, 0, col_base,
                                             a_bases + kb, a_steps + kb, b_panels,
                                             C, ep, false, &dummy_nt);
                }
            }
        }
    }
}

static void v18_scalar_prepacked_fallback(int M, int N, int K,
                                          const float *A, int lda,
                                          const struct sgemm_packed_b *pb,
                                          float *C, int ldc,
                                          const struct sgemm_epilogue *ep) {
    float alpha = ep ? ep->alpha : 1.0f;
    float beta = ep ? ep->beta : 0.0f;
    enum sgemm_bias_mode bmode = ep ? ep->bias_mode : SGEMM_BIAS_NONE;
    const float *bias = (ep && bmode != SGEMM_BIAS_NONE) ? ep->bias : NULL;
    bool relu = ep && (ep->act == SGEMM_ACT_RELU);
    const int nr = pb->nr;
    const int kc = pb->kc;

    for (int i = 0; i < M; ++i) {
        float rb = (bmode == SGEMM_BIAS_PER_ROW) ? bias[i] : 0.0f;
        for (int j = 0; j < N; ++j) {
            int gp = j / nr;
            int lane = j % nr;
            float sum = 0.0f;
            for (int p_idx = 0; p_idx < pb->num_pc; ++p_idx) {
                int pc = p_idx * kc;
                int depth = jit_min_int(K - pc, kc);
                size_t b_step = jit_panel_stride(depth, nr);
                const float *panel = pb->data + pb->pc_offsets[p_idx] + (size_t)gp * b_step;
                for (int r = 0; r < depth; ++r) {
                    sum += A[(size_t)i * (size_t)lda + (size_t)(pc + r)] *
                           panel[(size_t)r * (size_t)nr + (size_t)lane];
                }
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

static void v18_run_core(int M, int N, int K,
                         const float *A, int lda,
                         const float *B, int ldb,
                         const struct sgemm_packed_b *packed_B,
                         float *C, int ldc,
                         const struct sgemm_epilogue *epilogue,
                         bool allow_nt) {
    pthread_once(&g_v18_once, v18_init_once);
    if (!g_v18_ready) {
        if (packed_B) {
            v18_scalar_prepacked_fallback(M, N, K, A, lda, packed_B, C, ldc, epilogue);
        } else {
            jit_scalar_fallback_ex(M, N, K, A, lda, B, ldb, C, ldc, epilogue);
        }
        return;
    }

    int requested = sgemm_team_size();
    if (requested < 1) { requested = 1; }
    if (requested > JIT_MT_MAX_THREADS) {
        fprintf(stderr, "omp_prepack_nt: team size %d exceeds %d\n", requested, JIT_MT_MAX_THREADS);
        abort();
    }

    bool default_epi = sgemm_epilogue_is_default(epilogue);
    size_t mt_sup = (size_t)(g_v18_plan.mt_sup_max_n > 0 ? g_v18_plan.mt_sup_max_n : 0);
    if (!packed_B && default_epi &&
        M <= g_v18_plan.sup_max_n && N <= g_v18_plan.sup_max_n && K <= g_v18_plan.sup_max_n &&
        (requested <= 1 || (mt_sup > 0u && (size_t)M * (size_t)N * (size_t)K <= mt_sup * mt_sup * mt_sup))) {
        size_t way_floats = (g_v18_plan.hw.l1d_bytes / (size_t)g_v18_plan.hw.l1d_ways) / sizeof(float);
        if (way_floats == 0u || (size_t)lda < way_floats || ((size_t)lda % way_floats) != 0u) {
            jit_mt_run_sup_1t(&g_v18_uk, g_v18_plan.kc, M, N, K, A, lda, B, ldb, C, ldc);
            return;
        }
    }

    if (packed_B && g_v18_force_splitk <= 1 && packed_B->num_pc <= V18_MAX_K_CHUNKS &&
        (size_t)M * (size_t)K * sizeof(float) <= 512u * 1024u) {
        if (requested <= 1 ||
            (mt_sup > 0u && M <= g_v18_plan.sup_max_n && N <= g_v18_plan.sup_max_n &&
             K <= g_v18_plan.sup_max_n &&
             (size_t)M * (size_t)N * (size_t)K <= mt_sup * mt_sup * mt_sup)) {
            v18_run_prepacked_skinny_m(M, N, K, A, lda, packed_B, C, ldc, epilogue, 1);
            return;
        }
        if (M <= 64 && packed_B->total_panels >= 2 * requested) {
            v18_run_prepacked_skinny_m(M, N, K, A, lda, packed_B, C, ldc, epilogue, requested);
            return;
        }
    }

    const int mr = g_v18_plan.mr;
    const int nr = g_v18_plan.nr;
    const int kc_base = packed_B ? packed_B->kc : g_v18_plan.kc;

    if (!packed_B && g_v18_force_splitk <= 1 &&
        jit_mt_can_col_sup(&g_v18_uk, M, N, requested, epilogue)) {
        int total_panels = sgemm_ceil_div_pos(N, nr);
        int ckc = jit_mt_choose_col_sup_kc(g_v18_uk.sup_mr, M, g_v18_col_sup_kc);
        #pragma omp parallel num_threads(requested) if(requested > 1)
        {
            int nt = omp_get_num_threads();
            int tid = omp_get_thread_num();
            int p_lo = (int)(((size_t)total_panels * (size_t)tid) / (size_t)nt);
            int p_hi = (int)(((size_t)total_panels * (size_t)(tid + 1)) / (size_t)nt);
            jit_mt_run_col_sup_panel(&g_v18_uk, M, N, K, A, lda, B, ldb, C, ldc,
                                     p_lo, p_hi, ckc, epilogue);
        }
        return;
    }

    size_t tiles_m = (size_t)sgemm_ceil_div_pos(M, mr);
    size_t tiles_n = (size_t)sgemm_ceil_div_pos(N, nr);
    size_t tiles_mn = tiles_m * tiles_n;
    size_t mn_elems = (size_t)M * (size_t)N;
    int k_chunks = sgemm_ceil_div_pos(K, kc_base);
    bool skinny_starved_m = (tiles_m < (size_t)requested && k_chunks >= 4 && mn_elems <= 65536u);
    bool want_splitk = (g_v18_force_splitk >= 2)
        ? (requested > 1 && k_chunks >= 2)
        : (g_v18_force_splitk == 0 && requested > 1 && k_chunks >= 2 &&
           (tiles_mn < (size_t)(2 * requested) || skinny_starved_m));
    if (want_splitk) {
        size_t slice_stride = (mn_elems + 15u) & ~(size_t)15u;
        int max_mem_sk = (slice_stride > 0u)
            ? (int)((16u * 1024u * 1024u / sizeof(float)) / slice_stride)
            : V18_MAX_SPLITK;
        if (max_mem_sk >= 2) {
            int target_sk;
            if (g_v18_force_splitk >= 2) {
                target_sk = g_v18_force_splitk;
            } else if (tiles_mn < (size_t)(2 * requested)) {
                target_sk = (2 * requested + (int)tiles_mn - 1) / jit_max_int(1, (int)tiles_mn);
            } else {
                target_sk = jit_min_int(4, jit_max_int(2, k_chunks / 2));
            }
            int sk = jit_min_int(k_chunks, jit_min_int(requested,
                     jit_min_int(V18_MAX_SPLITK, jit_max_int(2, target_sk))));
            sk = jit_min_int(sk, max_mem_sk);
            if (sk >= 2) {
                v18_run_splitk(M, N, K, A, lda, B, ldb, packed_B, C, ldc, epilogue, requested, sk);
                return;
            }
        }
    }

    /* Check L3 working-set size for serpentine traversal & Gate 1+2 for full-K streaming store. */
    size_t total_ws_bytes = sizeof(float) * ((size_t)M * (size_t)K +
                                             (size_t)K * (size_t)N +
                                             (size_t)M * (size_t)N);
    size_t c_bytes = sizeof(float) * (size_t)M * (size_t)N;
    bool use_snake = (total_ws_bytes > g_v18_total_l3_bytes);
    bool beta_is_zero = (!epilogue || epilogue->beta == 0.0f);
    bool large_c_regime = (c_bytes >= g_v18_nt_threshold_bytes) && beta_is_zero &&
                          (k_chunks <= V18_MAX_K_CHUNKS);
    bool want_nt = allow_nt && large_c_regime;

    if (!packed_B && !large_c_regime) {
        struct jit_ws_sync_arena *ws_2d = jit_ws_get_sync_arena(g_v18_ws_key, "omp_prepack_nt");
        jit_mt_run_worksteal_2d(&g_v18_plan, &g_v18_uk, ws_2d, requested, use_snake,
                                M, N, K, A, lda, B, ldb, C, ldc, default_epi, epilogue);
        return;
    }

    struct v18_sync_arena *ws = v18_get_sync_arena();
    const bool use_c_acc = (!beta_is_zero && k_chunks > 1);
    float *c_acc = use_c_acc ? sgemm_workspace(SPLITK_C, mn_elems) : NULL;
    int raw_dom[JIT_MT_MAX_THREADS];
    atomic_int any_nt_issued;
    atomic_init(&any_nt_issued, 0);

    #pragma omp parallel num_threads(requested) if(requested > 1)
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
        jit_choose_mt_blocking(&g_v18_plan, M, N, K, nthreads, ngroups, &mc, &nc, &kc);
        if (packed_B) {
            kc = packed_B->kc;
        }

        int total_pc_steps = sgemm_ceil_div_pos(K, kc);
        int batch_k = 2;

        /*
         * In the large-C (> L3) write-only regime (or when B is pre-packed and full-K A strip
         * fits in private L2 <= 384 KiB), reduce all K chunks in a single full-depth BRGEMM pass!
         * Both `omp_prepack_nt` and `omp_prepack_nt+nont` use the identical full-K serpentine
         * schedule so `+nont` isolates the exact microarchitectural gain of `vmovntps`.
         */
        if (large_c_regime && total_pc_steps <= V18_MAX_K_CHUNKS) {
            mc = mr; /* MR x K (e.g. 8 x 6144 = 192 KiB) stays resident in private 1 MiB L2! */
            batch_k = total_pc_steps;
            /* Size NC per CCD so full-K B_c (K x NC_nt) stays <= 6 MiB inside 32 MiB L3. */
            size_t panel_full_k_bytes = (size_t)total_pc_steps * jit_panel_stride(kc, nr) * sizeof(float);
            int max_l3_panels = (panel_full_k_bytes > 0u)
                ? (int)((6u * 1024u * 1024u) / panel_full_k_bytes)
                : 8;
            max_l3_panels = jit_max_int(4, jit_min_int(V18_MAX_CHUNK_PANELS, max_l3_panels));
            if (g_v18_nc_nt_override > 0) {
                int ov_panels = jit_max_int(1, jit_min_int(V18_MAX_CHUNK_PANELS, g_v18_nc_nt_override / nr));
                nc = ov_panels * nr;
            } else {
                nc = max_l3_panels * nr;
            }
        } else if (packed_B && total_pc_steps <= 16 &&
                   (size_t)mr * (size_t)K * sizeof(float) <= 256u * 1024u) {
            mc = jit_min_int(mc, 2 * mr);
            batch_k = total_pc_steps;
        }

        while (sgemm_ceil_div_pos(M, mc) > V18_MAX_TASKS_PER_DOM / 2) {
            mc *= 2;
        }
        int nc_panels = jit_min_int(V18_MAX_CHUNK_PANELS, jit_max_int(1, nc / nr));

        int depth_max = jit_min_int(K, kc);
        int rows_max = jit_min_int(M, mc);
        size_t a_panels = ((size_t)rows_max + (size_t)mr - 1u) / (size_t)mr;
        size_t a_one_floats = a_panels * jit_panel_stride(depth_max, mr);
        float *a_buf_all = sgemm_workspace(PRIVATE_A, (size_t)batch_k * a_one_floats);

        if (local_tid == 0) {
            struct v18_dom_runtime *dr = &ws->dom[my_grp];
            jit_partition_ccd_panels(M, N, mc, mr, nr, cum_threads, nthreads, my_grp, &dr->slice);
            if (!packed_B && dr->slice.num_panels > 0) {
                int max_p = jit_min_int(dr->slice.num_panels, nc_panels);
                size_t b_floats = (size_t)batch_k * (size_t)max_p * jit_panel_stride(depth_max, nr);
                dr->b_buf[0] = sgemm_workspace(TEAM_B, b_floats);
            } else {
                dr->b_buf[0] = NULL;
            }
        }
        #pragma omp barrier

        int max_jc_steps = 0;
        for (int g = 0; g < ngroups; ++g) {
            int steps_g = sgemm_ceil_div_pos(ws->dom[g].slice.num_panels, nc_panels);
            if (steps_g > max_jc_steps) {
                max_jc_steps = steps_g;
            }
        }

        int num_ic = sgemm_ceil_div_pos(M, mc);
        bool local_c_acc = (use_c_acc && batch_k < total_pc_steps);
        float *dst_C = local_c_acc ? c_acc : C;
        int dst_ldc = local_c_acc ? N : ldc;
        const struct sgemm_epilogue *dst_ep = local_c_acc ? NULL : epilogue;
        bool dst_nt = local_c_acc ? false : want_nt;
        int local_nt = 0;
        int sweep_idx = 0;

        for (int jc_step = 0; jc_step < max_jc_steps; ++jc_step) {
            if (local_tid == 0) {
                struct v18_dom_runtime *dr = &ws->dom[my_grp];
                int lp_off = jc_step * nc_panels;
                int num_jr = jit_max_int(0, jit_min_int(nc_panels, dr->slice.num_panels - lp_off));
                dr->lp_off = lp_off;
                dr->num_jr = num_jr;
                dr->num_ic = num_ic;
                if (num_jr > 0) {
                    int tg = grp_size[my_grp];
                    int jrc = 1;
                    if (num_ic < 2 * tg) {
                        jrc = jit_min_int(num_jr, (2 * tg + num_ic - 1) / jit_max_int(1, num_ic));
                        int cap_jrc = V18_MAX_TASKS_PER_DOM / jit_max_int(1, num_ic);
                        if (jrc > cap_jrc) {
                            jrc = jit_max_int(1, cap_jrc);
                        }
                    }
                    dr->jr_chunks = jrc;
                    dr->num_tasks = num_ic * jrc;
                } else {
                    dr->jr_chunks = 1;
                    dr->num_tasks = 0;
                }
            }
            #pragma omp barrier

            for (int kb_lo = 0; kb_lo < total_pc_steps; kb_lo += batch_k) {
                int blen = jit_min_int(batch_k, total_pc_steps - kb_lo);
                /* Serpentine (Zig-Zag) row-block order reverses direction on odd outer sweeps! */
                bool reverse_ic = use_snake && ((sweep_idx & 1) != 0);
                ++sweep_idx;

                if (local_tid == 0) {
                    struct v18_dom_runtime *dr = &ws->dom[my_grp];
                    atomic_store_explicit(&dr->cursor.val, 0, memory_order_relaxed);
                    if (!packed_B) {
                        for (int b = 0; b < blen; ++b) {
                            for (int jp = 0; jp < dr->num_jr; ++jp) {
                                atomic_store_explicit(&dr->panel_state[b][jp].val, 0,
                                                      memory_order_relaxed);
                            }
                        }
                    }
                }
                #pragma omp barrier

                v18_drain_batch_domain(ws, my_grp, kb_lo, blen, reverse_ic,
                                       M, N, K, mc, mr, nr, kc, A, lda, B, ldb,
                                       packed_B, dst_C, dst_ldc, a_buf_all,
                                       dst_ep, dst_nt, &local_nt);
                for (int off = 1; off < ngroups; ++off) {
                    int victim = (my_grp + off) % ngroups;
                    v18_drain_batch_domain(ws, victim, kb_lo, blen, reverse_ic,
                                           M, N, K, mc, mr, nr, kc, A, lda, B, ldb,
                                           packed_B, dst_C, dst_ldc, a_buf_all,
                                           dst_ep, dst_nt, &local_nt);
                }
                #pragma omp barrier
            }
        }

        if (local_c_acc) {
            jit_mt_apply_c_acc_epilogue_team(tid, nthreads, M, N, c_acc, C, ldc, epilogue);
        }

        if (local_nt) {
            v18_sfence();
            atomic_store_explicit(&any_nt_issued, 1, memory_order_relaxed);
        }
    }

    if (atomic_load_explicit(&any_nt_issued, memory_order_relaxed)) {
        v18_sfence();
        atomic_fetch_add_explicit(&g_v18_nt_calls, 1ull, memory_order_relaxed);
    }
}

unsigned long long sgemm_v18_nt_calls(void) {
    return atomic_load_explicit(&g_v18_nt_calls, memory_order_relaxed);
}

void sgemm_compute_prepacked(int M, int N, int K,
                             const float *A, int lda,
                             const struct sgemm_packed_b *packed_B,
                             float *C, int ldc,
                             const struct sgemm_epilogue *epilogue) {
    if (!packed_B || packed_B->magic != V18_PACKED_MAGIC) {
        fprintf(stderr, "sgemm_compute_prepacked: invalid or null packed_B handle\n");
        abort();
    }
    if (packed_B->K != K || packed_B->N != N) {
        fprintf(stderr, "sgemm_compute_prepacked: handle (K=%d,N=%d) mismatches call (K=%d,N=%d)\n",
                packed_B->K, packed_B->N, K, N);
        abort();
    }
    if (!sgemm_validate_a_c_ex(M, N, K, A, lda, C, ldc, epilogue)) {
        return;
    }
    size_t c_bytes = ((size_t)(M - 1) * (size_t)ldc + (size_t)N) * sizeof(float);
    if (sgemm_ranges_overlap((uintptr_t)packed_B, packed_B->mmap_bytes, (uintptr_t)C, c_bytes)) {
        fprintf(stderr, "sgemm_compute_prepacked: packed_B overlaps writable C\n");
        abort();
    }
    if (K == 0 || (epilogue && epilogue->alpha == 0.0f)) {
        sgemm_apply_zero_k_epilogue(M, N, C, ldc, epilogue);
        return;
    }
    v18_run_core(M, N, K, A, lda, NULL, 0, packed_B, C, ldc, epilogue, true);
}

void omp_prepack_nt_sgemm_ex(int M, int N, int K,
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
    v18_run_core(M, N, K, A, lda, B, ldb, NULL, C, ldc, epilogue, true);
}

void omp_prepack_nt_nont_sgemm_ex(int M, int N, int K,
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
    v18_run_core(M, N, K, A, lda, B, ldb, NULL, C, ldc, epilogue, false);
}

void omp_prepack_nt_sgemm(int N, const float *restrict A, const float *restrict B,
                          float *restrict C) {
    if (!sgemm_validate(N, A, B, C)) {
        return;
    }
    omp_prepack_nt_sgemm_ex(N, N, N, A, N, B, N, C, N, NULL);
}
