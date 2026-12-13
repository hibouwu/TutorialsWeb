#define _GNU_SOURCE

#include "jit_solver.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
static inline void cpuid_count(uint32_t leaf, uint32_t subleaf,
                               uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    __asm__ __volatile__("cpuid"
                         : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
                         : "a"(leaf), "c"(subleaf));
}

static inline uint64_t xgetbv_u64(uint32_t idx) {
    uint32_t eax = 0;
    uint32_t edx = 0;
    /* xgetbv = 0F 01 D0 */
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(idx));
    return ((uint64_t)edx << 32) | eax;
}
#endif

static void probe_cpuid_cache_leaf(uint32_t leaf, struct jit_hw_info *hw) {
#if defined(__x86_64__) || defined(_M_X64)
    for (uint32_t sub = 0; sub < 16; ++sub) {
        uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
        cpuid_count(leaf, sub, &eax, &ebx, &ecx, &edx);
        uint32_t cache_type = eax & 0x1Fu;
        if (cache_type == 0) {
            break;
        }
        /* Only Data (1) or Unified (3) caches. */
        if (cache_type != 1u && cache_type != 3u) {
            continue;
        }
        uint32_t level = (eax >> 5) & 0x7u;
        uint32_t line  = (ebx & 0xFFFu) + 1u;
        uint32_t parts = ((ebx >> 12) & 0x3FFu) + 1u;
        uint32_t ways  = ((ebx >> 22) & 0x3FFu) + 1u;
        uint32_t sets  = ecx + 1u;
        size_t bytes   = (size_t)ways * (size_t)parts * (size_t)line * (size_t)sets;

        if (level == 1 && hw->l1d_bytes == 0) {
            hw->l1d_bytes = bytes;
            hw->l1d_ways  = (int)ways;
            hw->l1d_line  = (int)line;
        } else if (level == 2 && hw->l2_bytes == 0) {
            hw->l2_bytes = bytes;
            hw->l2_ways  = (int)ways;
        } else if (level == 3 && hw->l3_bytes == 0) {
            hw->l3_bytes = bytes;
        }
    }
#else
    (void)leaf;
    (void)hw;
#endif
}

static int read_sysfs_str(const char *path, char *buf, size_t cap) {
    if (cap < 2u) {
        return -1;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return -1;
    }
    ssize_t got = read(fd, buf, cap - 1u);
    close(fd);
    if (got <= 0) {
        return -1;
    }
    size_t n = (size_t)got;
    buf[n] = '\0';
    for (size_t i = 0; i < n; ++i) {
        if (buf[i] == '\n' || buf[i] == '\r') {
            buf[i] = '\0';
            n = i;
            break;
        }
    }
    while (n > 0 && buf[n - 1] == ' ') {
        buf[--n] = '\0';
    }
    return 0;
}

static size_t parse_cache_size(const char *s) {
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (!end || end == s) {
        return 0;
    }
    if (*end == 'K' || *end == 'k') {
        return (size_t)val * 1024u;
    }
    if (*end == 'M' || *end == 'm') {
        return (size_t)val * 1024u * 1024u;
    }
    return (size_t)val;
}

static void probe_sysfs_caches(struct jit_hw_info *hw) {
    char path[160];
    char buf[64];

    for (int idx = 0; idx < 8; ++idx) {
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/type", idx);
        if (read_sysfs_str(path, buf, sizeof(buf)) != 0) {
            continue;
        }
        if (strcmp(buf, "Data") != 0 && strcmp(buf, "Unified") != 0) {
            continue;
        }

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/level", idx);
        if (read_sysfs_str(path, buf, sizeof(buf)) != 0) {
            continue;
        }
        int level = atoi(buf);

        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/size", idx);
        size_t bytes = (read_sysfs_str(path, buf, sizeof(buf)) == 0) ? parse_cache_size(buf) : 0;

        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/ways_of_associativity", idx);
        int ways = (read_sysfs_str(path, buf, sizeof(buf)) == 0) ? atoi(buf) : 0;

        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/coherency_line_size", idx);
        int line = (read_sysfs_str(path, buf, sizeof(buf)) == 0) ? atoi(buf) : 64;

        if (level == 1 && hw->l1d_bytes == 0 && bytes > 0) {
            hw->l1d_bytes = bytes;
            hw->l1d_ways  = (ways > 0) ? ways : 8;
            hw->l1d_line  = (line > 0) ? line : 64;
        } else if (level == 2 && hw->l2_bytes == 0 && bytes > 0) {
            hw->l2_bytes = bytes;
            hw->l2_ways  = (ways > 0) ? ways : 8;
        } else if (level == 3 && hw->l3_bytes == 0 && bytes > 0) {
            hw->l3_bytes = bytes;
        }
    }
}

void jit_detect_hw(struct jit_hw_info *hw) {
    memset(hw, 0, sizeof(*hw));

#if defined(__x86_64__) || defined(_M_X64)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cpuid_count(0, 0, &eax, &ebx, &ecx, &edx);
    uint32_t max_basic = eax;

    if (max_basic >= 1u) {
        cpuid_count(1, 0, &eax, &ebx, &ecx, &edx);
        int has_osxsave = (int)((ecx >> 27) & 1u);
        int has_avx     = (int)((ecx >> 28) & 1u);
        int has_fma     = (int)((ecx >> 12) & 1u);

        if (has_osxsave && has_avx && has_fma && max_basic >= 7u) {
            uint64_t xcr0 = xgetbv_u64(0);
            int ymm_os_ok = ((xcr0 & 0x6u) == 0x6u);
            int zmm_os_ok = ((xcr0 & 0xE6u) == 0xE6u);

            cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
            if (ymm_os_ok && ((ebx >> 5) & 1u)) {
                hw->has_avx2 = 1;
            }
            if (hw->has_avx2 && zmm_os_ok && ((ebx >> 16) & 1u)) {
                hw->has_avx512f = 1;
            }
        }
    }

    if (max_basic >= 4u) {
        probe_cpuid_cache_leaf(4u, hw);
    }
    if (hw->l1d_bytes == 0 || hw->l2_bytes == 0 || hw->l3_bytes == 0) {
        cpuid_count(0x80000000u, 0, &eax, &ebx, &ecx, &edx);
        if (eax >= 0x8000001Du) {
            probe_cpuid_cache_leaf(0x8000001Du, hw);
        }
    }
#endif

    if (hw->l1d_bytes == 0 || hw->l2_bytes == 0 || hw->l3_bytes == 0) {
        probe_sysfs_caches(hw);
    }

    /* Conservative fallbacks if running under a stripped hypervisor without sysfs cache info. */
    if (hw->l1d_bytes < 16384u)   { hw->l1d_bytes = 32768u; }
    if (hw->l1d_ways < 2)         { hw->l1d_ways  = 8; }
    if (hw->l1d_line < 32)        { hw->l1d_line  = 64; }
    if (hw->l2_bytes < 131072u)   { hw->l2_bytes  = 524288u; }
    if (hw->l2_ways < 2)          { hw->l2_ways   = 8; }
    if (hw->l3_bytes < 1048576u)  { hw->l3_bytes  = 8388608u; }

    /* Optional deterministic ISA override for cross-ISA / scalar-fallback testing. */
    const char *force_isa = getenv("SGEMM_JIT_ISA");
    if (force_isa && force_isa[0] != '\0') {
        if (!strcmp(force_isa, "avx512")) {
            if (!hw->has_avx512f) {
                hw->has_avx2 = 0; /* fail fast rather than silently substituting AVX2 */
            }
        } else if (!strcmp(force_isa, "avx2")) {
            hw->has_avx512f = 0;
        } else if (!strcmp(force_isa, "scalar") || !strcmp(force_isa, "none")) {
            hw->has_avx512f = 0;
            hw->has_avx2 = 0;
        }
    }
}

/* ---------- BLOCKING_MODEL analytical candidate generator ---------- */

static int clamp_int(int v, int lo, int hi) {
    if (v < lo) { return lo; }
    if (v > hi) { return hi; }
    return v;
}

static int parse_env_int_strict(const char *name, int lo, int hi, int *out_val) {
    const char *s = getenv(name);
    if (!s || s[0] == '\0') {
        return 0;
    }
    if (s[0] < '0' || s[0] > '9') {
        fprintf(stderr, "jit_solver: invalid %s=%s (expected integer in [%d, %d])\n", name, s, lo, hi);
        abort();
    }
    char *endp = NULL;
    errno = 0;
    long v = strtol(s, &endp, 10);
    if (errno != 0 || endp == s || *endp != '\0' || v < (long)lo || v > (long)hi) {
        fprintf(stderr, "jit_solver: invalid %s=%s (expected integer in [%d, %d])\n", name, s, lo, hi);
        abort();
    }
    *out_val = (int)v;
    return 1;
}

static int round_nearest_mult(int v, int m) {
    int q = (v + m / 2) / m;
    if (q < 1) { q = 1; }
    return q * m;
}

static int round_down_mult(int v, int m) {
    int q = v / m;
    if (q < 1) { q = 1; }
    return q * m;
}

enum analytical_regime {
    REGIME_L1_ANCHOR = 0, /* BLOCKING_MODEL §4.1 dual-branch L1d anchor */
    REGIME_DEEP_L2   = 1  /* BLOCKING_MODEL §4.2-4.3 L2-streaming deep anchor */
};

struct candidate_cfg {
    enum jit_isa isa;
    int mr;
    int nr;
    int mc;
    int nc;
    int kc;
};

static struct candidate_cfg make_analytical_candidate(const struct jit_hw_info *hw,
                                                      enum jit_isa isa, int mr, int nr,
                                                      enum analytical_regime regime) {
    struct candidate_cfg c;
    c.isa = isa;
    c.mr  = mr;
    c.nr  = nr;

    if (regime == REGIME_L1_ANCHOR || hw->l2_bytes < 512u * 1024u) {
        /* §4.1 Dual-branch L1d anchor: integer way center when C_Ar >= 1, else byte fallback. */
        size_t way_bytes = hw->l1d_bytes / (size_t)hw->l1d_ways;
        int usable_ways = (hw->l1d_ways > 1) ? (hw->l1d_ways - 1) : 1;
        int c_ar_way = (int)((double)usable_ways / (1.0 + (double)nr / (double)mr));
        int kc_raw;
        if (c_ar_way >= 1) {
            kc_raw = (int)(((size_t)c_ar_way * way_bytes) / (4u * (size_t)mr));
        } else {
            kc_raw = (int)(((size_t)usable_ways * way_bytes) / (4u * (size_t)(mr + nr)));
        }
        c.kc = clamp_int(round_nearest_mult(kc_raw, 32), 64, 512);

        /* MC from L2 / 54-page L1-DTLB anchor around 128 rows. */
        int mc_dtlb = (54 * 4096) / (4 * c.kc);
        int mc_target = clamp_int(mc_dtlb < 128 ? mc_dtlb : 128, 2 * mr, 256);
        c.mc = round_nearest_mult(mc_target, mr);

        /* NC from L3 budget (0.15 * S_L3), capped at 2048. */
        int nc_raw = (int)((0.15 * (double)hw->l3_bytes) / (4.0 * (double)c.kc));
        c.nc = round_down_mult(clamp_int(nc_raw, 256, 2048), nr);
    } else {
        /* §4.2-4.3 L2-streaming deep regime: |A_c| + |B_r| ~= 0.43 * S_L2 at MC ~= 128. */
        c.mc = round_nearest_mult(128, mr);
        int kc_raw = (int)((0.43 * (double)hw->l2_bytes) / (4.0 * (double)(c.mc + nr)));
        c.kc = clamp_int(round_nearest_mult(kc_raw, 128), 256, 1024);

        /* NC from L3 budget (0.20 * S_L3), capped at 2048. */
        int nc_raw = (int)((0.20 * (double)hw->l3_bytes) / (4.0 * (double)c.kc));
        c.nc = round_down_mult(clamp_int(nc_raw, 256, 2048), nr);
    }
    return c;
}

static size_t append_unique_candidate(struct candidate_cfg *list, size_t n,
                                      struct candidate_cfg cand) {
    for (size_t i = 0; i < n; ++i) {
        if (list[i].isa == cand.isa && list[i].mr == cand.mr && list[i].nr == cand.nr &&
            list[i].mc == cand.mc && list[i].nc == cand.nc && list[i].kc == cand.kc) {
            return n;
        }
    }
    list[n] = cand;
    return n + 1u;
}

/* ---------- Isolated mmap micro-calibration on (120 x 192 x 256) ---------- */

enum {
    CAL_M = 120, /* lcm(4, 5, 6, 8, 12) = 120: zero row-tail bias across all candidate shapes */
    CAL_N = 192, /* multiple of 8, 16, 32: zero col-tail bias across all candidate shapes */
    CAL_K = 256, /* hot L2 depth isolating execution pipeline & downclocking across shapes */
    CAL_PAIRS = 3 /* 3 forward + reverse AB..BA pairs cancel frequency ramp-up drift */
};

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static size_t cal_panel_stride(int depth, int width) {
    size_t raw = (size_t)depth * (size_t)width;
    return (raw + 15u) & ~(size_t)15u;
}

static void cal_run_once(const struct candidate_cfg *cfg, jit_packed_fn kern,
                         const float *A, const float *B, float *C, float *pa, float *pb) {
    int mr = cfg->mr;
    int nr = cfg->nr;
    int depth = CAL_K;
    size_t b_step = cal_panel_stride(depth, nr);
    size_t a_step = cal_panel_stride(depth, mr);

    for (int jr = 0; jr < CAL_N; jr += nr) {
        float *dst = pb + (size_t)(jr / nr) * b_step;
        const float *src = B + jr;
        if (nr == 32) {
            for (int p = 0; p < depth; ++p) {
                memcpy(dst + (size_t)p * 32, src + (size_t)p * CAL_N, 32 * sizeof(float));
            }
        } else if (nr == 16) {
            for (int p = 0; p < depth; ++p) {
                memcpy(dst + (size_t)p * 16, src + (size_t)p * CAL_N, 16 * sizeof(float));
            }
        } else {
            for (int p = 0; p < depth; ++p) {
                memcpy(dst + (size_t)p * 8, src + (size_t)p * CAL_N, 8 * sizeof(float));
            }
        }
    }

    for (int ir = 0; ir < CAL_M; ir += mr) {
        float *dst = pa + (size_t)(ir / mr) * a_step;
        const float *as = A + (size_t)ir * CAL_K;
        if (mr == 4) {
            for (int p = 0; p < depth; ++p) {
                for (int r = 0; r < 4; ++r) { dst[(size_t)p * 4 + r] = as[(size_t)r * CAL_K + p]; }
            }
        } else if (mr == 5) {
            for (int p = 0; p < depth; ++p) {
                for (int r = 0; r < 5; ++r) { dst[(size_t)p * 5 + r] = as[(size_t)r * CAL_K + p]; }
            }
        } else if (mr == 6) {
            for (int p = 0; p < depth; ++p) {
                for (int r = 0; r < 6; ++r) { dst[(size_t)p * 6 + r] = as[(size_t)r * CAL_K + p]; }
            }
        } else if (mr == 8) {
            for (int p = 0; p < depth; ++p) {
                for (int r = 0; r < 8; ++r) { dst[(size_t)p * 8 + r] = as[(size_t)r * CAL_K + p]; }
            }
        } else if (mr == 12) {
            for (int p = 0; p < depth; ++p) {
                for (int r = 0; r < 12; ++r) { dst[(size_t)p * 12 + r] = as[(size_t)r * CAL_K + p]; }
            }
        } else {
            for (int p = 0; p < depth; ++p) {
                for (int r = 0; r < mr; ++r) { dst[(size_t)p * mr + r] = as[(size_t)r * CAL_K + p]; }
            }
        }
    }

    const void *fk = (const void *)(uintptr_t)1u;
    size_t ldc_bytes = (size_t)CAL_N * sizeof(float);
    /* Repeat hot-panel compute twice per packed buffer to match large-matrix compute/pack ratio. */
    for (int pass = 0; pass < 2; ++pass) {
        for (int jr = 0; jr < CAL_N; jr += nr) {
            const float *bp = pb + (size_t)(jr / nr) * b_step;
            for (int ir = 0; ir < CAL_M; ir += mr) {
                const float *ap = pa + (size_t)(ir / mr) * a_step;
                kern(depth, ap, bp, C + (size_t)ir * CAL_N + jr, ldc_bytes, fk);
            }
        }
    }
}

static int try_parse_frozen_plan(const char *spec, struct jit_solved_plan *plan) {
    char isa_tok[32];
    int mr = 0, nr = 0, mc = 0, nc = 0, kc = 0, sup_mr = 0, sup_nr = 0, sup_max = 0;
    int mc_lo = 0, mc_hi = 0, l3dom = 0, is_mt_auto = 0;
    int parsed_mt_sup = -1;
    if (!spec) {
        return -1;
    }
    if (sscanf(spec, "%31s %dx%d/%dx%dx%d sup%dx%d<=%d mtsup<=%d",
               isa_tok, &mr, &nr, &mc, &nc, &kc, &sup_mr, &sup_nr, &sup_max, &parsed_mt_sup) >= 9) {
        is_mt_auto = 0;
    } else if (sscanf(spec, "%31s %dx%d/auto(%d..%d)x%dx%d l3dom=%d sup%dx%d<=%d mtsup<=%d",
                      isa_tok, &mr, &nr, &mc_lo, &mc_hi, &nc, &kc, &l3dom,
                      &sup_mr, &sup_nr, &sup_max, &parsed_mt_sup) >= 11) {
        mc = (mr > 0) ? (2 * mr) : mc_lo;
        is_mt_auto = 1;
    } else {
        return -1;
    }

    enum jit_isa isa;
    int lanes, max_acc;
    const char *force_isa = getenv("SGEMM_JIT_ISA");
    if (!strcmp(isa_tok, "jit-avx512") || !strcmp(isa_tok, "avx512")) {
        if (!plan->hw.has_avx512f) { return -1; }
        if (force_isa && force_isa[0] != '\0' && strcmp(force_isa, "avx512") != 0) { return -1; }
        isa = JIT_ISA_AVX512;
        lanes = 16;
        max_acc = 24;
    } else if (!strcmp(isa_tok, "jit-avx2") || !strcmp(isa_tok, "avx2")) {
        if (!plan->hw.has_avx2) { return -1; }
        if (force_isa && force_isa[0] != '\0' && strcmp(force_isa, "avx2") != 0) { return -1; }
        isa = JIT_ISA_AVX2;
        lanes = 8;
        max_acc = 12;
    } else {
        return -1;
    }

    if ((nr != lanes && nr != 2 * lanes) || sup_nr != nr) {
        return -1;
    }
    int groups = nr / lanes;
    if (mr < 1 || mr > JIT_MAX_MR || mr > max_acc / groups) {
        return -1;
    }
    if (sup_mr < 1 || sup_mr > JIT_MAX_SUP_MR || sup_mr > max_acc / groups) {
        return -1;
    }
    if (mc < 1 || mc > 46340 || nc < 1 || nc > 46340 || kc < 1 || kc > 46340 ||
        sup_max < 0 || sup_max > 46340) {
        return -1;
    }

    plan->isa        = isa;
    plan->mr         = mr;
    plan->nr         = nr;
    plan->mc         = mc;
    plan->nc         = nc;
    plan->kc         = kc;
    plan->sup_mr     = sup_mr;
    plan->sup_max_n  = sup_max;
    plan->mt_sup_max_n = (parsed_mt_sup >= 0 && parsed_mt_sup <= 4096)
        ? parsed_mt_sup
        : ((sup_max < 64) ? sup_max : 64);
    int has_mt_sup_override = (parsed_mt_sup >= 0 && parsed_mt_sup <= 4096);
    if (parse_env_int_strict("SGEMM_JIT_MT_SUP_MAX", 0, 4096, &plan->mt_sup_max_n)) {
        has_mt_sup_override = 1;
    }
    plan->fixed_mc   = is_mt_auto ? 0 : 1;
    plan->pfa_lines  = 0;
    plan->pfb_lines  = 0;
    plan->cal_gflops = 0.0;
    if (is_mt_auto) {
        if (has_mt_sup_override) {
            snprintf(plan->params_str, sizeof(plan->params_str),
                     "%s %dx%d/auto(%d..%d)x%dx%d l3dom=%d sup%dx%d<=%d mtsup<=%d",
                     (isa == JIT_ISA_AVX512) ? "jit-avx512" : "jit-avx2",
                     mr, nr, mr, 4 * mr, nc, kc,
                     (l3dom > 0) ? l3dom : 1, sup_mr, nr, sup_max, plan->mt_sup_max_n);
        } else {
            snprintf(plan->params_str, sizeof(plan->params_str),
                     "%s %dx%d/auto(%d..%d)x%dx%d l3dom=%d sup%dx%d<=%d",
                     (isa == JIT_ISA_AVX512) ? "jit-avx512" : "jit-avx2",
                     mr, nr, mr, 4 * mr, nc, kc,
                     (l3dom > 0) ? l3dom : 1, sup_mr, nr, sup_max);
        }
    } else {
        if (has_mt_sup_override) {
            snprintf(plan->params_str, sizeof(plan->params_str),
                     "%s %dx%d/%dx%dx%d sup%dx%d<=%d mtsup<=%d",
                     (isa == JIT_ISA_AVX512) ? "jit-avx512" : "jit-avx2",
                     mr, nr, mc, nc, kc, sup_mr, nr, sup_max, plan->mt_sup_max_n);
        } else {
            snprintf(plan->params_str, sizeof(plan->params_str),
                     "%s %dx%d/%dx%dx%d sup%dx%d<=%d",
                     (isa == JIT_ISA_AVX512) ? "jit-avx512" : "jit-avx2",
                     mr, nr, mc, nc, kc, sup_mr, nr, sup_max);
        }
    }
    return 0;
}

int jit_solve_1t(struct jit_solved_plan *plan) {
    memset(plan, 0, sizeof(*plan));
    jit_detect_hw(&plan->hw);
    if (!plan->hw.has_avx512f && !plan->hw.has_avx2) {
        return -1;
    }

    /*
     * Optional pre-frozen plan (used by scripts/profile.py across multi-process PMU groups so
     * every perf stat subprocess runs the exact same tile with zero micro-calibration FLOPs).
     */
    const char *frozen = getenv("SGEMM_JIT_PLAN");
    if (frozen && frozen[0] != '\0' && try_parse_frozen_plan(frozen, plan) == 0) {
        return 0;
    }

    const char *force_isa = getenv("SGEMM_JIT_ISA");
    int strict_avx512 = (force_isa && !strcmp(force_isa, "avx512"));

    /*
     * Macro-blocking (mc, nc, kc) is solved analytically from CPUID cache capacities
     * (BLOCKING_MODEL.md §4.1-4.3: L2-streaming deep regime when S_L2 >= 512 KiB, else L1 anchor),
     * because multi-MiB C-eviction penalties at N >= 1024 cannot be observed in a tiny probe.
     * Micro-calibration then selects the fastest (isa, mr, nr) register tile using symmetric
     * forward/reverse AB..BA rounds (cancelling OS frequency ramp-up and guarding against
     * AVX-512 license downclocking unless SGEMM_JIT_ISA=avx512 explicitly restricts to AVX-512).
     */
    struct candidate_cfg cands[8];
    size_t ncands = 0;

    if (plan->hw.has_avx512f) {
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX512, 6, 32, REGIME_DEEP_L2));
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX512, 8, 32, REGIME_DEEP_L2));
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX512, 4, 32, REGIME_DEEP_L2));
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX512, 12, 32, REGIME_DEEP_L2));
        if (!strict_avx512) {
            ncands = append_unique_candidate(cands, ncands,
                make_analytical_candidate(&plan->hw, JIT_ISA_AVX2, 6, 16, REGIME_DEEP_L2));
        }
    } else {
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX2, 6, 16, REGIME_DEEP_L2));
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX2, 5, 16, REGIME_DEEP_L2));
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX2, 4, 16, REGIME_DEEP_L2));
        ncands = append_unique_candidate(cands, ncands,
            make_analytical_candidate(&plan->hw, JIT_ISA_AVX2, 8, 8, REGIME_DEEP_L2));
    }

    size_t a_floats  = ((size_t)CAL_M * CAL_K + 15u) & ~(size_t)15u;
    size_t b_floats  = ((size_t)CAL_K * CAL_N + 15u) & ~(size_t)15u;
    size_t c_floats  = ((size_t)CAL_M * CAL_N + 15u) & ~(size_t)15u;
    size_t pa_floats = 256u * 1024u / sizeof(float);
    size_t pb_floats = 256u * 1024u / sizeof(float);
    size_t total_bytes = (a_floats + b_floats + c_floats + pa_floats + pb_floats) * sizeof(float) + 512u;

    size_t best_idx = 0;
    double best_gflops = 0.0;

    struct jit_arena cal_arena;
    void *cal_mem = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (cal_mem != MAP_FAILED && jit_arena_init(&cal_arena, 16384u) == 0) {
        ptrdiff_t offs[8];
        jit_packed_fn kerns[8];
        int emit_ok = 1;
        for (size_t i = 0; i < ncands; ++i) {
            offs[i] = jit_emit_packed_kernel(&cal_arena, cands[i].isa, cands[i].mr, cands[i].nr,
                                             JIT_COL_FULL, 0, 0);
            if (offs[i] < 0) { emit_ok = 0; }
        }
        if (emit_ok && jit_arena_seal(&cal_arena) == 0) {
            for (size_t i = 0; i < ncands; ++i) {
                void *p = cal_arena.base + offs[i];
                memcpy(&kerns[i], &p, sizeof(kerns[i]));
            }

            float *A  = (float *)cal_mem;
            float *B  = A  + a_floats;
            float *C  = B  + b_floats;
            float *pa = C  + c_floats;
            float *pb = pa + pa_floats;

            for (size_t i = 0; i < (size_t)CAL_M * CAL_K; ++i) {
                A[i] = (float)((int)(i % 17u) - 8) * 0.125f;
            }
            for (size_t i = 0; i < (size_t)CAL_K * CAL_N; ++i) {
                B[i] = (float)((int)(i % 13u) - 6) * 0.125f;
            }

            /* Warmup pass across all candidates to wake core clock & touch pages. */
            for (size_t i = 0; i < ncands; ++i) {
                cal_run_once(&cands[i], kerns[i], A, B, C, pa, pb);
            }

            uint64_t samples[8][2 * CAL_PAIRS];
            for (int pair = 0; pair < CAL_PAIRS; ++pair) {
                for (size_t i = 0; i < ncands; ++i) {
                    uint64_t t0 = monotonic_ns();
                    cal_run_once(&cands[i], kerns[i], A, B, C, pa, pb);
                    uint64_t t1 = monotonic_ns();
                    samples[i][2 * pair] = (t1 > t0) ? (t1 - t0) : 1ull;
                }
                for (size_t rev = 0; rev < ncands; ++rev) {
                    size_t i = ncands - 1u - rev;
                    uint64_t t0 = monotonic_ns();
                    cal_run_once(&cands[i], kerns[i], A, B, C, pa, pb);
                    uint64_t t1 = monotonic_ns();
                    samples[i][2 * pair + 1] = (t1 > t0) ? (t1 - t0) : 1ull;
                }
            }

            double flops = 2.0 * 2.0 * (double)CAL_M * (double)CAL_N * (double)CAL_K;
            size_t best_512_idx = 0, best_avx2_idx = 0;
            double best_512_gf = 0.0, best_avx2_gf = 0.0;
            for (size_t i = 0; i < ncands; ++i) {
                for (int a = 0; a < 2 * CAL_PAIRS; ++a) {
                    for (int b = a + 1; b < 2 * CAL_PAIRS; ++b) {
                        if (samples[i][b] < samples[i][a]) {
                            uint64_t tmp = samples[i][a];
                            samples[i][a] = samples[i][b];
                            samples[i][b] = tmp;
                        }
                    }
                }
                /* 2nd-fastest of 6 AB..BA runs rejects one-sided OS interrupt spikes cleanly.
                 * Candidate 0 in each ISA group is the analytical 1T prior (6x32 on AVX-512,
                 * 6x16 on AVX2); require >2.5% gain to override so probe jitter cannot flip
                 * into 24-ZMM 12x32 scheduler stalls at large N. */
                uint64_t clean_ns = samples[i][1];
                double gf = flops / (double)(clean_ns ? clean_ns : 1ull);
                if (cands[i].isa == JIT_ISA_AVX512) {
                    if (best_512_gf == 0.0 || gf > 1.025 * best_512_gf) {
                        best_512_gf = gf;
                        best_512_idx = i;
                    }
                } else {
                    if (best_avx2_gf == 0.0 || gf > 1.025 * best_avx2_gf) {
                        best_avx2_gf = gf;
                        best_avx2_idx = i;
                    }
                }
            }
            /* Only downgrade AVX-512 -> AVX2 if AVX2 wins by >5% (real frequency-license drop). */
            if (best_512_gf > 0.0 && !(best_avx2_gf > 1.05 * best_512_gf)) {
                best_idx = best_512_idx;
                best_gflops = best_512_gf;
            } else if (best_avx2_gf > 0.0) {
                best_idx = best_avx2_idx;
                best_gflops = best_avx2_gf;
            }
        }
        jit_arena_free(&cal_arena);
    }
    if (cal_mem != MAP_FAILED) {
        munmap(cal_mem, total_bytes);
    }

    struct candidate_cfg win = cands[best_idx];
    plan->isa        = win.isa;
    plan->mr         = win.mr;
    plan->nr         = win.nr;
    plan->mc         = win.mc;
    plan->nc         = win.nc;
    plan->kc         = win.kc;
    plan->pfa_lines  = 0;
    plan->pfb_lines  = 0;
    plan->cal_gflops = best_gflops;

    /* SUP unpacked direct tile height: 6 rows (12 vector accumulators on 2-group tiles). */
    plan->sup_mr = JIT_MAX_SUP_MR;

    /*
     * Analytical SUP direct threshold from L1d working-set & set-associativity:
     *   1) N * (nr + sup_mr) * 4 <= 0.75 * S_L1 (one N x nr B panel + sup_mr x N A strip fit in L1d)
     *   2) 4 * N <= (S_L1 / W_L1) / 8 = 512 B (N <= 128 on 4 KiB/way L1d) avoids power-of-two
     *      intra-strip L1d set-associativity thrashing before strided A reads lose to pack_a.
     */
    size_t way_bytes = plan->hw.l1d_bytes / (size_t)plan->hw.l1d_ways;
    int cap_l1 = (int)((0.75 * (double)plan->hw.l1d_bytes) /
                       (4.0 * (double)(plan->nr + plan->sup_mr)));
    int cap_set = (int)(way_bytes / 32u); /* 4096 / 32 = 128 */
    int sup_max = (cap_l1 < cap_set) ? cap_l1 : cap_set;
    sup_max = clamp_int(round_down_mult(sup_max, 32), 32, 192);

    (void)parse_env_int_strict("SGEMM_JIT_SUP_MAX", 0, 4096, &sup_max);
    plan->sup_max_n = sup_max;
    plan->mt_sup_max_n = (sup_max < 64) ? sup_max : 64;
    (void)parse_env_int_strict("SGEMM_JIT_MT_SUP_MAX", 0, 4096, &plan->mt_sup_max_n);
    plan->fixed_mc = 0;

    snprintf(plan->params_str, sizeof(plan->params_str),
             "%s %dx%d/%dx%dx%d sup%dx%d<=%d",
             (plan->isa == JIT_ISA_AVX512) ? "jit-avx512" : "jit-avx2",
             plan->mr, plan->nr, plan->mc, plan->nc, plan->kc,
             plan->sup_mr, plan->nr, plan->sup_max_n);
    return 0;
}

/* ---------- Physical Core / SMT / L3 (CCD) Topology & Multi-Core Solver ---------- */

static pthread_once_t g_topo_once = PTHREAD_ONCE_INIT;
static struct jit_cpu_topo g_topo;

static void detect_topo_once(void) {
    memset(&g_topo, 0, sizeof(g_topo));
    int seen_l3[JIT_MAX_CPUS];
    int n_l3 = 0;
    int seen_core_key[JIT_MAX_CPUS];
    int n_cores = 0;

    char path[160];
    char buf[64];

    for (int cpu = 0; cpu < JIT_MAX_CPUS; ++cpu) {
        g_topo.cpu_domain[cpu] = 0;
        g_topo.cpu_phys_core[cpu] = cpu;
        g_topo.cpu_is_primary[cpu] = 1;

        /* L3 cache domain ID (CCD on AMD Zen, LLC slice/package on Intel). */
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/id", cpu);
        if (read_sysfs_str(path, buf, sizeof(buf)) == 0) {
            int raw_l3 = atoi(buf);
            if (raw_l3 >= 0) {
                int dom = -1;
                for (int k = 0; k < n_l3; ++k) {
                    if (seen_l3[k] == raw_l3) {
                        dom = k;
                        break;
                    }
                }
                if (dom < 0 && n_l3 < JIT_MAX_CPUS) {
                    dom = n_l3;
                    seen_l3[n_l3++] = raw_l3;
                }
                if (dom >= 0) {
                    g_topo.cpu_domain[cpu] = (dom < JIT_MAX_DOMAINS) ? dom : (JIT_MAX_DOMAINS - 1);
                }
            }
        }

        /* Physical package + core_id to distinguish physical cores from SMT siblings. */
        int pkg = 0;
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        if (read_sysfs_str(path, buf, sizeof(buf)) == 0) {
            pkg = atoi(buf);
            if (pkg < 0) { pkg = 0; }
        }
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        if (read_sysfs_str(path, buf, sizeof(buf)) == 0) {
            int cid = atoi(buf);
            if (cid >= 0) {
                int key = pkg * 4096 + cid;
                int pcore = -1;
                for (int k = 0; k < n_cores; ++k) {
                    if (seen_core_key[k] == key) {
                        pcore = k;
                        break;
                    }
                }
                if (pcore < 0 && n_cores < JIT_MAX_CPUS) {
                    pcore = n_cores;
                    seen_core_key[n_cores++] = key;
                    g_topo.cpu_is_primary[cpu] = 1;
                } else {
                    g_topo.cpu_is_primary[cpu] = 0;
                }
                if (pcore >= 0) {
                    g_topo.cpu_phys_core[cpu] = pcore;
                }
            }
        }
    }

    g_topo.num_domains = (n_l3 > 0) ? (n_l3 < JIT_MAX_DOMAINS ? n_l3 : JIT_MAX_DOMAINS) : 1;
    g_topo.num_phys_cores = (n_cores > 0) ? n_cores : 1;
}

const struct jit_cpu_topo *jit_get_topology(void) {
    pthread_once(&g_topo_once, detect_topo_once);
    return &g_topo;
}

int jit_current_l3_domain(void) {
    const struct jit_cpu_topo *t = jit_get_topology();
    int cpu = sched_getcpu();
    if (cpu < 0 || cpu >= JIT_MAX_CPUS) {
        return 0;
    }
    return t->cpu_domain[cpu];
}

static struct candidate_cfg make_mt_candidate(const struct jit_hw_info *hw,
                                              enum jit_isa isa, int mr, int nr) {
    struct candidate_cfg c;
    c.isa = isa;
    c.mr  = mr;
    c.nr  = nr;
    c.mc  = 2 * mr;

    /*
     * BLOCKING_MODEL §5.2-6.2 multi-core shared-L3 anchor (calibrated by HM07-HM16, HM21):
     *   - With fine multi-core row blocks (MC <= 4*MR <= 32), private |A_c| + |B_r| at KC=512
     *     is <= 128 KiB (12.5% of 1 MiB L2), so KC scales as S_L2 / 2048 up to 512 (halving C
     *     accumulation RMW traffic and per-K-slab queue transitions relative to KC=256);
     *   - Per-CCD shared |B_c| stays strictly <= 10% of per-domain L3 capacity (3.0 MiB single-slot
     *     / 6.0 MiB dual-slot inside 32 MiB L3), rounded down to 8*NR panels (NC=1536 on Zen 4)
     *     and stepping down in 2*NR multiples on small-L3 (< 10 MiB) systems.
     */
    int kc_l2 = round_nearest_mult((int)(hw->l2_bytes / 2048u), 64);
    int kc_l3 = round_down_mult((int)((0.10 * (double)hw->l3_bytes) / (4.0 * 512.0)), 64);
    int kc_raw = (kc_l2 < kc_l3) ? kc_l2 : kc_l3;
    c.kc = clamp_int(kc_raw, 128, 512);

    int nc_raw = (int)((0.10 * (double)hw->l3_bytes) / (4.0 * (double)c.kc));
    int nc_quantum = 8 * nr;
    if (nc_raw >= 512) {
        c.nc = round_down_mult(clamp_int(nc_raw, 512, 2048), nc_quantum);
    } else {
        c.nc = round_down_mult(clamp_int(nc_raw, 2 * nr, 512), 2 * nr);
    }
    return c;
}

static pthread_once_t g_mt_base_once = PTHREAD_ONCE_INIT;
static struct jit_solved_plan g_mt_base_cached;
static int g_mt_base_cached_rc = -1;

static int jit_solve_mt_base_uncached(struct jit_solved_plan *plan) {
    memset(plan, 0, sizeof(*plan));
    jit_detect_hw(&plan->hw);
    (void)jit_get_topology();
    if (!plan->hw.has_avx512f && !plan->hw.has_avx2) {
        return -1;
    }

    const char *frozen = getenv("SGEMM_JIT_MT_PLAN");
    if (!frozen || frozen[0] == '\0') {
        frozen = getenv("SGEMM_JIT_PLAN");
    }
    if (frozen && frozen[0] != '\0' && try_parse_frozen_plan(frozen, plan) == 0) {
        return 0;
    }

    const char *force_isa = getenv("SGEMM_JIT_ISA");
    int strict_avx512 = (force_isa && !strcmp(force_isa, "avx512"));

    /*
     * Multi-core candidate tiles restrict MR <= 8 on AVX-512 (avoiding 24-ZMM 10.6-12.0% FP
     * scheduler stalls and preserving fine M/(MR*T) wave balance across 8-16 cores).
     */
    struct candidate_cfg cands[6];
    size_t ncands = 0;
    if (plan->hw.has_avx512f) {
        ncands = append_unique_candidate(cands, ncands,
                                         make_mt_candidate(&plan->hw, JIT_ISA_AVX512, 8, 32));
        ncands = append_unique_candidate(cands, ncands,
                                         make_mt_candidate(&plan->hw, JIT_ISA_AVX512, 6, 32));
        if (!strict_avx512) {
            ncands = append_unique_candidate(cands, ncands,
                                             make_mt_candidate(&plan->hw, JIT_ISA_AVX2, 6, 16));
        }
    } else {
        ncands = append_unique_candidate(cands, ncands,
                                         make_mt_candidate(&plan->hw, JIT_ISA_AVX2, 6, 16));
        ncands = append_unique_candidate(cands, ncands,
                                         make_mt_candidate(&plan->hw, JIT_ISA_AVX2, 5, 16));
        ncands = append_unique_candidate(cands, ncands,
                                         make_mt_candidate(&plan->hw, JIT_ISA_AVX2, 4, 16));
        ncands = append_unique_candidate(cands, ncands,
                                         make_mt_candidate(&plan->hw, JIT_ISA_AVX2, 8, 8));
    }

    size_t a_floats  = ((size_t)CAL_M * CAL_K + 15u) & ~(size_t)15u;
    size_t b_floats  = ((size_t)CAL_K * CAL_N + 15u) & ~(size_t)15u;
    size_t c_floats  = ((size_t)CAL_M * CAL_N + 15u) & ~(size_t)15u;
    size_t pa_floats = 256u * 1024u / sizeof(float);
    size_t pb_floats = 256u * 1024u / sizeof(float);
    size_t total_bytes = (a_floats + b_floats + c_floats + pa_floats + pb_floats) * sizeof(float) + 512u;

    size_t best_idx = 0;
    double best_gflops = 0.0;

    struct jit_arena cal_arena;
    void *cal_mem = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (cal_mem != MAP_FAILED && jit_arena_init(&cal_arena, 16384u) == 0) {
        ptrdiff_t offs[6];
        jit_packed_fn kerns[6];
        int emit_ok = 1;
        for (size_t i = 0; i < ncands; ++i) {
            offs[i] = jit_emit_packed_kernel(&cal_arena, cands[i].isa, cands[i].mr, cands[i].nr,
                                             JIT_COL_FULL, 0, 0);
            if (offs[i] < 0) { emit_ok = 0; }
        }
        if (emit_ok && jit_arena_seal(&cal_arena) == 0) {
            for (size_t i = 0; i < ncands; ++i) {
                void *p = cal_arena.base + offs[i];
                memcpy(&kerns[i], &p, sizeof(kerns[i]));
            }

            float *A  = (float *)cal_mem;
            float *B  = A  + a_floats;
            float *C  = B  + b_floats;
            float *pa = C  + c_floats;
            float *pb = pa + pa_floats;

            for (size_t i = 0; i < (size_t)CAL_M * CAL_K; ++i) {
                A[i] = (float)((int)(i % 17u) - 8) * 0.125f;
            }
            for (size_t i = 0; i < (size_t)CAL_K * CAL_N; ++i) {
                B[i] = (float)((int)(i % 13u) - 6) * 0.125f;
            }

            for (size_t i = 0; i < ncands; ++i) {
                cal_run_once(&cands[i], kerns[i], A, B, C, pa, pb);
            }

            uint64_t samples[6][2 * CAL_PAIRS];
            for (int pair = 0; pair < CAL_PAIRS; ++pair) {
                for (size_t i = 0; i < ncands; ++i) {
                    uint64_t t0 = monotonic_ns();
                    cal_run_once(&cands[i], kerns[i], A, B, C, pa, pb);
                    uint64_t t1 = monotonic_ns();
                    samples[i][2 * pair] = (t1 > t0) ? (t1 - t0) : 1ull;
                }
                for (size_t rev = 0; rev < ncands; ++rev) {
                    size_t i = ncands - 1u - rev;
                    uint64_t t0 = monotonic_ns();
                    cal_run_once(&cands[i], kerns[i], A, B, C, pa, pb);
                    uint64_t t1 = monotonic_ns();
                    samples[i][2 * pair + 1] = (t1 > t0) ? (t1 - t0) : 1ull;
                }
            }

            double flops = 2.0 * 2.0 * (double)CAL_M * (double)CAL_N * (double)CAL_K;
            size_t best_512_idx = 0, best_avx2_idx = 0;
            double best_512_gf = 0.0, best_avx2_gf = 0.0;
            for (size_t i = 0; i < ncands; ++i) {
                for (int a = 0; a < 2 * CAL_PAIRS; ++a) {
                    for (int b = a + 1; b < 2 * CAL_PAIRS; ++b) {
                        if (samples[i][b] < samples[i][a]) {
                            uint64_t tmp = samples[i][a];
                            samples[i][a] = samples[i][b];
                            samples[i][b] = tmp;
                        }
                    }
                }
                uint64_t clean_ns = samples[i][1];
                double gf = flops / (double)(clean_ns ? clean_ns : 1ull);
                /*
                 * Candidate 0 in each ISA group is the analytical multi-core prior
                 * (8x32 on AVX-512, 6x16 on AVX2). Require >2.5% gain to override the
                 * analytical prior so <1% probe timer jitter does not flip tiles across runs.
                 */
                if (cands[i].isa == JIT_ISA_AVX512) {
                    if (best_512_gf == 0.0 || gf > 1.025 * best_512_gf) {
                        best_512_gf = gf;
                        best_512_idx = i;
                    }
                } else {
                    if (best_avx2_gf == 0.0 || gf > 1.025 * best_avx2_gf) {
                        best_avx2_gf = gf;
                        best_avx2_idx = i;
                    }
                }
            }
            if (best_512_gf > 0.0 && !(best_avx2_gf > 1.05 * best_512_gf)) {
                best_idx = best_512_idx;
                best_gflops = best_512_gf;
            } else if (best_avx2_gf > 0.0) {
                best_idx = best_avx2_idx;
                best_gflops = best_avx2_gf;
            }
        }
        jit_arena_free(&cal_arena);
    }
    if (cal_mem != MAP_FAILED) {
        munmap(cal_mem, total_bytes);
    }

    struct candidate_cfg win = cands[best_idx];
    plan->isa        = win.isa;
    plan->mr         = win.mr;
    plan->nr         = win.nr;
    plan->mc         = win.mc;
    plan->nc         = win.nc;
    plan->kc         = win.kc;
    plan->pfa_lines  = 0;
    plan->pfb_lines  = 0;
    plan->cal_gflops = best_gflops;
    plan->sup_mr     = JIT_MAX_SUP_MR;

    size_t way_bytes = plan->hw.l1d_bytes / (size_t)plan->hw.l1d_ways;
    int cap_l1 = (int)((0.75 * (double)plan->hw.l1d_bytes) /
                       (4.0 * (double)(plan->nr + plan->sup_mr)));
    int cap_set = (int)(way_bytes / 32u);
    int sup_max = (cap_l1 < cap_set) ? cap_l1 : cap_set;
    sup_max = clamp_int(round_down_mult(sup_max, 32), 32, 128);

    (void)parse_env_int_strict("SGEMM_JIT_SUP_MAX", 0, 4096, &sup_max);
    plan->sup_max_n = sup_max;
    plan->mt_sup_max_n = (sup_max < 64) ? sup_max : 64;
    int has_mt_sup_override = parse_env_int_strict("SGEMM_JIT_MT_SUP_MAX", 0, 4096, &plan->mt_sup_max_n);
    plan->fixed_mc = 0;

    if (has_mt_sup_override) {
        snprintf(plan->params_str, sizeof(plan->params_str),
                 "%s %dx%d/auto(%d..%d)x%dx%d l3dom=%d sup%dx%d<=%d mtsup<=%d",
                 (plan->isa == JIT_ISA_AVX512) ? "jit-avx512" : "jit-avx2",
                 plan->mr, plan->nr, plan->mr, 4 * plan->mr, plan->nc, plan->kc,
                 g_topo.num_domains, plan->sup_mr, plan->nr, plan->sup_max_n, plan->mt_sup_max_n);
    } else {
        snprintf(plan->params_str, sizeof(plan->params_str),
                 "%s %dx%d/auto(%d..%d)x%dx%d l3dom=%d sup%dx%d<=%d",
                 (plan->isa == JIT_ISA_AVX512) ? "jit-avx512" : "jit-avx2",
                 plan->mr, plan->nr, plan->mr, 4 * plan->mr, plan->nc, plan->kc,
                 g_topo.num_domains, plan->sup_mr, plan->nr, plan->sup_max_n);
    }
    return 0;
}

static void solve_mt_base_once(void) {
    g_mt_base_cached_rc = jit_solve_mt_base_uncached(&g_mt_base_cached);
}

int jit_solve_mt_base(struct jit_solved_plan *plan) {
    pthread_once(&g_mt_base_once, solve_mt_base_once);
    if (g_mt_base_cached_rc != 0) {
        memset(plan, 0, sizeof(*plan));
        return g_mt_base_cached_rc;
    }
    *plan = g_mt_base_cached;
    return 0;
}

void jit_choose_mt_blocking(const struct jit_solved_plan *base,
                            int M, int N, int K, int nthreads, int ngroups,
                            int *mc_out, int *nc_out, int *kc_out) {
    (void)N;
    (void)K;
    if (base->fixed_mc && base->mc > 0) {
        *mc_out = base->mc;
        *nc_out = base->nc;
        *kc_out = base->kc;
        return;
    }
    int mr = base->mr;
    int tg = (ngroups > 0) ? ((nthreads + ngroups - 1) / ngroups) : nthreads;
    if (tg < 1) {
        tg = 1;
    }

    int mc;
    if (nthreads <= 1) {
        mc = round_nearest_mult(128, mr);
    } else if (M >= 3072) {
        mc = 4 * mr;
    } else if (M >= 2 * mr * tg) {
        mc = 2 * mr;
    } else {
        mc = mr;
    }
    *mc_out = mc;
    *nc_out = base->nc;
    *kc_out = base->kc;
}
