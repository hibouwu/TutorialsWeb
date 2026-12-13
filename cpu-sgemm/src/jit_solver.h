/*
 * Pure-C11 runtime hardware introspection (CPUID + XGETBV + sysfs fallback),
 * docs/BLOCKING_MODEL.md analytical blocking solver, and one-time hot-cache micro-calibration.
 */
#ifndef SGEMM_JIT_SOLVER_H
#define SGEMM_JIT_SOLVER_H

#include "jit_x86.h"
#include <stddef.h>

struct jit_hw_info {
    int has_avx2;
    int has_avx512f;
    size_t l1d_bytes;
    int l1d_ways;
    int l1d_line;
    size_t l2_bytes;
    int l2_ways;
    size_t l3_bytes;
};

struct jit_solved_plan {
    enum jit_isa isa;
    int mr;
    int nr;
    int mc;
    int nc;
    int kc;
    int sup_mr;
    int sup_max_n;
    int mt_sup_max_n;
    int fixed_mc;
    int pfa_lines;
    int pfb_lines;
    double cal_gflops;
    struct jit_hw_info hw;
    char params_str[128];
};

void jit_detect_hw(struct jit_hw_info *hw);

/*
 * Detect ISA & cache hierarchy, generate BLOCKING_MODEL analytical candidates, micro-calibrate
 * in an isolated anonymous mmap workspace (~15-20 ms once per process), and return the winning
 * single-core plan. Returns 0 on success, -1 if neither AVX-512F nor AVX2+FMA is available.
 */
int jit_solve_1t(struct jit_solved_plan *plan);

/* ---------- Multi-core physical core / SMT / L3 (CCD) topology & adaptive solver ---------- */

enum {
    JIT_MAX_CPUS = 256,
    JIT_MAX_DOMAINS = 16
};

struct jit_cpu_topo {
    int num_domains;                  /* number of distinct L3 cache domains (>= 1) */
    int num_phys_cores;               /* number of distinct physical cores (>= 1) */
    int cpu_domain[JIT_MAX_CPUS];     /* compact L3 domain id 0..num_domains-1 */
    int cpu_phys_core[JIT_MAX_CPUS];  /* compact physical core id 0..num_phys_cores-1 */
    int cpu_is_primary[JIT_MAX_CPUS]; /* 1 if first logical thread of its physical core, else 0 */
};

/* Thread-safe zero-malloc singleton topology query (cached via pthread_once). */
const struct jit_cpu_topo *jit_get_topology(void);

/* Return compact L3 domain index (0..JIT_MAX_DOMAINS-1) of the calling thread's current CPU. */
int jit_current_l3_domain(void);

/*
 * Solve base multi-core microkernel & L3-shared blocking plan (BLOCKING_MODEL §5: moderate MR
 * <= 8 avoiding 24-ZMM scheduler pressure + wave quantization, KC=256 L2/L3 streaming anchor,
 * per-CCD NC scaled to ~5% of per-domain L3). Supports SGEMM_JIT_ISA and SGEMM_JIT_MT_PLAN.
 */
int jit_solve_mt_base(struct jit_solved_plan *plan);

/*
 * Fast (<20 ns) per-call multi-core macro-block adaptation for shape (M, N, K) on (nthreads, ngroups):
 * shrinks MC to {1..2}*MR when M/(MR*T_g) is tight so row waves stay balanced without duplicate
 * pack_a, and expands MC up to 4*MR when M >= 3072 to amortize task/loop overhead.
 */
void jit_choose_mt_blocking(const struct jit_solved_plan *base,
                            int M, int N, int K, int nthreads, int ngroups,
                            int *mc_out, int *nc_out, int *kc_out);

#endif
