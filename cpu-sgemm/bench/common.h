#ifndef BENCH_COMMON_H
#define BENCH_COMMON_H

#include "sgemm.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Layout contract of the benchmark matrices (METHODOLOGY §4.3): glibc's mmap threshold is
 * fixed at INPUT_MMAP_THRESHOLD, and make_inputs() checks that every matrix of at least that
 * many bytes starts INPUT_PAGE_OFFSET bytes into a 4 KiB page (where a fresh mmap puts it).
 */
#define INPUT_MMAP_THRESHOLD (128 * 1024)
#define INPUT_PAGE_OFFSET 64

/* Allocated square input/output matrices of size N x N (`count = N * N`). */
struct inputs {
    float *a;
    float *b;
    float *c;
    size_t count;
    unsigned page_offset[3];  /* A, B, C address mod 4096 */
    bool layout_checked;      /* bytes >= INPUT_MMAP_THRESHOLD: the offsets were checked */
};

/* Square ("1024") or rectangular ("16x4096x8192") benchmark dimension triple. */
struct shape {
    int m;
    int n;
    int k;
    bool is_square;
    char text[48];
};

/* Allocated rectangular input/output matrices A(MxK), B(KxN), C(MxN) + optional 1D bias. */
struct rect_inputs {
    float *a;
    float *b;
    float *c;
    float *bias;
    int m;
    int n;
    int k;
    size_t a_count;
    size_t b_count;
    size_t c_count;
    unsigned page_offset[3];  /* A, B, C address mod 4096 */
    bool page_checked[3];     /* per-matrix bytes >= INPUT_MMAP_THRESHOLD */
    bool layout_checked;      /* any of A, B, C >= INPUT_MMAP_THRESHOLD */
};

/* One active worker of the measured thread team, sampled inside a parallel region. */
struct thread_place {
    int omp_id;
    long tid;
    int cpu;            /* sched_getcpu() at probe time */
    int core;           /* physical core key of `cpu` (package * 4096 + core_id), -1 if unknown */
    int ccd;            /* L3 cache id of `cpu`, -1 if unknown */
    int allowed_cpus;   /* logical CPUs in the thread's affinity mask */
    int allowed_cores;  /* distinct physical cores in the thread's affinity mask */
    int mask_core;      /* the single physical core the mask allows, or -1 */
    char *allowed;      /* affinity mask formatted as "2,18" or "0-7" */
};

/*
 * Placement of a thread team. `kind`, from strictest to loosest:
 *   "pinned_1to1"     every thread allowed exactly one logical CPU, all on distinct cores;
 *   "pinned_core_smt" every thread confined to one distinct core, but allowed both SMT
 *                     siblings (e.g. OMP_PLACES=cores without taskset: {k, k+16}), so it
 *                     may hop between two CPUs that have separate cpufreq policies;
 *   "smt_collision"   every thread confined to one core, but two threads share a core;
 *   "floating"        some thread may run on more than one physical core.
 */
struct placement {
    int count;
    struct thread_place *threads;
    const char *kind;
    char *allowed_union;  /* union of all threads' masks, e.g. "0-7" */
    int union_count;
    int *union_cpus;      /* logical CPUs in allowed_union, ascending */
};

/* Print diagnostic message and terminate with EXIT_FAILURE. */
void die(const char *message);

/* Allocate 64-byte aligned inputs filled with deterministic pseudo-random floats in [-1, 1),
 * record each matrix's address mod 4096, and terminate if a matrix of INPUT_MMAP_THRESHOLD
 * bytes or more does not start INPUT_PAGE_OFFSET bytes into its page (layout contract). */
struct inputs make_inputs(int n);

/* Fill existing buffers `a` and `b` of length `count` using fixed seed 42. */
void fill_inputs(float *a, float *b, size_t count);

/* Fill rectangular buffers `a` (a_count), `b` (b_count), and optional `bias` (bias_count). */
void fill_rect_inputs(float *a, size_t a_count, float *b, size_t b_count,
                      float *bias, size_t bias_count);

/* Allocate 64-byte aligned rectangular inputs enforcing METHODOLOGY §4.3 per >=128 KiB matrix. */
struct rect_inputs make_rect_inputs(struct shape sh, bool with_bias);

/* Release matrices allocated by make_rect_inputs(). */
void free_rect_inputs(struct rect_inputs m);

/*
 * Reject environment variables that contradict `threads` or let a library shrink its team
 * (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, GOTO_NUM_THREADS, OMP_DYNAMIC other than false,
 * OMP_ADAPTIVE > 0), then configure OpenMP / OpenBLAS thread counts. The OpenMP pool is
 * only started (and its size verified) when a selected implementation uses it.
 */
void configure_threads(int threads, const bool *selected);

/* Release matrices allocated by make_inputs(). */
void free_inputs(struct inputs m);

/* Allocate 64-byte aligned memory or terminate on failure. */
void *allocate(size_t bytes);

/* Read CLOCK_MONOTONIC timestamp in seconds. */
double now(void);

/* Read CLOCK_MONOTONIC in nanoseconds. */
int64_t mono_ns(void);

/* Read CLOCK_PROCESS_CPUTIME_ID (all threads of the process) in nanoseconds. */
int64_t proc_cpu_ns(void);

/* Read the first line of a text file without its newline; false if unreadable. */
bool read_line(const char *path, char *buf, size_t size);

/* Format a cpu_set_t of `bytes` bytes as a compact range list such as "0-7,16". */
char *format_cpus(const void *mask, size_t bytes);

/* Size in bytes of the CPU masks used by format_cpus() callers in this program. */
size_t cpu_mask_bytes(void);

/* Parse a base-10 integer strictly within [minimum, maximum]. */
int parse_int(const char *s, int minimum, int maximum);

/* Parse a comma-separated list of positive matrix sizes (with N * N <= INT_MAX). */
int *parse_sizes(const char *s, size_t *count);

/* Parse a comma-separated list of square ("1024") or rectangular ("16x4096x8192") shapes. */
struct shape *parse_shapes(const char *s, size_t *count);

/* Return a boolean mask over `sgemm_registry` matching "all" or comma-separated names. */
bool *select_impls(const char *s);

/* Return the registry index of `name`, or terminate if unknown. */
size_t find_impl(const char *name);

/* Print all registered implementation names, one per line. */
void list_impls(void);

/* Record each worker of a `team`-thread OpenMP region (team 1 = calling thread only). */
struct placement probe_placement(int team);

/* Release the strings and arrays of a placement. */
void free_placement(struct placement p);

#endif
