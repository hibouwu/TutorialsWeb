#ifndef BENCH_COMMON_H
#define BENCH_COMMON_H

#include "sgemm.h"
#include <stdbool.h>

/* Allocated square input/output matrices of size N x N (`count = N * N`). */
struct inputs {
    float *a;
    float *b;
    float *c;
    size_t count;
};

/* Print diagnostic message and terminate with EXIT_FAILURE. */
void die(const char *message);

/* Allocate 64-byte aligned inputs filled with deterministic pseudo-random floats in [-1, 1). */
struct inputs make_inputs(int n);

/* Fill existing buffers `a` and `b` of length `count` using fixed seed 42. */
void fill_inputs(float *a, float *b, size_t count);

/* Configure OpenMP / OpenBLAS thread counts and verify actual team creation. */
void configure_threads(int threads, const bool *selected);

/* Release matrices allocated by make_inputs(). */
void free_inputs(struct inputs m);

/* Allocate 64-byte aligned memory or terminate on failure. */
void *allocate(size_t bytes);

/* Read CLOCK_MONOTONIC timestamp in seconds. */
double now(void);

/* Parse a base-10 integer strictly within [minimum, maximum]. */
int parse_int(const char *s, int minimum, int maximum);

/* Parse a comma-separated list of positive matrix sizes (with N * N <= INT_MAX). */
int *parse_sizes(const char *s, size_t *count);

/* Return a boolean mask over `sgemm_registry` matching "all" or comma-separated names. */
bool *select_impls(const char *s);

/* Print all registered implementation names, one per line. */
void list_impls(void);

#endif
