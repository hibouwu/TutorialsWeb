#include "common.h"
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void die(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

void *allocate(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes)) {
        die("out of memory");
    }
    return p;
}

/* Deterministic 32-bit LCG mapped to float32 in [-1.0, 1.0). */
static float next_value(uint32_t *state) {
    *state = 1664525u * (*state) + 1013904223u;
    return (float)(*state >> 8) * 0x1p-23f - 1.0f;
}

void fill_inputs(float *a, float *b, size_t count) {
    uint32_t state = 42;
    for (size_t i = 0; i < count; ++i) {
        a[i] = next_value(&state);
        b[i] = next_value(&state);
    }
}

struct inputs make_inputs(int n) {
    size_t count = (size_t)n * (size_t)n;
    size_t bytes = count * sizeof(float);
    struct inputs m = {
        .a = allocate(bytes),
        .b = allocate(bytes),
        .c = allocate(bytes),
        .count = count
    };
    fill_inputs(m.a, m.b, count);
    memset(m.c, 0, bytes);
    return m;
}

void free_inputs(struct inputs m) {
    free(m.a);
    free(m.b);
    free(m.c);
}

double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        die("clock_gettime failed");
    }
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int parse_int(const char *s, int minimum, int maximum) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < minimum || v > maximum) {
        die("invalid integer or value outside supported range");
    }
    return (int)v;
}

static char *copy_list(const char *s) {
    size_t len = strlen(s);
    if (!len || *s == ',' || s[len - 1] == ',' || strstr(s, ",,")) {
        die("empty list item");
    }
    char *copy = strdup(s);
    if (!copy) {
        die("out of memory");
    }
    return copy;
}

int *parse_sizes(const char *s, size_t *count) {
    size_t capacity = 1;
    for (const char *p = s; *p; ++p) {
        capacity += (*p == ',');
    }

    int *sizes = allocate(capacity * sizeof(*sizes));
    char *copy = copy_list(s);
    *count = 0;

    for (char *p = strtok(copy, ","); p; p = strtok(NULL, ",")) {
        int n = parse_int(p, 1, INT_MAX);
        if (n > INT_MAX / n) {
            die("N*N exceeds kernel indexing range");
        }
        sizes[(*count)++] = n;
    }

    free(copy);
    return sizes;
}

void list_impls(void) {
    for (size_t i = 0; i < sgemm_count; ++i) {
        puts(sgemm_registry[i].name);
    }
}

bool *select_impls(const char *s) {
    bool *selected = calloc(sgemm_count, sizeof(*selected));
    if (!selected) {
        die("out of memory");
    }

    if (!strcmp(s, "all")) {
        for (size_t i = 0; i < sgemm_count; ++i) {
            selected[i] = true;
        }
        return selected;
    }

    char *copy = copy_list(s);
    for (char *p = strtok(copy, ","); p; p = strtok(NULL, ",")) {
        size_t i = 0;
        while (i < sgemm_count && strcmp(p, sgemm_registry[i].name)) {
            ++i;
        }
        if (i == sgemm_count) {
            die("unknown implementation (see --list)");
        }
        selected[i] = true;
    }

    free(copy);
    return selected;
}

/*
 * Apply requested thread count to both OpenMP and OpenBLAS, then read back the
 * actual active OpenMP team size and OpenBLAS thread setting. Reject runs where
 * OMP_THREAD_LIMIT or library configuration silently caps a requested multi-thread run.
 */
void configure_threads(int threads, const bool *selected) {
    sgemm_set_num_threads(threads);
    int team = sgemm_omp_team_size();
    int mode = sgemm_openblas_parallel_mode();
    int blas_threads = (mode < 0) ? 0 : sgemm_get_num_threads();

    printf("requested_threads=%d omp_team=%d openblas_threads=%d openblas_parallel_mode=%d\n",
           threads, team, blas_threads, mode);

    bool need_omp = false;
    for (size_t i = 0; i < sgemm_count; ++i) {
        if (!selected[i]) {
            continue;
        }
        bool is_omp = !strncmp(sgemm_registry[i].name, "omp_", 4);
        bool is_omp_blas = (!strcmp(sgemm_registry[i].name, "openblas") && mode == 2);
        if (is_omp || is_omp_blas) {
            need_omp = true;
        }
    }

    if (need_omp && threads > 1 && team != threads) {
        fprintf(stderr, "requested %d OpenMP threads, actual team has %d\n", threads, team);
        exit(EXIT_FAILURE);
    }
    if (mode >= 0 && blas_threads != threads) {
        die("OpenBLAS thread count differs from the request");
    }
}
