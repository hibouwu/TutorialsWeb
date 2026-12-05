#ifndef SGEMM_RUNTIME_H
#define SGEMM_RUNTIME_H

#include "sgemm.h"
#include "sgemm_tuned.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Each parameterised kernel exports `const char sgemm_vK_params[]`, built from the macro
 * values it was compiled with, for the `params` column of the CSV and meta logs
 * (registry.c). Fields: MRxNR/MCxNCxKC, then the prefetch distances (pfa/pfb: A/B lines
 * ahead in the microkernel; pka: A lines, pkb: B rows ahead while packing; pfc: C tile)
 * and the schedule fence, where the kernel has them.
 */
#define SGEMM_STR1(x) #x
#define SGEMM_STR(x) SGEMM_STR1(x)
#define SGEMM_BLOCK_STR(mr, nr, mc, nc, kc) \
    SGEMM_STR(mr) "x" SGEMM_STR(nr) "/" SGEMM_STR(mc) "x" SGEMM_STR(nc) "x" SGEMM_STR(kc)
#define SGEMM_PF_STR(a, b, pa, pb, c) \
    " pfa=" SGEMM_STR(a) " pfb=" SGEMM_STR(b) " pka=" SGEMM_STR(pa) " pkb=" SGEMM_STR(pb) \
    " pfc=" SGEMM_STR(c)
#define SGEMM_FENCE_STR(f) " fence=" SGEMM_STR(f)

/*
 * Persistent packing buffer slots managed per OS thread via pthread TLS:
 *   - PRIVATE_A: thread-local packed A macro-panel (MC x KC).
 *   - PRIVATE_B: thread-local packed B macro-panel (KC x NC) for single-core or v10.
 *   - TEAM_B:    shared packed B macro-panel allocated by the calling thread for v11-v13.
 */
enum buffer_kind {
    PRIVATE_A,
    PRIVATE_B,
    TEAM_B,
    BUFFER_COUNT
};

enum {
    CACHE_LINE = 64,
    /* Extra zero-initialized padding at buffer tail so unguarded prefetches never fault. */
    PREFETCH_PADDING = 256
};

/* Return a 64-byte aligned persistent workspace buffer of at least `floats` elements. */
float *sgemm_workspace(enum buffer_kind kind, size_t floats);

/* Return the requested OpenMP team size stored by sgemm_set_num_threads(). */
int sgemm_team_size(void);

/*
 * Validate public entry arguments at every kernel boundary.
 * Returns false if N == 0 (caller must return immediately as a no-op),
 * returns true if computation should proceed, and aborts on invalid arguments.
 * Diagnostic message formats are verified by bench/verify.c.
 */
static inline bool sgemm_validate(int n, const float *a, const float *b, float *c) {
    if (n == 0) {
        return false;
    }
    if (n < 0 || n > SGEMM_MAX_N) {
        fprintf(stderr, "sgemm: invalid N=%d (expected 0..%d)\n", n, SGEMM_MAX_N);
        abort();
    }
    if (!a || !b || !c) {
        const char *which = !a ? "A" : (!b ? "B" : "C");
        fprintf(stderr, "sgemm: null matrix %s for N=%d\n", which, n);
        abort();
    }
    return true;
}

#endif
