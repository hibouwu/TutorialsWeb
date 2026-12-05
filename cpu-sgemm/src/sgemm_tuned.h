/*
 * Locked kernel parameters (docs/EXPERIMENT_PLAN.md §3).
 *
 * Written by experiments/search.sh: one section per version, between its BEGIN and END
 * lines, replaced as a whole when that version is searched again. Each value is guarded
 * by #ifndef so a -D flag still overrides it (search.sh compiles every candidate that way).
 * A version without a section uses the defaults in its own source file.
 *
 * Included by src/runtime.h (every kernel) and src/v9_avx512_kernel.S, so it may contain
 * only comments and preprocessor lines.
 */
#ifndef SGEMM_TUNED_H
#define SGEMM_TUNED_H

#endif
