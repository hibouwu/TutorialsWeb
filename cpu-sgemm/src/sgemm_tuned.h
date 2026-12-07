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

/* BEGIN v2: blocked_scalar; experiments/search.sh 2026-12-07, results/fedora/search/v2/20261207-202025
 * `BS=256`: 4.51 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `BS=192`: 4.47 (-0.90%) */
#ifndef SGEMM_V2_BS
#define SGEMM_V2_BS 256
#endif
/* END v2 */

/* BEGIN v2b: blocked_autovec; experiments/search.sh 2026-12-07, results/fedora/search/v2b/20261207-212400
 * `BS=256`: 32.54 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `BS=384`: 31.87 (-2.07%) */
#ifndef SGEMM_V2B_BS
#define SGEMM_V2B_BS 256
#endif
/* END v2b */

/* BEGIN v3: avx2_8x8; experiments/search.sh 2026-12-07, results/fedora/search/v3/20261207-214513
 * `BS=256`: 48.65 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `BS=768`: 48.47 (-0.38%) */
#ifndef SGEMM_V3_BS
#define SGEMM_V3_BS 256
#endif
/* END v3 */

/* BEGIN v4: avx2_gotoblas_pack; experiments/search.sh 2026-12-07, results/fedora/search/v4/20261207-220018
 * `8x8/128x2048x768`: 59.23 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `8x8/128x1024x768`: 59.21 (-0.04%) */
#ifndef SGEMM_V4_KC
#define SGEMM_V4_KC 768
#endif
#ifndef SGEMM_V4_MC
#define SGEMM_V4_MC 128
#endif
#ifndef SGEMM_V4_MR
#define SGEMM_V4_MR 8
#endif
#ifndef SGEMM_V4_NC
#define SGEMM_V4_NC 2048
#endif
#ifndef SGEMM_V4_NR
#define SGEMM_V4_NR 8
#endif
/* END v4 */

#endif
