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

/* BEGIN v5: avx2_unroll; scripts/heatmap_sweep.py 2026-12-08, results/fedora/tonight_7h/20261208-231357/search_1t/v5
 * `8x8/192x2048x1024`: 59.99 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `8x8/128x2048x1024`: 59.75 (-0.40%) */
#ifndef SGEMM_V5_KC
#define SGEMM_V5_KC 1024
#endif
#ifndef SGEMM_V5_MC
#define SGEMM_V5_MC 192
#endif
#ifndef SGEMM_V5_MR
#define SGEMM_V5_MR 8
#endif
#ifndef SGEMM_V5_NC
#define SGEMM_V5_NC 2048
#endif
#ifndef SGEMM_V5_NR
#define SGEMM_V5_NR 8
#endif
/* END v5 */

/* BEGIN v6: avx2_prefetch; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_1t/v6
 * `8x8/192x2048x1024 pfa=4 pfb=0 pka=0 pkb=0 pfc=0`: 60.49 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `8x8/192x2048x1024 pfa=2 pfb=0 pka=0 pkb=0 pfc=0`: 60.39 (-0.16%) */
#ifndef SGEMM_V6_KC
#define SGEMM_V6_KC 1024
#endif
#ifndef SGEMM_V6_MC
#define SGEMM_V6_MC 192
#endif
#ifndef SGEMM_V6_MR
#define SGEMM_V6_MR 8
#endif
#ifndef SGEMM_V6_NC
#define SGEMM_V6_NC 2048
#endif
#ifndef SGEMM_V6_NR
#define SGEMM_V6_NR 8
#endif
#ifndef SGEMM_V6_PREFETCH_A_LINES
#define SGEMM_V6_PREFETCH_A_LINES 4
#endif
#ifndef SGEMM_V6_PREFETCH_B_LINES
#define SGEMM_V6_PREFETCH_B_LINES 0
#endif
#ifndef SGEMM_V6_PREFETCH_C
#define SGEMM_V6_PREFETCH_C 0
#endif
#ifndef SGEMM_V6_PACK_A_LINES
#define SGEMM_V6_PACK_A_LINES 0
#endif
#ifndef SGEMM_V6_PACK_B_ROWS
#define SGEMM_V6_PACK_B_ROWS 0
#endif
/* END v6 */

/* BEGIN v7: avx2_params_tuned; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_1t/v7
 * `6x16/126x2048x768 pfa=2 pfb=2 pka=1 pkb=0 pfc=0 fence=1`: 68.77 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `6x16/126x2048x768 pfa=2 pfb=2 pka=1 pkb=1 pfc=0 fence=1`: 68.75 (-0.03%) */
#ifndef SGEMM_V7_SCHEDULE_FENCE
#define SGEMM_V7_SCHEDULE_FENCE 1
#endif
#ifndef SGEMM_V7_KC
#define SGEMM_V7_KC 768
#endif
#ifndef SGEMM_V7_MC
#define SGEMM_V7_MC 126
#endif
#ifndef SGEMM_V7_MR
#define SGEMM_V7_MR 6
#endif
#ifndef SGEMM_V7_NC
#define SGEMM_V7_NC 2048
#endif
#ifndef SGEMM_V7_NR
#define SGEMM_V7_NR 16
#endif
#ifndef SGEMM_V7_PREFETCH_A_LINES
#define SGEMM_V7_PREFETCH_A_LINES 2
#endif
#ifndef SGEMM_V7_PREFETCH_B_LINES
#define SGEMM_V7_PREFETCH_B_LINES 2
#endif
#ifndef SGEMM_V7_PREFETCH_C
#define SGEMM_V7_PREFETCH_C 0
#endif
#ifndef SGEMM_V7_PACK_A_LINES
#define SGEMM_V7_PACK_A_LINES 1
#endif
#ifndef SGEMM_V7_PACK_B_ROWS
#define SGEMM_V7_PACK_B_ROWS 0
#endif
/* END v7 */

/* BEGIN v8: avx512_params_tuned; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_1t/v8
 * `4x32/128x2048x768 pfa=0 pfb=0 pka=0 pkb=0 pfc=0 fence=1`: 70.35 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `4x32/128x2048x768 pfa=1 pfb=0 pka=1 pkb=1 pfc=0 fence=1`: 70.35 (-0.01%) */
#ifndef SGEMM_V8_SCHEDULE_FENCE
#define SGEMM_V8_SCHEDULE_FENCE 1
#endif
#ifndef SGEMM_V8_KC
#define SGEMM_V8_KC 768
#endif
#ifndef SGEMM_V8_MC
#define SGEMM_V8_MC 128
#endif
#ifndef SGEMM_V8_MR
#define SGEMM_V8_MR 4
#endif
#ifndef SGEMM_V8_NC
#define SGEMM_V8_NC 2048
#endif
#ifndef SGEMM_V8_NR
#define SGEMM_V8_NR 32
#endif
#ifndef SGEMM_V8_PREFETCH_A_LINES
#define SGEMM_V8_PREFETCH_A_LINES 0
#endif
#ifndef SGEMM_V8_PREFETCH_B_LINES
#define SGEMM_V8_PREFETCH_B_LINES 0
#endif
#ifndef SGEMM_V8_PREFETCH_C
#define SGEMM_V8_PREFETCH_C 0
#endif
#ifndef SGEMM_V8_PACK_A_LINES
#define SGEMM_V8_PACK_A_LINES 0
#endif
#ifndef SGEMM_V8_PACK_B_ROWS
#define SGEMM_V8_PACK_B_ROWS 0
#endif
/* END v8 */

/* BEGIN v9: avx512_asm; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_1t/v9
 * `12x32/24x1536x256 pfa=0 pfb=0 pka=0 pkb=0 pfc=0 fence=1`: 67.87 GFLOPS (geometric mean over N=128,256,512,1024,2048, median of 8 processes)
 * runner-up `12x32/24x1536x256 pfa=2 pfb=2 pka=0 pkb=1 pfc=0 fence=1`: 67.83 (-0.06%) */
#ifndef SGEMM_V9_SCHEDULE_FENCE
#define SGEMM_V9_SCHEDULE_FENCE 1
#endif
#ifndef SGEMM_V9_KC
#define SGEMM_V9_KC 256
#endif
#ifndef SGEMM_V9_MC
#define SGEMM_V9_MC 24
#endif
#ifndef SGEMM_V9_MR
#define SGEMM_V9_MR 12
#endif
#ifndef SGEMM_V9_NC
#define SGEMM_V9_NC 1536
#endif
#ifndef SGEMM_V9_NR
#define SGEMM_V9_NR 32
#endif
#ifndef SGEMM_V9_PREFETCH_A_LINES
#define SGEMM_V9_PREFETCH_A_LINES 0
#endif
#ifndef SGEMM_V9_PREFETCH_B_LINES
#define SGEMM_V9_PREFETCH_B_LINES 0
#endif
#ifndef SGEMM_V9_PREFETCH_C
#define SGEMM_V9_PREFETCH_C 0
#endif
#ifndef SGEMM_V9_PACK_A_LINES
#define SGEMM_V9_PACK_A_LINES 0
#endif
#ifndef SGEMM_V9_PACK_B_ROWS
#define SGEMM_V9_PACK_B_ROWS 0
#endif
/* END v9 */

/* BEGIN v10: omp_ic; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_mt
 * `8x32/16x1024x256 pfa=2 pfb=2 pka=1 pkb=1 pfc=0 fence=1`: 935.17 GFLOPS (geometric mean over N=256,512,1024,2048,3072, median of 8 processes)
 * runner-up `8x32/16x512x256 pfa=2 pfb=2 pka=1 pkb=1 pfc=0 fence=1`: 933.14 (-0.22%) */
#ifndef SGEMM_V10_SCHEDULE_FENCE
#define SGEMM_V10_SCHEDULE_FENCE 1
#endif
#ifndef SGEMM_V10_KC
#define SGEMM_V10_KC 256
#endif
#ifndef SGEMM_V10_MC
#define SGEMM_V10_MC 16
#endif
#ifndef SGEMM_V10_MR
#define SGEMM_V10_MR 8
#endif
#ifndef SGEMM_V10_NC
#define SGEMM_V10_NC 1024
#endif
#ifndef SGEMM_V10_NR
#define SGEMM_V10_NR 32
#endif
#ifndef SGEMM_V10_PREFETCH_A_LINES
#define SGEMM_V10_PREFETCH_A_LINES 2
#endif
#ifndef SGEMM_V10_PREFETCH_B_LINES
#define SGEMM_V10_PREFETCH_B_LINES 2
#endif
#ifndef SGEMM_V10_PREFETCH_C
#define SGEMM_V10_PREFETCH_C 0
#endif
#ifndef SGEMM_V10_PACK_A_LINES
#define SGEMM_V10_PACK_A_LINES 1
#endif
#ifndef SGEMM_V10_PACK_B_ROWS
#define SGEMM_V10_PACK_B_ROWS 1
#endif
/* END v10 */

/* BEGIN v11: omp_shared_b; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_mt
 * `8x32/16x1536x256 pfa=2 pfb=2 pka=1 pkb=1 pfc=1 fence=1`: 881.43 GFLOPS (geometric mean over N=256,512,1024,2048,3072, median of 8 processes)
 * runner-up `8x32/16x1024x256 pfa=2 pfb=2 pka=1 pkb=1 pfc=0 fence=1`: 878.54 (-0.33%) */
#ifndef SGEMM_V11_SCHEDULE_FENCE
#define SGEMM_V11_SCHEDULE_FENCE 1
#endif
#ifndef SGEMM_V11_KC
#define SGEMM_V11_KC 256
#endif
#ifndef SGEMM_V11_MC
#define SGEMM_V11_MC 16
#endif
#ifndef SGEMM_V11_MR
#define SGEMM_V11_MR 8
#endif
#ifndef SGEMM_V11_NC
#define SGEMM_V11_NC 1536
#endif
#ifndef SGEMM_V11_NR
#define SGEMM_V11_NR 32
#endif
#ifndef SGEMM_V11_PREFETCH_A_LINES
#define SGEMM_V11_PREFETCH_A_LINES 2
#endif
#ifndef SGEMM_V11_PREFETCH_B_LINES
#define SGEMM_V11_PREFETCH_B_LINES 2
#endif
#ifndef SGEMM_V11_PREFETCH_C
#define SGEMM_V11_PREFETCH_C 1
#endif
#ifndef SGEMM_V11_PACK_A_LINES
#define SGEMM_V11_PACK_A_LINES 1
#endif
#ifndef SGEMM_V11_PACK_B_ROWS
#define SGEMM_V11_PACK_B_ROWS 1
#endif
/* END v11 */

/* BEGIN v12: omp_ic_jr; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_mt
 * `8x32/16x1536x256 pfa=2 pfb=2 pka=1 pkb=1 pfc=0 fence=1`: 880.64 GFLOPS (geometric mean over N=256,512,1024,2048,3072, median of 8 processes)
 * runner-up `8x32/16x1536x256 pfa=2 pfb=2 pka=2 pkb=2 pfc=0 fence=1`: 880.45 (-0.02%) */
#ifndef SGEMM_V12_SCHEDULE_FENCE
#define SGEMM_V12_SCHEDULE_FENCE 1
#endif
#ifndef SGEMM_V12_KC
#define SGEMM_V12_KC 256
#endif
#ifndef SGEMM_V12_MC
#define SGEMM_V12_MC 16
#endif
#ifndef SGEMM_V12_MR
#define SGEMM_V12_MR 8
#endif
#ifndef SGEMM_V12_NC
#define SGEMM_V12_NC 1536
#endif
#ifndef SGEMM_V12_NR
#define SGEMM_V12_NR 32
#endif
#ifndef SGEMM_V12_PREFETCH_A_LINES
#define SGEMM_V12_PREFETCH_A_LINES 2
#endif
#ifndef SGEMM_V12_PREFETCH_B_LINES
#define SGEMM_V12_PREFETCH_B_LINES 2
#endif
#ifndef SGEMM_V12_PREFETCH_C
#define SGEMM_V12_PREFETCH_C 0
#endif
#ifndef SGEMM_V12_PACK_A_LINES
#define SGEMM_V12_PACK_A_LINES 1
#endif
#ifndef SGEMM_V12_PACK_B_ROWS
#define SGEMM_V12_PACK_B_ROWS 1
#endif
/* END v12 */

/* BEGIN v13: omp_ccd; scripts/heatmap_sweep.py 2026-12-09, results/fedora/tonight_7h/20261208-231357/search_mt
 * `8x32/16x1536x256 pfa=2 pfb=2 pka=1 pkb=1 pfc=0 fence=1`: 1003.14 GFLOPS (geometric mean over N=256,512,1024,2048,3072, median of 8 processes)
 * runner-up `8x32/16x1536x256 pfa=2 pfb=2 pka=0 pkb=0 pfc=0 fence=1`: 1001.15 (-0.20%) */
#ifndef SGEMM_V13_SCHEDULE_FENCE
#define SGEMM_V13_SCHEDULE_FENCE 1
#endif
#ifndef SGEMM_V13_KC
#define SGEMM_V13_KC 256
#endif
#ifndef SGEMM_V13_MC
#define SGEMM_V13_MC 16
#endif
#ifndef SGEMM_V13_MR
#define SGEMM_V13_MR 8
#endif
#ifndef SGEMM_V13_NC
#define SGEMM_V13_NC 1536
#endif
#ifndef SGEMM_V13_NR
#define SGEMM_V13_NR 32
#endif
#ifndef SGEMM_V13_PREFETCH_A_LINES
#define SGEMM_V13_PREFETCH_A_LINES 2
#endif
#ifndef SGEMM_V13_PREFETCH_B_LINES
#define SGEMM_V13_PREFETCH_B_LINES 2
#endif
#ifndef SGEMM_V13_PREFETCH_C
#define SGEMM_V13_PREFETCH_C 0
#endif
#ifndef SGEMM_V13_PACK_A_LINES
#define SGEMM_V13_PACK_A_LINES 1
#endif
#ifndef SGEMM_V13_PACK_B_ROWS
#define SGEMM_V13_PACK_B_ROWS 1
#endif
/* END v13 */

#endif
