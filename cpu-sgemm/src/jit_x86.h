/*
 * Pure-C11 zero-dependency x86-64 VEX (AVX2+FMA) and EVEX (AVX-512F) JIT micro-emitter.
 *
 * Security & ABI invariants:
 *   - Strict W^X memory protection: pages are allocated PROT_READ | PROT_WRITE via anonymous
 *     mmap, populated, and frozen to PROT_READ | PROT_EXEC via mprotect before execution.
 *     Zero RWX pages exist at any instant; glibc malloc heap is untouched.
 *   - 100% System V AMD64 caller-saved registers only (GPRs: rdi, rsi, rdx, rcx, r8..r11, rax;
 *     vectors: ymm0..15 / zmm0..31, opmask k1): zero stack frame pushes or spills.
 */
#ifndef SGEMM_JIT_X86_H
#define SGEMM_JIT_X86_H

#include <stddef.h>
#include <stdint.h>

enum jit_isa {
    JIT_ISA_NONE = 0,
    JIT_ISA_AVX2 = 1,
    JIT_ISA_AVX512 = 2
};

enum jit_col_mode {
    JIT_COL_FULL = 0,     /* cols == nr: unmasked vector loads/stores across all groups */
    JIT_COL_TAIL_LO = 1,  /* 1 <= cols <= lanes: single masked low group, high group skipped */
    JIT_COL_TAIL_HI = 2,  /* lanes < cols < 2*lanes: unmasked low group + masked high group */
    JIT_COL_MODE_COUNT = 3
};

#define JIT_MAX_MR 24
#define JIT_MAX_SUP_MR 6

/* Auxiliary tail descriptor passed in r9 when col_mode != JIT_COL_FULL. */
struct jit_tail_aux {
    const int32_t *avx2_mask; /* +0 : 8 x int32_t lane mask (-1 or 0) for AVX2 vmaskmovps */
    uint32_t k_mask;          /* +8 : 16-bit lane mask for AVX-512 k1 */
    int32_t first_k;          /* +12: non-zero => zero accumulators, 0 => load & accumulate C */
};

/* Auxiliary descriptor passed in r8 to unpacked SUP direct microkernels. */
struct jit_sup_aux {
    uint64_t lda_bytes;       /* +0  */
    uint64_t ldb_bytes;       /* +8  */
    uint64_t ldc_bytes;       /* +16 */
    const int32_t *avx2_mask; /* +24 */
    uint32_t k_mask;          /* +32 */
    int32_t first_k;          /* +36 */
};

/*
 * Packed microkernel:
 *   col_mode == JIT_COL_FULL : aux_or_first_k is (const void *)(uintptr_t)(first_k != 0)
 *   col_mode != JIT_COL_FULL : aux_or_first_k points to struct jit_tail_aux
 *   Note: packed `a` has row-stride equal to `rows` floats per k-step (exact row-tail packing).
 */
typedef void (*jit_packed_fn)(int depth, const float *a, const float *b, float *c,
                              size_t ldc_bytes, const void *aux_or_first_k);

/* Unpacked SUP (Small/Skinny Unpacked) direct microkernel reading strided A and B in place. */
typedef void (*jit_sup_fn)(int depth, const float *a, const float *b, float *c,
                           const struct jit_sup_aux *aux);

/* In-register epilogue & store control flags for jit_brgemm_fn. */
enum jit_epi_flags {
    JIT_EPI_NONE     = 0u,
    JIT_EPI_ACCUM_C  = 1u << 0, /* Initialize accumulators by loading C instead of zeroing */
    JIT_EPI_ALPHA    = 1u << 1, /* Multiply accumulated product by aux->alpha */
    JIT_EPI_BETA     = 1u << 2, /* Add aux->beta * old_C (skipped when beta == 0) */
    JIT_EPI_BIAS_COL = 1u << 3, /* Add row vector aux->bias_ptr[0..cols-1] to every row */
    JIT_EPI_BIAS_ROW = 1u << 4, /* Broadcast aux->bias_ptr[r] and add to row r */
    JIT_EPI_RELU     = 1u << 5, /* Clamp negative values and -0.0f to +0.0f via vmaxps */
    JIT_EPI_NT_STORE = 1u << 6  /* Streaming vmovntps store (valid only on JIT_COL_FULL) */
};

/* Auxiliary batch & epilogue descriptor passed in rcx to jit_brgemm_fn. */
struct jit_brgemm_aux {
    const float *const *a_batch; /* +0 : array[batch_len] of packed A micro-panel pointers */
    const float *const *b_batch; /* +8 : array[batch_len] of packed B micro-panel pointers */
    const int32_t *depths;       /* +16: array[batch_len] of panel k-depths */
    const float *bias_ptr;       /* +24: &bias[jr] (PER_COL) or &bias[ir] (PER_ROW) */
    const int32_t *avx2_mask;    /* +32: 8 x int32_t lane mask (-1 or 0) for AVX2 tail */
    uint32_t k_mask;             /* +40: 16-bit lane mask for AVX-512 k1 */
    uint32_t flags;              /* +44: bitmask of enum jit_epi_flags */
    float alpha;                 /* +48: alpha scalar multiplier */
    float beta;                  /* +52: beta scalar multiplier */
};

/*
 * Batch-Reduce GEMM (BRGEMM) + fused in-register epilogue + conditional streaming-store kernel:
 *   Accumulates `sum_{b=0}^{batch_len-1} A_batch[b] * B_batch[b]` in vector registers without
 *   intermediate C spills, then applies the epilogue selected by `aux->flags` and writes `c`.
 */
typedef void (*jit_brgemm_fn)(int batch_len, float *c, size_t ldc_bytes,
                              const struct jit_brgemm_aux *aux);

/* W^X anonymous mmap code arena holding one or more compiled microkernels. */
struct jit_arena {
    uint8_t *base;
    size_t len;
    size_t cap;
    int sealed;
    int err;
};

/* Complete immutable dispatch table for one solved single-core / multi-core configuration. */
struct jit_ukernel_set {
    struct jit_arena arena;
    enum jit_isa isa;
    int lanes;
    int mr;
    int nr;
    int sup_mr;
    jit_packed_fn packed[JIT_MAX_MR + 1][JIT_COL_MODE_COUNT];
    jit_sup_fn sup[JIT_MAX_SUP_MR + 1][JIT_COL_MODE_COUNT];
    jit_brgemm_fn brgemm[JIT_MAX_MR + 1][JIT_COL_MODE_COUNT];
};

int jit_arena_init(struct jit_arena *a, size_t min_bytes);
int jit_arena_seal(struct jit_arena *a);
void jit_arena_free(struct jit_arena *a);

/* Emit a single packed microkernel into an unsealed RW arena; returns byte offset or -1 on error. */
ptrdiff_t jit_emit_packed_kernel(struct jit_arena *a, enum jit_isa isa, int rows, int nr,
                                 enum jit_col_mode col_mode, int pfa_lines, int pfb_lines);

/* Emit a single unpacked SUP direct microkernel (1 <= rows <= 6) into an unsealed RW arena. */
ptrdiff_t jit_emit_sup_kernel(struct jit_arena *a, enum jit_isa isa, int rows, int nr,
                              enum jit_col_mode col_mode);

/* Emit a single BRGEMM + fused-epilogue + optional vmovntps microkernel into an unsealed RW arena. */
ptrdiff_t jit_emit_brgemm_kernel(struct jit_arena *a, enum jit_isa isa, int rows, int nr,
                                 enum jit_col_mode col_mode, int pfa_lines, int pfb_lines);

/* Compile and W^X-seal the full packed + SUP microkernel suite for (isa, mr, nr, sup_mr). */
int jit_compile_ukernel_set(struct jit_ukernel_set *set, enum jit_isa isa,
                            int mr, int nr, int sup_mr, int pfa_lines, int pfb_lines);

void jit_free_ukernel_set(struct jit_ukernel_set *set);

/* Return pointer to 8-lane AVX2 mask array with first `active_lanes` (0..8) set to -1. */
const int32_t *jit_avx2_lane_mask(int active_lanes);

#endif
