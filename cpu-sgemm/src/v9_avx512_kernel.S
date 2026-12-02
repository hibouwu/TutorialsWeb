/*
 * Hand-written x86-64 System V AMD64 AVX-512 microkernel for full 12x32 tiles (v9).
 *
 * Signature:
 *   void sgemm_asm_12x32(int depth, const float *a, const float *b,
 *                        float *c, size_t row_bytes, int first_k);
 *
 * Register allocation (100% caller-saved, zero stack usage, no red-zone writes):
 *   - edi      : depth (KC-block depth, reduced by 4x main loop then 1x tail)
 *   - rsi      : packed A micro-panel pointer (64 B aligned, 12 floats = 48 B per k-step)
 *   - rdx      : packed B micro-panel pointer (64 B aligned, 32 floats = 128 B per k-step)
 *   - rcx      : C tile base pointer
 *   - r8       : row stride of C in bytes (ldc * sizeof(float))
 *   - r9d      : first_k (non-zero => zero accumulators; zero => load and accumulate C)
 *   - zmm0..23 : 12 rows x 2 ZMMs/row (low 16 cols + high 16 cols) C accumulators
 *   - zmm24,25 : packed B[p, 0..15] and B[p, 16..31]
 *   - zmm26    : broadcast A[r, p]
 */
#ifndef SGEMM_PREFETCH_A_LINES
#define SGEMM_PREFETCH_A_LINES 2
#endif

#ifndef SGEMM_PREFETCH_B_LINES
#define SGEMM_PREFETCH_B_LINES 2
#endif

#if SGEMM_PREFETCH_A_LINES < 0 || SGEMM_PREFETCH_A_LINES > 4 || \
    SGEMM_PREFETCH_B_LINES < 0 || SGEMM_PREFETCH_B_LINES > 4
#error "assembly prefetch distance exceeds 256B workspace padding"
#endif

.text
.globl sgemm_asm_12x32
.hidden sgemm_asm_12x32
.type sgemm_asm_12x32, @function

/* Map each of the 12 rows to a consecutive pair of ZMM accumulators (lo, hi, row). */
.macro rows op
    \op 0, 1, 0
    \op 2, 3, 1
    \op 4, 5, 2
    \op 6, 7, 3
    \op 8, 9, 4
    \op 10, 11, 5
    \op 12, 13, 6
    \op 14, 15, 7
    \op 16, 17, 8
    \op 18, 19, 9
    \op 20, 21, 10
    \op 22, 23, 11
.endm

/* Zero-initialize accumulators on first_k (avoids reading NaN/dirty entries in C). */
.macro zero lo, hi, row
    vxorps %zmm\lo, %zmm\lo, %zmm\lo
    vxorps %zmm\hi, %zmm\hi, %zmm\hi
.endm

/* Load unaligned C row pairs on subsequent K-blocks (first_k == 0). */
.macro load lo, hi, row
    vmovups (%rax), %zmm\lo
    vmovups 64(%rax), %zmm\hi
    addq %r8, %rax
.endm

/* Store 12x32 output tile back to row-major C (unaligned to handle arbitrary N). */
.macro store lo, hi, row
    vmovups %zmm\lo, (%rcx)
    vmovups %zmm\hi, 64(%rcx)
    addq %r8, %rcx
.endm

/* Broadcast one scalar A[row, p] and perform two 16-wide FMAs against B[p, 0..31]. */
.macro update lo, hi, row
    vbroadcastss (4*\row)(%rsi), %zmm26
    vfmadd231ps %zmm24, %zmm26, %zmm\lo
    vfmadd231ps %zmm25, %zmm26, %zmm\hi
.endm

/* Advance one p-step across packed A (48 B) and packed B (128 B). */
.macro step
    vmovaps (%rdx), %zmm24
    vmovaps 64(%rdx), %zmm25
    rows update
    addq $48, %rsi
    addq $128, %rdx
.endm

sgemm_asm_12x32:
    testl %r9d, %r9d
    jz .Lcontinue
    rows zero
    jmp .Ldepth

.Lcontinue:
    movq %rcx, %rax
    rows load

.Ldepth:
    movl %edi, %eax
    vmovups 64(%rax), %zmm\hi
    addq %r8, %rax
.endm

/* Store 12x32 output tile back to row-major C (unaligned to handle arbitrary N). */
.macro store lo, hi, row
    vmovups %zmm\lo, (%rcx)
    vmovups %zmm\hi, 64(%rcx)
    addq %r8, %rcx
.endm

/* Broadcast one scalar A[row, p] and perform two 16-wide FMAs against B[p, 0..31]. */
.macro update lo, hi, row
    vbroadcastss (4*\row)(%rsi), %zmm26
    vfmadd231ps %zmm24, %zmm26, %zmm\lo
    vfmadd231ps %zmm25, %zmm26, %zmm\hi
    andl $3, %edi               /* edi = depth % 4 (remainder steps) */
    shrl $2, %eax               /* eax = depth / 4 (4x unrolled groups) */
    jz .Ltail
    .p2align 4

.Lfour:
#if SGEMM_PREFETCH_A_LINES > 0
    /* 4 * 48 B = 192 B (3 cache lines) per 4-step group; tail covered by 256 B padding. */
    .irp off, 0,64,128
        prefetcht0 (64*SGEMM_PREFETCH_A_LINES+\off)(%rsi)
    .endr
#endif
#if SGEMM_PREFETCH_B_LINES > 0
    /* 4 * 128 B = 512 B (8 cache lines) per 4-step group; tail covered by 256 B padding. */
    .irp off, 0,64,128,192,256,320,384,448
        prefetcht0 (64*SGEMM_PREFETCH_B_LINES+\off)(%rdx)
    .endr
#endif
    .rept 4
        step
    .endr
    decl %eax
    jnz .Lfour

.Ltail:
    testl %edi, %edi
    jz .Lstore

.Lone:
    step
    decl %edi
    jnz .Lone

.Lstore:
    rows store
    vzeroupper
    ret

.size sgemm_asm_12x32, .-sgemm_asm_12x32
.section .note.GNU-stack,"",@progbits
