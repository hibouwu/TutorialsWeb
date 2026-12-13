#define _DEFAULT_SOURCE

#include "jit_x86.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

_Static_assert(offsetof(struct jit_tail_aux, avx2_mask) == 0, "jit_tail_aux.avx2_mask offset");
_Static_assert(offsetof(struct jit_tail_aux, k_mask) == 8, "jit_tail_aux.k_mask offset");
_Static_assert(offsetof(struct jit_tail_aux, first_k) == 12, "jit_tail_aux.first_k offset");

_Static_assert(offsetof(struct jit_sup_aux, lda_bytes) == 0, "jit_sup_aux.lda_bytes offset");
_Static_assert(offsetof(struct jit_sup_aux, ldb_bytes) == 8, "jit_sup_aux.ldb_bytes offset");
_Static_assert(offsetof(struct jit_sup_aux, ldc_bytes) == 16, "jit_sup_aux.ldc_bytes offset");
_Static_assert(offsetof(struct jit_sup_aux, avx2_mask) == 24, "jit_sup_aux.avx2_mask offset");
_Static_assert(offsetof(struct jit_sup_aux, k_mask) == 32, "jit_sup_aux.k_mask offset");
_Static_assert(offsetof(struct jit_sup_aux, first_k) == 36, "jit_sup_aux.first_k offset");

_Static_assert(offsetof(struct jit_brgemm_aux, a_batch) == 0, "jit_brgemm_aux.a_batch offset");
_Static_assert(offsetof(struct jit_brgemm_aux, b_batch) == 8, "jit_brgemm_aux.b_batch offset");
_Static_assert(offsetof(struct jit_brgemm_aux, depths) == 16, "jit_brgemm_aux.depths offset");
_Static_assert(offsetof(struct jit_brgemm_aux, bias_ptr) == 24, "jit_brgemm_aux.bias_ptr offset");
_Static_assert(offsetof(struct jit_brgemm_aux, avx2_mask) == 32, "jit_brgemm_aux.avx2_mask offset");
_Static_assert(offsetof(struct jit_brgemm_aux, k_mask) == 40, "jit_brgemm_aux.k_mask offset");
_Static_assert(offsetof(struct jit_brgemm_aux, flags) == 44, "jit_brgemm_aux.flags offset");
_Static_assert(offsetof(struct jit_brgemm_aux, alpha) == 48, "jit_brgemm_aux.alpha offset");
_Static_assert(offsetof(struct jit_brgemm_aux, beta) == 52, "jit_brgemm_aux.beta offset");

/* System V AMD64 caller-saved GPR indices (no callee-saved GPRs are ever touched). */
enum {
    GPR_RAX = 0,
    GPR_RCX = 1,
    GPR_RDX = 2,
    GPR_RSP = 4,
    GPR_RBP = 5,
    GPR_RSI = 6,
    GPR_RDI = 7,
    GPR_R8  = 8,
    GPR_R9  = 9,
    GPR_R10 = 10,
    GPR_R11 = 11
};

/* 32-byte aligned AVX2 lane mask table for active_lanes in 0..8 (bit 31 = 1 selects lane). */
static const int32_t g_avx2_lane_masks[9][8] __attribute__((aligned(32))) = {
    { 0,  0,  0,  0,  0,  0,  0,  0},
    {-1,  0,  0,  0,  0,  0,  0,  0},
    {-1, -1,  0,  0,  0,  0,  0,  0},
    {-1, -1, -1,  0,  0,  0,  0,  0},
    {-1, -1, -1, -1,  0,  0,  0,  0},
    {-1, -1, -1, -1, -1,  0,  0,  0},
    {-1, -1, -1, -1, -1, -1,  0,  0},
    {-1, -1, -1, -1, -1, -1, -1,  0},
    {-1, -1, -1, -1, -1, -1, -1, -1}
};

const int32_t *jit_avx2_lane_mask(int active_lanes) {
    if (active_lanes <= 0) {
        return g_avx2_lane_masks[0];
    }
    if (active_lanes >= 8) {
        return g_avx2_lane_masks[8];
    }
    return g_avx2_lane_masks[active_lanes];
}

int jit_arena_init(struct jit_arena *a, size_t min_bytes) {
    memset(a, 0, sizeof(*a));
    long page = sysconf(_SC_PAGESIZE);
    size_t page_bytes = (page > 0) ? (size_t)page : 4096u;
    size_t req = (min_bytes > 0) ? min_bytes : page_bytes;
    size_t cap = ((req + page_bytes - 1u) / page_bytes) * page_bytes;

    void *mem = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        a->err = 1;
        return -1;
    }
    a->base = (uint8_t *)mem;
    a->cap = cap;
    return 0;
}

int jit_arena_seal(struct jit_arena *a) {
    if (!a->base || a->err) {
        return -1;
    }
    if (a->sealed) {
        return 0;
    }
    /* Pad remaining bytes with 0xCC (int3) before switching RW -> RE (strict W^X). */
    if (a->len < a->cap) {
        memset(a->base + a->len, 0xCC, a->cap - a->len);
    }
    if (mprotect(a->base, a->cap, PROT_READ | PROT_EXEC) != 0) {
        a->err = 1;
        return -1;
    }
    a->sealed = 1;
    return 0;
}

void jit_arena_free(struct jit_arena *a) {
    if (a->base && a->cap > 0) {
        munmap(a->base, a->cap);
    }
    memset(a, 0, sizeof(*a));
}

/* ---------- Low-level byte & x86-64 operand encoders ---------- */

static inline void emit_u8(struct jit_arena *a, uint8_t v) {
    if (a->sealed || a->len >= a->cap) {
        a->err = 1;
        return;
    }
    a->base[a->len++] = v;
}

static inline void emit_i32(struct jit_arena *a, int32_t v) {
    uint32_t u = (uint32_t)v;
    emit_u8(a, (uint8_t)(u & 0xFFu));
    emit_u8(a, (uint8_t)((u >> 8) & 0xFFu));
    emit_u8(a, (uint8_t)((u >> 16) & 0xFFu));
    emit_u8(a, (uint8_t)((u >> 24) & 0xFFu));
}

static inline void align_code(struct jit_arena *a, size_t align, uint8_t pad_byte) {
    while ((a->len & (align - 1u)) != 0 && !a->err) {
        emit_u8(a, pad_byte);
    }
}

/*
 * Emit ModRM (+ optional SIB + disp8/disp32) for [base + index * scale + disp].
 *   index < 0 : no index register (base-only addressing).
 *   disp_scale: 1 for legacy/VEX, or EVEX tuple scale (64 for ZMM full-mem, 4 for broadcastss).
 */
static void emit_mem_modrm(struct jit_arena *a, int reg_low3, int base, int index, int scale,
                           int32_t disp, int32_t disp_scale) {
    int mod;
    int32_t scaled_disp = 0;

    if (disp == 0 && (base & 7) != GPR_RBP) {
        mod = 0;
    } else if (disp_scale > 0 && (disp % disp_scale) == 0 &&
               (disp / disp_scale) >= -128 && (disp / disp_scale) <= 127) {
        mod = 1;
        scaled_disp = disp / disp_scale;
    } else {
        mod = 2;
    }

    if (index >= 0) {
        if (index == GPR_RSP) {
            a->err = 1;
            return;
        }
        int ss = (scale == 1) ? 0 : (scale == 2 ? 1 : (scale == 4 ? 2 : 3));
        emit_u8(a, (uint8_t)((mod << 6) | ((reg_low3 & 7) << 3) | 4));
        emit_u8(a, (uint8_t)((ss << 6) | ((index & 7) << 3) | (base & 7)));
    } else if ((base & 7) == GPR_RSP) {
        emit_u8(a, (uint8_t)((mod << 6) | ((reg_low3 & 7) << 3) | 4));
        emit_u8(a, 0x24u);
    } else {
        emit_u8(a, (uint8_t)((mod << 6) | ((reg_low3 & 7) << 3) | (base & 7)));
    }

    if (mod == 1) {
        emit_u8(a, (uint8_t)(int8_t)scaled_disp);
    } else if (mod == 2) {
        emit_i32(a, disp);
    }
}

/* ---------- GPR / Control-flow instructions ---------- */

static void emit_rex_opt(struct jit_arena *a, int w, int reg, int index, int rm) {
    int r_bit = (reg >> 3) & 1;
    int x_bit = (index >= 0) ? ((index >> 3) & 1) : 0;
    int b_bit = (rm >> 3) & 1;
    if (w || r_bit || x_bit || b_bit) {
        emit_u8(a, (uint8_t)(0x40 | ((w & 1) << 3) | (r_bit << 2) | (x_bit << 1) | b_bit));
    }
}

static void emit_test_r32(struct jit_arena *a, int r) {
    emit_rex_opt(a, 0, r, -1, r);
    emit_u8(a, 0x85);
    emit_u8(a, (uint8_t)(0xC0 | ((r & 7) << 3) | (r & 7)));
}

static void emit_test_r32_imm32(struct jit_arena *a, int r, uint32_t imm) {
    emit_rex_opt(a, 0, 0, -1, r);
    emit_u8(a, 0xF7);
    emit_u8(a, (uint8_t)(0xC0 | (0 << 3) | (r & 7)));
    emit_i32(a, (int32_t)imm);
}

static void emit_xor_r32(struct jit_arena *a, int r) {
    emit_rex_opt(a, 0, r, -1, r);
    emit_u8(a, 0x31);
    emit_u8(a, (uint8_t)(0xC0 | ((r & 7) << 3) | (r & 7)));
}

static void emit_cmp_r32(struct jit_arena *a, int lhs, int rhs) {
    emit_rex_opt(a, 0, rhs, -1, lhs);
    emit_u8(a, 0x39);
    emit_u8(a, (uint8_t)(0xC0 | ((rhs & 7) << 3) | (lhs & 7)));
}

static void emit_inc_r32(struct jit_arena *a, int dst) {
    emit_rex_opt(a, 0, 0, -1, dst);
    emit_u8(a, 0xFF);
    emit_u8(a, (uint8_t)(0xC0 | (0 << 3) | (dst & 7)));
}

static void emit_mov_r32(struct jit_arena *a, int dst, int src) {
    emit_rex_opt(a, 0, src, -1, dst);
    emit_u8(a, 0x89);
    emit_u8(a, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emit_mov_r64(struct jit_arena *a, int dst, int src) {
    emit_rex_opt(a, 1, src, -1, dst);
    emit_u8(a, 0x89);
    emit_u8(a, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emit_mov_r32_mem(struct jit_arena *a, int dst, int base, int32_t disp) {
    emit_rex_opt(a, 0, dst, -1, base);
    emit_u8(a, 0x8B);
    emit_mem_modrm(a, dst & 7, base, -1, 1, disp, 1);
}

static void emit_mov_r64_mem(struct jit_arena *a, int dst, int base, int32_t disp) {
    emit_rex_opt(a, 1, dst, -1, base);
    emit_u8(a, 0x8B);
    emit_mem_modrm(a, dst & 7, base, -1, 1, disp, 1);
}

static void emit_mov_r32_arr(struct jit_arena *a, int dst, int base, int index, int scale) {
    emit_rex_opt(a, 0, dst, index, base);
    emit_u8(a, 0x8B);
    emit_mem_modrm(a, dst & 7, base, index, scale, 0, 1);
}

static void emit_mov_r64_arr(struct jit_arena *a, int dst, int base, int index, int scale) {
    emit_rex_opt(a, 1, dst, index, base);
    emit_u8(a, 0x8B);
    emit_mem_modrm(a, dst & 7, base, index, scale, 0, 1);
}

static void emit_lea_r64(struct jit_arena *a, int dst, int base, int index, int scale,
                         int32_t disp) {
    emit_rex_opt(a, 1, dst, index, base);
    emit_u8(a, 0x8D);
    emit_mem_modrm(a, dst & 7, base, index, scale, disp, 1);
}

static void emit_add_r64_reg(struct jit_arena *a, int dst, int src) {
    emit_rex_opt(a, 1, src, -1, dst);
    emit_u8(a, 0x01);
    emit_u8(a, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)));
}

static void emit_add_r64_imm(struct jit_arena *a, int dst, int32_t imm) {
    emit_rex_opt(a, 1, 0, -1, dst);
    if (imm >= -128 && imm <= 127) {
        emit_u8(a, 0x83);
        emit_u8(a, (uint8_t)(0xC0 | (dst & 7)));
        emit_u8(a, (uint8_t)(int8_t)imm);
    } else {
        emit_u8(a, 0x81);
        emit_u8(a, (uint8_t)(0xC0 | (dst & 7)));
        emit_i32(a, imm);
    }
}

static void emit_and_r32_imm8(struct jit_arena *a, int dst, uint8_t imm) {
    emit_rex_opt(a, 0, 0, -1, dst);
    emit_u8(a, 0x83);
    emit_u8(a, (uint8_t)(0xC0 | (4 << 3) | (dst & 7)));
    emit_u8(a, imm);
}

static void emit_shr_r32_imm8(struct jit_arena *a, int dst, uint8_t imm) {
    emit_rex_opt(a, 0, 0, -1, dst);
    emit_u8(a, 0xC1);
    emit_u8(a, (uint8_t)(0xC0 | (5 << 3) | (dst & 7)));
    emit_u8(a, imm);
}

static void emit_dec_r32(struct jit_arena *a, int dst) {
    emit_rex_opt(a, 0, 0, -1, dst);
    emit_u8(a, 0xFF);
    emit_u8(a, (uint8_t)(0xC0 | (1 << 3) | (dst & 7)));
}

static void emit_prefetcht0(struct jit_arena *a, int base, int32_t disp) {
    emit_rex_opt(a, 0, 0, -1, base);
    emit_u8(a, 0x0F);
    emit_u8(a, 0x18);
    emit_mem_modrm(a, 1, base, -1, 1, disp, 1);
}

static size_t emit_jcc_rel32(struct jit_arena *a, uint8_t cc_opcode) {
    emit_u8(a, 0x0F);
    emit_u8(a, cc_opcode);
    size_t patch_pos = a->len;
    emit_i32(a, 0);
    return patch_pos;
}

static size_t emit_je_fwd(struct jit_arena *a)  { return emit_jcc_rel32(a, 0x84); }
static size_t emit_jle_fwd(struct jit_arena *a) { return emit_jcc_rel32(a, 0x8E); }

static size_t emit_jmp_fwd(struct jit_arena *a) {
    emit_u8(a, 0xE9);
    size_t patch_pos = a->len;
    emit_i32(a, 0);
    return patch_pos;
}

static void patch_rel32(struct jit_arena *a, size_t patch_pos) {
    if (a->err || patch_pos + 4u > a->len) {
        a->err = 1;
        return;
    }
    int64_t rel = (int64_t)a->len - (int64_t)(patch_pos + 4u);
    if (rel < INT32_MIN || rel > INT32_MAX) {
        a->err = 1;
        return;
    }
    uint32_t u = (uint32_t)(int32_t)rel;
    a->base[patch_pos + 0] = (uint8_t)(u & 0xFFu);
    a->base[patch_pos + 1] = (uint8_t)((u >> 8) & 0xFFu);
    a->base[patch_pos + 2] = (uint8_t)((u >> 16) & 0xFFu);
    a->base[patch_pos + 3] = (uint8_t)((u >> 24) & 0xFFu);
}

static void emit_jnz_back(struct jit_arena *a, size_t target_pos) {
    emit_u8(a, 0x0F);
    emit_u8(a, 0x85);
    int64_t rel = (int64_t)target_pos - (int64_t)(a->len + 4u);
    if (rel < INT32_MIN || rel > INT32_MAX) {
        a->err = 1;
        return;
    }
    emit_i32(a, (int32_t)rel);
}

static void emit_jl_back(struct jit_arena *a, size_t target_pos) {
    emit_u8(a, 0x0F);
    emit_u8(a, 0x8C);
    int64_t rel = (int64_t)target_pos - (int64_t)(a->len + 4u);
    if (rel < INT32_MIN || rel > INT32_MAX) {
        a->err = 1;
        return;
    }
    emit_i32(a, (int32_t)rel);
}

static void emit_vzeroupper(struct jit_arena *a) {
    emit_u8(a, 0xC5);
    emit_u8(a, 0xF8);
    emit_u8(a, 0x77);
}

static void emit_ret(struct jit_arena *a) {
    emit_u8(a, 0xC3);
}

/* ---------- VEX (AVX2 256-bit & AVX-512F kmovw) encoders ---------- */

static void emit_vex3_prefix(struct jit_arena *a, int mmmmm, int w, int l, int pp,
                             int reg, int nds, int index, int rm_or_base) {
    int r_inv = ((reg >> 3) & 1) ^ 1;
    int x_inv = ((index >= 0 ? ((index >> 3) & 1) : 0)) ^ 1;
    int b_inv = ((rm_or_base >> 3) & 1) ^ 1;
    uint8_t b1 = (uint8_t)((r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (mmmmm & 0x1F));
    uint8_t b2 = (uint8_t)(((w & 1) << 7) | (((~nds) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3));
    emit_u8(a, 0xC4);
    emit_u8(a, b1);
    emit_u8(a, b2);
}

/* kmovw k_dst, r32_src : VEX.L0.0F.W0 92 /r */
static void emit_kmovw_k_r32(struct jit_arena *a, int k_dst, int r32_src) {
    emit_vex3_prefix(a, 1, 0, 0, 0, k_dst, 0, -1, r32_src);
    emit_u8(a, 0x92);
    emit_u8(a, (uint8_t)(0xC0 | ((k_dst & 7) << 3) | (r32_src & 7)));
}

static void emit_avx2_vxorps(struct jit_arena *a, int ymm) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm, ymm, -1, ymm);
    emit_u8(a, 0x57);
    emit_u8(a, (uint8_t)(0xC0 | ((ymm & 7) << 3) | (ymm & 7)));
}

static void emit_avx2_vmovups_load(struct jit_arena *a, int ymm_dst, int base, int32_t disp) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm_dst, 0, -1, base);
    emit_u8(a, 0x10);
    emit_mem_modrm(a, ymm_dst & 7, base, -1, 1, disp, 1);
}

static void emit_avx2_vmovaps_load(struct jit_arena *a, int ymm_dst, int base, int32_t disp) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm_dst, 0, -1, base);
    emit_u8(a, 0x28);
    emit_mem_modrm(a, ymm_dst & 7, base, -1, 1, disp, 1);
}

static void emit_avx2_vmovups_store(struct jit_arena *a, int base, int32_t disp, int ymm_src) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm_src, 0, -1, base);
    emit_u8(a, 0x11);
    emit_mem_modrm(a, ymm_src & 7, base, -1, 1, disp, 1);
}

static void emit_avx2_vmaskmovps_load(struct jit_arena *a, int ymm_dst, int ymm_mask,
                                      int base, int32_t disp) {
    emit_vex3_prefix(a, 2, 0, 1, 1, ymm_dst, ymm_mask, -1, base);
    emit_u8(a, 0x2C);
    emit_mem_modrm(a, ymm_dst & 7, base, -1, 1, disp, 1);
}

static void emit_avx2_vmaskmovps_store(struct jit_arena *a, int base, int32_t disp,
                                       int ymm_mask, int ymm_src) {
    emit_vex3_prefix(a, 2, 0, 1, 1, ymm_src, ymm_mask, -1, base);
    emit_u8(a, 0x2E);
    emit_mem_modrm(a, ymm_src & 7, base, -1, 1, disp, 1);
}

static void emit_avx2_vbroadcastss(struct jit_arena *a, int ymm_dst, int base, int index,
                                   int scale, int32_t disp) {
    emit_vex3_prefix(a, 2, 0, 1, 1, ymm_dst, 0, index, base);
    emit_u8(a, 0x18);
    emit_mem_modrm(a, ymm_dst & 7, base, index, scale, disp, 1);
}

static void emit_avx2_vfmadd231ps(struct jit_arena *a, int ymm_dst, int ymm_s1, int ymm_s2) {
    emit_vex3_prefix(a, 2, 0, 1, 1, ymm_dst, ymm_s1, -1, ymm_s2);
    emit_u8(a, 0xB8);
    emit_u8(a, (uint8_t)(0xC0 | ((ymm_dst & 7) << 3) | (ymm_s2 & 7)));
}

static void emit_avx2_vmulps(struct jit_arena *a, int ymm_dst, int ymm_s1, int ymm_s2) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm_dst, ymm_s1, -1, ymm_s2);
    emit_u8(a, 0x59);
    emit_u8(a, (uint8_t)(0xC0 | ((ymm_dst & 7) << 3) | (ymm_s2 & 7)));
}

static void emit_avx2_vaddps(struct jit_arena *a, int ymm_dst, int ymm_s1, int ymm_s2) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm_dst, ymm_s1, -1, ymm_s2);
    emit_u8(a, 0x58);
    emit_u8(a, (uint8_t)(0xC0 | ((ymm_dst & 7) << 3) | (ymm_s2 & 7)));
}

static void emit_avx2_vmaxps(struct jit_arena *a, int ymm_dst, int ymm_s1, int ymm_s2) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm_dst, ymm_s1, -1, ymm_s2);
    emit_u8(a, 0x5F);
    emit_u8(a, (uint8_t)(0xC0 | ((ymm_dst & 7) << 3) | (ymm_s2 & 7)));
}

static void emit_avx2_vmovntps_store(struct jit_arena *a, int base, int32_t disp, int ymm_src) {
    emit_vex3_prefix(a, 1, 0, 1, 0, ymm_src, 0, -1, base);
    emit_u8(a, 0x2B);
    emit_mem_modrm(a, ymm_src & 7, base, -1, 1, disp, 1);
}

/* ---------- EVEX (AVX-512F 512-bit) encoders ---------- */

static void emit_evex_reg(struct jit_arena *a, int mmm, int pp, int w,
                          int reg, int nds, int rm_zmm, int k, int z, uint8_t opcode) {
    if (z && k == 0) {
        a->err = 1;
        return;
    }
    int r_inv  = ((reg >> 3) & 1) ^ 1;
    int rp_inv = ((reg >> 4) & 1) ^ 1;
    int b_inv  = ((rm_zmm >> 3) & 1) ^ 1;
    int x_inv  = ((rm_zmm >> 4) & 1) ^ 1; /* EVEX.X encodes bit 4 of ZMM rm in Mod=11 */
    int vp_inv = ((nds >> 4) & 1) ^ 1;

    uint8_t p0 = (uint8_t)((r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (rp_inv << 4) | (mmm & 7));
    uint8_t p1 = (uint8_t)(((w & 1) << 7) | (((~nds) & 0x0F) << 3) | 0x04 | (pp & 3));
    uint8_t p2 = (uint8_t)(((z & 1) << 7) | (2 << 5) | (vp_inv << 3) | (k & 7));

    emit_u8(a, 0x62);
    emit_u8(a, p0);
    emit_u8(a, p1);
    emit_u8(a, p2);
    emit_u8(a, opcode);
    emit_u8(a, (uint8_t)(0xC0 | ((reg & 7) << 3) | (rm_zmm & 7)));
}

static void emit_evex_mem(struct jit_arena *a, int mmm, int pp, int w,
                          int reg, int nds, int base, int index, int scale,
                          int32_t disp, int32_t disp_scale, int k, int z, uint8_t opcode) {
    if (z && k == 0) {
        a->err = 1;
        return;
    }
    int r_inv  = ((reg >> 3) & 1) ^ 1;
    int rp_inv = ((reg >> 4) & 1) ^ 1;
    int b_inv  = ((base >> 3) & 1) ^ 1;
    int x_inv  = ((index >= 0 ? ((index >> 3) & 1) : 0)) ^ 1;
    int vp_inv = ((nds >> 4) & 1) ^ 1;

    uint8_t p0 = (uint8_t)((r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (rp_inv << 4) | (mmm & 7));
    uint8_t p1 = (uint8_t)(((w & 1) << 7) | (((~nds) & 0x0F) << 3) | 0x04 | (pp & 3));
    uint8_t p2 = (uint8_t)(((z & 1) << 7) | (2 << 5) | (vp_inv << 3) | (k & 7));

    emit_u8(a, 0x62);
    emit_u8(a, p0);
    emit_u8(a, p1);
    emit_u8(a, p2);
    emit_u8(a, opcode);
    emit_mem_modrm(a, reg & 7, base, index, scale, disp, disp_scale);
}

/* vpxord zmm, zmm, zmm : EVEX.512.66.0F.W0 EF /r (pure AVX-512F zeroing idiom) */
static void emit_avx512_vzero(struct jit_arena *a, int zmm) {
    emit_evex_reg(a, 1, 1, 0, zmm, zmm, zmm, 0, 0, 0xEF);
}

static void emit_avx512_vmovups_load(struct jit_arena *a, int zmm_dst, int base, int32_t disp,
                                     int k_mask) {
    emit_evex_mem(a, 1, 0, 0, zmm_dst, 0, base, -1, 1, disp, 64, k_mask, k_mask ? 1 : 0, 0x10);
}

static void emit_avx512_vmovaps_load(struct jit_arena *a, int zmm_dst, int base, int32_t disp) {
    emit_evex_mem(a, 1, 0, 0, zmm_dst, 0, base, -1, 1, disp, 64, 0, 0, 0x28);
}

static void emit_avx512_vmovups_store(struct jit_arena *a, int base, int32_t disp, int zmm_src,
                                      int k_mask) {
    /* EVEX stores never set zeroing bit z (z must be 0 or hardware raises #UD). */
    emit_evex_mem(a, 1, 0, 0, zmm_src, 0, base, -1, 1, disp, 64, k_mask, 0, 0x11);
}

static void emit_avx512_vbroadcastss(struct jit_arena *a, int zmm_dst, int base, int index,
                                     int scale, int32_t disp) {
    emit_evex_mem(a, 2, 1, 0, zmm_dst, 0, base, index, scale, disp, 4, 0, 0, 0x18);
}

static void emit_avx512_vfmadd231ps(struct jit_arena *a, int zmm_dst, int zmm_s1, int zmm_s2) {
    emit_evex_reg(a, 2, 1, 0, zmm_dst, zmm_s1, zmm_s2, 0, 0, 0xB8);
}

static void emit_avx512_vmulps(struct jit_arena *a, int zmm_dst, int zmm_s1, int zmm_s2) {
    emit_evex_reg(a, 1, 0, 0, zmm_dst, zmm_s1, zmm_s2, 0, 0, 0x59);
}

static void emit_avx512_vaddps(struct jit_arena *a, int zmm_dst, int zmm_s1, int zmm_s2) {
    emit_evex_reg(a, 1, 0, 0, zmm_dst, zmm_s1, zmm_s2, 0, 0, 0x58);
}

static void emit_avx512_vmaxps(struct jit_arena *a, int zmm_dst, int zmm_s1, int zmm_s2) {
    emit_evex_reg(a, 1, 0, 0, zmm_dst, zmm_s1, zmm_s2, 0, 0, 0x5F);
}

static void emit_avx512_vmovntps_store(struct jit_arena *a, int base, int32_t disp, int zmm_src) {
    emit_evex_mem(a, 1, 0, 0, zmm_src, 0, base, -1, 1, disp, 64, 0, 0, 0x2B);
}

/* ---------- Unified ISA helpers for C init/load/store and FMA steps ---------- */

static void emit_zero_acc(struct jit_arena *a, enum jit_isa isa, int rows, int groups,
                          int active_groups) {
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vzero(a, acc);
            } else {
                emit_avx2_vxorps(a, acc);
            }
        }
    }
}

static void emit_load_c_rows(struct jit_arena *a, enum jit_isa isa, int rows, int groups,
                             enum jit_col_mode col_mode, int ptr_gpr, int stride_gpr) {
    int vec_bytes = (isa == JIT_ISA_AVX512) ? 64 : 32;

    for (int r = 0; r < rows; ++r) {
        int acc0 = r * groups + 0;
        int acc1 = r * groups + 1;

        if (col_mode == JIT_COL_FULL) {
            for (int g = 0; g < groups; ++g) {
                if (isa == JIT_ISA_AVX512) {
                    emit_avx512_vmovups_load(a, r * groups + g, ptr_gpr, g * vec_bytes, 0);
                } else {
                    emit_avx2_vmovups_load(a, r * groups + g, ptr_gpr, g * vec_bytes);
                }
            }
        } else if (col_mode == JIT_COL_TAIL_LO) {
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmovups_load(a, acc0, ptr_gpr, 0, 1);
            } else {
                emit_avx2_vmaskmovps_load(a, acc0, 15, ptr_gpr, 0);
            }
        } else { /* JIT_COL_TAIL_HI */
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmovups_load(a, acc0, ptr_gpr, 0, 0);
                emit_avx512_vmovups_load(a, acc1, ptr_gpr, vec_bytes, 1);
            } else {
                emit_avx2_vmovups_load(a, acc0, ptr_gpr, 0);
                emit_avx2_vmaskmovps_load(a, acc1, 15, ptr_gpr, vec_bytes);
            }
        }

        if (r + 1 < rows) {
            emit_add_r64_reg(a, ptr_gpr, stride_gpr);
        }
    }
}

static void emit_store_c_rows(struct jit_arena *a, enum jit_isa isa, int rows, int groups,
                              enum jit_col_mode col_mode, int ptr_gpr, int stride_gpr) {
    int vec_bytes = (isa == JIT_ISA_AVX512) ? 64 : 32;

    for (int r = 0; r < rows; ++r) {
        int acc0 = r * groups + 0;
        int acc1 = r * groups + 1;

        if (col_mode == JIT_COL_FULL) {
            for (int g = 0; g < groups; ++g) {
                if (isa == JIT_ISA_AVX512) {
                    emit_avx512_vmovups_store(a, ptr_gpr, g * vec_bytes, r * groups + g, 0);
                } else {
                    emit_avx2_vmovups_store(a, ptr_gpr, g * vec_bytes, r * groups + g);
                }
            }
        } else if (col_mode == JIT_COL_TAIL_LO) {
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmovups_store(a, ptr_gpr, 0, acc0, 1);
            } else {
                emit_avx2_vmaskmovps_store(a, ptr_gpr, 0, 15, acc0);
            }
        } else { /* JIT_COL_TAIL_HI */
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmovups_store(a, ptr_gpr, 0, acc0, 0);
                emit_avx512_vmovups_store(a, ptr_gpr, vec_bytes, acc1, 1);
            } else {
                emit_avx2_vmovups_store(a, ptr_gpr, 0, acc0);
                emit_avx2_vmaskmovps_store(a, ptr_gpr, vec_bytes, 15, acc1);
            }
        }

        if (r + 1 < rows) {
            emit_add_r64_reg(a, ptr_gpr, stride_gpr);
        }
    }
}

static void emit_load_vec_row(struct jit_arena *a, enum jit_isa isa, int groups,
                              enum jit_col_mode col_mode, int ptr_gpr, int v_dst0, int v_dst1) {
    int vec_bytes = (isa == JIT_ISA_AVX512) ? 64 : 32;
    if (col_mode == JIT_COL_FULL) {
        for (int g = 0; g < groups; ++g) {
            int dst = (g == 0) ? v_dst0 : v_dst1;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmovups_load(a, dst, ptr_gpr, g * vec_bytes, 0);
            } else {
                emit_avx2_vmovups_load(a, dst, ptr_gpr, g * vec_bytes);
            }
        }
    } else if (col_mode == JIT_COL_TAIL_LO) {
        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vmovups_load(a, v_dst0, ptr_gpr, 0, 1);
        } else {
            emit_avx2_vmaskmovps_load(a, v_dst0, 15, ptr_gpr, 0);
        }
    } else { /* JIT_COL_TAIL_HI */
        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vmovups_load(a, v_dst0, ptr_gpr, 0, 0);
            emit_avx512_vmovups_load(a, v_dst1, ptr_gpr, vec_bytes, 1);
        } else {
            emit_avx2_vmovups_load(a, v_dst0, ptr_gpr, 0);
            emit_avx2_vmaskmovps_load(a, v_dst1, 15, ptr_gpr, vec_bytes);
        }
    }
}

static void emit_store_c_rows_nt(struct jit_arena *a, enum jit_isa isa, int rows, int groups,
                                 int ptr_gpr, int stride_gpr) {
    int vec_bytes = (isa == JIT_ISA_AVX512) ? 64 : 32;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            int acc = r * groups + g;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmovntps_store(a, ptr_gpr, g * vec_bytes, acc);
            } else {
                emit_avx2_vmovntps_store(a, ptr_gpr, g * vec_bytes, acc);
            }
        }
        if (r + 1 < rows) {
            emit_add_r64_reg(a, ptr_gpr, stride_gpr);
        }
    }
}

static void emit_packed_step(struct jit_arena *a, enum jit_isa isa, int rows, int nr,
                             int groups, int active_groups, int step_u) {
    int vec_bytes = (isa == JIT_ISA_AVX512) ? 64 : 32;
    int bv_base = (isa == JIT_ISA_AVX512) ? 28 : 12;

    for (int g = 0; g < active_groups; ++g) {
        int32_t b_disp = (step_u * nr * 4) + g * vec_bytes;
        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vmovaps_load(a, bv_base + g, GPR_RDX, b_disp);
        } else {
            emit_avx2_vmovaps_load(a, bv_base + g, GPR_RDX, b_disp);
        }
    }

    for (int r = 0; r < rows; ++r) {
        int32_t a_disp = (step_u * rows + r) * 4;
        int av = (isa == JIT_ISA_AVX512) ? (30 + (r & 1)) : 14;
        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vbroadcastss(a, av, GPR_RSI, -1, 1, a_disp);
        } else {
            emit_avx2_vbroadcastss(a, av, GPR_RSI, -1, 1, a_disp);
        }
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vfmadd231ps(a, acc, av, bv_base + g);
            } else {
                emit_avx2_vfmadd231ps(a, acc, av, bv_base + g);
            }
        }
    }
}

static void emit_sup_step(struct jit_arena *a, enum jit_isa isa, int rows, int groups,
                          enum jit_col_mode col_mode, int step_u) {
    int vec_bytes = (isa == JIT_ISA_AVX512) ? 64 : 32;
    int bv_base = (isa == JIT_ISA_AVX512) ? 28 : 12;
    int active_groups = (col_mode == JIT_COL_TAIL_LO) ? 1 : groups;

    /* Unaligned / masked load of B[p, jr ..] directly from user matrix B (rdx), then rdx += ldb. */
    if (col_mode == JIT_COL_FULL) {
        for (int g = 0; g < groups; ++g) {
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmovups_load(a, bv_base + g, GPR_RDX, g * vec_bytes, 0);
            } else {
                emit_avx2_vmovups_load(a, bv_base + g, GPR_RDX, g * vec_bytes);
            }
        }
    } else if (col_mode == JIT_COL_TAIL_LO) {
        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vmovups_load(a, bv_base + 0, GPR_RDX, 0, 1);
        } else {
            emit_avx2_vmaskmovps_load(a, bv_base + 0, 15, GPR_RDX, 0);
        }
    } else { /* JIT_COL_TAIL_HI */
        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vmovups_load(a, bv_base + 0, GPR_RDX, 0, 0);
            emit_avx512_vmovups_load(a, bv_base + 1, GPR_RDX, vec_bytes, 1);
        } else {
            emit_avx2_vmovups_load(a, bv_base + 0, GPR_RDX, 0);
            emit_avx2_vmaskmovps_load(a, bv_base + 1, 15, GPR_RDX, vec_bytes);
        }
    }
    emit_add_r64_reg(a, GPR_RDX, GPR_R10);

    /* Strided scalar broadcast of A[ir + r, p + step_u] via SIB [rsi/rax + {0,1,2}*r9 + u*4]. */
    for (int r = 0; r < rows; ++r) {
        int base_gpr = (r < 3) ? GPR_RSI : GPR_RAX;
        int sub_r = (r < 3) ? r : (r - 3);
        int idx_gpr = (sub_r == 0) ? -1 : GPR_R9;
        int scale = (sub_r == 2) ? 2 : 1;
        int32_t disp = step_u * 4;
        int av = (isa == JIT_ISA_AVX512) ? (30 + (r & 1)) : 14;

        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vbroadcastss(a, av, base_gpr, idx_gpr, scale, disp);
        } else {
            emit_avx2_vbroadcastss(a, av, base_gpr, idx_gpr, scale, disp);
        }
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vfmadd231ps(a, acc, av, bv_base + g);
            } else {
                emit_avx2_vfmadd231ps(a, acc, av, bv_base + g);
            }
        }
    }
}

/* ---------- Public Packed & SUP Microkernel Compilers ---------- */

ptrdiff_t jit_emit_packed_kernel(struct jit_arena *a, enum jit_isa isa, int rows, int nr,
                                 enum jit_col_mode col_mode, int pfa_lines, int pfb_lines) {
    int lanes = (isa == JIT_ISA_AVX512) ? 16 : (isa == JIT_ISA_AVX2 ? 8 : 0);
    int max_acc = (isa == JIT_ISA_AVX512) ? 24 : 12;
    if (!lanes || rows < 1 || (nr != lanes && nr != 2 * lanes)) {
        return -1;
    }
    if ((int)col_mode < JIT_COL_FULL || (int)col_mode >= JIT_COL_MODE_COUNT) {
        return -1;
    }
    int groups = nr / lanes;
    if (rows > max_acc / groups || (col_mode == JIT_COL_TAIL_HI && groups < 2)) {
        return -1;
    }
    if (pfa_lines < 0 || pfa_lines > 4 || pfb_lines < 0 || pfb_lines > 4) {
        return -1;
    }

    align_code(a, 64, 0xCC);
    ptrdiff_t entry = (ptrdiff_t)a->len;
    int active_groups = (col_mode == JIT_COL_TAIL_LO) ? 1 : groups;

    /* Guard depth <= 0. */
    emit_test_r32(a, GPR_RDI);
    size_t jle_noop = emit_jle_fwd(a);

    /* Unpack tail mask + first_k from struct jit_tail_aux when col_mode != JIT_COL_FULL. */
    if (col_mode != JIT_COL_FULL) {
        if (isa == JIT_ISA_AVX512) {
            emit_mov_r32_mem(a, GPR_RAX, GPR_R9, (int32_t)offsetof(struct jit_tail_aux, k_mask));
            emit_kmovw_k_r32(a, 1, GPR_RAX);
        } else {
            emit_mov_r64_mem(a, GPR_RAX, GPR_R9, (int32_t)offsetof(struct jit_tail_aux, avx2_mask));
            emit_avx2_vmovups_load(a, 15, GPR_RAX, 0);
        }
        emit_mov_r32_mem(a, GPR_R9, GPR_R9, (int32_t)offsetof(struct jit_tail_aux, first_k));
    }

    /* first_k != 0 ? zero accumulators : load existing C rows via rax. */
    emit_test_r32(a, GPR_R9);
    size_t je_load_c = emit_je_fwd(a);
    emit_zero_acc(a, isa, rows, groups, active_groups);
    size_t jmp_depth = emit_jmp_fwd(a);

    patch_rel32(a, je_load_c);
    emit_mov_r64(a, GPR_RAX, GPR_RCX);
    emit_load_c_rows(a, isa, rows, groups, col_mode, GPR_RAX, GPR_R8);

    /* 4x-unrolled main k-loop + 1x remainder loop. */
    patch_rel32(a, jmp_depth);
    emit_mov_r32(a, GPR_RAX, GPR_RDI);
    emit_and_r32_imm8(a, GPR_RDI, 3);
    emit_shr_r32_imm8(a, GPR_RAX, 2);
    size_t jz_tail = emit_je_fwd(a);

    align_code(a, 16, 0x90);
    size_t loop_four = a->len;
    if (pfa_lines > 0) {
        for (int off = 0; off < 4 * rows * 4; off += 64) {
            emit_prefetcht0(a, GPR_RSI, pfa_lines * 64 + off);
        }
    }
    if (pfb_lines > 0) {
        for (int off = 0; off < 4 * nr * 4; off += 64) {
            emit_prefetcht0(a, GPR_RDX, pfb_lines * 64 + off);
        }
    }
    for (int u = 0; u < 4; ++u) {
        emit_packed_step(a, isa, rows, nr, groups, active_groups, u);
    }
    emit_add_r64_imm(a, GPR_RSI, 4 * rows * 4);
    emit_add_r64_imm(a, GPR_RDX, 4 * nr * 4);
    emit_dec_r32(a, GPR_RAX);
    emit_jnz_back(a, loop_four);

    patch_rel32(a, jz_tail);
    emit_test_r32(a, GPR_RDI);
    size_t jz_store = emit_je_fwd(a);

    size_t loop_one = a->len;
    emit_packed_step(a, isa, rows, nr, groups, active_groups, 0);
    emit_add_r64_imm(a, GPR_RSI, rows * 4);
    emit_add_r64_imm(a, GPR_RDX, nr * 4);
    emit_dec_r32(a, GPR_RDI);
    emit_jnz_back(a, loop_one);

    /* Store accumulators back to C, vzeroupper, ret. */
    patch_rel32(a, jz_store);
    emit_store_c_rows(a, isa, rows, groups, col_mode, GPR_RCX, GPR_R8);
    emit_vzeroupper(a);

    patch_rel32(a, jle_noop);
    emit_ret(a);

    return a->err ? -1 : entry;
}

ptrdiff_t jit_emit_sup_kernel(struct jit_arena *a, enum jit_isa isa, int rows, int nr,
                              enum jit_col_mode col_mode) {
    int lanes = (isa == JIT_ISA_AVX512) ? 16 : (isa == JIT_ISA_AVX2 ? 8 : 0);
    int max_acc = (isa == JIT_ISA_AVX512) ? 24 : 12;
    if (!lanes || rows < 1 || rows > JIT_MAX_SUP_MR || (nr != lanes && nr != 2 * lanes)) {
        return -1;
    }
    if ((int)col_mode < JIT_COL_FULL || (int)col_mode >= JIT_COL_MODE_COUNT) {
        return -1;
    }
    int groups = nr / lanes;
    if (rows > max_acc / groups || (col_mode == JIT_COL_TAIL_HI && groups < 2)) {
        return -1;
    }

    align_code(a, 64, 0xCC);
    ptrdiff_t entry = (ptrdiff_t)a->len;
    int active_groups = (col_mode == JIT_COL_TAIL_LO) ? 1 : groups;

    emit_test_r32(a, GPR_RDI);
    size_t jle_noop = emit_jle_fwd(a);

    /* Load ldc_bytes into r11 (preserved across p-loop along with rcx = c). */
    emit_mov_r64_mem(a, GPR_R11, GPR_R8, (int32_t)offsetof(struct jit_sup_aux, ldc_bytes));

    if (col_mode != JIT_COL_FULL) {
        if (isa == JIT_ISA_AVX512) {
            emit_mov_r32_mem(a, GPR_RAX, GPR_R8, (int32_t)offsetof(struct jit_sup_aux, k_mask));
            emit_kmovw_k_r32(a, 1, GPR_RAX);
        } else {
            emit_mov_r64_mem(a, GPR_RAX, GPR_R8, (int32_t)offsetof(struct jit_sup_aux, avx2_mask));
            emit_avx2_vmovups_load(a, 15, GPR_RAX, 0);
        }
    }

    /* Check aux->first_k. */
    emit_mov_r32_mem(a, GPR_RAX, GPR_R8, (int32_t)offsetof(struct jit_sup_aux, first_k));
    emit_test_r32(a, GPR_RAX);
    size_t je_load_c = emit_je_fwd(a);
    emit_zero_acc(a, isa, rows, groups, active_groups);
    size_t jmp_setup = emit_jmp_fwd(a);

    patch_rel32(a, je_load_c);
    emit_mov_r64(a, GPR_R10, GPR_RCX);
    emit_load_c_rows(a, isa, rows, groups, col_mode, GPR_R10, GPR_R11);

    /* Setup strided A/B loop registers: r9 = lda_bytes, r10 = ldb_bytes, rax = a + 3*lda_bytes. */
    patch_rel32(a, jmp_setup);
    emit_mov_r64_mem(a, GPR_R9, GPR_R8, (int32_t)offsetof(struct jit_sup_aux, lda_bytes));
    emit_mov_r64_mem(a, GPR_R10, GPR_R8, (int32_t)offsetof(struct jit_sup_aux, ldb_bytes));
    if (rows >= 4) {
        emit_lea_r64(a, GPR_RAX, GPR_RSI, GPR_R9, 2, 0);
        emit_add_r64_reg(a, GPR_RAX, GPR_R9);
    }

    /* r8d is now free to count 4x-unrolled k-groups while edi holds depth % 4. */
    emit_mov_r32(a, GPR_R8, GPR_RDI);
    emit_and_r32_imm8(a, GPR_RDI, 3);
    emit_shr_r32_imm8(a, GPR_R8, 2);
    size_t jz_tail = emit_je_fwd(a);

    align_code(a, 16, 0x90);
    size_t loop_four = a->len;
    for (int u = 0; u < 4; ++u) {
        emit_sup_step(a, isa, rows, groups, col_mode, u);
    }
    emit_add_r64_imm(a, GPR_RSI, 16);
    if (rows >= 4) {
        emit_add_r64_imm(a, GPR_RAX, 16);
    }
    emit_dec_r32(a, GPR_R8);
    emit_jnz_back(a, loop_four);

    patch_rel32(a, jz_tail);
    emit_test_r32(a, GPR_RDI);
    size_t jz_store = emit_je_fwd(a);

    size_t loop_one = a->len;
    emit_sup_step(a, isa, rows, groups, col_mode, 0);
    emit_add_r64_imm(a, GPR_RSI, 4);
    if (rows >= 4) {
        emit_add_r64_imm(a, GPR_RAX, 4);
    }
    emit_dec_r32(a, GPR_RDI);
    emit_jnz_back(a, loop_one);

    patch_rel32(a, jz_store);
    emit_store_c_rows(a, isa, rows, groups, col_mode, GPR_RCX, GPR_R11);
    emit_vzeroupper(a);

    patch_rel32(a, jle_noop);
    emit_ret(a);

    return a->err ? -1 : entry;
}

ptrdiff_t jit_emit_brgemm_kernel(struct jit_arena *a, enum jit_isa isa, int rows, int nr,
                                 enum jit_col_mode col_mode, int pfa_lines, int pfb_lines) {
    int lanes = (isa == JIT_ISA_AVX512) ? 16 : (isa == JIT_ISA_AVX2 ? 8 : 0);
    int max_acc = (isa == JIT_ISA_AVX512) ? 24 : 12;
    if (!lanes || rows < 1 || (nr != lanes && nr != 2 * lanes)) {
        return -1;
    }
    if ((int)col_mode < JIT_COL_FULL || (int)col_mode >= JIT_COL_MODE_COUNT) {
        return -1;
    }
    int groups = nr / lanes;
    if (rows > max_acc / groups || (col_mode == JIT_COL_TAIL_HI && groups < 2)) {
        return -1;
    }
    if (pfa_lines < 0 || pfa_lines > 4 || pfb_lines < 0 || pfb_lines > 4) {
        return -1;
    }

    align_code(a, 64, 0xCC);
    ptrdiff_t entry = (ptrdiff_t)a->len;
    int active_groups = (col_mode == JIT_COL_TAIL_LO) ? 1 : groups;
    int v_tmp0 = (isa == JIT_ISA_AVX512) ? 28 : 12;
    int v_tmp1 = (isa == JIT_ISA_AVX512) ? 29 : 13;
    int v_sc   = (isa == JIT_ISA_AVX512) ? 30 : 14;

    /*
     * System V AMD64 entry arguments:
     *   edi = batch_len, rsi = c, rdx = ldc_bytes, rcx = aux
     * Preserve in caller-saved GPRs:
     *   r11 = c, r10 = ldc_bytes, r9 = aux, ecx = batch_len
     */
    emit_mov_r64(a, GPR_R11, GPR_RSI);
    emit_mov_r64(a, GPR_R10, GPR_RDX);
    emit_mov_r64(a, GPR_R9, GPR_RCX);
    emit_mov_r32(a, GPR_RCX, GPR_RDI);

    if (col_mode != JIT_COL_FULL) {
        if (isa == JIT_ISA_AVX512) {
            emit_mov_r32_mem(a, GPR_RAX, GPR_R9,
                             (int32_t)offsetof(struct jit_brgemm_aux, k_mask));
            emit_kmovw_k_r32(a, 1, GPR_RAX);
        } else {
            emit_mov_r64_mem(a, GPR_RAX, GPR_R9,
                             (int32_t)offsetof(struct jit_brgemm_aux, avx2_mask));
            emit_avx2_vmovups_load(a, 15, GPR_RAX, 0);
        }
    }

    /* Initialize accumulators: load C when JIT_EPI_ACCUM_C is set, else zero accumulators. */
    emit_mov_r32_mem(a, GPR_RDI, GPR_R9, (int32_t)offsetof(struct jit_brgemm_aux, flags));
    emit_test_r32_imm32(a, GPR_RDI, JIT_EPI_ACCUM_C);
    size_t jz_zero_init = emit_je_fwd(a);
    emit_mov_r64(a, GPR_RAX, GPR_R11);
    emit_load_c_rows(a, isa, rows, groups, col_mode, GPR_RAX, GPR_R10);
    size_t jmp_batch_guard = emit_jmp_fwd(a);

    patch_rel32(a, jz_zero_init);
    emit_zero_acc(a, isa, rows, groups, active_groups);

    /* Batch loop: for (r8d = 0; r8d < ecx; ++r8d) accumulate A_batch[r8] * B_batch[r8]. */
    patch_rel32(a, jmp_batch_guard);
    emit_test_r32(a, GPR_RCX);
    size_t jle_after_batch = emit_jle_fwd(a);
    emit_xor_r32(a, GPR_R8);

    align_code(a, 16, 0x90);
    size_t batch_loop = a->len;
    emit_mov_r64_mem(a, GPR_RAX, GPR_R9, (int32_t)offsetof(struct jit_brgemm_aux, depths));
    emit_mov_r32_arr(a, GPR_RDI, GPR_RAX, GPR_R8, 4);
    emit_test_r32(a, GPR_RDI);
    size_t jle_next_batch = emit_jle_fwd(a);

    emit_mov_r64_mem(a, GPR_RAX, GPR_R9, (int32_t)offsetof(struct jit_brgemm_aux, a_batch));
    emit_mov_r64_arr(a, GPR_RSI, GPR_RAX, GPR_R8, 8);
    emit_mov_r64_mem(a, GPR_RAX, GPR_R9, (int32_t)offsetof(struct jit_brgemm_aux, b_batch));
    emit_mov_r64_arr(a, GPR_RDX, GPR_RAX, GPR_R8, 8);

    emit_mov_r32(a, GPR_RAX, GPR_RDI);
    emit_and_r32_imm8(a, GPR_RDI, 3);
    emit_shr_r32_imm8(a, GPR_RAX, 2);
    size_t jz_tail_1x = emit_je_fwd(a);

    align_code(a, 16, 0x90);
    size_t loop_four = a->len;
    if (pfa_lines > 0) {
        for (int off = 0; off < 4 * rows * 4; off += 64) {
            emit_prefetcht0(a, GPR_RSI, pfa_lines * 64 + off);
        }
    }
    if (pfb_lines > 0) {
        for (int off = 0; off < 4 * nr * 4; off += 64) {
            emit_prefetcht0(a, GPR_RDX, pfb_lines * 64 + off);
        }
    }
    for (int u = 0; u < 4; ++u) {
        emit_packed_step(a, isa, rows, nr, groups, active_groups, u);
    }
    emit_add_r64_imm(a, GPR_RSI, 4 * rows * 4);
    emit_add_r64_imm(a, GPR_RDX, 4 * nr * 4);
    emit_dec_r32(a, GPR_RAX);
    emit_jnz_back(a, loop_four);

    patch_rel32(a, jz_tail_1x);
    emit_test_r32(a, GPR_RDI);
    size_t jz_done_panel = emit_je_fwd(a);

    size_t loop_one = a->len;
    emit_packed_step(a, isa, rows, nr, groups, active_groups, 0);
    emit_add_r64_imm(a, GPR_RSI, rows * 4);
    emit_add_r64_imm(a, GPR_RDX, nr * 4);
    emit_dec_r32(a, GPR_RDI);
    emit_jnz_back(a, loop_one);

    patch_rel32(a, jz_done_panel);
    patch_rel32(a, jle_next_batch);
    emit_inc_r32(a, GPR_R8);
    emit_cmp_r32(a, GPR_R8, GPR_RCX);
    emit_jl_back(a, batch_loop);

    /* ---------- Fused In-Register Epilogue ---------- */
    patch_rel32(a, jle_after_batch);
    emit_mov_r32_mem(a, GPR_RDI, GPR_R9, (int32_t)offsetof(struct jit_brgemm_aux, flags));

    /* 1) Optional alpha scaling: acc *= alpha */
    emit_test_r32_imm32(a, GPR_RDI, JIT_EPI_ALPHA);
    size_t jz_skip_alpha = emit_je_fwd(a);
    if (isa == JIT_ISA_AVX512) {
        emit_avx512_vbroadcastss(a, v_sc, GPR_R9, -1, 1,
                                 (int32_t)offsetof(struct jit_brgemm_aux, alpha));
    } else {
        emit_avx2_vbroadcastss(a, v_sc, GPR_R9, -1, 1,
                               (int32_t)offsetof(struct jit_brgemm_aux, alpha));
    }
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmulps(a, acc, acc, v_sc);
            } else {
                emit_avx2_vmulps(a, acc, acc, v_sc);
            }
        }
    }
    patch_rel32(a, jz_skip_alpha);

    /* 2) Optional beta * old_C accumulation (never reads C when JIT_EPI_BETA is clear) */
    emit_test_r32_imm32(a, GPR_RDI, JIT_EPI_BETA);
    size_t jz_skip_beta = emit_je_fwd(a);
    if (isa == JIT_ISA_AVX512) {
        emit_avx512_vbroadcastss(a, v_sc, GPR_R9, -1, 1,
                                 (int32_t)offsetof(struct jit_brgemm_aux, beta));
    } else {
        emit_avx2_vbroadcastss(a, v_sc, GPR_R9, -1, 1,
                               (int32_t)offsetof(struct jit_brgemm_aux, beta));
    }
    emit_mov_r64(a, GPR_RAX, GPR_R11);
    for (int r = 0; r < rows; ++r) {
        emit_load_vec_row(a, isa, groups, col_mode, GPR_RAX, v_tmp0, v_tmp1);
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            int vt = (g == 0) ? v_tmp0 : v_tmp1;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vfmadd231ps(a, acc, v_sc, vt);
            } else {
                emit_avx2_vfmadd231ps(a, acc, v_sc, vt);
            }
        }
        if (r + 1 < rows) {
            emit_add_r64_reg(a, GPR_RAX, GPR_R10);
        }
    }
    patch_rel32(a, jz_skip_beta);

    /* 3) Optional per-column bias: acc[r] += bias[jr .. jr + cols - 1] */
    emit_test_r32_imm32(a, GPR_RDI, JIT_EPI_BIAS_COL);
    size_t jz_skip_bcol = emit_je_fwd(a);
    emit_mov_r64_mem(a, GPR_RAX, GPR_R9, (int32_t)offsetof(struct jit_brgemm_aux, bias_ptr));
    emit_load_vec_row(a, isa, groups, col_mode, GPR_RAX, v_tmp0, v_tmp1);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            int vt = (g == 0) ? v_tmp0 : v_tmp1;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vaddps(a, acc, acc, vt);
            } else {
                emit_avx2_vaddps(a, acc, acc, vt);
            }
        }
    }
    patch_rel32(a, jz_skip_bcol);

    /* 4) Optional per-row bias: acc[r] += broadcast(bias[ir + r]) */
    emit_test_r32_imm32(a, GPR_RDI, JIT_EPI_BIAS_ROW);
    size_t jz_skip_brow = emit_je_fwd(a);
    emit_mov_r64_mem(a, GPR_RAX, GPR_R9, (int32_t)offsetof(struct jit_brgemm_aux, bias_ptr));
    for (int r = 0; r < rows; ++r) {
        if (isa == JIT_ISA_AVX512) {
            emit_avx512_vbroadcastss(a, v_sc, GPR_RAX, -1, 1, r * 4);
        } else {
            emit_avx2_vbroadcastss(a, v_sc, GPR_RAX, -1, 1, r * 4);
        }
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vaddps(a, acc, acc, v_sc);
            } else {
                emit_avx2_vaddps(a, acc, acc, v_sc);
            }
        }
    }
    patch_rel32(a, jz_skip_brow);

    /* 5) Optional ReLU: acc = vmaxps(acc, +0.0f) */
    emit_test_r32_imm32(a, GPR_RDI, JIT_EPI_RELU);
    size_t jz_skip_relu = emit_je_fwd(a);
    if (isa == JIT_ISA_AVX512) {
        emit_avx512_vzero(a, v_sc);
    } else {
        emit_avx2_vxorps(a, v_sc);
    }
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < active_groups; ++g) {
            int acc = r * groups + g;
            if (isa == JIT_ISA_AVX512) {
                emit_avx512_vmaxps(a, acc, acc, v_sc);
            } else {
                emit_avx2_vmaxps(a, acc, acc, v_sc);
            }
        }
    }
    patch_rel32(a, jz_skip_relu);

    /* 6) Write back to C (conditional vmovntps on JIT_COL_FULL when JIT_EPI_NT_STORE is set) */
    if (col_mode == JIT_COL_FULL) {
        emit_test_r32_imm32(a, GPR_RDI, JIT_EPI_NT_STORE);
        size_t jz_normal_store = emit_je_fwd(a);
        emit_mov_r64(a, GPR_RAX, GPR_R11);
        emit_store_c_rows_nt(a, isa, rows, groups, GPR_RAX, GPR_R10);
        size_t jmp_done_store = emit_jmp_fwd(a);

        patch_rel32(a, jz_normal_store);
        emit_store_c_rows(a, isa, rows, groups, JIT_COL_FULL, GPR_R11, GPR_R10);
        patch_rel32(a, jmp_done_store);
    } else {
        emit_store_c_rows(a, isa, rows, groups, col_mode, GPR_R11, GPR_R10);
    }

    emit_vzeroupper(a);
    emit_ret(a);

    return a->err ? -1 : entry;
}

int jit_compile_ukernel_set(struct jit_ukernel_set *set, enum jit_isa isa,
                            int mr, int nr, int sup_mr, int pfa_lines, int pfb_lines) {
    memset(set, 0, sizeof(*set));
    int lanes = (isa == JIT_ISA_AVX512) ? 16 : (isa == JIT_ISA_AVX2 ? 8 : 0);
    if (!lanes || mr < 1 || mr > JIT_MAX_MR || sup_mr < 1 || sup_mr > JIT_MAX_SUP_MR) {
        return -1;
    }
    int groups = nr / lanes;

    /* 256 KiB W^X code arena comfortably holds all packed + SUP + BRGEMM microkernel variants. */
    if (jit_arena_init(&set->arena, 262144u) != 0) {
        return -1;
    }

    ptrdiff_t packed_off[JIT_MAX_MR + 1][JIT_COL_MODE_COUNT];
    ptrdiff_t sup_off[JIT_MAX_SUP_MR + 1][JIT_COL_MODE_COUNT];
    ptrdiff_t brgemm_off[JIT_MAX_MR + 1][JIT_COL_MODE_COUNT];
    for (int r = 0; r <= JIT_MAX_MR; ++r) {
        for (int m = 0; m < JIT_COL_MODE_COUNT; ++m) {
            packed_off[r][m] = -1;
            brgemm_off[r][m] = -1;
        }
    }
    for (int r = 0; r <= JIT_MAX_SUP_MR; ++r) {
        for (int m = 0; m < JIT_COL_MODE_COUNT; ++m) {
            sup_off[r][m] = -1;
        }
    }

    int max_mode = (groups == 2) ? JIT_COL_TAIL_HI : JIT_COL_TAIL_LO;
    for (int r = 1; r <= mr; ++r) {
        for (int m = JIT_COL_FULL; m <= max_mode; ++m) {
            packed_off[r][m] = jit_emit_packed_kernel(&set->arena, isa, r, nr,
                                                      (enum jit_col_mode)m, pfa_lines, pfb_lines);
            if (packed_off[r][m] < 0) {
                jit_arena_free(&set->arena);
                return -1;
            }
        }
    }

    for (int r = 1; r <= sup_mr; ++r) {
        for (int m = JIT_COL_FULL; m <= max_mode; ++m) {
            sup_off[r][m] = jit_emit_sup_kernel(&set->arena, isa, r, nr, (enum jit_col_mode)m);
            if (sup_off[r][m] < 0) {
                jit_arena_free(&set->arena);
                return -1;
            }
        }
    }

    for (int r = 1; r <= mr; ++r) {
        for (int m = JIT_COL_FULL; m <= max_mode; ++m) {
            brgemm_off[r][m] = jit_emit_brgemm_kernel(&set->arena, isa, r, nr,
                                                      (enum jit_col_mode)m, pfa_lines, pfb_lines);
            if (brgemm_off[r][m] < 0) {
                jit_arena_free(&set->arena);
                return -1;
            }
        }
    }

    if (jit_arena_seal(&set->arena) != 0) {
        jit_arena_free(&set->arena);
        return -1;
    }

    set->isa = isa;
    set->lanes = lanes;
    set->mr = mr;
    set->nr = nr;
    set->sup_mr = sup_mr;

    for (int r = 1; r <= mr; ++r) {
        for (int m = JIT_COL_FULL; m <= max_mode; ++m) {
            void *p = set->arena.base + packed_off[r][m];
            memcpy(&set->packed[r][m], &p, sizeof(set->packed[r][m]));
            void *bp = set->arena.base + brgemm_off[r][m];
            memcpy(&set->brgemm[r][m], &bp, sizeof(set->brgemm[r][m]));
        }
    }
    for (int r = 1; r <= sup_mr; ++r) {
        for (int m = JIT_COL_FULL; m <= max_mode; ++m) {
            void *p = set->arena.base + sup_off[r][m];
            memcpy(&set->sup[r][m], &p, sizeof(set->sup[r][m]));
        }
    }
    return 0;
}

void jit_free_ukernel_set(struct jit_ukernel_set *set) {
    jit_arena_free(&set->arena);
    memset(set, 0, sizeof(*set));
}
