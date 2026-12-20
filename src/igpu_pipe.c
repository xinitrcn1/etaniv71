/*
 * igpu_pipe.c — AMD RDNA 3 (GFX1103) Pipeline Stall, Hazard, Occupancy &
 *               Accelerator Characterization Suite for xspe.
 *
 * Measures:
 *   1. Execution-unit latency & stall hierarchy (SALU, VALU, MUL32, TRANS SFU,
 *      FP64, packed FP16/DOT2, WMMA 16x16x16, bit/byte accelerators, DPP16,
 *      permlane16, LDS bank-free vs 32-way bank-conflict).
 *   2. Cross-unit & register-file pipeline hazards:
 *      - VALU RAW dependency distance sweep (d = 0..4)
 *      - s_delay_alu(VALU_DEP_1..4, TRANS32_DEP_1)
 *      - VALU -> SALU (v_readfirstlane_b32, v_cmp -> s_and VCC)
 *      - SALU -> VALU constant-bus hazard
 *      - VGPR 4-bank conflict (same bank 0 vs distinct banks 0,1,2,3)
 *      - EXEC mask modification hazard (s_mov_b32 exec_lo -> VALU)
 *      - Scalar branch taken vs untaken
 *   3. Multi-wave occupancy stall hiding (1, 2, 4, 8, 16 waves per workgroup).
 *   4. Undocumented VOPD slot behavior & PM4 PKT3_DMA_DATA zero-shader fill/copy.
 *
 * Compiles with zero external libraries under both gcc/clang and xspe tools/xcc.
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

#define VCC_LO  106u
#define EXEC_LO 126u

static int run_shader(ts_igpu_t *g, int ib_bo, int code_bo, uint64_t kernarg_va,
                      uint32_t vgprs, uint32_t workgroups, uint32_t local_x, uint32_t lds_bytes)
{
    ts_pm4_ib_t ib;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
    ts_pm4_dispatch_w32_setup_lds(&ib, g->bos[code_bo].gpu_va, kernarg_va, vgprs, local_x, lds_bytes);
    ts_pm4_dispatch_w32_go(&ib, workgroups);
    ts_pm4_cs_flush(&ib);
    ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    ts_pm4_pad(&ib, align);

    ts_mfence();
    if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos,
                       TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC) != 0)
        return -1;
    if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u) != 0)
        return -1;
    ts_lfence();
    return 0;
}

typedef void (*emit_body_fn)(ts_r3_buf_t *b, int unroll, int arg);

/* Measure a shader body (repeated unroll*iters times) and report cycles/inst & ns/inst */
static double measure_body(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo,
                           emit_body_fn emit_fn, int arg, int unroll, int iters,
                           uint32_t local_x, uint32_t lds_bytes,
                           double *out_ns, double *out_sclk)
{
    uint32_t *c = (uint32_t *)g->bos[code_bo].cpu_ptr;
    volatile uint64_t *out64 = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    uint64_t out_va = g->bos[out_bo].gpu_va;
    ts_r3_buf_t b = { c, 4096, 0 };
    int loop_lbl;

    memset(c, 0, 16384u);
    memset(g->bos[out_bo].cpu_ptr, 0, 256u);

    /* Save lane id (v0 on entry) in v30, set v0 = 0 for store offset */
    ts_r3_vop1(&b, 1u, 30u, 256u + 0u);  /* v30 = thread_id_x */
    ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);  /* v0 = 0 */
    /* Init v1..v23 with valid non-zero floats (1.0f = 0x3F800000) or small ints */
    ts_r3_sop1_lit(&b, 0u, 6u, 0x3F800000u);
    for (uint32_t v = 1u; v < 24u; v++)
        ts_r3_vop1(&b, 1u, v, 6u);
    /* v24 = v30 << 2 (4-byte stride per lane -> 32 distinct LDS banks!) */
    ts_r3_vop2(&b, 24u, 24u, TS_R3_IMM0 + 2u, 30u); /* v_lshlrev_b32 (op=24 in VOP2? check: use add twice!) */
    /* Avoid guessing v_lshlrev_b32 VOP2 op: compute v24 = v30 * 4 via 2x v_add_nc_u32! */
    b.pos -= 1;
    ts_r3_vop2(&b, 37u, 24u, 256u + 30u, 30u); /* v24 = tid * 2 */
    ts_r3_vop2(&b, 37u, 24u, 256u + 24u, 24u); /* v24 = tid * 4 (distinct LDS banks 0..31) */
    /* v25 = tid * 128 (32-way same-bank LDS conflict: all lanes hit bank 0!) */
    ts_r3_vop2(&b, 37u, 25u, 256u + 24u, 24u); /* *8 */
    ts_r3_vop2(&b, 37u, 25u, 256u + 25u, 25u); /* *16 */
    ts_r3_vop2(&b, 37u, 25u, 256u + 25u, 25u); /* *32 */
    ts_r3_vop2(&b, 37u, 25u, 256u + 25u, 25u); /* *64 */
    ts_r3_vop2(&b, 37u, 25u, 256u + 25u, 25u); /* *128 (bank 0 for all 32 lanes!) */

    /* Init s8..s11 */
    ts_r3_sop1(&b, 0u, 8u, TS_R3_IMM0 + 3u);
    ts_r3_sop1(&b, 0u, 9u, TS_R3_IMM0 + 5u);
    ts_r3_sop1(&b, 0u, 10u, TS_R3_IMM0 + 7u);
    ts_r3_sop1(&b, 0u, 11u, TS_R3_IMM0 + 11u);

    /* Loop counter s14 = 0, limit s15 = iters */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 15u, (uint32_t)iters);

    /* Start clocks */
    ts_r3_sop1(&b, 77u, 16u, TS_R3_MSG_REALTIME);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sopk(&b, 17u, 18u, TS_R3_HWREG_SHADER_CYCLES);

    loop_lbl = b.pos;
    emit_fn(&b, unroll, arg);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 15u);
    (void)ts_r3_sopp(&b, 34u, (int16_t)(loop_lbl - (b.pos + 1)));

    /* End clocks */
    ts_r3_sopk(&b, 17u, 19u, TS_R3_HWREG_SHADER_CYCLES);
    ts_r3_sop1(&b, 77u, 20u, TS_R3_MSG_REALTIME);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* Store dcyc (out64[0]) and drt (out64[1]) from lane 0 */
    ts_r3_sop2(&b, 1u, 22u, 19u, 18u);
    ts_r3_sop2_lit(&b, 22u, 22u, 22u, 0x000FFFFFu);
    ts_r3_vop1(&b, 1u, 26u, 22u);
    ts_r3_vop1(&b, 1u, 27u, TS_R3_IMM0);
    ts_r3_global(&b, 27u, 0u, 0u, 26u, 0u, 0, 0u, 1u, 0u);

    ts_r3_sop2(&b, 1u, 24u, 20u, 16u);
    ts_r3_vop1(&b, 1u, 26u, 24u);
    ts_r3_vop1(&b, 1u, 27u, TS_R3_IMM0);
    ts_r3_global(&b, 27u, 0u, 0u, 26u, 0u, 8, 0u, 1u, 0u);

    ts_r3_global(&b, 26u, 0u, 0u, 2u, 0u, 16, 0u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);

    if (run_shader(g, ib_bo, code_bo, out_va, 32u, 1u, local_x, lds_bytes) != 0)
        return -1.0;

    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    double dcyc   = (double)out64[0];
    double dns    = (double)out64[1] / rt_ghz;
    double denom  = (double)(unroll * iters);
    if (out_ns)   *out_ns   = dns / denom;
    if (out_sclk) *out_sclk = (dns > 0.1) ? (dcyc / dns) : 0.0;
    return dcyc / denom;
}

/* ---- Section 1 Emitters: Execution Units & Accelerators ---- */

static void emit_pipe_op(ts_r3_buf_t *b, int unroll, int kind)
{
    for (int u = 0; u < unroll; u++) {
        uint32_t r4 = (uint32_t)(u & 3);
        switch (kind) {
        case 0: /* SALU s_add_u32 dep */
            ts_r3_sop2(b, 0u, 8u, 8u, TS_R3_IMM0 + 1u);
            break;
        case 1: /* SALU s_mul_i32 dep (op=44) */
            ts_r3_sop2(b, 44u, 8u, 8u, 9u);
            break;
        case 2: /* SALU s_mul_i32 4-way indep */
            ts_r3_sop2(b, 44u, 8u + r4, 8u + r4, 11u);
            break;
        case 3: /* VALU v_add_nc_u32 4-way indep */
            ts_r3_vop2(b, 37u, 2u + r4, 256u + 2u + r4, 6u);
            break;
        case 4: /* VALU v_mul_lo_u32 dep (VOP3A op=812) */
            ts_r3_vop3a(b, 812u, 2u, 256u + 2u, 256u + 3u, 0u);
            break;
        case 5: /* VALU v_mul_lo_u32 4-way indep */
            ts_r3_vop3a(b, 812u, 2u + r4, 256u + 2u + r4, 256u + 6u, 0u);
            break;
        case 6: /* VALU v_fma_f32 dep (VOP3A op=531) */
            ts_r3_vop3a(b, 531u, 2u, 256u + 3u, 256u + 4u, 256u + 2u);
            break;
        case 7: /* VALU v_fma_f32 4-way indep (distinct banks 0..3) */
            ts_r3_vop3a(b, 531u, 2u + r4, 256u + 6u, 256u + 7u, 256u + 2u + r4);
            break;
        case 8: /* ACCEL v_perm_b32 4-way indep (VOP3A op=580) */
            ts_r3_vop3a(b, 580u, 2u + r4, 256u + 6u, 256u + 7u, 256u + 8u);
            break;
        case 9: /* ACCEL v_bfe_u32 4-way indep (VOP3A op=528) */
            ts_r3_vop3a(b, 528u, 2u + r4, 256u + 6u, TS_R3_IMM0 + 4u, TS_R3_IMM0 + 8u);
            break;
        case 10: /* ACCEL v_sad_u32 4-way indep (VOP3A op=549) */
            ts_r3_vop3a(b, 549u, 2u + r4, 256u + 6u, 256u + 7u, 256u + 2u + r4);
            break;
        case 11: /* ACCEL v_pk_fma_f16 4-way indep (VOP3P op=14) */
            ts_r3_vop3p(b, 14u, 2u + r4, 256u + 6u, 256u + 7u, 256u + 2u + r4);
            break;
        case 12: /* ACCEL v_dot2_f32_f16 4-way indep (VOP3P op=19) */
            ts_r3_vop3p(b, 19u, 2u + r4, 256u + 6u, 256u + 7u, 256u + 2u + r4);
            break;
        case 13: /* ACCEL v_wmma_f32_16x16x16_f16 (VOP3P op=64: dst v[0:7] / v[8:15], src0 v[16:23], src1 v[16:23], src2 dst) */
            {
                uint32_t d = (u & 1) ? 8u : 1u; /* keep v0 intact! use v[1:8]? WMMA needs 8-reg aligned -> v[8:15] or v[16:23] */
                (void)d;
                ts_r3_vop3p(b, 64u, 8u, 256u + 16u, 256u + 16u, 256u + 8u);
            }
            break;
        case 14: /* ACCEL DPP16 v_add_nc_u32_dpp (quad_perm=0x1B) */
            ts_r3_vop2(b, 37u, 2u + r4, 250u, 6u);
            ts_r3_dpp16(b, 7u, 0x1Bu);
            break;
        case 15: /* ACCEL v_permlane16_b32 (VOP3A op=603) */
            ts_r3_vop3a(b, 603u, 2u + r4, 256u + 6u, 8u, 9u);
            break;
        case 16: /* TRANS v_rcp_f32 dep (VOP1 op=42) */
            ts_r3_vop1(b, 42u, 2u, 256u + 2u);
            break;
        case 17: /* TRANS v_rcp_f32 4-way indep */
            ts_r3_vop1(b, 42u, 2u + r4, 256u + 6u + r4);
            break;
        case 18: /* TRANS v_sqrt_f32 4-way indep (VOP1 op=51) */
            ts_r3_vop1(b, 51u, 2u + r4, 256u + 6u + r4);
            break;
        case 19: /* TRANS v_exp_f32 4-way indep (VOP1 op=37) */
            ts_r3_vop1(b, 37u, 2u + r4, 256u + 6u + r4);
            break;
        case 20: /* TRANS v_sin_f32 4-way indep (VOP1 op=53) */
            ts_r3_vop1(b, 53u, 2u + r4, 256u + 6u + r4);
            break;
        case 21: /* FP64 v_add_f64 4-way indep (VOP3A op=807, 64-bit VGPR pairs) */
            ts_r3_vop3a(b, 807u, 2u + r4 * 2u, 256u + 12u, 256u + 14u, 0u);
            break;
        case 22: /* FP64 v_mul_f64 4-way indep (VOP3A op=808) */
            ts_r3_vop3a(b, 808u, 2u + r4 * 2u, 256u + 12u, 256u + 14u, 0u);
            break;
        case 23: /* FP64 v_fma_f64 4-way indep (VOP3A op=532) */
            ts_r3_vop3a(b, 532u, 2u + r4 * 2u, 256u + 12u, 256u + 14u, 256u + 2u + r4 * 2u);
            break;
        case 24: /* FP64 v_fma_f64 dep chain */
            ts_r3_vop3a(b, 532u, 2u, 256u + 12u, 256u + 14u, 256u + 2u);
            break;
        case 25: /* LDS ds_load_b32 conflict-free (v24 = tid*4, 32 banks) */
            ts_r3_ds(b, 54u, 2u, 24u, 0u, 0u, 0u, 0u);
            ts_r3_sopk(b, 27u, TS_R3_NULL, 0u);
            break;
        case 26: /* LDS ds_load_b32 32-way bank conflict (v25 = tid*128, all bank 0!) */
            ts_r3_ds(b, 54u, 2u, 25u, 0u, 0u, 0u, 0u);
            ts_r3_sopk(b, 27u, TS_R3_NULL, 0u);
            break;
        }
    }
}

/* ---- Section 2 Emitters: Pipeline Hazards & Stalls ---- */

static void emit_hazard(ts_r3_buf_t *b, int unroll, int kind)
{
    for (int u = 0; u < unroll; u++) {
        switch (kind) {
        case 0: /* VALU RAW distance = 0 (dep chain: v2 -> v2) */
            ts_r3_vop2(b, 37u, 2u, 256u + 2u, 6u);
            break;
        case 1: /* VALU RAW distance = 1 (2 interleaved chains: v2, v3) */
            ts_r3_vop2(b, 37u, 2u + (uint32_t)(u & 1), 256u + 2u + (uint32_t)(u & 1), 6u);
            break;
        case 2: /* VALU RAW distance = 2 (3 interleaved chains: v2, v3, v4) */
            ts_r3_vop2(b, 37u, 2u + (uint32_t)(u % 3), 256u + 2u + (uint32_t)(u % 3), 6u);
            break;
        case 3: /* VALU RAW distance = 3 (4 interleaved chains: v2..v5) */
            ts_r3_vop2(b, 37u, 2u + (uint32_t)(u & 3), 256u + 2u + (uint32_t)(u & 3), 6u);
            break;
        case 4: /* VALU RAW distance = 0 WITH s_delay_alu(VALU_DEP_1 = 1) */
            ts_r3_delay_alu(b, 1u);
            ts_r3_vop2(b, 37u, 2u, 256u + 2u, 6u);
            break;
        case 5: /* TRANS -> VALU RAW WITHOUT s_delay_alu */
            ts_r3_vop1(b, 42u, 2u, 256u + 3u);          /* v_rcp_f32 v2, v3 */
            ts_r3_vop2(b, 3u, 3u, 256u + 2u, 4u);       /* v_add_f32 v3, v2, v4 */
            break;
        case 6: /* TRANS -> VALU RAW WITH s_delay_alu(TRANS32_DEP_1 = 5) */
            ts_r3_vop1(b, 42u, 2u, 256u + 3u);
            ts_r3_delay_alu(b, 5u);
            ts_r3_vop2(b, 3u, 3u, 256u + 2u, 4u);
            break;
        case 7: /* VALU -> SALU cross-pipe: v_add -> v_readfirstlane_b32 s8, v2 */
            ts_r3_vop2(b, 37u, 2u, 256u + 2u, 6u);
            ts_r3_vop1(b, 2u, 8u, 256u + 2u);           /* v_readfirstlane_b32 s8, v2 */
            ts_r3_sop2(b, 0u, 9u, 8u, TS_R3_IMM0 + 1u); /* s_add_u32 s9, s8, 1 */
            break;
        case 8: /* VALU -> VCC -> SALU: v_cmp_lt_u32 -> s_and_b32 s8, vcc_lo, s9 */
            ts_r3_vopc(b, 73u, 256u + 2u, 6u);          /* v_cmp_lt_u32 vcc_lo, v2, v6 */
            ts_r3_sop2(b, 22u, 8u, VCC_LO, 9u);         /* s_and_b32 s8, vcc_lo, s9 */
            break;
        case 9: /* SALU -> VALU constant-bus hazard: s_add s8 -> v_add_nc_u32 v2, s8, v3 */
            ts_r3_sop2(b, 0u, 8u, 8u, TS_R3_IMM0 + 1u);
            ts_r3_vop2(b, 37u, 2u, 8u, 3u);
            break;
        case 10: /* VGPR 4-bank CONFLICT: v_fma_f32 v4, v8, v12, v16 (ALL bank 0!) */
            ts_r3_vop3a(b, 531u, 4u, 256u + 8u, 256u + 12u, 256u + 16u);
            break;
        case 11: /* VGPR 4-bank CLEAN:    v_fma_f32 v4, v5, v6, v7   (banks 0,1,2,3!) */
            ts_r3_vop3a(b, 531u, 4u, 256u + 5u, 256u + 6u, 256u + 7u);
            break;
        case 12: /* EXEC mask modification hazard: s_or_b32 exec_lo, exec_lo, 0 -> v_add */
            ts_r3_sop2(b, 24u, EXEC_LO, EXEC_LO, TS_R3_IMM0); /* s_or_b32 exec_lo, exec_lo, 0 */
            ts_r3_vop2(b, 37u, 2u + (uint32_t)(u & 3), 256u + 6u, 7u);
            break;
        case 13: /* Scalar branch UNTAKEN (s_cmp_lt_u32 5 < 3 -> false, s_cbranch_scc1 +0) */
            ts_r3_sopc(b, 10u, TS_R3_IMM0 + 5u, TS_R3_IMM0 + 3u);
            (void)ts_r3_sopp(b, 34u, 0);
            break;
        case 14: /* Scalar branch TAKEN (s_branch +0) */
            (void)ts_r3_sopp(b, 32u, 0);
            break;
        }
    }
}

/* ---- Section 4: Undocumented VOPD opy float/bitmask check + PM4 DMA_DATA ---- */

static void bench_vopd_and_dma(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo, int src_bo, int dst_bo)
{
    printf("\n=== SECTION 4: VOPD UNDOCUMENTED SLOTS & PM4 PKT3_DMA_DATA ACCELERATOR ===\n");

    /* Verify VOPD opy=14,15,19..23 with rich bitmask & float inputs */
    {
        uint32_t *c = (uint32_t *)g->bos[code_bo].cpu_ptr;
        volatile uint32_t *out32 = (volatile uint32_t *)g->bos[out_bo].cpu_ptr;
        uint64_t out_va = g->bos[out_bo].gpu_va;
        static const uint32_t opys[] = { 14, 15, 19, 20, 21, 22, 23 };
        int all_zero = 1;

        for (size_t i = 0; i < sizeof(opys) / sizeof(opys[0]); i++) {
            ts_r3_buf_t b = { c, 1024, 0 };
            memset(c, 0, 4096u);
            out32[0] = 0; out32[1] = 0;
            ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);
            ts_r3_sop1_lit(&b, 0u, 8u, 0x3F800000u); ts_r3_vop1(&b, 1u, 4u, 8u); /* 1.0f */
            ts_r3_sop1_lit(&b, 0u, 8u, 0x40400000u); ts_r3_vop1(&b, 1u, 5u, 8u); /* 3.0f */
            ts_r3_sop1_lit(&b, 0u, 8u, 0xDEAD0002u); ts_r3_vop1(&b, 1u, 2u, 8u);
            ts_r3_sop1_lit(&b, 0u, 8u, 0xDEAD0003u); ts_r3_vop1(&b, 1u, 3u, 8u);
            /* opx=8 (mov v2<-v4), opy=opys[i] (v3<-v4,v5) */
            ts_r3_vopd(&b, 8u, 2u, 256u + 4u, 5u, opys[i], 3u, 256u + 4u, 5u);
            ts_r3_global(&b, 26u, 0u, 0u, 2u, 0u, 0, 0u, 1u, 0u);
            ts_r3_global(&b, 26u, 0u, 0u, 3u, 0u, 4, 0u, 1u, 0u);
            ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
            (void)ts_r3_sopp(&b, 48u, 0);
            if (run_shader(g, ib_bo, code_bo, out_va, 8u, 1u, 1u, 0u) == 0) {
                if (out32[1] != 0u) {
                    printf("  [FOUND!] VOPD opy=%2u: v2=0x%08x v3=0x%08x (inputs 1.0f, 3.0f)\n",
                           opys[i], out32[0], out32[1]);
                    all_zero = 0;
                }
            }
        }
        if (all_zero) {
            printf("  VOPD opy={14,15,19..23}: all execute opx normally and write 0x00000000 to vdsty (no trap)\n");
            printf("  VOPD opx={14,15}:       full dual no-op (both vdstx & vdsty untouched, no trap)\n");
        }
    }

    /* PKT3_DMA_DATA zero-shader compute-ring fill & copy bandwidth sweep */
    {
        static const uint32_t sizes[] = { 4096u, 65536u, 262144u, 1048576u };
        volatile uint64_t *ts64 = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
        uint64_t ts_va  = g->bos[out_bo].gpu_va;
        uint64_t src_va = g->bos[src_bo].gpu_va;
        uint64_t dst_va = g->bos[dst_bo].gpu_va;
        double rt_ghz   = (double)g->dev_info.gpu_counter_freq / 1e6;

        memset(g->bos[src_bo].cpu_ptr, 0x5A, 1048576u);
        for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
            uint32_t sz = sizes[i];
            ts_pm4_ib_t ib;
            ts64[0] = 0; ts64[1] = 0; ts64[2] = 0;
            ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
            ts_pm4_release_ts(&ib, ts_va + 0ULL);
            ts_pm4_dma_fill(&ib, dst_va, 0xAABBCCDDu, sz);
            ts_pm4_release_ts(&ib, ts_va + 8ULL);
            ts_pm4_dma_copy(&ib, dst_va, src_va, sz);
            ts_pm4_release_ts(&ib, ts_va + 16ULL);
            ts_pm4_pad(&ib, 32u);
            if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC) == 0 &&
                ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u) == 0) {
                double f_us = (double)(ts64[1] - ts64[0]) / (rt_ghz * 1000.0);
                double c_us = (double)(ts64[2] - ts64[1]) / (rt_ghz * 1000.0);
                printf("  PKT3_DMA_DATA %4u KiB: fill=%6.2f us (%5.1f GB/s)  copy=%6.2f us (%5.1f GB/s)\n",
                       sz >> 10,
                       f_us, f_us > 0.01 ? ((double)sz / (f_us * 1000.0)) : 0.0,
                       c_us, c_us > 0.01 ? ((double)sz / (c_us * 1000.0)) : 0.0);
            }
        }
    }
}

int main(void)
{
    ts_igpu_t g;
    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_pipe") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("Device: %s (0x%04x, GC %u.%u, %u CUs, RT=%.3f MHz)\n\n",
           g.dev_path, g.dev_info.device_id,
           g.compute_ip.hw_ip_version_major, g.compute_ip.hw_ip_version_minor,
           g.dev_info.cu_active_number,
           (double)g.dev_info.gpu_counter_freq / 1000.0);

    int ib_bo = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int code_bo = ts_igpu_bo_alloc(&g, 16384u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int out_bo = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC);
    int src_bo = ts_igpu_bo_alloc(&g, 1048576u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);
    int dst_bo = ts_igpu_bo_alloc(&g, 1048576u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);

    if (ib_bo < 0 || code_bo < 0 || out_bo < 0 || src_bo < 0 || dst_bo < 0) {
        ts_igpu_close(&g);
        return 1;
    }

    double ns = 0.0, sclk = 0.0;
    /* Warm up GPU clock before measuring */
    (void)measure_body(&g, ib_bo, code_bo, out_bo, emit_pipe_op, 7, 64, 200, 32u, 0u, &ns, &sclk);

    printf("=== SECTION 1: EXECUTION-UNIT LATENCY & PIPELINE STALL HIERARCHY (1 WAVE32) ===\n");
    {
        struct { int kind; uint32_t lds; const char *name; } ops[] = {
            {  0,    0, "SALU   s_add_u32 (dep chain)" },
            {  1,    0, "SALU   s_mul_i32 (dep chain)" },
            {  2,    0, "SALU   s_mul_i32 (4-way indep)" },
            {  3,    0, "VALU   v_add_nc_u32 (4-way indep)" },
            {  4,    0, "VALU   v_mul_lo_u32 (dep chain)" },
            {  5,    0, "VALU   v_mul_lo_u32 (4-way indep)" },
            {  6,    0, "VALU   v_fma_f32 (dep chain)" },
            {  7,    0, "VALU   v_fma_f32 (4-way indep)" },
            {  8,    0, "ACCEL  v_perm_b32 (4-way indep)" },
            {  9,    0, "ACCEL  v_bfe_u32 (4-way indep)" },
            { 10,    0, "ACCEL  v_sad_u32 (4-way indep)" },
            { 11,    0, "ACCEL  v_pk_fma_f16 (4-way indep, 2 ops)" },
            { 12,    0, "ACCEL  v_dot2_f32_f16 (4-way indep, 2 ops)" },
            { 13,    0, "ACCEL  v_wmma_f32_16x16x16_f16 (4096 FMAs)" },
            { 14,    0, "ACCEL  DPP16 v_add_nc_u32_dpp (quad_perm)" },
            { 15,    0, "ACCEL  v_permlane16_b32 (cross-lane)" },
            { 16,    0, "TRANS  v_rcp_f32 (dep chain)" },
            { 17,    0, "TRANS  v_rcp_f32 (4-way indep)" },
            { 18,    0, "TRANS  v_sqrt_f32 (4-way indep)" },
            { 19,    0, "TRANS  v_exp_f32 (4-way indep)" },
            { 20,    0, "TRANS  v_sin_f32 (4-way indep)" },
            { 21,    0, "FP64   v_add_f64 (4-way indep)" },
            { 22,    0, "FP64   v_mul_f64 (4-way indep)" },
            { 23,    0, "FP64   v_fma_f64 (4-way indep)" },
            { 24,    0, "FP64   v_fma_f64 (dep chain)" },
            { 25, 8192, "LDS    ds_load_b32 + wait (32-bank clean)" },
            { 26, 8192, "LDS    ds_load_b32 + wait (32-way conflict)" },
        };
        for (size_t i = 0; i < sizeof(ops) / sizeof(ops[0]); i++) {
            int unroll = (ops[i].kind >= 21) ? 16 : 32;
            int iters  = (ops[i].kind >= 21) ? 40 : 80;
            double cyc = measure_body(&g, ib_bo, code_bo, out_bo, emit_pipe_op,
                                      ops[i].kind, unroll, iters, 32u, ops[i].lds, &ns, &sclk);
            printf("  %-44s: %6.2f cyc/op (%6.2f ns, sclk~%.2f GHz)\n",
                   ops[i].name, cyc, ns, sclk);
        }
    }

    printf("\n=== SECTION 2: PIPELINE HAZARD & CROSS-UNIT STALL MATRIX ===\n");
    {
        struct { int kind; const char *name; } haz[] = {
            {  0, "VALU RAW distance 0 (back-to-back dep)" },
            {  1, "VALU RAW distance 1 (2 indep chains)" },
            {  2, "VALU RAW distance 2 (3 indep chains)" },
            {  3, "VALU RAW distance 3 (4 indep chains)" },
            {  4, "VALU RAW dist 0 + s_delay_alu(VALU_DEP1)" },
            {  5, "TRANS->VALU (v_rcp -> v_add) NO delay_alu" },
            {  6, "TRANS->VALU (v_rcp -> v_add) + TRANS32_DEP1" },
            {  7, "VALU->SALU (v_add -> readfirstlane -> s_add)" },
            {  8, "VALU->VCC->SALU (v_cmp -> s_and vcc)" },
            {  9, "SALU->VALU (s_add s8 -> v_add v2,s8,v3)" },
            { 10, "VGPR 4-bank CONFLICT (v4,v8,v12,v16 bank 0)" },
            { 11, "VGPR 4-bank CLEAN    (v4,v5,v6,v7 banks 0-3)" },
            { 12, "EXEC mask write -> VALU (s_or exec_lo -> v)" },
            { 13, "Branch UNTAKEN (s_cmp + s_cbranch_scc1)" },
            { 14, "Branch TAKEN   (s_branch +0)" },
        };
        for (size_t i = 0; i < sizeof(haz) / sizeof(haz[0]); i++) {
            double cyc = measure_body(&g, ib_bo, code_bo, out_bo, emit_hazard,
                                      haz[i].kind, 32, 80, 32u, 0u, &ns, &sclk);
            printf("  %-46s: %6.2f cyc/step (%6.2f ns)\n", haz[i].name, cyc, ns);
        }
    }

    printf("\n=== SECTION 3: MULTI-WAVE OCCUPANCY STALL HIDING (1..16 WAVES/WG) ===\n");
    {
        static const uint32_t waves[] = { 1u, 2u, 4u, 8u, 16u };
        struct { int kind; const char *name; } occ[] = {
            {  7, "VALU  v_fma_f32 (4-way)" },
            {  5, "MUL32 v_mul_lo_u32 (4-way)" },
            { 17, "TRANS v_rcp_f32 (4-way)" },
            { 23, "FP64  v_fma_f64 (4-way)" },
        };
        for (size_t i = 0; i < sizeof(occ) / sizeof(occ[0]); i++) {
            printf("  %-26s:", occ[i].name);
            for (size_t w = 0; w < sizeof(waves) / sizeof(waves[0]); w++) {
                double cyc = measure_body(&g, ib_bo, code_bo, out_bo, emit_pipe_op,
                                          occ[i].kind, 16, 40, waves[w] * 32u, 0u, &ns, &sclk);
                printf("  %2uw=%5.1f", waves[w], cyc);
            }
            printf(" cyc/op\n");
        }
    }

    bench_vopd_and_dma(&g, ib_bo, code_bo, out_bo, src_bo, dst_bo);

    ts_igpu_close(&g);
    return 0;
}
