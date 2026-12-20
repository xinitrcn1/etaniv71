/*
 * igpu_uarch.c — AMD RDNA 3 (GFX1103) microarchitecture, undocumented-feature,
 *                PM4 bubble-reducer, and submission-stride benchmark suite.
 *
 * Designed to measure exact hardware numbers for xspe's :rdna-apu and
 * phoenix-rdna cost models (src/isa/rdna/cost.lisp) directly over Linux
 * amdgpu DRM ioctls + raw PM4 + hand-assembled GFX11 wave32 shaders.
 *
 * Zero external dependencies; compiles under both gcc/clang and xspe tools/xcc.
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

static int dispatch_and_wait(ts_igpu_t *g, int ib_bo, int code_bo, uint64_t kernarg_va,
                             uint32_t vgprs, uint32_t timeout_ms)
{
    ts_pm4_ib_t ib;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
    ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, kernarg_va, vgprs, 1u, 1u);
    ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    ts_pm4_pad(&ib, align);

    ts_mfence();
    if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos,
                       TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC) != 0)
        return -1;
    if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, timeout_ms) != 0)
        return -1;
    ts_lfence();
    return 0;
}

/* =========================================================================
 * Part A: Undocumented / Architectural HW_REG & S_SENDMSG_RTN Audit
 * ========================================================================= */

static void bench_undoc_audit(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo)
{
    uint32_t *c = (uint32_t *)g->bos[code_bo].cpu_ptr;
    volatile uint32_t *out32 = (volatile uint32_t *)g->bos[out_bo].cpu_ptr;
    volatile uint64_t *out64 = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    uint64_t out_va = g->bos[out_bo].gpu_va;
    ts_r3_buf_t b;

    printf("=== PART A: GFX1103 HW_REG(0..63) & S_SENDMSG_RTN AUDIT ===\n");

    /* 1. HW_REG(0..31) two-pass live detection + alias check on (32..63) */
    memset(c, 0, 4096u);
    memset(g->bos[out_bo].cpu_ptr, 0, 4096u);
    b.words = c; b.max_dw = 1024; b.pos = 0;

    ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);
    for (uint32_t id = 0; id < 32u; id++) {
        ts_r3_sopk(&b, 17u, 8u, (id & 0x3Fu) | (31u << 11));
        ts_r3_vop1(&b, 1u, 4u, 8u);
        ts_r3_global(&b, 26u, 0u, 0u, 4u, 0u, (int32_t)(id * 4u), 0u, 1u, 0u);
    }
    for (int k = 0; k < 16; k++)
        ts_r3_nop(&b, 15u);
    for (uint32_t id = 0; id < 32u; id++) {
        ts_r3_sopk(&b, 17u, 8u, (id & 0x3Fu) | (31u << 11));
        ts_r3_vop1(&b, 1u, 4u, 8u);
        ts_r3_global(&b, 26u, 0u, 0u, 4u, 0u, (int32_t)(0x100u + id * 4u), 0u, 1u, 0u);
    }
    for (uint32_t id = 32u; id < 64u; id++) {
        ts_r3_sopk(&b, 17u, 8u, (id & 0x3Fu) | (31u << 11));
        ts_r3_vop1(&b, 1u, 4u, 8u);
        ts_r3_global(&b, 26u, 0u, 0u, 4u, 0u, (int32_t)(0x200u + (id - 32u) * 4u), 0u, 1u, 0u);
    }
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);

    if (dispatch_and_wait(g, ib_bo, code_bo, out_va, 8u, 1000u) == 0) {
        int alias_static = 0, alias_total = 0;
        for (uint32_t id = 0; id < 32u; id++) {
            uint32_t p0 = out32[id];
            uint32_t p1 = out32[64u + id];
            uint32_t p2 = out32[128u + id];
            if (p0 == p1) {
                alias_total++;
                if (p1 == p2) alias_static++;
            }
            if (p0 != 0 || p1 != 0) {
                printf("  hwreg(%2u): pass0=0x%08x  pass1=0x%08x  hi(+32)=0x%08x%s\n",
                       id, p0, p1, p2, (p0 != p1) ? "  [LIVE]" : "");
            }
        }
        printf("  hwreg bit-5 aliasing (static regs matching id+32): %d/%d\n",
               alias_static, alias_total);
    }

    /* 2. S_SENDMSG_RTN_B64 sweep (0x80..0x8F excluding 0x84 SAVE_WAVE) with sentinel pre-fill */
    {
        static const uint32_t ids[] = {
            0x80, 0x81, 0x82, 0x83, 0x85, 0x86, 0x87,
            0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e, 0x8f
        };
        printf("  S_SENDMSG_RTN_B64 sweep (sentinel=0xa5a5a5a55a5a5a5a):\n");
        for (size_t i = 0; i < sizeof(ids) / sizeof(ids[0]); i++) {
            uint32_t id = ids[i];
            memset(c, 0, 4096u);
            out64[0] = 0; out64[1] = 0;
            b.words = c; b.max_dw = 1024; b.pos = 0;

            ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);
            /* Pre-fill s[8:9] with known sentinel */
            ts_r3_sop1_lit(&b, 0u, 8u, 0x5A5A5A5Au);
            ts_r3_sop1_lit(&b, 0u, 9u, 0xA5A5A5A5u);
            ts_r3_sop1(&b, 77u, 8u, id);
            ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
            /* Second read into s[10:11] with same sentinel */
            ts_r3_sop1_lit(&b, 0u, 10u, 0x5A5A5A5Au);
            ts_r3_sop1_lit(&b, 0u, 11u, 0xA5A5A5A5u);
            ts_r3_sop1(&b, 77u, 10u, id);
            ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

            ts_r3_vop1(&b, 1u, 4u, 8u);
            ts_r3_vop1(&b, 1u, 5u, 9u);
            ts_r3_global(&b, 27u, 0u, 0u, 4u, 0u, 0, 0u, 1u, 0u);
            ts_r3_vop1(&b, 1u, 4u, 10u);
            ts_r3_vop1(&b, 1u, 5u, 11u);
            ts_r3_global(&b, 27u, 0u, 0u, 4u, 0u, 8, 0u, 1u, 0u);
            ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
            (void)ts_r3_sopp(&b, 48u, 0);

            if (dispatch_and_wait(g, ib_bo, code_bo, out_va, 8u, 500u) == 0) {
                uint64_t r0 = out64[0], r1 = out64[1];
                int wrote = (r0 != 0xA5A5A5A55A5A5A5AULL);
                if (wrote && (r0 != 0 || r1 != 0 || id <= 0x87u)) {
                    printf("    msg 0x%02x: r0=0x%016" PRIx64 " r1=0x%016" PRIx64 " delta=%" PRId64 "\n",
                           id, r0, r1, (int64_t)(r1 - r0));
                } else if (!wrote) {
                    printf("    msg 0x%02x: UNWRITTEN (no-op)\n", id);
                }
            } else {
                printf("    msg 0x%02x: TIMEOUT/FAULT\n", id);
                break;
            }
        }
    }
}

/* =========================================================================
 * Part B: GFX1103 Instruction Latency, VOPD, s_delay_alu, s_clause & Memory
 * ========================================================================= */

static double run_alu_bench(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo,
                            int kind, int unroll, int iters, double *out_sclk_ghz)
{
    uint32_t *c = (uint32_t *)g->bos[code_bo].cpu_ptr;
    volatile uint64_t *out64 = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    uint64_t out_va = g->bos[out_bo].gpu_va;
    ts_r3_buf_t b = { c, 4096, 0 };
    int loop_lbl;

    memset(c, 0, 16384u);
    memset(g->bos[out_bo].cpu_ptr, 0, 256u);

    ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);
    for (uint32_t v = 2u; v < 14u; v++)
        ts_r3_vop1(&b, 1u, v, TS_R3_IMM0 + 1u);
    ts_r3_sop1(&b, 0u, 8u, TS_R3_IMM0 + 1u);
    ts_r3_sop1(&b, 0u, 9u, TS_R3_IMM0 + 2u);
    ts_r3_sop1(&b, 0u, 10u, TS_R3_IMM0 + 3u);
    ts_r3_sop1(&b, 0u, 11u, TS_R3_IMM0 + 4u);

    /* Loop counter s14 = 0, limit s15 = iters */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 15u, (uint32_t)iters);

    /* Read start clocks: RT s[16:17], SHADER_CYCLES s18 */
    ts_r3_sop1(&b, 77u, 16u, TS_R3_MSG_REALTIME);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sopk(&b, 17u, 18u, TS_R3_HWREG_SHADER_CYCLES);

    loop_lbl = b.pos;
    for (int u = 0; u < unroll; u++) {
        switch (kind) {
        case 0: /* s_add_u32 dep chain */
            ts_r3_sop2(&b, 0u, 8u, 8u, TS_R3_IMM0 + 1u);
            break;
        case 1: /* s_add_u32 4-way indep */
            ts_r3_sop2(&b, 0u, 8u + (uint32_t)(u & 3), 8u + (uint32_t)(u & 3), TS_R3_IMM0 + 1u);
            break;
        case 2: /* v_add_nc_u32 dep chain */
            ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 3u);
            break;
        case 3: /* v_add_nc_u32 dep chain + s_delay_alu(VALU_DEP_1 = 1) */
            ts_r3_delay_alu(&b, 1u);
            ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 3u);
            break;
        case 4: /* v_add_nc_u32 4-way indep */
            ts_r3_vop2(&b, 37u, 2u + (uint32_t)(u & 3), 256u + 2u + (uint32_t)(u & 3), 6u);
            break;
        case 5: /* v_fmac_f32 dep chain */
            ts_r3_vop2(&b, 43u, 2u, 256u + 3u, 4u);
            break;
        case 6: /* v_fmac_f32 4-way indep */
            ts_r3_vop2(&b, 43u, 2u + (uint32_t)(u & 3), 256u + 6u, 7u);
            break;
        case 7: /* VOPD dual-issue: v_dual_fmac_f32 :: v_dual_fmac_f32 (2 ops per insn!) */
            {
                uint32_t gx = 2u + (uint32_t)((u & 3) * 2); /* even: 2,4,6,8 */
                uint32_t gy = gx + 1u;                     /* odd:  3,5,7,9 */
                ts_r3_vopd(&b, 0u, gx, 256u + 10u, 11u, 0u, gy, 256u + 12u, 13u);
            }
            break;
        case 8: /* VOPD dual-issue mixed: v_dual_add_f32 :: v_dual_add_nc_u32 */
            {
                uint32_t gx = 2u + (uint32_t)((u & 3) * 2);
                uint32_t gy = gx + 1u;
                ts_r3_vopd(&b, 4u, gx, 256u + 10u, 11u, 16u, gy, 256u + 12u, 13u);
            }
            break;
        }
    }
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 15u);
    (void)ts_r3_sopp(&b, 34u, (int16_t)(loop_lbl - (b.pos + 1)));

    ts_r3_sopk(&b, 17u, 19u, TS_R3_HWREG_SHADER_CYCLES);
    ts_r3_sop1(&b, 77u, 20u, TS_R3_MSG_REALTIME);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* Store dcyc (out64[0]) and drt (out64[1]) + sink v2/s8 */
    ts_r3_sop2(&b, 1u, 22u, 19u, 18u);
    ts_r3_sop2_lit(&b, 22u, 22u, 22u, 0x000FFFFFu);
    ts_r3_vop1(&b, 1u, 14u, 22u);
    ts_r3_vop1(&b, 1u, 15u, TS_R3_IMM0);
    ts_r3_global(&b, 27u, 0u, 0u, 14u, 0u, 0, 0u, 1u, 0u);

    ts_r3_sop2(&b, 1u, 24u, 20u, 16u);
    ts_r3_vop1(&b, 1u, 14u, 24u);
    ts_r3_vop1(&b, 1u, 15u, TS_R3_IMM0);
    ts_r3_global(&b, 27u, 0u, 0u, 14u, 0u, 8, 0u, 1u, 0u);

    ts_r3_global(&b, 26u, 0u, 0u, 2u, 0u, 16, 0u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);

    if (dispatch_and_wait(g, ib_bo, code_bo, out_va, 16u, 1000u) != 0)
        return -1.0;

    uint64_t dcyc = out64[0];
    uint64_t drt  = out64[1];
    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    if (out_sclk_ghz && drt > 0)
        *out_sclk_ghz = ((double)dcyc / ((double)drt / rt_ghz));
    return (double)dcyc / (double)(unroll * iters);
}

static double run_mem_bench(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo,
                            uint64_t target_va, uint32_t slc, uint32_t glc, uint32_t dlc,
                            int is_smem, int clause_n, int iters, double *out_ns)
{
    uint32_t *c = (uint32_t *)g->bos[code_bo].cpu_ptr;
    volatile uint64_t *out64 = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    uint64_t out_va = g->bos[out_bo].gpu_va;
    ts_r3_buf_t b = { c, 4096, 0 };
    int loop_lbl;
    int batch = (clause_n < 0) ? -clause_n : (clause_n > 0 ? clause_n : 1);

    memset(c, 0, 16384u);
    memset(g->bos[out_bo].cpu_ptr, 0, 256u);
    out64[4] = target_va; /* kernarg +0x20 */

    ts_r3_smem(&b, 1u, 4u, 0u, 0x20u, 0u, 0u); /* s[4:5] = target_va */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);

    /* Warmup 64 loads */
    for (int w = 0; w < 16; w++) {
        if (is_smem) {
            ts_r3_smem(&b, 0u, 8u, 4u, 0u, glc, dlc);
            ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
        } else {
            ts_r3_global(&b, 20u, 2u, 0u, 0u, 4u, 0, slc, glc, dlc);
            ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
        }
    }

    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 15u, (uint32_t)iters);

    ts_r3_sop1(&b, 77u, 16u, TS_R3_MSG_REALTIME);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sopk(&b, 17u, 18u, TS_R3_HWREG_SHADER_CYCLES);

    loop_lbl = b.pos;
    if (clause_n > 1)
        ts_r3_clause(&b, (uint16_t)clause_n);
    for (int k = 0; k < batch; k++) {
        if (is_smem)
            ts_r3_smem(&b, 0u, 8u + (uint32_t)(k & 3), 4u, (uint32_t)(k * 64), glc, dlc);
        else
            ts_r3_global(&b, 20u, 2u + (uint32_t)(k & 3), 0u, 0u, 4u, k * 64, slc, glc, dlc);
    }
    if (is_smem)
        ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    else
        ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);

    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 15u);
    (void)ts_r3_sopp(&b, 34u, (int16_t)(loop_lbl - (b.pos + 1)));

    ts_r3_sopk(&b, 17u, 19u, TS_R3_HWREG_SHADER_CYCLES);
    ts_r3_sop1(&b, 77u, 20u, TS_R3_MSG_REALTIME);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    ts_r3_sop2(&b, 1u, 22u, 19u, 18u);
    ts_r3_sop2_lit(&b, 22u, 22u, 22u, 0x000FFFFFu);
    ts_r3_vop1(&b, 1u, 14u, 22u);
    ts_r3_vop1(&b, 1u, 15u, TS_R3_IMM0);
    ts_r3_global(&b, 27u, 0u, 0u, 14u, 0u, 0, 0u, 1u, 0u);

    ts_r3_sop2(&b, 1u, 24u, 20u, 16u);
    ts_r3_vop1(&b, 1u, 14u, 24u);
    ts_r3_vop1(&b, 1u, 15u, TS_R3_IMM0);
    ts_r3_global(&b, 27u, 0u, 0u, 14u, 0u, 8, 0u, 1u, 0u);

    ts_r3_global(&b, 26u, 0u, 0u, 2u, 0u, 16, 0u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);

    if (dispatch_and_wait(g, ib_bo, code_bo, out_va, 16u, 1000u) != 0)
        return -1.0;

    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    if (out_ns)
        *out_ns = ((double)out64[1] / rt_ghz) / (double)(iters * batch);
    return (double)out64[0] / (double)(iters * batch);
}

static void bench_uarch_insns(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo,
                              int vram_def, int vram_nc, int vram_uc, int gtt_uc)
{
    double sclk = 0.0, ns = 0.0, cyc;

    printf("\n=== PART B: GFX1103 INSTRUCTION & MEMORY HIERARCHY COSTS ===\n");

    /* Warmup clock once */
    (void)run_alu_bench(g, ib_bo, code_bo, out_bo, 6, 64, 50, &sclk);

    struct { int kind; const char *name; int ops_per_inst; } alus[] = {
        { 0, "s_add_u32 (dep chain latency)",              1 },
        { 1, "s_add_u32 (4-way indep throughput)",         1 },
        { 2, "v_add_nc_u32 (dep chain latency)",           1 },
        { 3, "v_add_nc_u32 (dep + s_delay_alu VALU_DEP1)", 1 },
        { 4, "v_add_nc_u32 (4-way indep throughput)",      1 },
        { 5, "v_fmac_f32 (dep chain latency)",             1 },
        { 6, "v_fmac_f32 (4-way indep throughput)",        1 },
        { 7, "VOPD v_dual_fmac_f32 x2 (4-way indep)",      2 },
        { 8, "VOPD v_dual_add_f32+add_nc_u32 (4-way)",     2 },
    };
    for (size_t i = 0; i < sizeof(alus) / sizeof(alus[0]); i++) {
        sclk = 0.0;
        cyc = run_alu_bench(g, ib_bo, code_bo, out_bo, alus[i].kind, 64, 100, &sclk);
        printf("  %-44s: %6.2f cyc/inst (%5.2f cyc/op, sclk~%.2f GHz)\n",
               alus[i].name, cyc, cyc / (double)alus[i].ops_per_inst, sclk);
    }

    printf("  --- Memory hierarchy (1-wave single-thread load) ---\n");
    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_def].gpu_va, 0, 0, 0, 0, 1, 200, &ns);
    printf("  %-44s: %6.1f cyc  (%6.1f ns)\n", "L0 V$ hit  (global_load_b32, MTYPE_DEFAULT)", cyc, ns);

    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_nc].gpu_va, 0, 0, 0, 0, 1, 200, &ns);
    printf("  %-44s: %6.1f cyc  (%6.1f ns)\n", "GL1/L2 hit (global_load_b32, MTYPE_NC)", cyc, ns);

    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_def].gpu_va, 0, 1, 0, 0, 1, 200, &ns);
    printf("  %-44s: %6.1f cyc  (%6.1f ns)\n", "GL2 hit    (global_load_b32 glc, DEFAULT)", cyc, ns);

    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_uc].gpu_va, 1, 1, 1, 0, 1, 200, &ns);
    printf("  %-44s: %6.1f cyc  (%6.1f ns)\n", "DRAM VRAM  (global_load_b32 glc slc dlc, UC)", cyc, ns);

    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[gtt_uc].gpu_va, 1, 1, 1, 0, 1, 200, &ns);
    printf("  %-44s: %6.1f cyc  (%6.1f ns)\n", "DRAM GTT   (global_load_b32 glc slc dlc, UC)", cyc, ns);

    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_def].gpu_va, 0, 0, 0, 1, 1, 200, &ns);
    printf("  %-44s: %6.1f cyc  (%6.1f ns)\n", "SMEM K$ hit (s_load_b32, MTYPE_DEFAULT)", cyc, ns);

    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_def].gpu_va, 0, 1, 1, 1, 1, 200, &ns);
    printf("  %-44s: %6.1f cyc  (%6.1f ns)\n", "SMEM L2 hit (s_load_b32 glc dlc, DEFAULT)", cyc, ns);

    printf("  --- s_clause A/B (4x global_load_b32 to distinct 64B lines) ---\n");
    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_def].gpu_va, 0, 0, 0, 0, -4, 100, &ns);
    printf("  %-44s: %6.1f cyc/ld (%5.1f ns/ld)\n", "4x L0/DEFAULT WITHOUT s_clause", cyc, ns);
    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_def].gpu_va, 0, 0, 0, 0, 4, 100, &ns);
    printf("  %-44s: %6.1f cyc/ld (%5.1f ns/ld)\n", "4x L0/DEFAULT WITH s_clause(3)", cyc, ns);
    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_uc].gpu_va, 1, 1, 1, 0, -4, 100, &ns);
    printf("  %-44s: %6.1f cyc/ld (%5.1f ns/ld)\n", "4x DRAM UC WITHOUT s_clause", cyc, ns);
    cyc = run_mem_bench(g, ib_bo, code_bo, out_bo, g->bos[vram_uc].gpu_va, 1, 1, 1, 0, 4, 100, &ns);
    printf("  %-44s: %6.1f cyc/ld (%5.1f ns/ld)\n", "4x DRAM UC WITH s_clause(3)", cyc, ns);
}

/* =========================================================================
 * Part C: PM4 Barrier & Packet Microbenchmarks (for :rdna-apu :barriers)
 * ========================================================================= */

static double bench_pm4_pkt(ts_igpu_t *g, int ib_bo, int out_bo, int pkt_kind, int reps)
{
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    uint64_t va = g->bos[out_bo].gpu_va;
    ts_pm4_ib_t ib;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;

    ts[0] = 0; ts[1] = 0;
    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_release_ts(&ib, va + 0ULL);

    for (int i = 0; i < reps; i++) {
        switch (pkt_kind) {
        case 0: ts_pm4_emit(&ib, TS_PM4_NOP_1DW); break;
        case 1: ts_pm4_write_data32(&ib, va + 64ULL, (uint32_t)i); break;
        case 2: ts_pm4_cs_flush(&ib); break;
        case 3: ts_pm4_acquire_mem(&ib, TS_GCR_GL0_GL1_INV); break;
        case 4: ts_pm4_acquire_mem(&ib, TS_GCR_ICACHE_INV); break;
        case 5: ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV); break;
        case 6: ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV); break;
        case 7: ts_pm4_release_ts(&ib, va + 128ULL); break;
        }
    }
    ts_pm4_release_ts(&ib, va + 8ULL);
    ts_pm4_pad(&ib, align);

    if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0)
        return -1.0;
    if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u) != 0)
        return -1.0;
    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    return ((double)(ts[1] - ts[0]) / rt_ghz) / (double)reps;
}

static void bench_pm4_barriers(ts_igpu_t *g, int ib_bo, int out_bo)
{
    struct { int kind; int reps; const char *name; } cases[] = {
        { 0, 256, "PKT3_NOP_1DW" },
        { 1,  64, "PKT3_WRITE_DATA (1 dword)" },
        { 2,  64, "PKT3_EVENT_WRITE (CS_PARTIAL_FLUSH)" },
        { 3,  64, "PKT3_ACQUIRE_MEM (GL0+GL1 inv 0x380)" },
        { 4,  64, "PKT3_ACQUIRE_MEM (I$+GL0+GL1  0x381)" },
        { 5,  64, "PKT3_ACQUIRE_MEM (GL2 WB+inv 0xC380)" },
        { 6,  64, "PKT3_ACQUIRE_MEM (ALL inv    0xC381)" },
        { 7,  64, "PKT3_RELEASE_MEM (EOP 64b timestamp)" },
    };
    printf("\n=== PART C: PM4 PACKET & BARRIER COSTS (EOP GPU CLOCK) ===\n");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        /* 1 warmup + 1 measured */
        (void)bench_pm4_pkt(g, ib_bo, out_bo, cases[i].kind, cases[i].reps);
        double ns = bench_pm4_pkt(g, ib_bo, out_bo, cases[i].kind, cases[i].reps);
        printf("  %-42s: %7.1f ns/pkt (%6.2f us)\n", cases[i].name, ns, ns / 1000.0);
    }
}

/* =========================================================================
 * Part D: Dispatch Bubble-Reducers (N=64 minimal dispatches inside 1 IB)
 * ========================================================================= */

static double bench_dispatch_mode(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo,
                                  int mode, int count, double *out_host_us)
{
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    uint64_t va = g->bos[out_bo].gpu_va;
    uint64_t code_va = g->bos[code_bo].gpu_va;
    ts_pm4_ib_t ib;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;

    ts[0] = 0; ts[1] = 0;
    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
    ts_pm4_release_ts(&ib, va + 0ULL);

    if (mode != 0)
        ts_pm4_dispatch_w32_setup(&ib, code_va, va + 64ULL, 4u, 1u);

    for (int i = 0; i < count; i++) {
        if (mode == 0) {
            /* Naive: full SH state + dispatch + CS_PARTIAL_FLUSH + GL2 WB/INV */
            ts_pm4_dispatch_w32(&ib, code_va, va + 64ULL, 4u, 1u, 1u);
            ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
        } else if (mode == 1) {
            /* State-shadowed + CS_PARTIAL_FLUSH + GL0/GL1 inv */
            ts_pm4_dispatch_w32_go(&ib, 1u);
            ts_pm4_cs_flush(&ib);
            ts_pm4_acquire_mem(&ib, TS_GCR_GL0_GL1_INV);
        } else if (mode == 2) {
            /* State-shadowed + CS_PARTIAL_FLUSH only */
            ts_pm4_dispatch_w32_go(&ib, 1u);
            ts_pm4_cs_flush(&ib);
        } else if (mode == 3) {
            /* State-shadowed + NOSYNC (back-to-back pipelined dispatches) */
            ts_pm4_dispatch_w32_go(&ib, 1u);
        }
    }
    if (mode == 3)
        ts_pm4_cs_flush(&ib);

    ts_pm4_release_ts(&ib, va + 8ULL);
    ts_pm4_pad(&ib, align);

    uint64_t h0 = ts_igpu_now_ns();
    if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0)
        return -1.0;
    if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 5000u) != 0)
        return -1.0;
    uint64_t h1 = ts_igpu_now_ns();
    if (out_host_us)
        *out_host_us = (double)(h1 - h0) / 1000.0;
    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    return ((double)(ts[1] - ts[0]) / rt_ghz) / (double)count;
}

static void bench_bubble_reducers(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo)
{
    uint32_t *c = (uint32_t *)g->bos[code_bo].cpu_ptr;
    (void)ts_rdna3_emit_noop_kernel(c, 1024);

    printf("\n=== PART D: DISPATCH BUBBLE-REDUCERS (64x s_endpgm waves in 1 IB) ===\n");
    const char *names[4] = {
        "Naive (full SH + CS_FLUSH + GL2_WB_INV)",
        "Shadowed + CS_FLUSH + GL0_GL1_INV",
        "Shadowed + CS_FLUSH only (no ACQUIRE)",
        "Shadowed + NOSYNC (pipelined back-to-back)"
    };
    double base_ns = 0.0;
    for (int m = 0; m < 4; m++) {
        double hus = 0.0;
        (void)bench_dispatch_mode(g, ib_bo, code_bo, out_bo, m, 64, NULL);
        double ns = bench_dispatch_mode(g, ib_bo, code_bo, out_bo, m, 64, &hus);
        if (m == 0) base_ns = ns;
        printf("  %-44s: %7.1f ns/disp (%5.2fx speedup, host=%.1f us)\n",
               names[m], ns, base_ns / (ns > 0.1 ? ns : 0.1), hus);
    }
}

/* =========================================================================
 * Part E: Userspace Doorbell (PKT3_WAIT_REG_MEM) vs AMDGPU_CS IOCTL RTT
 * ========================================================================= */

static void bench_doorbell_vs_ioctl(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo)
{
    volatile uint32_t *d32 = (volatile uint32_t *)g->bos[out_bo].cpu_ptr;
    uint64_t va = g->bos[out_bo].gpu_va;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    enum { N = 64 };

    printf("\n=== PART E: ZERO-IOCTL PKT3_WAIT_REG_MEM DOORBELL VS AMDGPU_CS ===\n");

    /* Emit minimal stamp shader */
    (void)ts_rdna3_emit_stamp_kernel((uint32_t *)g->bos[code_bo].cpu_ptr, 1024);

    /* 1. Standard AMDGPU_CS + WAIT_CS ioctl RTT (single dispatch per submit) */
    {
        ts_pm4_ib_t ib;
        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
        ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, va + 64ULL, 4u, 1u, 1u);
        ts_pm4_pad(&ib, align);

        for (int i = 0; i < 4; i++) {
            (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
        }
        uint64_t t0 = ts_igpu_now_ns();
        for (int i = 0; i < N; i++) {
            (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
        }
        uint64_t t1 = ts_igpu_now_ns();
        printf("  %-44s: %7.2f us/launch (N=%d)\n",
               "AMDGPU_CS + WAIT_CS ioctl (1 shader)",
               (double)(t1 - t0) / 1000.0 / (double)N, N);
    }

    /* 2. AMDGPU_CS + CPU userspace spin on EOP sentinel (skips WAIT_CS ioctl) */
    {
        ts_pm4_ib_t ib;
        uint64_t t0, t1;
        d32[1] = 0;
        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
        ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, va + 64ULL, 4u, 1u, 1u);
        ts_pm4_write_data32(&ib, va + 4ULL, 1u);
        ts_pm4_pad(&ib, align);

        t0 = ts_igpu_now_ns();
        for (int i = 0; i < N; i++) {
            __atomic_store_n(&d32[1], 0u, __ATOMIC_RELEASE);
            (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
            uint64_t lim = ts_igpu_now_ns() + 500000000ULL;
            while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != 1u && ts_igpu_now_ns() < lim)
                ts_pause();
        }
        t1 = ts_igpu_now_ns();
        (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
        printf("  %-44s: %7.2f us/launch (N=%d)\n",
               "AMDGPU_CS + CPU spin on sentinel (no WAIT)",
               (double)(t1 - t0) / 1000.0 / (double)N, N);
    }

    /* 3. Zero-ioctl WAIT_REG_MEM -> WRITE_DATA ack */
    {
        ts_pm4_ib_t ib;
        d32[0] = 0; d32[1] = 0;
        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
        for (uint32_t k = 1u; k <= N; k++) {
            ts_pm4_wait_reg_mem(&ib, va + 0ULL, k, 0xFFFFFFFFu, 1u);
            ts_pm4_write_data32(&ib, va + 4ULL, k);
        }
        ts_pm4_pad(&ib, align);

        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) == 0) {
            uint64_t lim = ts_igpu_now_ns() + 1000000000ULL;
            __atomic_store_n(&d32[0], 1u, __ATOMIC_RELEASE);
            while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != 1u && ts_igpu_now_ns() < lim)
                ts_pause();
            uint64_t t0 = ts_igpu_now_ns();
            for (uint32_t k = 2u; k <= N; k++) {
                __atomic_store_n(&d32[0], k, __ATOMIC_RELEASE);
                while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != k && ts_igpu_now_ns() < lim)
                    ts_pause();
            }
            uint64_t t1 = ts_igpu_now_ns();
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
            printf("  %-44s: %7.2f us/step   (N=%d, ack=%u)\n",
                   "WAIT_REG_MEM doorbell -> WRITE_DATA ack",
                   (double)(t1 - t0) / 1000.0 / (double)(N - 1), N - 1, d32[1]);
        }
    }

    /* 4. Zero-ioctl WAIT_REG_MEM -> DISPATCH_DIRECT (real shader!) -> CS_FLUSH -> WRITE_DATA ack */
    {
        ts_pm4_ib_t ib;
        d32[0] = 0; d32[1] = 0; d32[16] = 0;
        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
        ts_pm4_dispatch_w32_setup(&ib, g->bos[code_bo].gpu_va, va + 64ULL, 4u, 1u);
        for (uint32_t k = 1u; k <= N; k++) {
            ts_pm4_wait_reg_mem(&ib, va + 0ULL, k, 0xFFFFFFFFu, 1u);
            ts_pm4_dispatch_w32_go(&ib, 1u);
            ts_pm4_cs_flush(&ib);
            ts_pm4_write_data32(&ib, va + 4ULL, k);
        }
        ts_pm4_pad(&ib, align);

        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) == 0) {
            uint64_t lim = ts_igpu_now_ns() + 1000000000ULL;
            __atomic_store_n(&d32[0], 1u, __ATOMIC_RELEASE);
            while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != 1u && ts_igpu_now_ns() < lim)
                ts_pause();
            uint64_t t0 = ts_igpu_now_ns();
            for (uint32_t k = 2u; k <= N; k++) {
                __atomic_store_n(&d32[0], k, __ATOMIC_RELEASE);
                while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != k && ts_igpu_now_ns() < lim)
                    ts_pause();
            }
            uint64_t t1 = ts_igpu_now_ns();
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
            printf("  %-44s: %7.2f us/launch (N=%d, shader_out=0x%08x)\n",
                   "WAIT_REG_MEM doorbell -> SHADER -> ack",
                   (double)(t1 - t0) / 1000.0 / (double)(N - 1), N - 1, d32[16]);
        }
    }
}

/* =========================================================================
 * Part F: Submission Stride Scaling (IB Batching + In-Flight Ring Strides)
 * ========================================================================= */

static void bench_submit_strides(ts_igpu_t *g, int big_ib_bo, int code_bo, int out_bo)
{
    uint32_t *c = (uint32_t *)g->bos[code_bo].cpu_ptr;
    (void)ts_rdna3_emit_noop_kernel(c, 1024);

    printf("\n=== PART F1: IB BATCHING STRIDE (NOSYNC DISPATCHES PER 1 SUBMIT) ===\n");
    {
        static const int ks[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384 };
        for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
            int k = ks[i];
            double hus = 0.0;
            double gpu_ns = bench_dispatch_mode(g, big_ib_bo, code_bo, out_bo, 3, k, &hus);
            printf("  K=%4d dispatches: host=%7.1f us (%6.2f us/disp)  gpu_EOP=%6.1f ns/disp (%5.1f M disp/s)\n",
                   k, hus, hus / (double)k, gpu_ns, gpu_ns > 0.1 ? (1000.0 / gpu_ns) : 0.0);
        }
    }

    printf("\n=== PART F2: IN-FLIGHT AMDGPU_CS SUBMIT STRIDE (1 RING VS 4 RINGS) ===\n");
    {
        /* Pre-build 1 tiny 16-dword IB slice at offset 0 of big_ib_bo */
        uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
        ts_pm4_ib_t ib;
        ts_pm4_reset(&ib, g->bos[big_ib_bo].cpu_ptr, 4096u);
        ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, g->bos[out_bo].gpu_va + 64ULL, 4u, 1u, 1u);
        ts_pm4_pad(&ib, align);
        uint32_t slice_dw = ib.pos;

        static const int depths[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256 };
        int n_rings_avail = 0;
        for (uint32_t r = 0; r < 8u; r++) {
            if (g->compute_ip.available_rings & (1u << r))
                n_rings_avail++;
        }
        if (n_rings_avail < 1) n_rings_avail = 1;
        if (n_rings_avail > 4) n_rings_avail = 4;

        for (int rings_mode = 0; rings_mode < 2; rings_mode++) {
            int nrings = (rings_mode == 0) ? 1 : n_rings_avail;
            printf("  --- %d compute ring(s) ---\n", nrings);
            for (size_t i = 0; i < sizeof(depths) / sizeof(depths[0]); i++) {
                int depth = depths[i];
                uint64_t last_seq[4] = {0, 0, 0, 0};
                uint64_t t0 = ts_igpu_now_ns();
                int ok = 1;
                for (int s = 0; s < depth; s++) {
                    uint32_t r = (uint32_t)(s % nrings);
                    uint64_t seq = 0;
                    if (ts_igpu_submit_at(g, TS_AMDGPU_HW_IP_COMPUTE, r, big_ib_bo, 0ULL, slice_dw, 0u, &seq) != 0) {
                        ok = 0;
                        break;
                    }
                    last_seq[r] = seq;
                }
                uint64_t t_sub = ts_igpu_now_ns();
                for (int r = 0; r < nrings; r++) {
                    if (last_seq[r] != 0)
                        (void)ts_igpu_wait_cs_seq(g, TS_AMDGPU_HW_IP_COMPUTE, (uint32_t)r, last_seq[r], 5000u);
                }
                uint64_t t_end = ts_igpu_now_ns();
                if (!ok) {
                    printf("  N=%3d in-flight: SUBMIT FAILED\n", depth);
                    break;
                }
                double sub_us = (double)(t_sub - t0) / 1000.0;
                double tot_us = (double)(t_end - t0) / 1000.0;
                printf("  N=%3d in-flight: submit=%7.1f us (%5.2f us/sub)  total=%7.1f us (%5.2f us/sub, %6.1f k sub/s)\n",
                       depth, sub_us, sub_us / (double)depth,
                       tot_us, tot_us / (double)depth,
                       (double)depth * 1000.0 / (tot_us > 0.1 ? tot_us : 0.1));
            }
        }
    }
}

int main(void)
{
    ts_igpu_t g;
    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_uarch") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("Device: %s (0x%04x, family=%u, GC %u.%u, %u CUs, wave=%u, RT=%.3f MHz, rings=0x%x)\n\n",
           g.dev_path, g.dev_info.device_id, g.dev_info.family,
           g.compute_ip.hw_ip_version_major, g.compute_ip.hw_ip_version_minor,
           g.dev_info.cu_active_number, g.dev_info.wave_front_size,
           (double)g.dev_info.gpu_counter_freq / 1000.0,
           g.compute_ip.available_rings);

    int big_ib = ts_igpu_bo_alloc(&g, 524288u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int code_bo = ts_igpu_bo_alloc(&g, 16384u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int out_bo = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC);
    int vram_def = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);
    int vram_nc = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_NC);
    int vram_uc = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC);
    int gtt_uc = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC);

    if (big_ib < 0 || code_bo < 0 || out_bo < 0 || vram_def < 0 || vram_nc < 0 || vram_uc < 0 || gtt_uc < 0) {
        ts_igpu_close(&g);
        return 1;
    }

    bench_undoc_audit(&g, big_ib, code_bo, out_bo);
    bench_uarch_insns(&g, big_ib, code_bo, out_bo, vram_def, vram_nc, vram_uc, gtt_uc);
    bench_pm4_barriers(&g, big_ib, out_bo);
    bench_bubble_reducers(&g, big_ib, code_bo, out_bo);
    bench_doorbell_vs_ioctl(&g, big_ib, code_bo, out_bo);
    bench_submit_strides(&g, big_ib, code_bo, out_bo);

    ts_igpu_close(&g);
    return 0;
}
