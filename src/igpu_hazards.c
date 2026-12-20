/*
 * igpu_hazards.c — GFX1103 & Linux amdgpu Performance Degradation Hazard Hunter
 *
 * Systematically probes and quantifies severe performance cliffs ("must-avoids"):
 *   1. CPU readback on WC/USWC/VRAM mapped BOs vs cached GTT
 *   2. Dirty-GL2 PKT3_ACQUIRE_MEM(GL2_WB_INV) barrier explosion (0 B .. 2 MiB dirty)
 *   3. Uncoalesced lane stride (4B .. 64 KiB) & UTCL1/UTCL2 TLB page-count cliff (VRAM vs GTT)
 *   4. Power-of-two cache-set / GL2-slice aliasing vs padded stride
 *   5. Misaligned global_load/store_b128 (+0/+4/+8/+12B) & sparse 4B/64B store RFO
 *   6. Global atomic hotspot contention (1 addr vs 16 vs 256 vs 2048 vs wave-reduced)
 *   7. VGPR allocation occupancy cliff (16..256 VGPRs in COMPUTE_PGM_RSRC1)
 *   8. LDS allocation occupancy cliff (0..64 KiB in COMPUTE_PGM_RSRC2)
 *   9. Wave underfill (local_x = 1..256) & CU/SIMD tail-effect quantization (12/13, 24/25, 48/49)
 *  10. Zero-MLP serialized global_load + vmcnt(0) vs 2x/4x/8x batched loads
 *  11. Lane-divergent EXEC split (s_and_saveexec/s_xor) vs uniform vs v_cndmask_b32
 *
 * Zero external libraries; raw C99.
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

static int cmp_dbl(const void *a, const void *b)
{
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) - (va < vb);
}

/* Capture TOP-OF-PIPE 99.81 MHz GPU clock via PKT3_COPY_DATA (SRC_SEL=9 GPU_CLOCK_COUNT)
 * so timing is strictly ordered BEFORE any following dispatch/barrier without triggering
 * the MEC RELEASE_MEM + WAIT_REG_MEM ~86 us / watchdog stall hazard! */
static void emit_ts_top(ts_pm4_ib_t *ib, uint64_t ts_va)
{
    ts_pm4_copy_data(ib, 0, 9u /* GPU_CLOCK_COUNT */, TS_COPY_DST_MEM,
                     0ULL, ts_va, 1 /* 64-bit */, 1 /* wr_confirm */, 0u, 0u, 0);
}

static double run_eop_lds(ts_igpu_t *g, int ib_bo, int ts_bo, int code_bo, int karg_bo,
                          uint32_t vgprs, uint32_t wgs, uint32_t local_x, uint32_t lds_bytes,
                          int flush_before, int iters)
{
    double samples[16];
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    ts_pm4_ib_t ib;
    if (iters > 16) iters = 16;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, flush_before ? TS_GCR_ALL_INV : TS_GCR_ICACHE_INV);
    emit_ts_top(&ib, ts_va + 0ULL);
    ts_pm4_dispatch_w32_setup_lds(&ib, g->bos[code_bo].gpu_va, g->bos[karg_bo].gpu_va,
                                  vgprs, local_x, lds_bytes);
    ts_pm4_dispatch_w32_go(&ib, wgs);
    ts_pm4_cs_flush(&ib);
    emit_ts_top(&ib, ts_va + 8ULL);
    ts_pm4_pad(&ib, align);

    for (int i = 0; i < iters; i++) {
        ts[0] = 0; ts[1] = 0;
        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0)
            return -1.0;
        if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 5000u) != 0)
            return -1.0;
        samples[i] = (double)(ts[1] - ts[0]) / rt_mhz;
    }
    qsort(samples, (size_t)iters, sizeof(double), cmp_dbl);
    return samples[iters / 2];
}

/* ---- Shader 1: Dirty-GL2 writer (writes `loops` * 2 KiB/wave to dst_va) ---- */
static int emit_dirty_writer(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* dst_va */
    ts_r3_smem(&b, 0u, 8u, 0u, 0x08u, 0u, 0u); /* loops */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sop2(&b, 44u, 9u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 9u, 9u, TS_R3_IMM0 + 11u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 9u, 1u);
    ts_r3_sop1_lit(&b, 0u, 10u, 0xCAFEBABEu);
    ts_r3_vop1(&b, 1u, 4u, 10u); ts_r3_vop1(&b, 1u, 5u, 10u);
    ts_r3_vop1(&b, 1u, 6u, 10u); ts_r3_vop1(&b, 1u, 7u, 10u);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 2048u);
    int lbl = b.pos;
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u,    0, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u,  512, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u, 1024, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u, 1536, 0, 0, 0);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* ---- Shader 2: Stride / TLB / Coalescing / Bank-Aliasing Reader ----
 * Kernargs:
 *   +0x00: src_va
 *   +0x08: out_va (sink 1 dword per wave)
 *   +0x10: lane_stride (bytes between adjacent lanes tid and tid+1)
 *   +0x14: wave_stride (bytes between adjacent waves wgid and wgid+1)
 *   +0x18: loop_stride (bytes added per loop iteration)
 *   +0x1C: buf_mask    (power-of-2 size - 1, aligned to 4/16)
 *   +0x20: iters       (loop iterations, each does 4x loads)
 */
static int emit_stride_reader(uint32_t *code, int max_dw, int use_b128)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u,  4u, 0u, 0x00u, 0u, 0u); /* s[4:5] = src_va */
    ts_r3_smem(&b, 1u,  6u, 0u, 0x08u, 0u, 0u); /* s[6:7] = out_va */
    ts_r3_smem(&b, 1u,  8u, 0u, 0x10u, 0u, 0u); /* s8=lane_stride, s9=wave_stride */
    ts_r3_smem(&b, 1u, 10u, 0u, 0x18u, 0u, 0u); /* s10=loop_stride, s11=buf_mask */
    ts_r3_smem(&b, 0u, 12u, 0u, 0x20u, 0u, 0u); /* s12=iters */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* v1 = (tid * lane_stride + wgid * wave_stride) & buf_mask */
    ts_r3_vop1(&b, 1u, 2u, 8u);                       /* v2 = lane_stride */
    ts_r3_vop3a(&b, 812u, 1u, 256u + 0u, 256u + 2u, 0u); /* v1 = tid * lane_stride */
    ts_r3_sop2(&b, 44u, 13u, 2u, 9u);                 /* s13 = wgid * wave_stride */
    ts_r3_vop2(&b, 37u, 1u, 13u, 1u);                 /* v1 += s13 */
    ts_r3_vop2(&b, 27u, 1u, 11u, 1u);                 /* v1 &= buf_mask */

    ts_r3_vop1(&b, 1u, 3u, TS_R3_IMM0);               /* v3 = accum */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);              /* s14 = 0 */

    int lbl = b.pos;
    for (int u = 0; u < 4; u++) {
        if (use_b128) {
            ts_r3_global(&b, 23u, 4u + (uint32_t)(u * 4), 1u, 0u, 4u, 0, 0, 0, 0);
        } else {
            ts_r3_global(&b, 20u, 4u + (uint32_t)u, 1u, 0u, 4u, 0, 0, 0, 0);
        }
        ts_r3_vop2(&b, 37u, 1u, 10u, 1u);             /* v1 += loop_stride */
        ts_r3_vop2(&b, 27u, 1u, 11u, 1u);             /* v1 &= buf_mask */
    }
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    for (int u = 0; u < 4; u++) {
        uint32_t r = use_b128 ? (4u + (uint32_t)(u * 4)) : (4u + (uint32_t)u);
        ts_r3_vop2(&b, 37u, 3u, 256u + 3u, r);
    }
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 12u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    /* Lane 0 writes 1 word to out_va + (wgid & 1023)*4 */
    ts_r3_sop2_lit(&b, 22u, 15u, 2u, 1023u);
    ts_r3_sop2(&b, 8u, 15u, 15u, TS_R3_IMM0 + 2u);
    ts_r3_vop1(&b, 1u, 20u, 15u);
    ts_r3_global(&b, 26u, 0u, 20u, 3u, 6u, 0, 0, 1, 0);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* ---- Shader 3: Misaligned b128 Copy & Sparse 4B/64B Store ---- */
static int emit_misaligned_copy(uint32_t *code, int max_dw, int32_t src_off, int32_t dst_off)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* src_va */
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u); /* dst_va */
    ts_r3_smem(&b, 0u, 8u, 0u, 0x10u, 0u, 0u); /* loops */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sop2(&b, 44u, 9u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 9u, 9u, TS_R3_IMM0 + 11u); /* 2048B/loop */
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 9u, 1u);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 2048u);
    int lbl = b.pos;
    ts_r3_global(&b, 23u,  4u, 1u, 0u, 4u,    0 + src_off, 0, 0, 0);
    ts_r3_global(&b, 23u,  8u, 1u, 0u, 4u,  512 + src_off, 0, 0, 0);
    ts_r3_global(&b, 23u, 12u, 1u, 0u, 4u, 1024 + src_off, 0, 0, 0);
    ts_r3_global(&b, 23u, 16u, 1u, 0u, 4u, 1536 + src_off, 0, 0, 0);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_global(&b, 29u, 0u, 1u,  4u, 6u,    0 + dst_off, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u,  8u, 6u,  512 + dst_off, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u, 12u, 6u, 1024 + dst_off, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u, 16u, 6u, 1536 + dst_off, 0, 0, 0);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

static int emit_sparse_store(uint32_t *code, int max_dw, uint32_t stride_log2)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Each wave writes 32 dwords * 4 loops = 128 dwords spaced by (1 << stride_log2) bytes! */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* dst_va */
    ts_r3_smem(&b, 0u, 8u, 0u, 0x08u, 0u, 0u); /* loops */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    /* base = (wgid * loops * 32 + tid) << stride_log2 */
    ts_r3_sop2(&b, 44u, 9u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 9u, 9u, TS_R3_IMM0 + 5u + stride_log2);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + stride_log2, 0u);
    ts_r3_vop2(&b, 37u, 1u, 9u, 1u);
    ts_r3_sop1_lit(&b, 0u, 10u, 0x11223344u);
    ts_r3_vop1(&b, 1u, 2u, 10u);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 32u << stride_log2);
    int lbl = b.pos;
    ts_r3_global(&b, 26u, 0u, 1u, 2u, 4u, 0, 0, 0, 0);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* ---- Shader 4: Global Atomic Hotspot Contention ----
 * Kernargs: +0x00 dst_va, +0x08 slot_mask (e.g. 0, 15, 255, 2047), +0x0C iters
 * If wave_reduced == 1, only lane 0 executes the atomic (simulating wave reduction -> 32x fewer atomics!).
 * Each slot is 64-byte aligned (separate cachelines).
 */
static int emit_atomic_shader(uint32_t *code, int max_dw, int wave_reduced)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* dst_va */
    ts_r3_smem(&b, 1u, 8u, 0u, 0x08u, 0u, 0u); /* s8=slot_mask, s9=iters */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    if (wave_reduced) {
        /* Only lane 0 active */
        ts_r3_vopc(&b, 74u, TS_R3_IMM0, 0u); /* v_cmp_eq_u32 vcc_lo, 0, v0 */
        ts_r3_sop2(&b, 22u, EXEC_LO, EXEC_LO, VCC_LO);
    }

    /* slot_id = (wgid * 32 + tid) & slot_mask, byte_off = slot_id << 6 (64B lines) */
    ts_r3_sop2(&b, 8u, 10u, 2u, TS_R3_IMM0 + 5u);
    ts_r3_vop2(&b, 37u, 1u, 10u, 0u);
    ts_r3_vop2(&b, 27u, 1u, 8u, 1u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 6u, 1u);

    ts_r3_vop1(&b, 1u, 2u, TS_R3_IMM0 + 1u); /* v2 = 1 */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    int lbl = b.pos;
    /* global_atomic_add_u32 (op 0x35 = 53), glc=0 (no return) */
    ts_r3_global(&b, 53u, 0u, 1u, 2u, 4u, 0, 0, 0, 0);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 9u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* ---- Shader 5: MLP (Memory-Level Parallelism) Batching (batch = 1, 2, 4, 8) ---- */
static int emit_mlp_shader(uint32_t *code, int max_dw, int batch)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 src_va, +0x08 out_va, +0x10 buf_mask, +0x14 total_loads_per_thread */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u);
    ts_r3_smem(&b, 1u, 8u, 0u, 0x10u, 0u, 0u); /* s8=mask, s9=outer_iters */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* v1 = ((wgid * 32 + tid) * 16) & mask */
    ts_r3_sop2(&b, 8u, 10u, 2u, TS_R3_IMM0 + 5u);
    ts_r3_vop2(&b, 37u, 1u, 10u, 0u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 1u);
    ts_r3_vop2(&b, 27u, 1u, 8u, 1u);
    ts_r3_vop1(&b, 1u, 2u, TS_R3_IMM0); /* accum */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 16384u + 512u); /* step across DRAM lines */

    int lbl = b.pos;
    for (int k = 0; k < batch; k++) {
        ts_r3_global(&b, 20u, (uint32_t)(4 + k), 1u, 0u, 4u, 0, 1, 1, 1); /* DRAM uncached load */
        ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
        ts_r3_vop2(&b, 27u, 1u, 8u, 1u);
    }
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u); /* wait ONCE per batch! */
    for (int k = 0; k < batch; k++)
        ts_r3_vop2(&b, 37u, 2u, 256u + 2u, (uint32_t)(4 + k));

    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 9u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_vop1(&b, 1u, 3u, TS_R3_IMM0);
    ts_r3_global(&b, 26u, 0u, 3u, 2u, 6u, 0, 0, 1, 0);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* ---- Shader 6: Control-Flow Divergence vs Uniform vs Branchless v_cndmask_b32 ----
 * mode 0 = uniform (all lanes take THEN branch, ELSE skipped via s_cbranch_execz)
 * mode 1 = 50/50 lane divergent (tid & 1: half wave runs THEN, half runs ELSE -> serialized!)
 * mode 2 = branchless v_cndmask_b32 (computes selected op without EXEC split)
 */
static int emit_divergence_shader(uint32_t *code, int max_dw, int mode)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* out_va */
    ts_r3_smem(&b, 0u, 8u, 0u, 0x08u, 0u, 0u); /* iters */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    ts_r3_sop1_lit(&b, 0u, 9u, 0x3F800000u); /* 1.0f */
    ts_r3_vop1(&b, 1u, 2u, 9u);
    ts_r3_vop1(&b, 1u, 3u, 9u);
    ts_r3_vop1(&b, 1u, 4u, 9u);
    ts_r3_vop1(&b, 1u, 5u, 9u);

    /* Predicate: mode 0 -> (v0 < 32) all true; mode 1/2 -> (v0 & 1) == 0 (50/50 split) */
    if (mode == 0) {
        ts_r3_vop1(&b, 1u, 10u, TS_R3_IMM0); /* 0 for all lanes */
    } else {
        ts_r3_vop2(&b, 27u, 10u, TS_R3_IMM0 + 1u, 0u); /* v10 = tid & 1 */
    }

    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    int lbl = b.pos;

    if (mode == 2) {
        /* Branchless: do 16 FMAs + 16 adds -> select via v_cndmask_b32 */
        ts_r3_vopc(&b, 74u, TS_R3_IMM0, 10u); /* vcc = (v10 == 0) */
        for (int u = 0; u < 8; u++) {
            ts_r3_vop3a(&b, 531u, 2u, 256u + 2u, 256u + 3u, 256u + 4u);
            ts_r3_vop3a(&b, 531u, 5u, 256u + 5u, 256u + 4u, 256u + 3u);
        }
        ts_r3_vop2(&b, 1u, 2u, 256u + 5u, 2u); /* v_cndmask_b32 v2, v5, v2, vcc */
    } else {
        /* Structured if/else with EXEC mask save/flip/restore */
        ts_r3_vopc(&b, 74u, TS_R3_IMM0, 10u);           /* vcc = (v10 == 0) */
        ts_r3_sop1(&b, 32u, 16u, VCC_LO);               /* s_and_saveexec_b32 s16, vcc_lo */
        int skip_then = ts_r3_sopp(&b, 37u, 0);         /* s_cbranch_execz (SOPP op 37? wait: check!) */
        /* Note: even without cbranch_execz, hardware masks lanes; let's skip dead half via scc0!
         * s_and_saveexec_b32 sets SCC = (exec_lo != 0)! So s_cbranch_scc0 (op 33) skips empty half! */
        b.pos = skip_then;
        skip_then = ts_r3_sopp(&b, 33u, 0);             /* s_cbranch_scc0 -> skip THEN if exec==0 */
        for (int u = 0; u < 16; u++)
            ts_r3_vop3a(&b, 531u, 2u, 256u + 2u, 256u + 3u, 256u + 4u);
        ts_r3_patch_branch(&b, skip_then, b.pos);

        /* Flip to ELSE half: s_xor_b32 exec_lo, exec_lo, s16 (sets SCC = exec != 0) */
        ts_r3_sop2(&b, 26u, EXEC_LO, EXEC_LO, 16u);
        int skip_else = ts_r3_sopp(&b, 33u, 0);         /* s_cbranch_scc0 -> skip ELSE if exec==0 */
        for (int u = 0; u < 16; u++)
            ts_r3_vop3a(&b, 531u, 2u, 256u + 2u, 256u + 4u, 256u + 3u);
        ts_r3_patch_branch(&b, skip_else, b.pos);

        /* Restore EXEC: s_mov_b32 exec_lo, s16 */
        ts_r3_sop1(&b, 0u, EXEC_LO, 16u);
    }

    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_vop1(&b, 1u, 1u, TS_R3_IMM0);
    ts_r3_global(&b, 26u, 0u, 1u, 2u, 4u, 0, 0, 1, 0);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* ---- Shader 7: Heavy ALU+Mem workgroup for Tail-Effect & Wave-Underfill ---- */
static int emit_tail_shader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* out_va */
    ts_r3_smem(&b, 0u, 8u, 0u, 0x08u, 0u, 0u); /* iters */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sop1_lit(&b, 0u, 9u, 0x3F800000u);
    ts_r3_vop1(&b, 1u, 2u, 9u); ts_r3_vop1(&b, 1u, 3u, 9u);
    ts_r3_vop1(&b, 1u, 4u, 9u); ts_r3_vop1(&b, 1u, 5u, 9u);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    int lbl = b.pos;
    for (int u = 0; u < 8; u++) {
        ts_r3_vop3a(&b, 531u, 2u, 256u + 2u, 256u + 3u, 256u + 4u);
        ts_r3_vop3a(&b, 531u, 3u, 256u + 3u, 256u + 4u, 256u + 5u);
        ts_r3_vop3a(&b, 531u, 4u, 256u + 4u, 256u + 5u, 256u + 2u);
        ts_r3_vop3a(&b, 531u, 5u, 256u + 5u, 256u + 2u, 256u + 3u);
    }
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_vop1(&b, 1u, 1u, TS_R3_IMM0);
    ts_r3_global(&b, 26u, 0u, 1u, 2u, 4u, 0, 0, 1, 0);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

int main(void)
{
    ts_igpu_t g;
    uint32_t vm_rw   = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE;
    uint32_t vm_def  = vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_uc   = vm_rw | TS_AMDGPU_VM_MTYPE_UC;
    uint32_t vm_ib   = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint64_t gtt_av  = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint64_t vram_av = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_hazards") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("=== GFX1103 & LINUX AMDGPU PERFORMANCE HAZARD HUNTER ===\n");
    printf("  Device: 0x%04x, CUs=%u (6 WGPs / 24 SIMDs), TCC=%u, GL2=%u KiB, clock=%.3f MHz\n",
           g.dev_info.device_id, g.dev_info.cu_active_number, g.dev_info.num_tcc_blocks,
           g.dev_info.gl2c_cache_size, (double)g.dev_info.gpu_counter_freq / 1000.0);

    int ib_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int code_bo = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int karg_bo = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_def);
    int ts_bo   = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int out_bo  = ts_igpu_bo_alloc(&g, 256u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int big_v   = ts_igpu_bo_alloc(&g, 32u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int big_v2  = ts_igpu_bo_alloc(&g, 16u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int big_g   = ts_igpu_bo_alloc(&g, 32u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_def);

    if (ib_bo < 0 || code_bo < 0 || karg_bo < 0 || ts_bo < 0 || out_bo < 0 ||
        big_v < 0 || big_v2 < 0 || big_g < 0) {
        fprintf(stderr, "BO allocation failed\n");
        ts_igpu_close(&g);
        return 1;
    }

    /* Warm up GPU boost clock */
    {
        (void)emit_dirty_writer((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[big_v2].gpu_va; ka[1] = 4u;
        (void)run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 2048u, 32u, 0u, 1, 6);
    }

    /* =====================================================================
     * HAZARD 1: CPU LINEAR READBACK ON WC / USWC / VRAM vs CACHED GTT
     * ===================================================================== */
    printf("\n=== HAZARD 1: CPU LINEAR READBACK & WRITE ON MAPPED GPU BOs (4 MiB) ===\n");
    {
        const size_t SZ = 4u * 1024u * 1024u;
        int bo_gtt_wb   = ts_igpu_bo_alloc(&g, SZ, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av, vm_def);
        int bo_gtt_uswc = ts_igpu_bo_alloc(&g, SZ, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av | TS_AMDGPU_GEM_CREATE_CPU_GTT_USWC, vm_def);
        int bo_vram_bar = ts_igpu_bo_alloc(&g, SZ, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
        int slots[3] = { bo_gtt_wb, bo_gtt_uswc, bo_vram_bar };
        const char *names[3] = { "GTT  (CPU WB cached)  ", "GTT  (CPU_GTT_USWC)   ", "VRAM (WC BAR mapping) " };
        double base_r_us = 0.0;
        for (int k = 0; k < 3; k++) {
            volatile uint64_t *p = (volatile uint64_t *)g.bos[slots[k]].cpu_ptr;
            size_t n64 = SZ / 8u;
            /* CPU write */
            uint64_t tw0 = ts_igpu_now_ns();
            for (size_t i = 0; i < n64; i++) p[i] = i;
            ts_mfence();
            uint64_t tw1 = ts_igpu_now_ns();
            /* CPU read (2 passes, measure 2nd) */
            uint64_t sum = 0;
            uint64_t tr0 = ts_igpu_now_ns();
            for (size_t i = 0; i < n64; i++) sum += p[i];
            uint64_t tr1 = ts_igpu_now_ns();
            double w_us = (double)(tw1 - tw0) / 1000.0;
            double r_us = (double)(tr1 - tr0) / 1000.0;
            if (k == 0) base_r_us = r_us;
            printf("  %s: write=%7.1f us (%5.2f GB/s) | read=%8.1f us (%6.3f GB/s, %5.1fx slower) sum=%" PRIx64 "\n",
                   names[k], w_us, (double)SZ / (w_us * 1000.0),
                   r_us, (double)SZ / (r_us * 1000.0), r_us / base_r_us, (uint64_t)(sum & 0xFFFFULL));
        }
        ts_igpu_bo_free(&g, bo_gtt_wb);
        ts_igpu_bo_free(&g, bo_gtt_uswc);
        ts_igpu_bo_free(&g, bo_vram_bar);
    }

    /* =====================================================================
     * HAZARD 2: DIRTY-GL2 PKT3_ACQUIRE_MEM(GL2_WB_INV) BARRIER EXPLOSION
     * ===================================================================== */
    printf("\n=== HAZARD 2: DIRTY-GL2 PKT3_ACQUIRE_MEM(GL2_WB_INV) STALL EXPLOSION ===\n");
    {
        uint32_t align = g.compute_ip.ib_size_alignment > 0 ? g.compute_ip.ib_size_alignment : 32u;
        double rt_mhz = (double)g.dev_info.gpu_counter_freq / 1000.0;
        volatile uint64_t *ts = (volatile uint64_t *)g.bos[ts_bo].cpu_ptr;
        uint64_t ts_va = g.bos[ts_bo].gpu_va;
        (void)emit_dirty_writer((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[big_v2].gpu_va; ka[1] = 1u; /* 2 KiB/wave */

        static const uint32_t dirty_kb[] = { 0u, 64u, 256u, 512u, 1024u, 2048u, 4096u };
        for (size_t i = 0; i < sizeof(dirty_kb) / sizeof(dirty_kb[0]); i++) {
            uint32_t kb = dirty_kb[i];
            uint32_t wgs = kb / 2u;
            double s_gl2[9], s_gl0[9];
            for (int mode = 0; mode < 2; mode++) {
                uint32_t gcr = (mode == 0) ? TS_GCR_GL2_WB_INV : TS_GCR_GL0_GL1_INV;
                ts_pm4_ib_t ib;
                ts_pm4_reset(&ib, g.bos[ib_bo].cpu_ptr, g.bos[ib_bo].size);
                ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
                if (wgs > 0)
                    ts_pm4_dispatch_w32(&ib, g.bos[code_bo].gpu_va, g.bos[karg_bo].gpu_va, 16u, wgs, 32u);
                emit_ts_top(&ib, ts_va + 0ULL);
                ts_pm4_acquire_mem(&ib, gcr);
                emit_ts_top(&ib, ts_va + 8ULL);
                ts_pm4_pad(&ib, align);

                for (int it = 0; it < 9; it++) {
                    ts[0] = 0; ts[1] = 0;
                    (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                    double us = (double)(ts[1] - ts[0]) / rt_mhz;
                    if (mode == 0) s_gl2[it] = us; else s_gl0[it] = us;
                }
            }
            qsort(s_gl2, 9, sizeof(double), cmp_dbl);
            qsort(s_gl0, 9, sizeof(double), cmp_dbl);
            printf("  Dirty=%4u KiB: ACQUIRE(GL2_WB_INV)=%7.2f us | ACQUIRE(GL0_GL1_INV)=%6.2f us (%5.1fx)\n",
                   kb, s_gl2[4], s_gl0[4], s_gl2[4] / s_gl0[4]);
        }
    }

    /* =====================================================================
     * HAZARD 3A: UNCOALESCED LANE STRIDE (4B .. 64 KiB, VRAM vs GTT)
     * ===================================================================== */
    printf("\n=== HAZARD 3A: UNCOALESCED LANE STRIDE (1024 WAVES x 32 LANES x 16 LOADS = 512K LOADS) ===\n");
    {
        (void)emit_stride_reader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 0);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
        static const uint32_t strides[] = { 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 65536u };
        double base_v = 0.0, base_g = 0.0;
        printf("  %9s | %16s | %16s\n", "LaneStride", "VRAM us (slow)", "GTT  us (slow)");
        for (size_t i = 0; i < sizeof(strides) / sizeof(strides[0]); i++) {
            uint32_t st = strides[i];
            ka[1] = g.bos[out_bo].gpu_va;
            ka32[4] = st;                       /* lane_stride */
            ka32[5] = 128u;                     /* wave_stride */
            ka32[6] = 65536u + 256u;            /* loop_stride */
            ka32[7] = (32u * 1024u * 1024u - 1u) & ~3u; /* 32 MiB mask */
            ka32[8] = 4u;                       /* 4 iters * 4 = 16 loads/thread */

            ka[0] = g.bos[big_v].gpu_va;
            double tv = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 1024u, 32u, 0u, 1, 7);
            ka[0] = g.bos[big_g].gpu_va;
            double tg = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 1024u, 32u, 0u, 1, 7);
            if (i == 0) { base_v = tv; base_g = tg; }
            printf("  %7u B | %7.1f (%5.2fx) | %7.1f (%5.2fx)\n",
                   st, tv, tv / base_v, tg, tg / base_g);
        }
    }

    /* =====================================================================
     * HAZARD 3B: UTCL1 / UTCL2 TLB PAGE-COUNT CLIFF (4 KiB PAGE STRIDE, VRAM vs GTT)
     * ===================================================================== */
    printf("\n=== HAZARD 3B: UTCL1/UTCL2 TLB WORKING-SET CLIFF (4 KiB PAGE STRIDE, 512 WAVES) ===\n");
    {
        (void)emit_stride_reader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 0);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
        static const uint32_t pages[] = { 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u };
        printf("  %6s (%8s) | %10s | %10s | GTT/VRAM\n", "Pages", "Span", "VRAM us", "GTT us");
        for (size_t i = 0; i < sizeof(pages) / sizeof(pages[0]); i++) {
            uint32_t p = pages[i];
            uint32_t span = p * 4096u;
            ka[1] = g.bos[out_bo].gpu_va;
            ka32[4] = 4096u;                    /* 1 distinct 4 KiB page per lane! */
            ka32[5] = 4096u * 32u;              /* wave stride */
            ka32[6] = 4096u * 17u;              /* prime page step */
            ka32[7] = (span - 1u) & ~3u;
            ka32[8] = 8u;                       /* 32 page-touches/thread */

            ka[0] = g.bos[big_v].gpu_va;
            double tv = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 512u, 32u, 0u, 1, 7);
            ka[0] = g.bos[big_g].gpu_va;
            double tg = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 512u, 32u, 0u, 1, 7);
            printf("  %6u (%5u KiB) | %8.1f us | %8.1f us | %5.2fx\n",
                   p, span / 1024u, tv, tg, tg / tv);
        }
    }

    /* =====================================================================
     * HAZARD 4: POWER-OF-TWO CACHE-SET / GL2-SLICE / CHANNEL ALIASING
     * ===================================================================== */
    printf("\n=== HAZARD 4: POWER-OF-TWO BANK/SLICE ALIASING vs +256B PADDED STRIDE (1024 WAVES, b128) ===\n");
    {
        (void)emit_stride_reader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 1);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
        static const uint32_t wstrides[] = { 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u };
        printf("  %10s | %10s | %12s | Penalty\n", "WaveStride", "Pow2 (us)", "Padded+256B");
        for (size_t i = 0; i < sizeof(wstrides) / sizeof(wstrides[0]); i++) {
            uint32_t ws = wstrides[i];
            ka[0] = g.bos[big_v].gpu_va;
            ka[1] = g.bos[out_bo].gpu_va;
            ka32[4] = 16u; /* coalesced 512B/wave */
            ka32[7] = (32u * 1024u * 1024u - 1u) & ~15u;
            ka32[8] = 16u; /* 64 x 512B = 32 KiB/wave */

            ka32[5] = ws;
            ka32[6] = ws;
            double t_pow2 = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 1024u, 32u, 0u, 1, 7);

            ka32[5] = ws + 256u;
            ka32[6] = ws + 256u;
            double t_pad  = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 1024u, 32u, 0u, 1, 7);

            printf("  %8u B | %8.1f us | %9.1f us | %5.2fx\n",
                   ws, t_pow2, t_pad, t_pow2 / t_pad);
        }
    }

    /* =====================================================================
     * HAZARD 5: MISALIGNED b128 COPY & SPARSE 4B/64B STORE RFO
     * ===================================================================== */
    printf("\n=== HAZARD 5: MISALIGNED b128 COPY (16 MiB) & SPARSE STORE RFO ===\n");
    {
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[big_v].gpu_va;
        ka[1] = g.bos[big_v2].gpu_va;
        ka[2] = 4u; /* 2048 waves * 4 * 2 KiB = 16 MiB (with safety margin in 32/16 MiB) */
        struct { const char *name; int32_t so, doff; } mis[] = {
            { "Aligned   src=+0B  dst=+0B ", 0,  0 },
            { "Misalign  src=+4B  dst=+0B ", 4,  0 },
            { "Misalign  src=+0B  dst=+4B ", 0,  4 },
            { "Misalign  src=+4B  dst=+4B ", 4,  4 },
            { "Misalign  src=+12B dst=+12B", 12, 12 },
        };
        double base = 0.0;
        for (size_t i = 0; i < sizeof(mis) / sizeof(mis[0]); i++) {
            (void)emit_misaligned_copy((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, mis[i].so, mis[i].doff);
            /* Use 2000 waves so +12B never exceeds 16 MiB */
            double us = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 2000u, 32u, 0u, 1, 7);
            if (i == 0) base = us;
            double bw = (2.0 * 2000.0 * 8192.0) / (us * 1000.0);
            printf("  %s: %7.2f us (%5.2f GB/s, %4.2fx)\n", mis[i].name, us, bw, us / base);
        }

        /* Sparse 32-bit store: same 262,144 dwords (1 MiB payload!) stored at stride 4B, 16B, 64B, 128B */
        printf("  --- Sparse 32-bit Stores (1 MiB useful payload = 262,144 dwords, 2048 waves) ---\n");
        static const uint32_t sl2[] = { 2u, 4u, 6u, 7u }; /* 4B, 16B, 64B, 128B */
        double sbase = 0.0;
        for (size_t i = 0; i < sizeof(sl2) / sizeof(sl2[0]); i++) {
            (void)emit_sparse_store((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, sl2[i]);
            ka[0] = g.bos[big_v].gpu_va; ka[1] = 4u; /* 2048 * 32 * 4 = 262,144 dwords */
            double us = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 2048u, 32u, 0u, 1, 7);
            if (i == 0) sbase = us;
            printf("  Store stride=%3u B (1 MiB payload): %7.2f us (eff %5.2f GB/s, %5.2fx slower)\n",
                   1u << sl2[i], us, (1048576.0) / (us * 1000.0), us / sbase);
        }
    }

    /* =====================================================================
     * HAZARD 6: GLOBAL ATOMIC HOTSPOT CONTENTION (global_atomic_add_u32)
     * ===================================================================== */
    printf("\n=== HAZARD 6: GLOBAL ATOMIC HOTSPOT CONTENTION (2048 WAVES = 65,536 THREADS x 4 ATOMICS) ===\n");
    {
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
        struct { const char *name; uint32_t mask; int wred; } acfgs[] = {
            { "ALL 65,536 threads -> 1 single addr! (HOTSPOT)", 0u,    0 },
            { "65,536 threads ->   16 distinct 64B counters  ", 15u,   0 },
            { "65,536 threads ->  256 distinct 64B counters  ", 255u,  0 },
            { "65,536 threads -> 2048 distinct 64B counters  ", 2047u, 0 },
            { "Wave-reduced (1 lane/wave) -> 1 single addr   ", 0u,    1 },
            { "Wave-reduced (1 lane/wave) -> 2048 counters   ", 2047u, 1 },
        };
        double t_best = 0.0;
        double times[6];
        for (size_t i = 0; i < 6; i++) {
            (void)emit_atomic_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, acfgs[i].wred);
            ka[0] = g.bos[out_bo].gpu_va;
            ka32[2] = acfgs[i].mask;
            ka32[3] = 4u;
            times[i] = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 2048u, 32u, 0u, 1, 7);
        }
        t_best = times[5];
        for (size_t i = 0; i < 6; i++) {
            printf("  %s: %8.2f us (%6.1fx vs wave-reduced)\n",
                   acfgs[i].name, times[i], times[i] / t_best);
        }
    }

    /* =====================================================================
     * HAZARD 7 & 8: VGPR & LDS ALLOCATION OCCUPANCY CLIFFS
     * ===================================================================== */
    printf("\n=== HAZARD 7: VGPR ALLOCATION OCCUPANCY CLIFF (1024 WAVES, DRAM-LATENCY-BOUND) ===\n");
    {
        /* Use MLP=1 DRAM reader so hiding memory latency strictly requires high wave occupancy! */
        (void)emit_mlp_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 1);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[big_v].gpu_va;
        ka[1] = g.bos[out_bo].gpu_va;
        ka32[4] = (32u * 1024u * 1024u - 1u) & ~3u;
        ka32[5] = 16u; /* 16 serial DRAM loads/thread */

        static const uint32_t vgpr_list[] = { 16u, 32u, 48u, 64u, 80u, 96u, 104u, 128u, 136u, 160u, 192u, 200u, 256u };
        double base = 0.0;
        for (size_t i = 0; i < sizeof(vgpr_list) / sizeof(vgpr_list[0]); i++) {
            uint32_t v = vgpr_list[i];
            double us = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, v, 1024u, 32u, 0u, 1, 7);
            if (i == 0) base = us;
            uint32_t max_w_simd = 1024u / v;
            if (max_w_simd > 16u) max_w_simd = 16u;
            printf("  VGPRs=%3u (<=%2u w/SIMD): %7.2f us (%4.2fx)\n", v, max_w_simd, us, us / base);
        }

        printf("\n=== HAZARD 8: LDS ALLOCATION OCCUPANCY CLIFF (1024 1-WAVE WGs, SAME KERNEL) ===\n");
        static const uint32_t lds_kb[] = { 0u, 2u, 4u, 8u, 16u, 20u, 32u, 36u, 48u, 64u };
        double lbase = 0.0;
        for (size_t i = 0; i < sizeof(lds_kb) / sizeof(lds_kb[0]); i++) {
            uint32_t kb = lds_kb[i];
            double us = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 1024u, 32u, kb * 1024u, 1, 7);
            if (i == 0) lbase = us;
            printf("  LDS=%2u KiB/WG (1w/WG): %7.2f us (%5.2fx)\n", kb, us, us / lbase);
        }
    }

    /* =====================================================================
     * HAZARD 9: WAVE UNDERFILL (local_x < 32) & CU/SIMD TAIL QUANTIZATION
     * ===================================================================== */
    printf("\n=== HAZARD 9A: WAVE UNDERFILL (CONSTANT 32,768 WORKITEMS, local_x = 1..256) ===\n");
    {
        (void)emit_tail_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[out_bo].gpu_va;
        ka[1] = 64u;
        static const uint32_t lxs[] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u };
        double t32 = 0.0;
        double ts_arr[9];
        for (size_t i = 0; i < 9; i++) {
            uint32_t lx = lxs[i];
            uint32_t wgs = 32768u / lx;
            ts_arr[i] = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, wgs, lx, 0u, 0, 7);
        }
        t32 = ts_arr[5];
        for (size_t i = 0; i < 9; i++) {
            printf("  local_x=%3u (wgs=%5u): %8.2f us (%5.2fx vs local_x=32)\n",
                   lxs[i], 32768u / lxs[i], ts_arr[i], ts_arr[i] / t32);
        }

        printf("\n=== HAZARD 9B: CU/SIMD TAIL-EFFECT QUANTIZATION (HEAVY 1-WAVE WGs, 12 CUs / 24 SIMDs) ===\n");
        ka[1] = 2048u; /* heavy wave so scheduling overhead is tiny */
        static const uint32_t wlist[] = { 1u, 12u, 13u, 24u, 25u, 48u, 49u, 96u, 97u, 192u, 193u };
        for (size_t i = 0; i < sizeof(wlist) / sizeof(wlist[0]); i++) {
            uint32_t w = wlist[i];
            double us = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, w, 32u, 0u, 0, 7);
            printf("  WGs=%3u: %7.2f us (%6.2f us/WG)\n", w, us, us / (double)w);
        }
    }

    /* =====================================================================
     * HAZARD 10: ZERO-MLP SERIALIZED vmcnt(0) vs BATCHED LOADS
     * ===================================================================== */
    printf("\n=== HAZARD 10: ZERO-MLP SERIALIZED LOADS (vmcnt 0) vs 2x/4x/8x BATCHING (16 DRAM LOADS/TH) ===\n");
    {
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[big_v].gpu_va;
        ka[1] = g.bos[out_bo].gpu_va;
        ka32[4] = (32u * 1024u * 1024u - 1u) & ~3u;
        static const int batches[] = { 1, 2, 4, 8 };
        double t1w_base = 0.0, t256w_base = 0.0;
        for (size_t i = 0; i < 4; i++) {
            int B = batches[i];
            (void)emit_mlp_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, B);
            ka32[5] = (uint32_t)(32 / B); /* constant 32 DRAM loads per thread */
            double t1   = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 1u,   32u, 0u, 1, 7);
            double t256 = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 256u, 32u, 0u, 1, 7);
            if (i == 0) { t1w_base = t1; t256w_base = t256; }
            printf("  MLP batch=%d: 1 wave=%6.2f us (%4.2fx faster) | 256 waves=%7.2f us (%4.2fx faster)\n",
                   B, t1, t1w_base / t1, t256, t256w_base / t256);
        }
    }

    /* =====================================================================
     * HAZARD 11: LANE-DIVERGENT EXEC SPLIT vs UNIFORM vs BRANCHLESS v_cndmask
     * ===================================================================== */
    printf("\n=== HAZARD 11: LANE-DIVERGENT IF/ELSE (EXEC SPLIT) vs UNIFORM vs v_cndmask_b32 (1024 WAVES) ===\n");
    {
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[out_bo].gpu_va;
        ka[1] = 256u;
        const char *dnames[3] = {
            "Uniform branch (all lanes THEN, ELSE skipped)",
            "50/50 Lane-divergent (tid&1: THEN + ELSE!)",
            "Branchless v_cndmask_b32 (both halves + sel)"
        };
        double t0 = 0.0;
        for (int m = 0; m < 3; m++) {
            (void)emit_divergence_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, m);
            double us = run_eop_lds(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 1024u, 32u, 0u, 0, 7);
            if (m == 0) t0 = us;
            printf("  %-46s: %7.2f us (%4.2fx vs uniform)\n", dnames[m], us, us / t0);
        }
    }

    ts_igpu_close(&g);
    return 0;
}
