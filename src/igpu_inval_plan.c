/*
 * igpu_inval_plan.c — GFX1103 Cache Invalidation Hazards, Benefits & Cross-Ring Parallel Planning
 *
 * Empirically characterizes every GFX11 PKT3_ACQUIRE_MEM (0x58) GCR_CNTL invalidation mode,
 * range-scoped vs full-cache invalidations, cross-CS KMD invalidations, cases where
 * invalidation/discard is actively BENEFICIAL, and multi-ring parallel invalidation plans:
 *   1. Complete GCR_CNTL matrix (clean vs 2 MiB dirty GL2$) + post-barrier GL2 residency check
 *      + Cross-AMDGPU_CS KMD invalidation test (flags=0 vs AMDGPU_IB_FLAG_TC_WB_NOT_INVALIDATE)
 *   2. Range-scoped GL2_RANGE=RANGE (4 KiB..1 MiB) vs ALL: direct cost, CPU visibility,
 *      and collateral preservation of an untouched 1.5 MiB Hot LUT in GL2$!
 *   3. Most-Hazardous vs Less-Hazardous vs Actively-Beneficial invalidations:
 *      - Hazardous: per-pass GL2_WB_INV in hot multi-pass GL2 pipeline
 *      - Beneficial: GL2_DISCARD on dead 2 MiB dirty scratch before a DRAM-read/LUT pass!
 *      - Beneficial: GL2_WB (without INV) keeping GPU hot while publishing to host
 *   4. Cross-Ring Parallel Invalidation Planning (Compute Ring 0 + Compute Ring 1 via GTT fence):
 *      - Plan A: Ring 1 GL2_WB / GL2_WB_INV overlapped with Ring 0 ALU waves
 *      - Plan B: Ring 1 RANGE-scoped GL2_WB_INV(Buf A) overlapped with Ring 0 GL2-Hot(Buf B)
 *      - Plan C: 8-frame double-buffered Produce+ALU (Ring 0) + Async Flush (Ring 1) vs Serial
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

/* Fine-grained GFX11 PKT3_ACQUIRE_MEM GCR_CNTL bit builders */
#define GCR_GLI_INV(x)     (((uint32_t)(x) & 3u) << 0)
#define GCR_GL1_RANGE(x)   (((uint32_t)(x) & 3u) << 2)
#define GCR_GLM_WB         (1u << 4)
#define GCR_GLM_INV        (1u << 5)
#define GCR_GLK_WB         (1u << 6)
#define GCR_GLK_INV        (1u << 7)
#define GCR_GLV_INV        (1u << 8)
#define GCR_GL1_INV        (1u << 9)
#define GCR_GL2_US         (1u << 10)
#define GCR_GL2_RANGE(x)   (((uint32_t)(x) & 3u) << 11) /* 0=ALL, 1=VOL, 2=RANGE, 3=ALL_NON_VOL */
#define GCR_GL2_DISCARD    (1u << 13)
#define GCR_GL2_INV        (1u << 14)
#define GCR_GL2_WB         (1u << 15)
#define GCR_SEQ(x)         (((uint32_t)(x) & 3u) << 16) /* 0=PARALLEL, 1=FORWARD, 2=REVERSE */

static int cmp_dbl(const void *a, const void *b)
{
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) - (va < vb);
}

static void emit_ts_top(ts_pm4_ib_t *ib, uint64_t ts_va)
{
    ts_pm4_copy_data(ib, 0, 9u /* GPU_CLOCK_COUNT */, TS_COPY_DST_MEM,
                     0ULL, ts_va, 1, 1, 0u, 0u, 0);
}

/* Race-free cross-ring wait: WAIT_REG_MEM mem_space=1, func=5 (GE, >= ref) -> 0x15 */
static void emit_wait_mem_ge(ts_pm4_ib_t *ib, uint64_t poll_va, uint32_t ref)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_WAIT_REG_MEM, 6u));
    ts_pm4_emit(ib, 0x00000015u);
    ts_pm4_emit(ib, (uint32_t)(poll_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(poll_va >> 32));
    ts_pm4_emit(ib, ref);
    ts_pm4_emit(ib, 0xFFFFFFFFu);
    ts_pm4_emit(ib, 1u);
}

/* Range-capable PKT3_ACQUIRE_MEM (base & size in bytes; shifted >>8 in 256B units) */
static void emit_acquire_range(ts_pm4_ib_t *ib, uint64_t base_va, uint64_t size_bytes, uint32_t gcr_cntl)
{
    uint64_t sz256, ba256;
    if (size_bytes == 0ULL) {
        sz256 = 0x000000FFFFFFFFFFULL;
        ba256 = 0ULL;
    } else {
        uint64_t start = base_va & ~255ULL;
        uint64_t end   = (base_va + size_bytes + 255ULL) & ~255ULL;
        ba256 = start >> 8;
        sz256 = (end - start) >> 8;
    }
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_ACQUIRE_MEM, 7u));
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, (uint32_t)(sz256 & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)((sz256 >> 32) & 0xFFULL));
    ts_pm4_emit(ib, (uint32_t)(ba256 & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)((ba256 >> 32) & 0xFFFFFFULL));
    ts_pm4_emit(ib, 0x0000000Au);
    ts_pm4_emit(ib, gcr_cntl);
}

/* ---- Shader 1: Dirty GL2 Writer (writes 2 KiB/wave * loops, 100% cached into GL2$) ---- */
static int emit_dirty_writer(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 dst_va, +0x08 loops, +0x0C stamp_val */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* s[4:5] = dst_va */
    ts_r3_smem(&b, 1u, 8u, 0u, 0x08u, 0u, 0u); /* s8 = loops, s9 = stamp_val */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    ts_r3_sop2(&b, 44u, 10u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 10u, 10u, TS_R3_IMM0 + 11u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 10u, 1u);

    ts_r3_vop1(&b, 1u, 4u, 9u); ts_r3_vop1(&b, 1u, 5u, 9u);
    ts_r3_vop1(&b, 1u, 6u, 9u); ts_r3_vop1(&b, 1u, 7u, 9u);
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

/* ---- Shader 2: GL2 Residency Reader (glc=1 bypasses L0 so BW = pure GL2 hit vs DRAM miss!) ---- */
static int emit_gl2_reader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 src_va, +0x08 out_va, +0x10 loops (each loop = 2 KiB/wave) */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u);
    ts_r3_smem(&b, 0u, 8u, 0u, 0x10u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    ts_r3_sop2(&b, 44u, 9u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 9u, 9u, TS_R3_IMM0 + 11u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 9u, 1u);
    ts_r3_vop1(&b, 1u, 2u, TS_R3_IMM0);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 2048u);
    int lbl = b.pos;
    ts_r3_global(&b, 23u,  4u, 1u, 0u, 4u,    0, 0, 1, 0); /* glc=1 -> test GL2! */
    ts_r3_global(&b, 23u,  8u, 1u, 0u, 4u,  512, 0, 1, 0);
    ts_r3_global(&b, 23u, 12u, 1u, 0u, 4u, 1024, 0, 1, 0);
    ts_r3_global(&b, 23u, 16u, 1u, 0u, 4u, 1536, 0, 1, 0);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u,  4u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u,  8u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 12u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 16u);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_vop1(&b, 1u, 3u, TS_R3_IMM0);
    ts_r3_global(&b, 26u, 0u, 3u, 2u, 6u, 0, 0, 1, 0);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* ---- Shader 3: Pure ALU Work Kernel (v_fma_f32, zero DRAM traffic) ---- */
static int emit_alu_shader(uint32_t *code, int max_dw)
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
    uint32_t vm_rw    = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE;
    uint32_t vm_def   = vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_uc    = vm_rw | TS_AMDGPU_VM_MTYPE_UC;
    uint32_t vm_ib    = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_ib_uc = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_UC;
    uint64_t gtt_av   = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint64_t vram_av  = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0) return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_inval_plan") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    uint32_t align = g.compute_ip.ib_size_alignment > 0 ? g.compute_ip.ib_size_alignment : 32u;
    double rt_mhz  = (double)g.dev_info.gpu_counter_freq / 1000.0;

    printf("=== GFX1103 CACHE INVALIDATION HAZARDS, BENEFITS & PARALLEL RING PLANNING ===\n");
    printf("  Device: 0x%04x, CUs=%u, GL2=%u KiB, rings=0x%x, clock=%.3f MHz\n",
           g.dev_info.device_id, g.dev_info.cu_active_number, g.dev_info.gl2c_cache_size,
           g.compute_ip.available_rings, rt_mhz);

    int ib0_bo  = ts_igpu_bo_alloc(&g, 128u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib_uc);
    int ib1_bo  = ts_igpu_bo_alloc(&g, 128u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib_uc);
    int code_w  = ts_igpu_bo_alloc(&g, 16u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int code_r  = ts_igpu_bo_alloc(&g, 16u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int code_a  = ts_igpu_bo_alloc(&g, 16u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int ka_bo   = ts_igpu_bo_alloc(&g, 16u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int sync_bo = ts_igpu_bo_alloc(&g, 16u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int buf_a   = ts_igpu_bo_alloc(&g, 4u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int buf_b   = ts_igpu_bo_alloc(&g, 4u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int buf_big = ts_igpu_bo_alloc(&g, 16u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int out_bo  = ts_igpu_bo_alloc(&g, 64u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);

    if (ib0_bo < 0 || ib1_bo < 0 || code_w < 0 || code_r < 0 || code_a < 0 ||
        ka_bo < 0 || sync_bo < 0 || buf_a < 0 || buf_b < 0 || buf_big < 0 || out_bo < 0) {
        fprintf(stderr, "BO allocation failed\n");
        ts_igpu_close(&g);
        return 1;
    }

    (void)emit_dirty_writer((uint32_t *)g.bos[code_w].cpu_ptr, 1024);
    (void)emit_gl2_reader((uint32_t *)g.bos[code_r].cpu_ptr, 1024);
    (void)emit_alu_shader((uint32_t *)g.bos[code_a].cpu_ptr, 1024);

    /* Kernarg slots inside ka_bo (64B stride):
     *   slot 0 (+0x000): writer -> buf_a (loops=1)
     *   slot 1 (+0x040): reader -> buf_a (loops=1)
     *   slot 2 (+0x080): writer -> buf_b (loops=1)
     *   slot 3 (+0x0C0): reader -> buf_b (loops=1)
     *   slot 4 (+0x100): alu    -> out_bo (iters=128)
     *   slot 5 (+0x140): reader -> buf_big (loops=4 -> 16 MiB @ 2048w)
     */
    uint8_t *ka_base = (uint8_t *)g.bos[ka_bo].cpu_ptr;
    uint64_t ka_va   = g.bos[ka_bo].gpu_va;
    volatile uint64_t *ts64 = (volatile uint64_t *)g.bos[sync_bo].cpu_ptr;
    volatile uint32_t *sem  = (volatile uint32_t *)((uint8_t *)g.bos[sync_bo].cpu_ptr + 1024u);
    uint64_t ts_va  = g.bos[sync_bo].gpu_va;
    uint64_t sem_va = g.bos[sync_bo].gpu_va + 1024ULL;
    uint64_t sink_va = g.bos[out_bo].gpu_va;

    ((uint64_t *)(ka_base + 0x000))[0] = g.bos[buf_a].gpu_va;
    ((uint32_t *)(ka_base + 0x000))[2] = 1u;
    ((uint32_t *)(ka_base + 0x000))[3] = 0xCAFE1111u;

    ((uint64_t *)(ka_base + 0x040))[0] = g.bos[buf_a].gpu_va;
    ((uint64_t *)(ka_base + 0x040))[1] = sink_va;
    ((uint32_t *)(ka_base + 0x040))[4] = 1u;

    ((uint64_t *)(ka_base + 0x080))[0] = g.bos[buf_b].gpu_va;
    ((uint32_t *)(ka_base + 0x080))[2] = 1u;
    ((uint32_t *)(ka_base + 0x080))[3] = 0xBEEF2222u;

    ((uint64_t *)(ka_base + 0x0C0))[0] = g.bos[buf_b].gpu_va;
    ((uint64_t *)(ka_base + 0x0C0))[1] = sink_va;
    ((uint32_t *)(ka_base + 0x0C0))[4] = 1u;

    ((uint64_t *)(ka_base + 0x100))[0] = sink_va;
    ((uint32_t *)(ka_base + 0x100))[2] = 128u;

    ((uint64_t *)(ka_base + 0x140))[0] = g.bos[buf_big].gpu_va;
    ((uint64_t *)(ka_base + 0x140))[1] = sink_va;
    ((uint32_t *)(ka_base + 0x140))[4] = 4u;

    /* Warm GPU solidly to 2.7 GHz boost clock & invalidate I$ */
    {
        ((uint32_t *)(ka_base + 0x100))[2] = 1024u;
        ts_pm4_ib_t ib;
        ts_pm4_reset(&ib, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
        ts_pm4_dispatch_w32(&ib, g.bos[code_a].gpu_va, ka_va + 0x100ULL, 16u, 2048u, 32u);
        ts_pm4_pad(&ib, align);
        for (int i = 0; i < 16; i++) {
            (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib.pos, 0u);
            (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
        }
        ((uint32_t *)(ka_base + 0x100))[2] = 128u;
    }

    /* =====================================================================
     * SECTION 1A: COMPLETE GCR_CNTL MATRIX (CLEAN vs 1.5 MiB DIRTY + POST-BARRIER GL2 RESIDENCY)
     * ===================================================================== */
    printf("\n=== SECTION 1A: SURGICAL GCR_CNTL COST & POST-BARRIER GL2 RESIDENCY (1.5 MiB HOT DATA) ===\n");
    {
        struct { const char *name; uint32_t gcr; } gcrs[] = {
            { "NOP (no acquire_mem)                  ", 0u },
            { "GLI_INV       (I$ only)               ", GCR_GLI_INV(1) },
            { "GLK_INV       (Scalar K$ only)        ", GCR_GLK_INV },
            { "GLV_INV       (Vector L0 V$ only)     ", GCR_GLV_INV },
            { "GL1_INV       (GL1$ only)             ", GCR_GL1_INV },
            { "GL0+GL1_INV   (GLK+GLV+GL1, no GL2)   ", GCR_GLK_INV | GCR_GLV_INV | GCR_GL1_INV },
            { "GL2_WB only   (WB without INV!)       ", GCR_GL2_WB },
            { "GL2_INV only  (INV without WB!)       ", GCR_GL2_INV },
            { "GL2_DISCARD   (DISCARD only!)         ", GCR_GL2_DISCARD },
            { "GL2_DISC+INV  (DISCARD + INV!)        ", GCR_GL2_DISCARD | GCR_GL2_INV },
            { "GL2_WB+INV    (ALL, SEQ=PARALLEL)     ", GCR_GL2_WB | GCR_GL2_INV | GCR_SEQ(0) },
            { "GL2_WB+INV    (ALL, SEQ=FORWARD)      ", GCR_GL2_WB | GCR_GL2_INV | GCR_SEQ(1) },
            { "GL2_WB+INV    (ALL, SEQ=REVERSE)      ", GCR_GL2_WB | GCR_GL2_INV | GCR_SEQ(2) },
            { "ALL_INV       (I$+GL0+GL1+GL2 WB+INV) ", TS_GCR_ALL_INV },
        };

        printf("  %-38s | %8s | %8s | %15s | %s\n",
               "GCR_CNTL Mode", "Clean us", "Dirty us", "Post-Read 1.5MB", "GL2 Kept?");

        for (size_t c = 0; c < sizeof(gcrs) / sizeof(gcrs[0]); c++) {
            double sc[9], sd[9], sr[9];
            ts_pm4_ib_t ib;

            /* 1. Clean barrier cost */
            ts_pm4_reset(&ib, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
            ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
            emit_ts_top(&ib, ts_va + 0ULL);
            if (gcrs[c].gcr != 0u) emit_acquire_range(&ib, 0ULL, 0ULL, gcrs[c].gcr);
            emit_ts_top(&ib, ts_va + 8ULL);
            ts_pm4_pad(&ib, align);
            for (int it = 0; it < 9; it++) {
                (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib.pos, 0u);
                (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                sc[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
            }

            /* 2. Dirty 1.5 MiB barrier cost + immediate post-barrier glc=1 read of that 1.5 MiB! */
            ts_pm4_reset(&ib, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
            ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
            /* Write 768 waves * 2 KiB = 1.5 MiB dirty into GL2$ */
            ts_pm4_dispatch_w32(&ib, g.bos[code_w].gpu_va, ka_va + 0x000ULL, 16u, 768u, 32u);
            emit_ts_top(&ib, ts_va + 0ULL);
            if (gcrs[c].gcr != 0u) emit_acquire_range(&ib, 0ULL, 0ULL, gcrs[c].gcr);
            emit_ts_top(&ib, ts_va + 8ULL);
            /* Immediately read back 1.5 MiB with glc=1 (pure GL2 vs DRAM speed!) */
            ts_pm4_dispatch_w32(&ib, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
            emit_ts_top(&ib, ts_va + 16ULL);
            ts_pm4_pad(&ib, align);

            for (int it = 0; it < 9; it++) {
                (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib.pos, 0u);
                (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                sd[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
                sr[it] = (double)(ts64[2] - ts64[1]) / rt_mhz;
            }

            qsort(sc, 9, sizeof(double), cmp_dbl);
            qsort(sd, 9, sizeof(double), cmp_dbl);
            qsort(sr, 9, sizeof(double), cmp_dbl);
            double bw = (1.5 * 1048576.0) / (sr[4] * 1000.0);
            const char *kept = (bw > 200.0) ? "YES (HOT!)" : "NO  (EVICTED)";
            printf("  %-38s | %6.2f us | %6.2f us | %5.2f us (%5.0f GB/s) | %s\n",
                   gcrs[c].name, sc[4], sd[4], sr[4], bw, kept);
        }
    }

    /* =====================================================================
     * SECTION 1B: CROSS-AMDGPU_CS KMD INVALIDATION (flags=0 vs TC_WB_NOT_INVALIDATE)
     * ===================================================================== */
    printf("\n=== SECTION 1B: CROSS-AMDGPU_CS KMD IMPLICIT INVALIDATION (IB FLAGS TEST) ===\n");
    {
        struct { const char *name; uint32_t flags; } ibf[] = {
            { "Cross-CS flags=0 (default KMD flush+inv)     ", 0u },
            { "Cross-CS flags=TC_WB_NOT_INVALIDATE (0x08)   ", TS_AMDGPU_IB_FLAG_TC_WB_NOT_INVALIDATE },
            { "Cross-CS flags=EMIT_MEM_SYNC        (0x40)   ", TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC },
        };
        ts_pm4_ib_t ib_w, ib_r;
        ts_pm4_reset(&ib_w, (uint8_t *)g.bos[ib0_bo].cpu_ptr + 0u, 4096u);
        ts_pm4_dispatch_w32(&ib_w, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
        ts_pm4_pad(&ib_w, align);

        ts_pm4_reset(&ib_r, (uint8_t *)g.bos[ib0_bo].cpu_ptr + 4096u, 4096u);
        emit_ts_top(&ib_r, ts_va + 0ULL);
        ts_pm4_dispatch_w32(&ib_r, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
        emit_ts_top(&ib_r, ts_va + 8ULL);
        ts_pm4_pad(&ib_r, align);

        for (size_t i = 0; i < 3; i++) {
            double s[9];
            for (int it = 0; it < 9; it++) {
                (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, 0ULL, ib_w.pos, ibf[i].flags, NULL);
                (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
                (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, 4096ULL, ib_r.pos, ibf[i].flags, NULL);
                (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
                s[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
            }
            qsort(s, 9, sizeof(double), cmp_dbl);
            double bw = (1.5 * 1048576.0) / (s[4] * 1000.0);
            printf("  %s: %6.2f us (%5.1f GB/s) [%s]\n",
                   ibf[i].name, s[4], bw, bw > 200.0 ? "GL2 PRESERVED!" : "GL2 EVICTED");
        }
    }

    /* =====================================================================
     * SECTION 2: RANGE-SCOPED GL2_RANGE=RANGE (2) vs FULL GL2_RANGE=ALL (0)
     * ===================================================================== */
    printf("\n=== SECTION 2: RANGE-SCOPED GL2_WB_INV(Buf B) WHILE PRESERVING 1.5 MiB HOT Buf A ===\n");
    {
        /* Warm 1.5 MiB Hot Buf A (read-only) + write `sz` dirty bytes to Buf B,
         * then flush Buf B using RANGE vs ALL, then read Hot Buf A & verify CPU sees Buf B! */
        static const uint32_t r_kb[] = { 4u, 64u, 256u, 512u };
        volatile uint32_t *cpu_b = (volatile uint32_t *)g.bos[buf_b].cpu_ptr;

        printf("  %-26s | %9s | %17s | %s\n", "Flush Mode & Size", "Flush us", "Untouched Buf A", "CPU Buf B");
        for (size_t i = 0; i < sizeof(r_kb) / sizeof(r_kb[0]); i++) {
            uint32_t kb = r_kb[i];
            uint32_t b_wgs = kb / 2u; /* 2 KiB/wave */
            for (int use_range = 0; use_range < 2; use_range++) {
                uint32_t stamp = 0xBEEF0000u + (uint32_t)(i * 2 + (size_t)use_range + 1);
                ((uint32_t *)(ka_base + 0x080))[3] = stamp;
                cpu_b[0] = 0u;

                double sf[9], sa[9];
                ts_pm4_ib_t ib;
                ts_pm4_reset(&ib, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
                ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
                /* 1. Warm 1.5 MiB Buf A in GL2$ */
                ts_pm4_dispatch_w32(&ib, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
                /* 2. Dirty `kb` KiB in Buf B */
                ts_pm4_dispatch_w32(&ib, g.bos[code_w].gpu_va, ka_va + 0x080ULL, 16u, b_wgs, 32u);
                /* 3. Flush Buf B (ALL vs RANGE) */
                emit_ts_top(&ib, ts_va + 0ULL);
                if (use_range) {
                    emit_acquire_range(&ib, g.bos[buf_b].gpu_va, (uint64_t)kb * 1024ULL,
                                       GCR_GL2_WB | GCR_GL2_INV | GCR_GL2_RANGE(2));
                } else {
                    emit_acquire_range(&ib, 0ULL, 0ULL,
                                       GCR_GL2_WB | GCR_GL2_INV | GCR_GL2_RANGE(0));
                }
                emit_ts_top(&ib, ts_va + 8ULL);
                /* 4. Re-read untouched 1.5 MiB Buf A (measures collateral GL2 damage!) */
                ts_pm4_dispatch_w32(&ib, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
                emit_ts_top(&ib, ts_va + 16ULL);
                ts_pm4_pad(&ib, align);

                for (int it = 0; it < 9; it++) {
                    (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib.pos, 0u);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                    sf[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
                    sa[it] = (double)(ts64[2] - ts64[1]) / rt_mhz;
                }
                qsort(sf, 9, sizeof(double), cmp_dbl);
                qsort(sa, 9, sizeof(double), cmp_dbl);
                double bw_a = (1.5 * 1048576.0) / (sa[4] * 1000.0);
                char tag[40];
                snprintf(tag, sizeof(tag), "%-5s GL2_WB_INV (%3u KiB)", use_range ? "RANGE" : "ALL", kb);
                printf("  %-26s | %7.2f us | %5.2f us (%5.0f GB/s) | %s\n",
                       tag, sf[4], sa[4], bw_a, (cpu_b[0] == stamp) ? "VISIBLE" : "STALE");
            }
        }
    }

    /* =====================================================================
     * SECTION 3: MOST HAZARDOUS vs ACTIVELY BENEFICIAL (GL2_DISCARD ON DEAD SCRATCH!)
     * ===================================================================== */
    printf("\n=== SECTION 3A: HAZARDOUS OVER-INVALIDATION (8 PASSES OVER 1.5 MiB HOT GL2 DATA) ===\n");
    {
        struct { const char *name; uint32_t gcr; } pcfgs[] = {
            { "No barrier between passes          ", 0u },
            { "GL0+GL1_INV (0x380) every pass     ", GCR_GLK_INV | GCR_GLV_INV | GCR_GL1_INV },
            { "GL2_WB only (0x8000) every pass    ", GCR_GL2_WB },
            { "GL2_WB+INV  (0xC380) every pass!   ", TS_GCR_GL2_WB_INV },
        };
        double base = 0.0;
        for (size_t c = 0; c < 4; c++) {
            double s[9];
            ts_pm4_ib_t ib;
            ts_pm4_reset(&ib, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
            ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
            /* Warm pass */
            ts_pm4_dispatch_w32(&ib, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
            emit_ts_top(&ib, ts_va + 0ULL);
            for (int p = 0; p < 8; p++) {
                ts_pm4_dispatch_w32(&ib, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
                if (pcfgs[c].gcr != 0u) emit_acquire_range(&ib, 0ULL, 0ULL, pcfgs[c].gcr);
            }
            emit_ts_top(&ib, ts_va + 8ULL);
            ts_pm4_pad(&ib, align);
            for (int it = 0; it < 9; it++) {
                (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib.pos, 0u);
                (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                s[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
            }
            qsort(s, 9, sizeof(double), cmp_dbl);
            if (c == 0) base = s[4];
            printf("  %s: %7.2f us (%5.2fx vs optimal)\n", pcfgs[c].name, s[4], s[4] / base);
        }
    }

    printf("\n=== SECTION 3B: BENEFICIAL INVALIDATION — GL2_DISCARD ON DEAD 2 MiB DIRTY SCRATCH ===\n");
    {
        /* Step 1: Producer leaves 2 MiB of DEAD dirty scratch (buf_a, 1024 waves) in GL2$.
         * Step 2: Next kernel streams 16 MiB read from buf_big (2048 waves, glc=1).
         * Compare:
         *   0: Do nothing (2 MiB dirty scratch gets evicted synchronously to DRAM during 16 MiB read!)
         *   1: GL2_WB+INV before 16 MiB read (still pays DRAM writeback upfront)
         *   2: GL2_DISCARD|GL2_INV before 16 MiB read (DROPS dead dirty lines -> ZERO writeback!)
         *   3: RANGE GL2_DISCARD|GL2_INV on buf_a (2 MiB) before 16 MiB read! */
        const char *bnames[4] = {
            "Leave 2 MiB dirty scratch (no inval)       ",
            "Explicit GL2_WB+INV before 16 MiB read     ",
            "GL2_DISCARD|INV (ALL) before 16 MiB read   ",
            "GL2_DISCARD|INV (RANGE 2MB) before read    "
        };
        double t_none = 0.0;
        for (int m = 0; m < 4; m++) {
            double s_bar[9], s_rd[9], s_tot[9];
            ts_pm4_ib_t ib;
            ts_pm4_reset(&ib, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
            ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
            /* Leave 2 MiB dirty in GL2$ (1024 waves * 2 KiB = 2 MiB) */
            ts_pm4_dispatch_w32(&ib, g.bos[code_w].gpu_va, ka_va + 0x000ULL, 16u, 1024u, 32u);
            emit_ts_top(&ib, ts_va + 0ULL);
            if (m == 1)
                emit_acquire_range(&ib, 0ULL, 0ULL, GCR_GL2_WB | GCR_GL2_INV);
            else if (m == 2)
                emit_acquire_range(&ib, 0ULL, 0ULL, GCR_GL2_DISCARD | GCR_GL2_INV);
            else if (m == 3)
                emit_acquire_range(&ib, g.bos[buf_a].gpu_va, 2u * 1024u * 1024ULL,
                                   GCR_GL2_DISCARD | GCR_GL2_INV | GCR_GL2_RANGE(2));
            emit_ts_top(&ib, ts_va + 8ULL);
            /* Stream 16 MiB read from buf_big */
            ts_pm4_dispatch_w32(&ib, g.bos[code_r].gpu_va, ka_va + 0x140ULL, 24u, 2048u, 32u);
            emit_ts_top(&ib, ts_va + 16ULL);
            ts_pm4_pad(&ib, align);

            for (int it = 0; it < 9; it++) {
                (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib.pos, 0u);
                (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                s_bar[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
                s_rd[it]  = (double)(ts64[2] - ts64[1]) / rt_mhz;
                s_tot[it] = (double)(ts64[2] - ts64[0]) / rt_mhz;
            }
            qsort(s_bar, 9, sizeof(double), cmp_dbl);
            qsort(s_rd,  9, sizeof(double), cmp_dbl);
            qsort(s_tot, 9, sizeof(double), cmp_dbl);
            if (m == 0) t_none = s_tot[4];
            printf("  %s: bar=%5.2f + read=%6.2f = %6.2f us (%+5.1f%%)\n",
                   bnames[m], s_bar[4], s_rd[4], s_tot[4], (s_tot[4] / t_none - 1.0) * 100.0);
        }
    }

    /* =====================================================================
     * SECTION 4: PARALLEL CROSS-RING INVALIDATION PLANNING (RING 0 + RING 1)
     * ===================================================================== */
    printf("\n=== SECTION 4A: PARALLEL INVALIDATE (RING 1) OVERLAPPED WITH ALU WAVES (RING 0) ===\n");
    {
        /* Producer writes 2 MiB dirty into GL2$ on Ring 0, then:
         *  - Serial (Ring 0 only):   Produce(2MB) -> ACQUIRE(GL2_WB_INV) -> ALU(2048w x 128 iters ~300us)
         *  - Parallel (Ring 0 + R1): Ring 0: Produce(2MB) -> write sem[0]=1 -> ALU(2048w) -> wait sem[1]==1
         *                            Ring 1: wait sem[0]==1 -> ACQUIRE(GL2_WB or GL2_WB_INV) -> write sem[1]=1 */
        const char *plnames[3] = {
            "Serial   1-Ring : Produce(2MB) -> GL2_WB_INV -> ALU   ",
            "Parallel 2-Rings: R0 ALU || R1 GL2_WB (writeback)     ",
            "Parallel 2-Rings: R0 ALU || R1 GL2_WB_INV (full flush)"
        };
        double t_ser = 0.0;
        for (int m = 0; m < 3; m++) {
            double s_tot[9], s_r0[9], s_r1[9];
            ts_pm4_ib_t ib0, ib1;
            for (int it = 0; it < 9; it++) {
                sem[0] = 0; sem[1] = 0;
                ts64[0] = ts64[1] = ts64[2] = ts64[3] = 0;
                if (m == 0) {
                    ts_pm4_reset(&ib0, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
                    ts_pm4_acquire_mem(&ib0, TS_GCR_ALL_INV);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_w].gpu_va, ka_va + 0x000ULL, 16u, 1024u, 32u);
                    emit_ts_top(&ib0, ts_va + 0ULL);
                    emit_acquire_range(&ib0, 0ULL, 0ULL, GCR_GL2_WB | GCR_GL2_INV);
                    emit_ts_top(&ib0, ts_va + 8ULL);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_a].gpu_va, ka_va + 0x100ULL, 16u, 2048u, 32u);
                    emit_ts_top(&ib0, ts_va + 16ULL);
                    ts_pm4_pad(&ib0, align);
                    (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib0.pos, 0u);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                    s_r1[it]  = (double)(ts64[1] - ts64[0]) / rt_mhz;
                    s_r0[it]  = (double)(ts64[2] - ts64[1]) / rt_mhz;
                    s_tot[it] = (double)(ts64[2] - ts64[0]) / rt_mhz;
                } else {
                    uint32_t gcr = (m == 1) ? GCR_GL2_WB : (GCR_GL2_WB | GCR_GL2_INV);
                    /* Ring 1: wait for sem[0]>=1 -> run GL2 flush -> signal sem[1]=1 */
                    ts_pm4_reset(&ib1, g.bos[ib1_bo].cpu_ptr, g.bos[ib1_bo].size);
                    emit_wait_mem_ge(&ib1, sem_va + 0ULL, 1u);
                    emit_ts_top(&ib1, ts_va + 24ULL);
                    emit_acquire_range(&ib1, 0ULL, 0ULL, gcr);
                    emit_ts_top(&ib1, ts_va + 32ULL);
                    ts_pm4_write_data32(&ib1, sem_va + 4ULL, 1u);
                    ts_pm4_pad(&ib1, align);

                    /* Ring 0: Produce(2MB) -> signal sem[0]=1 -> ALU -> wait sem[1]>=1 */
                    ts_pm4_reset(&ib0, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
                    ts_pm4_acquire_mem(&ib0, TS_GCR_ALL_INV);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_w].gpu_va, ka_va + 0x000ULL, 16u, 1024u, 32u);
                    emit_ts_top(&ib0, ts_va + 0ULL);
                    ts_pm4_write_data32(&ib0, sem_va + 0ULL, 1u);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_a].gpu_va, ka_va + 0x100ULL, 16u, 2048u, 32u);
                    emit_ts_top(&ib0, ts_va + 8ULL);
                    emit_wait_mem_ge(&ib0, sem_va + 4ULL, 1u);
                    emit_ts_top(&ib0, ts_va + 16ULL);
                    ts_pm4_pad(&ib0, align);

                    uint64_t seq0 = 0, seq1 = 0;
                    /* Submit Ring 1 first so it's already parked on sem[0] when Ring 0 finishes Produce! */
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 1u, ib1_bo, 0ULL, ib1.pos, 0u, &seq1);
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, 0ULL, ib0.pos, 0u, &seq0);
                    (void)ts_igpu_wait_cs_seq(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, seq0, 3000u);
                    (void)ts_igpu_wait_cs_seq(&g, TS_AMDGPU_HW_IP_COMPUTE, 1u, seq1, 3000u);

                    s_r0[it]  = (double)(ts64[1] - ts64[0]) / rt_mhz; /* R0 ALU time */
                    s_r1[it]  = (double)(ts64[4] - ts64[3]) / rt_mhz; /* R1 flush time */
                    s_tot[it] = (double)(ts64[2] - ts64[0]) / rt_mhz; /* total post-produce wall time */
                }
            }
            qsort(s_tot, 9, sizeof(double), cmp_dbl);
            qsort(s_r0,  9, sizeof(double), cmp_dbl);
            qsort(s_r1,  9, sizeof(double), cmp_dbl);
            if (m == 0) t_ser = s_tot[4];
            printf("  %s: tot=%6.2f us (R0_ALU=%6.2f, R1_flush=%5.2f) [%+5.1f%%, saved %5.1f us]\n",
                   plnames[m], s_tot[4], s_r0[4], s_r1[4],
                   (s_tot[4] / t_ser - 1.0) * 100.0, t_ser - s_tot[4]);
        }
    }

    printf("\n=== SECTION 4B: 8-FRAME DOUBLE-BUFFERED PIPELINE (RING 0 WORK || RING 1 ASYNC FLUSH) ===\n");
    {
        /* 8 frames of: Produce(512 KiB dirty) + ALU(2048w x 32 iters ~80us) + Flush(512 KiB to host)
         * Compare:
         *   0: Serial 1-Ring (Produce -> ALL GL2_WB_INV -> ALU) x 8
         *   1: Serial 1-Ring (Produce -> RANGE GL2_WB_INV -> ALU) x 8
         *   2: Parallel 2-Ring (Ring 0: Produce(f) -> signal R1 -> ALU(f); Ring 1: RANGE GL2_WB_INV(f) in parallel!)
         *   3: Parallel 2-Ring (Ring 0: Produce(f) -> signal R1 -> ALU(f); Ring 1: ALL GL2_WB(f) in parallel!)
         */
        ((uint32_t *)(ka_base + 0x100))[2] = 32u; /* ~80 us ALU per frame so flush (~15-30 us) is ~20-35% of frame! */
        const char *fnames[4] = {
            "Serial   1-Ring (ALL   GL2_WB_INV each frame)",
            "Serial   1-Ring (RANGE GL2_WB_INV each frame)",
            "Parallel 2-Ring (R1 RANGE GL2_WB_INV || R0 ALU)",
            "Parallel 2-Ring (R1 ALL   GL2_WB     || R0 ALU)"
        };
        double t_base = 0.0;
        for (int m = 0; m < 4; m++) {
            double s_tot[9];
            ts_pm4_ib_t ib0, ib1;
            for (int it = 0; it < 9; it++) {
                sem[0] = 0; sem[1] = 0;
                if (m <= 1) {
                    ts_pm4_reset(&ib0, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
                    ts_pm4_acquire_mem(&ib0, TS_GCR_ALL_INV);
                    emit_ts_top(&ib0, ts_va + 0ULL);
                    for (uint32_t f = 0; f < 8u; f++) {
                        uint64_t bva = (f & 1u) ? g.bos[buf_b].gpu_va : g.bos[buf_a].gpu_va;
                        uint64_t kva = (f & 1u) ? (ka_va + 0x080ULL) : (ka_va + 0x000ULL);
                        ts_pm4_dispatch_w32(&ib0, g.bos[code_w].gpu_va, kva, 16u, 256u, 32u); /* 512 KiB */
                        if (m == 0)
                            emit_acquire_range(&ib0, 0ULL, 0ULL, GCR_GL2_WB | GCR_GL2_INV);
                        else
                            emit_acquire_range(&ib0, bva, 512u * 1024ULL, GCR_GL2_WB | GCR_GL2_INV | GCR_GL2_RANGE(2));
                        ts_pm4_dispatch_w32(&ib0, g.bos[code_a].gpu_va, ka_va + 0x100ULL, 16u, 2048u, 32u);
                    }
                    emit_ts_top(&ib0, ts_va + 8ULL);
                    ts_pm4_pad(&ib0, align);
                    (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib0.pos, 0u);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                    s_tot[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
                } else {
                    ts_pm4_reset(&ib1, g.bos[ib1_bo].cpu_ptr, g.bos[ib1_bo].size);
                    for (uint32_t f = 1u; f <= 8u; f++) {
                        uint64_t bva = ((f - 1u) & 1u) ? g.bos[buf_b].gpu_va : g.bos[buf_a].gpu_va;
                        emit_wait_mem_ge(&ib1, sem_va + 0ULL, f);
                        if (m == 2)
                            emit_acquire_range(&ib1, bva, 512u * 1024ULL, GCR_GL2_WB | GCR_GL2_INV | GCR_GL2_RANGE(2));
                        else
                            emit_acquire_range(&ib1, 0ULL, 0ULL, GCR_GL2_WB);
                        ts_pm4_write_data32(&ib1, sem_va + 4ULL, f);
                    }
                    ts_pm4_pad(&ib1, align);

                    ts_pm4_reset(&ib0, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
                    ts_pm4_acquire_mem(&ib0, TS_GCR_ALL_INV);
                    emit_ts_top(&ib0, ts_va + 0ULL);
                    for (uint32_t f = 1u; f <= 8u; f++) {
                        uint64_t kva = ((f - 1u) & 1u) ? (ka_va + 0x080ULL) : (ka_va + 0x000ULL);
                        /* Wait for R1 to finish flushing this same ping-pong buffer 2 frames ago */
                        if (f >= 3u)
                            emit_wait_mem_ge(&ib0, sem_va + 4ULL, f - 2u);
                        ts_pm4_dispatch_w32(&ib0, g.bos[code_w].gpu_va, kva, 16u, 256u, 32u); /* 512 KiB */
                        ts_pm4_write_data32(&ib0, sem_va + 0ULL, f); /* kick R1 flush! */
                        ts_pm4_dispatch_w32(&ib0, g.bos[code_a].gpu_va, ka_va + 0x100ULL, 16u, 2048u, 32u);
                    }
                    emit_wait_mem_ge(&ib0, sem_va + 4ULL, 8u);
                    emit_ts_top(&ib0, ts_va + 8ULL);
                    ts_pm4_pad(&ib0, align);

                    uint64_t seq0 = 0, seq1 = 0;
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 1u, ib1_bo, 0ULL, ib1.pos, 0u, &seq1);
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, 0ULL, ib0.pos, 0u, &seq0);
                    (void)ts_igpu_wait_cs_seq(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, seq0, 3000u);
                    (void)ts_igpu_wait_cs_seq(&g, TS_AMDGPU_HW_IP_COMPUTE, 1u, seq1, 3000u);
                    s_tot[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
                }
            }
            qsort(s_tot, 9, sizeof(double), cmp_dbl);
            if (m == 0) t_base = s_tot[4];
            printf("  %-47s: %7.2f us (%4.2fx, saved %5.1f us)\n",
                   fnames[m], s_tot[4], t_base / s_tot[4], t_base - s_tot[4]);
        }
    }

    printf("\n=== SECTION 4C: RING 1 FLUSH(Buf B 256 KiB) || RING 0 GL2-HOT WORK(Buf A 1.5 MiB x 4) ===\n");
    {
        /* Ring 0 warms Buf A (1.5 MiB) + dirties Buf B (256 KiB), then runs 4x GL2-hot reads on Buf A
         * while Ring 1 concurrently flushes Buf B using RANGE vs ALL! */
        const char *cnames[3] = {
            "Serial   1-Ring: ALL   GL2_WB_INV(B) -> 4x Read(A)",
            "Parallel 2-Ring: R1 ALL   GL2_WB_INV || R0 4x Rd(A)",
            "Parallel 2-Ring: R1 RANGE GL2_WB_INV || R0 4x Rd(A)"
        };
        double t_ser = 0.0;
        for (int m = 0; m < 3; m++) {
            double s_tot[9];
            ts_pm4_ib_t ib0, ib1;
            for (int it = 0; it < 9; it++) {
                sem[0] = 0; sem[1] = 0;
                if (m == 0) {
                    ts_pm4_reset(&ib0, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
                    ts_pm4_acquire_mem(&ib0, TS_GCR_ALL_INV);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_w].gpu_va, ka_va + 0x080ULL, 16u, 128u, 32u);
                    emit_ts_top(&ib0, ts_va + 0ULL);
                    emit_acquire_range(&ib0, 0ULL, 0ULL, GCR_GL2_WB | GCR_GL2_INV);
                    for (int k = 0; k < 4; k++)
                        ts_pm4_dispatch_w32(&ib0, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
                    emit_ts_top(&ib0, ts_va + 8ULL);
                    ts_pm4_pad(&ib0, align);
                    (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, ib0.pos, 0u);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                    s_tot[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
                } else {
                    ts_pm4_reset(&ib1, g.bos[ib1_bo].cpu_ptr, g.bos[ib1_bo].size);
                    emit_wait_mem_ge(&ib1, sem_va + 0ULL, 1u);
                    if (m == 1)
                        emit_acquire_range(&ib1, 0ULL, 0ULL, GCR_GL2_WB | GCR_GL2_INV);
                    else
                        emit_acquire_range(&ib1, g.bos[buf_b].gpu_va, 256u * 1024ULL,
                                           GCR_GL2_WB | GCR_GL2_INV | GCR_GL2_RANGE(2));
                    ts_pm4_write_data32(&ib1, sem_va + 4ULL, 1u);
                    ts_pm4_pad(&ib1, align);

                    ts_pm4_reset(&ib0, g.bos[ib0_bo].cpu_ptr, g.bos[ib0_bo].size);
                    ts_pm4_acquire_mem(&ib0, TS_GCR_ALL_INV);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
                    ts_pm4_dispatch_w32(&ib0, g.bos[code_w].gpu_va, ka_va + 0x080ULL, 16u, 128u, 32u);
                    emit_ts_top(&ib0, ts_va + 0ULL);
                    ts_pm4_write_data32(&ib0, sem_va + 0ULL, 1u);
                    for (int k = 0; k < 4; k++)
                        ts_pm4_dispatch_w32(&ib0, g.bos[code_r].gpu_va, ka_va + 0x040ULL, 24u, 768u, 32u);
                    emit_wait_mem_ge(&ib0, sem_va + 4ULL, 1u);
                    emit_ts_top(&ib0, ts_va + 8ULL);
                    ts_pm4_pad(&ib0, align);

                    uint64_t seq0 = 0, seq1 = 0;
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 1u, ib1_bo, 0ULL, ib1.pos, 0u, &seq1);
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib0_bo, 0ULL, ib0.pos, 0u, &seq0);
                    (void)ts_igpu_wait_cs_seq(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, seq0, 3000u);
                    (void)ts_igpu_wait_cs_seq(&g, TS_AMDGPU_HW_IP_COMPUTE, 1u, seq1, 3000u);
                    s_tot[it] = (double)(ts64[1] - ts64[0]) / rt_mhz;
                }
            }
            qsort(s_tot, 9, sizeof(double), cmp_dbl);
            if (m == 0) t_ser = s_tot[4];
            printf("  %-51s: %7.2f us (%4.2fx, saved %5.1f us)\n",
                   cnames[m], s_tot[4], t_ser / s_tot[4], t_ser - s_tot[4]);
        }
    }

    ts_igpu_close(&g);
    return 0;
}
