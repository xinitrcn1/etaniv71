/*
 * igpu_ib_sg.c — GFX1103 IB-Packet Cached Data & Scatter/Gather Acceleration Suite
 *
 * Experiments with Command Processor (MEC / GFX ME / PFP) PM4 IB packets reading
 * cached GL2 data to accelerate scatter/gather without (or ahead of) compute shaders:
 *   1. PKT3_DMA_DATA (0x50): SRC/DST_MEM vs SRC/DST_USING_L2, LRU/STREAM/NOA/BYPASS,
 *      CP_SYNC=1 vs pipelined CP_SYNC=0, Compute (MEC) vs GFX (ME) rings, L2-warm vs cold
 *   2. PKT3_COPY_DATA (0x40): TC_L2 vs MEM, 32b/64b, WR_CONFIRM=0/1, MEC vs GFX ME/PFP
 *      + PKT3_WRITE_DATA (GL2 vs MEM) + PKT3_INDIRECT_BUFFER cache policy
 *   3. Full Scatter/Gather Crossover Matrix (B = 4B..4096B, N = 1..256):
 *      Naive DMA vs Cached Pipelined DMA (MEC & GFX) vs COPY_DATA(TC_L2) vs RDNA 3 Shader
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

/* Kernargs for RDNA 3 gather shader (64 bytes):
 *   +0x00: src_va (base of 2 MiB source buffer)
 *   +0x08: dst_va (contiguous destination buffer)
 *   +0x10: idx_va (array of uint32_t byte offsets into src_va, length N)
 *   +0x18: count (N)
 *   +0x1C: elem_dwords (B / 4)
 */
typedef struct sg_kernargs {
    uint64_t src_va;
    uint64_t dst_va;
    uint64_t idx_va;
    uint32_t count;
    uint32_t elem_dwords;
    uint64_t pad[4];
} sg_kernargs_t;

/*
 * Emit RDNA 3 wave32 gather shader:
 *   - One thread per (element * chunk) when B >= 16 (using global_load_b128 / 4 dwords per thread)
 *     OR one thread per element (for B = 4, 8, 16) OR 1 thread per dword (for B >= 16: each
 *     workitem copies 1 dword or 4 dwords so even N=1, B=4096 uses 256 threads!).
 *
 * Specifically:
 *   Mode 0 (32-bit per thread): total_work = N * elem_dwords;
 *     For elem_dwords == 1: elem_id = gid, dw_in_elem = 0
 *     For elem_dwords == 2: elem_id = gid >> 1, dw_in_elem = gid & 1
 *     For general power-of-2 elem_dwords = (1 << log2_dw):
 *       if (B >= 16) use 128-bit (4 dwords = 16 bytes) per thread!
 *         chunks_per_elem = elem_dwords >> 2 = (1 << log2_q)
 *         elem_id = gid >> log2_q, chunk_in_elem = gid & (chunks_per_elem - 1)
 *         byte_off_in_elem = chunk_in_elem << 4
 *         src_off = idx[elem_id] + byte_off_in_elem
 *         dst_off = (elem_id << (log2_q + 4)) + byte_off_in_elem = gid << 4
 *         global_load_b128 v[4:7], v_src_off, s_src_base
 *         global_store_b128 v_dst_off, v[4:7], s_dst_base
 *
 * That gives optimal coalescing AND full wave parallelism for BOTH large N small B
 * AND small N large B!
 */
static int emit_gather_shader_b32(uint32_t *code, int max_dw, uint32_t log2_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    uint32_t mask = (1u << log2_dw) - 1u;

    /* Load kernargs: s[4:5]=src, s[6:7]=dst, s[8:9]=idx, s[10:11]=(total_threads, unused) */
    ts_r3_smem(&b, 1u, 4u,  0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u, 6u,  0u, 0x08u, 0u, 0u);
    ts_r3_smem(&b, 1u, 8u,  0u, 0x10u, 0u, 0u);
    ts_r3_smem(&b, 1u, 10u, 0u, 0x18u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u); /* wait lgkmcnt 0 */

    /* gid = s2 * 32 + v0 -> v1 */
    ts_r3_sop2(&b, 8u, 12u, 2u, TS_R3_IMM0 + 5u);       /* s12 = wgid_x << 5 */
    ts_r3_vop2(&b, 37u, 1u, 12u, 0u);                   /* v1 = s12 + v0 (gid) */

    /* Active lane mask: exec_lo = (v1 < s10) */
    ts_r3_vop1(&b, 1u, 2u, 10u);                        /* v2 = total_threads */
    ts_r3_vopc(&b, 73u, 256u + 1u, 2u);                 /* v_cmp_lt_u32 vcc_lo, v1, v2 */
    ts_r3_sop2(&b, 22u, EXEC_LO, EXEC_LO, VCC_LO);      /* s_and_b32 exec_lo, exec_lo, vcc_lo */

    /* elem_id = gid >> log2_dw -> v3; dw_off = (gid & mask) << 2 -> v4 */
    if (log2_dw == 0u) {
        ts_r3_vop1(&b, 1u, 3u, 256u + 1u);              /* v3 = gid */
        ts_r3_vop1(&b, 1u, 4u, TS_R3_IMM0);             /* v4 = 0 */
    } else {
        /* v_lshrrev_b32 (VOP2 op 25) */
        ts_r3_vop2(&b, 25u, 3u, TS_R3_IMM0 + log2_dw, 1u);
        ts_r3_sop1_lit(&b, 0u, 13u, mask);
        ts_r3_vop2(&b, 27u, 4u, 13u, 1u);               /* v4 = gid & mask */
        ts_r3_vop2(&b, 24u, 4u, TS_R3_IMM0 + 2u, 4u);   /* v4 <<= 2 */
    }

    /* idx_byte_off = v3 << 2 -> v5 */
    ts_r3_vop2(&b, 24u, 5u, TS_R3_IMM0 + 2u, 3u);
    /* v6 = idx[elem_id] (byte offset in src) */
    ts_r3_global(&b, 20u, 6u, 5u, 0u, 8u, 0, 0u, 0u, 0u);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u); /* wait vmcnt 0 */

    /* src_off = v6 + v4 -> v6; dst_off = gid << 2 -> v7 */
    ts_r3_vop2(&b, 37u, 6u, 256u + 6u, 4u);
    ts_r3_vop2(&b, 24u, 7u, TS_R3_IMM0 + 2u, 1u);

    /* Load 32b from src, store 32b to dst */
    ts_r3_global(&b, 20u, 8u, 6u, 0u, 4u, 0, 0u, 0u, 0u);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u); /* wait vmcnt 0 */
    ts_r3_global(&b, 26u, 0u, 7u, 8u, 6u, 0, 0u, 0u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u); /* wait vscnt 0 */
    (void)ts_r3_sopp(&b, 48u, 0);        /* s_endpgm */
    return b.pos;
}

static int emit_gather_shader_b128(uint32_t *code, int max_dw, uint32_t log2_q)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    uint32_t mask = (1u << log2_q) - 1u;

    /* Load kernargs */
    ts_r3_smem(&b, 1u, 4u,  0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u, 6u,  0u, 0x08u, 0u, 0u);
    ts_r3_smem(&b, 1u, 8u,  0u, 0x10u, 0u, 0u);
    ts_r3_smem(&b, 1u, 10u, 0u, 0x18u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* gid = s2 * 32 + v0 -> v1 */
    ts_r3_sop2(&b, 8u, 12u, 2u, TS_R3_IMM0 + 5u);
    ts_r3_vop2(&b, 37u, 1u, 12u, 0u);

    /* exec_lo &= (gid < total_threads) */
    ts_r3_vop1(&b, 1u, 2u, 10u);
    ts_r3_vopc(&b, 73u, 256u + 1u, 2u);
    ts_r3_sop2(&b, 22u, EXEC_LO, EXEC_LO, VCC_LO);

    if (log2_q == 0u) {
        ts_r3_vop1(&b, 1u, 3u, 256u + 1u);
        ts_r3_vop1(&b, 1u, 4u, TS_R3_IMM0);
    } else {
        ts_r3_vop2(&b, 25u, 3u, TS_R3_IMM0 + log2_q, 1u); /* elem_id = gid >> log2_q */
        ts_r3_sop1_lit(&b, 0u, 13u, mask);
        ts_r3_vop2(&b, 27u, 4u, 13u, 1u);                 /* chunk = gid & mask */
        ts_r3_vop2(&b, 24u, 4u, TS_R3_IMM0 + 4u, 4u);     /* byte_off = chunk << 4 */
    }

    ts_r3_vop2(&b, 24u, 5u, TS_R3_IMM0 + 2u, 3u);         /* idx_off = elem_id << 2 */
    ts_r3_global(&b, 20u, 6u, 5u, 0u, 8u, 0, 0u, 0u, 0u); /* v6 = idx[elem_id] */
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);

    ts_r3_vop2(&b, 37u, 6u, 256u + 6u, 4u);               /* src_off = idx + byte_off */
    ts_r3_vop2(&b, 24u, 7u, TS_R3_IMM0 + 4u, 1u);         /* dst_off = gid << 4 */

    /* global_load_b128 v[8:11], v6, s[4:5] */
    ts_r3_global(&b, 23u, 8u, 6u, 0u, 4u, 0, 0u, 0u, 0u);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    /* global_store_b128 v7, v[8:11], s[6:7] */
    ts_r3_global(&b, 29u, 0u, 7u, 8u, 6u, 0, 0u, 0u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

static uint32_t u32_log2(uint32_t x)
{
    uint32_t r = 0;
    while (x > 1u) { x >>= 1; r++; }
    return r;
}

static int cmp_dbl(const void *a, const void *b)
{
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) - (va < vb);
}

/* Generate deterministic scattered byte offsets (4 KiB aligned / spaced across 1.5 MiB) */
static void make_scatter_offsets(uint32_t *offs, int n, uint32_t max_bytes, uint32_t elem_bytes)
{
    uint32_t slots = (max_bytes / 4096u);
    uint32_t x = 0x13579BDFu;
    int i;
    for (i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        uint32_t page = x % slots;
        uint32_t sub  = (elem_bytes < 4096u) ? (((x >> 16) * 64u) % (4096u - elem_bytes + 1u)) : 0u;
        sub &= ~3u;
        if (elem_bytes >= 8u) sub &= ~7u;
        offs[i] = page * 4096u + sub;
    }
}

/* Verify gathered output matches src[offs[i]] */
static int verify_gather(const uint32_t *src, const uint32_t *dst,
                         const uint32_t *offs, int n, uint32_t elem_bytes)
{
    uint32_t dw = elem_bytes / 4u;
    int i, mismatches = 0;
    for (i = 0; i < n; i++) {
        const uint32_t *sp = src + (offs[i] / 4u);
        const uint32_t *dp = dst + ((size_t)i * dw);
        for (uint32_t j = 0; j < dw; j++) {
            if (dp[j] != sp[j]) {
                mismatches++;
                if (mismatches <= 2) {
                    fprintf(stderr, "    MISMATCH elem=%d dw=%u: got=0x%08x exp=0x%08x\n",
                            i, j, dp[j], sp[j]);
                }
            }
        }
    }
    return mismatches;
}

/* Helper to emit an L2 warmer (copying the scattered elements into a scratch area using L2) */
static void emit_l2_warmup(ts_pm4_ib_t *ib, int gfx_ring,
                           uint64_t src_va, uint64_t scratch_va,
                           const uint32_t *offs, int n, uint32_t elem_bytes)
{
    int i;
    for (i = 0; i < n; i++) {
        ts_pm4_dma_copy_ex(ib, gfx_ring,
                           scratch_va + (uint64_t)i * elem_bytes,
                           src_va + offs[i], elem_bytes,
                           (i == n - 1) ? 1 : 0,
                           TS_DMA_SRC_L2, TS_DMA_DST_L2,
                           TS_DMA_CP_LRU, TS_DMA_CP_LRU, 0u);
    }
}

/* Run a single IB measurement returning median GPU EOP us across ITERS */
static double run_timed_dma(ts_igpu_t *g, int ib_bo, int ts_bo,
                            uint32_t ip_type,
                            uint64_t src_va, uint64_t dst_va, uint64_t scratch_va,
                            const uint32_t *src_cpu, uint32_t *dst_cpu,
                            const uint32_t *offs, int n, uint32_t elem_bytes,
                            int warm_l2, int cp_sync_all,
                            uint32_t src_sel, uint32_t dst_sel,
                            uint32_t src_cp, uint32_t dst_cp,
                            int *out_mismatches)
{
    enum { ITERS = 15 };
    double samples[ITERS];
    int gfx_ring = (ip_type == TS_AMDGPU_HW_IP_GFX);
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    ts_pm4_ib_t ib;
    int it, i;

    memset(dst_cpu, 0xAA, (size_t)n * elem_bytes);

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    if (warm_l2) {
        emit_l2_warmup(&ib, gfx_ring, src_va, scratch_va, offs, n, elem_bytes);
    } else {
        /* Evict GL2 completely so source reads miss to DRAM */
        ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    }
    ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 0ULL);
    for (i = 0; i < n; i++) {
        int sync_now = cp_sync_all ? 1 : ((i == n - 1) ? 1 : 0);
        ts_pm4_dma_copy_ex(&ib, gfx_ring,
                           dst_va + (uint64_t)i * elem_bytes,
                           src_va + offs[i], elem_bytes,
                           sync_now, src_sel, dst_sel, src_cp, dst_cp, 0u);
    }
    ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 8ULL);
    /* Flush GL2 so CPU can verify dst_cpu */
    ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    ts_pm4_pad(&ib, align);

    for (it = 0; it < ITERS; it++) {
        ts[0] = 0; ts[1] = 0;
        if (ts_igpu_submit(g, ip_type, 0u, ib_bo, ib.pos, 0u) != 0)
            return -1.0;
        if (ts_igpu_wait_cs(g, ip_type, 0u, 3000u) != 0)
            return -1.0;
        samples[it] = (double)(ts[1] - ts[0]) / rt_mhz;
    }

    if (out_mismatches)
        *out_mismatches = verify_gather(src_cpu, dst_cpu, offs, n, elem_bytes);

    qsort(samples, ITERS, sizeof(double), cmp_dbl);
    return samples[ITERS / 2];
}

static double run_timed_copy_data(ts_igpu_t *g, int ib_bo, int ts_bo,
                                  uint32_t ip_type,
                                  uint64_t src_va, uint64_t dst_va, uint64_t scratch_va,
                                  const uint32_t *src_cpu, uint32_t *dst_cpu,
                                  const uint32_t *offs, int n, uint32_t elem_bytes,
                                  int warm_l2, uint32_t src_sel, uint32_t dst_sel,
                                  int wr_confirm_all, uint32_t src_cp, uint32_t dst_cp,
                                  int pfp, int pfp_sync, int *out_mismatches)
{
    enum { ITERS = 15 };
    double samples[ITERS];
    int gfx_ring = (ip_type == TS_AMDGPU_HW_IP_GFX);
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    ts_pm4_ib_t ib;
    int it, i;
    int use64 = (elem_bytes >= 8u);
    uint32_t step = use64 ? 8u : 4u;
    uint32_t chunks = elem_bytes / step;

    memset(dst_cpu, 0xBB, (size_t)n * elem_bytes);

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    if (warm_l2) {
        emit_l2_warmup(&ib, gfx_ring, src_va, scratch_va, offs, n, elem_bytes);
    } else {
        ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    }
    ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 0ULL);
    if (gfx_ring && pfp && pfp_sync)
        ts_pm4_pfp_sync_me(&ib); /* force PFP to wait for ME ts0 before starting copies */
    for (i = 0; i < n; i++) {
        for (uint32_t c = 0; c < chunks; c++) {
            int last = (i == n - 1 && c == chunks - 1);
            int wrc = wr_confirm_all ? 1 : (last ? 1 : 0);
            ts_pm4_copy_data(&ib, gfx_ring, src_sel, dst_sel,
                             src_va + offs[i] + (uint64_t)c * step,
                             dst_va + (uint64_t)i * elem_bytes + (uint64_t)c * step,
                             use64, wrc, src_cp, dst_cp, pfp);
        }
    }
    ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 8ULL);
    ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    ts_pm4_pad(&ib, align);

    for (it = 0; it < ITERS; it++) {
        ts[0] = 0; ts[1] = 0;
        if (ts_igpu_submit(g, ip_type, 0u, ib_bo, ib.pos, 0u) != 0)
            return -1.0;
        if (ts_igpu_wait_cs(g, ip_type, 0u, 3000u) != 0)
            return -1.0;
        samples[it] = (double)(ts[1] - ts[0]) / rt_mhz;
    }

    if (out_mismatches)
        *out_mismatches = verify_gather(src_cpu, dst_cpu, offs, n, elem_bytes);

    qsort(samples, ITERS, sizeof(double), cmp_dbl);
    return samples[ITERS / 2];
}

static double run_timed_shader_gather(ts_igpu_t *g, int ib_bo, int ts_bo,
                                      int code_bo, int karg_bo, int idx_bo,
                                      uint64_t src_va, uint64_t dst_va, uint64_t scratch_va,
                                      const uint32_t *src_cpu, uint32_t *dst_cpu,
                                      const uint32_t *offs, int n, uint32_t elem_bytes,
                                      int warm_l2, int *out_mismatches)
{
    enum { ITERS = 15 };
    double samples[ITERS];
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    uint32_t *code = (uint32_t *)g->bos[code_bo].cpu_ptr;
    sg_kernargs_t *ka = (sg_kernargs_t *)g->bos[karg_bo].cpu_ptr;
    uint32_t *idx_cpu = (uint32_t *)g->bos[idx_bo].cpu_ptr;
    uint32_t total_threads, wgs;
    ts_pm4_ib_t ib;
    int it;

    memcpy(idx_cpu, offs, (size_t)n * sizeof(uint32_t));
    memset(dst_cpu, 0xCC, (size_t)n * elem_bytes);

    if (elem_bytes >= 16u) {
        uint32_t q_per_elem = elem_bytes / 16u;
        (void)emit_gather_shader_b128(code, 1024, u32_log2(q_per_elem));
        total_threads = (uint32_t)n * q_per_elem;
    } else {
        uint32_t dw_per_elem = elem_bytes / 4u;
        (void)emit_gather_shader_b32(code, 1024, u32_log2(dw_per_elem));
        total_threads = (uint32_t)n * dw_per_elem;
    }
    wgs = (total_threads + 31u) / 32u;

    ka->src_va      = src_va;
    ka->dst_va      = dst_va;
    ka->idx_va      = g->bos[idx_bo].gpu_va;
    ka->count       = total_threads;
    ka->elem_dwords = elem_bytes / 4u;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    /* Invalidate I$/L0/L1 for freshly emitted shader code */
    ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
    if (warm_l2) {
        emit_l2_warmup(&ib, 0, src_va, scratch_va, offs, n, elem_bytes);
        /* Also warm index buffer into L2 */
        ts_pm4_dma_copy_ex(&ib, 0, scratch_va, g->bos[idx_bo].gpu_va, (uint32_t)n * 4u,
                           1, TS_DMA_SRC_L2, TS_DMA_DST_L2, TS_DMA_CP_LRU, TS_DMA_CP_LRU, 0u);
    } else {
        ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    }
    ts_pm4_release_ts_ex(&ib, 0, ts_va + 0ULL);
    ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, g->bos[karg_bo].gpu_va, 16u, wgs, 32u);
    ts_pm4_release_ts_ex(&ib, 0, ts_va + 8ULL);
    ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    ts_pm4_pad(&ib, align);

    for (it = 0; it < ITERS; it++) {
        ts[0] = 0; ts[1] = 0;
        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0)
            return -1.0;
        if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u) != 0)
            return -1.0;
        samples[it] = (double)(ts[1] - ts[0]) / rt_mhz;
    }

    if (out_mismatches)
        *out_mismatches = verify_gather(src_cpu, dst_cpu, offs, n, elem_bytes);

    qsort(samples, ITERS, sizeof(double), cmp_dbl);
    return samples[ITERS / 2];
}

static void bench_write_and_ib_cache_policy(ts_igpu_t *g, int ib_bo, int sub_ib_bo, int ts_bo, int dst_bo)
{
    enum { N = 64, ITERS = 15 };
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    uint64_t dst_va = g->bos[dst_bo].gpu_va;
    uint32_t *dst_cpu = (uint32_t *)g->bos[dst_bo].cpu_ptr;
    ts_pm4_ib_t ib, sub;
    double samples[ITERS];

    printf("\n=== SECTION 2B: PKT3_WRITE_DATA (DST_SEL & CACHE POLICY) & PKT3_INDIRECT_BUFFER ===\n");

    /* WRITE_DATA: DST_SEL=5 (MEM) vs DST_SEL=2 (GL2), WR_CONFIRM=0 vs 1, CP=LRU vs STREAM */
    struct { const char *name; uint32_t ip; uint32_t dst_sel; int wrc; uint32_t cp; } wd_cfg[] = {
        { "COMPUTE WRITE_DATA MEM   WRC=1 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 5u, 1, 0u },
        { "COMPUTE WRITE_DATA MEM   WRC=0 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 5u, 0, 0u },
        { "COMPUTE WRITE_DATA GL2   WRC=1 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 2u, 1, 0u },
        { "COMPUTE WRITE_DATA GL2   WRC=0 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 2u, 0, 0u },
        { "COMPUTE WRITE_DATA GL2   WRC=0 STREAM", TS_AMDGPU_HW_IP_COMPUTE, 2u, 0, 1u },
        { "GFX     WRITE_DATA MEM   WRC=1 LRU",    TS_AMDGPU_HW_IP_GFX,     5u, 1, 0u },
        { "GFX     WRITE_DATA GL2   WRC=1 LRU",    TS_AMDGPU_HW_IP_GFX,     2u, 1, 0u },
        { "GFX     WRITE_DATA GL2   WRC=0 LRU",    TS_AMDGPU_HW_IP_GFX,     2u, 0, 0u },
    };

    for (size_t c = 0; c < sizeof(wd_cfg) / sizeof(wd_cfg[0]); c++) {
        int gfx_ring = (wd_cfg[c].ip == TS_AMDGPU_HW_IP_GFX);
        memset(dst_cpu, 0, N * 64u);
        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
        ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 0ULL);
        for (uint32_t i = 0; i < N; i++) {
            int wrc = wd_cfg[c].wrc ? 1 : ((i == N - 1) ? 1 : 0);
            ts_pm4_write_data_ex(&ib, gfx_ring, dst_va + (uint64_t)i * 64ULL,
                                 0xA0000000u + i, wd_cfg[c].dst_sel, wrc, wd_cfg[c].cp);
        }
        ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 8ULL);
        ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
        ts_pm4_pad(&ib, align);

        for (int it = 0; it < ITERS; it++) {
            ts[0] = 0; ts[1] = 0;
            (void)ts_igpu_submit(g, wd_cfg[c].ip, 0u, ib_bo, ib.pos, 0u);
            (void)ts_igpu_wait_cs(g, wd_cfg[c].ip, 0u, 3000u);
            samples[it] = (double)(ts[1] - ts[0]) / rt_mhz;
        }
        int err = 0;
        for (uint32_t i = 0; i < N; i++)
            if (dst_cpu[i * 16u] != 0xA0000000u + i) err++;
        qsort(samples, ITERS, sizeof(double), cmp_dbl);
        printf("  %-40s: %6.2f us (%6.1f ns/pkt)  err=%d\n",
               wd_cfg[c].name, samples[ITERS / 2], samples[ITERS / 2] * 1000.0 / N, err);
    }

    /* PKT3_INDIRECT_BUFFER (CHAIN=0 nested IB2) cache policy test on GFX ring
     * (Note: GFX11 MEC compute rings do not support nested IB2 CHAIN=0; only GFX PFP does!) */
    static const char *cp_names[4] = { "LRU(0)", "STREAM(1)", "NOA(2)", "BYPASS(3)" };
    {
        uint32_t ip = TS_AMDGPU_HW_IP_GFX;
        int gfx_ring = 1;
        ts_pm4_reset(&sub, g->bos[sub_ib_bo].cpu_ptr, 4096u);
        ts_pm4_write_data_ex(&sub, gfx_ring, dst_va, 0xCAFE0002u, 2u, 0, 0u);
        ts_pm4_pad(&sub, align);
        uint32_t sub_dw = sub.pos;

        for (uint32_t cp = 0; cp < 4u; cp++) {
            dst_cpu[0] = 0;
            ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
            ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 0ULL);
            for (int i = 0; i < N; i++)
                ts_pm4_indirect_buffer(&ib, gfx_ring, g->bos[sub_ib_bo].gpu_va, sub_dw, 0, cp);
            ts_pm4_release_ts_ex(&ib, gfx_ring, ts_va + 8ULL);
            ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
            ts_pm4_pad(&ib, align);

            int ok = 1;
            for (int it = 0; it < ITERS; it++) {
                ts[0] = 0; ts[1] = 0;
                if (ts_igpu_submit(g, ip, 0u, ib_bo, ib.pos, 0u) != 0 ||
                    ts_igpu_wait_cs(g, ip, 0u, 2000u) != 0) {
                    ok = 0;
                    break;
                }
                samples[it] = (double)(ts[1] - ts[0]) / rt_mhz;
            }
            if (ok) {
                qsort(samples, ITERS, sizeof(double), cmp_dbl);
                printf("  GFX     PKT3_INDIRECT_BUFFER(64x) %-9s: %6.2f us (%6.1f ns/ib)  val=0x%08x\n",
                       cp_names[cp],
                       samples[ITERS / 2], samples[ITERS / 2] * 1000.0 / N, dst_cpu[0]);
            } else {
                printf("  GFX     PKT3_INDIRECT_BUFFER(64x) %-9s: FAILED\n", cp_names[cp]);
            }
        }
    }
}

int main(void)
{
    ts_igpu_t g;
    uint32_t vm_rw_def = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_ib     = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_uc     = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC;
    uint64_t gtt_av    = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint64_t vram_av   = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_ib_sg") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("=== GFX1103 IB-PACKET CACHED SCATTER/GATHER SUITE ===\n");
    printf("  Device: 0x%04x, CUs=%u, clock=%.3f MHz\n",
           g.dev_info.device_id, g.dev_info.cu_active_number,
           (double)g.dev_info.gpu_counter_freq / 1000.0);

    int ib_bo      = ts_igpu_bo_alloc(&g, 256u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int sub_ib_bo  = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int ts_bo      = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int code_bo    = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int karg_bo    = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_rw_def);
    int idx_bo     = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_rw_def);
    int src_bo     = ts_igpu_bo_alloc(&g, 2u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_rw_def);
    int dst_bo     = ts_igpu_bo_alloc(&g, 2u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_rw_def);
    int scratch_bo = ts_igpu_bo_alloc(&g, 2u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_rw_def);

    if (ib_bo < 0 || sub_ib_bo < 0 || ts_bo < 0 || code_bo < 0 || karg_bo < 0 ||
        idx_bo < 0 || src_bo < 0 || dst_bo < 0 || scratch_bo < 0) {
        fprintf(stderr, "BO allocation failed\n");
        ts_igpu_close(&g);
        return 1;
    }

    /* Populate 2 MiB VRAM source buffer with deterministic unique words */
    uint32_t *src_cpu = (uint32_t *)g.bos[src_bo].cpu_ptr;
    uint32_t *dst_cpu = (uint32_t *)g.bos[dst_bo].cpu_ptr;
    for (uint32_t i = 0; i < (2u * 1024u * 1024u) / 4u; i++)
        src_cpu[i] = 0x5A000000u ^ (i * 2654435761u);

    uint32_t offs[256];

    /* =====================================================================
     * SECTION 1: PKT3_DMA_DATA CACHE & PIPELINING MATRIX (64 x 256B = 16 KiB)
     * ===================================================================== */
    printf("\n=== SECTION 1: PKT3_DMA_DATA CACHE/SYNC/RING MATRIX (64 x 256B SCATTERED GATHER = 16 KiB) ===\n");
    make_scatter_offsets(offs, 64, 1536u * 1024u, 256u);

    struct {
        const char *name;
        uint32_t ip;
        int sync_all;
        uint32_t src_sel, dst_sel;
        uint32_t src_cp, dst_cp;
    } dma_cfgs[] = {
        { "COMPUTE MEM->MEM  SYNC=1 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 1, TS_DMA_SRC_MEM, TS_DMA_DST_MEM, TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "COMPUTE MEM->MEM  SYNC=0 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 0, TS_DMA_SRC_MEM, TS_DMA_DST_MEM, TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "COMPUTE L2 ->L2   SYNC=1 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 1, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "COMPUTE L2 ->L2   SYNC=0 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "COMPUTE L2 ->L2   SYNC=0 STREAM", TS_AMDGPU_HW_IP_COMPUTE, 0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_STREAM, TS_DMA_CP_STREAM },
        { "COMPUTE L2 ->L2   SYNC=0 NOA",    TS_AMDGPU_HW_IP_COMPUTE, 0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_NOA,    TS_DMA_CP_NOA },
        { "COMPUTE L2 ->L2   SYNC=0 BYPASS", TS_AMDGPU_HW_IP_COMPUTE, 0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_BYPASS, TS_DMA_CP_BYPASS },
        { "COMPUTE L2 ->MEM  SYNC=0 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 0, TS_DMA_SRC_L2,  TS_DMA_DST_MEM, TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "COMPUTE MEM->L2   SYNC=0 LRU",    TS_AMDGPU_HW_IP_COMPUTE, 0, TS_DMA_SRC_MEM, TS_DMA_DST_L2,  TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "GFX     MEM->MEM  SYNC=1 LRU",    TS_AMDGPU_HW_IP_GFX,     1, TS_DMA_SRC_MEM, TS_DMA_DST_MEM, TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "GFX     MEM->MEM  SYNC=0 LRU",    TS_AMDGPU_HW_IP_GFX,     0, TS_DMA_SRC_MEM, TS_DMA_DST_MEM, TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "GFX     L2 ->L2   SYNC=1 LRU",    TS_AMDGPU_HW_IP_GFX,     1, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "GFX     L2 ->L2   SYNC=0 LRU",    TS_AMDGPU_HW_IP_GFX,     0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_LRU,    TS_DMA_CP_LRU },
        { "GFX     L2 ->L2   SYNC=0 STREAM", TS_AMDGPU_HW_IP_GFX,     0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_STREAM, TS_DMA_CP_STREAM },
        { "GFX     L2 ->L2   SYNC=0 NOA",    TS_AMDGPU_HW_IP_GFX,     0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_NOA,    TS_DMA_CP_NOA },
        { "GFX     L2 ->L2   SYNC=0 BYPASS", TS_AMDGPU_HW_IP_GFX,     0, TS_DMA_SRC_L2,  TS_DMA_DST_L2,  TS_DMA_CP_BYPASS, TS_DMA_CP_BYPASS },
    };

    printf("  %-34s | %10s %8s | %10s %8s | err\n",
           "Configuration", "L2-Warm us", "GB/s", "DRAM-Cold", "GB/s");
    for (size_t c = 0; c < sizeof(dma_cfgs) / sizeof(dma_cfgs[0]); c++) {
        int e1 = 0, e2 = 0;
        double warm = run_timed_dma(&g, ib_bo, ts_bo, dma_cfgs[c].ip,
                                    g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                    src_cpu, dst_cpu, offs, 64, 256u, 1, dma_cfgs[c].sync_all,
                                    dma_cfgs[c].src_sel, dma_cfgs[c].dst_sel,
                                    dma_cfgs[c].src_cp, dma_cfgs[c].dst_cp, &e1);
        double cold = run_timed_dma(&g, ib_bo, ts_bo, dma_cfgs[c].ip,
                                    g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                    src_cpu, dst_cpu, offs, 64, 256u, 0, dma_cfgs[c].sync_all,
                                    dma_cfgs[c].src_sel, dma_cfgs[c].dst_sel,
                                    dma_cfgs[c].src_cp, dma_cfgs[c].dst_cp, &e2);
        double bw_w = (warm > 0.0) ? (16384.0 / (warm * 1000.0)) : 0.0;
        double bw_c = (cold > 0.0) ? (16384.0 / (cold * 1000.0)) : 0.0;
        printf("  %-34s | %8.2f us %6.2f   | %8.2f us %6.2f   | %d/%d\n",
               dma_cfgs[c].name, warm, bw_w, cold, bw_c, e1, e2);
    }

    /* =====================================================================
     * SECTION 2A: PKT3_COPY_DATA (64 x 8B SCATTERED GATHER = 512 B)
     * ===================================================================== */
    printf("\n=== SECTION 2A: PKT3_COPY_DATA CACHE/SYNC/ENGINE MATRIX (64 x 8B SCATTERED GATHER) ===\n");
    make_scatter_offsets(offs, 64, 1536u * 1024u, 8u);

    struct {
        const char *name;
        uint32_t ip;
        uint32_t src_sel, dst_sel;
        int wrc_all;
        uint32_t src_cp, dst_cp;
        int pfp;
        int pfp_sync;
    } cp_cfgs[] = {
        { "COMPUTE MEM  ->MEM   WRC=1 LRU",         TS_AMDGPU_HW_IP_COMPUTE, TS_COPY_SRC_MEM,   TS_COPY_DST_MEM,   1, 0u, 0u, 0, 0 },
        { "COMPUTE MEM  ->MEM   WRC=0 LRU",         TS_AMDGPU_HW_IP_COMPUTE, TS_COPY_SRC_MEM,   TS_COPY_DST_MEM,   0, 0u, 0u, 0, 0 },
        { "COMPUTE TC_L2->TC_L2 WRC=1 LRU",         TS_AMDGPU_HW_IP_COMPUTE, TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 1, 0u, 0u, 0, 0 },
        { "COMPUTE TC_L2->TC_L2 WRC=0 LRU",         TS_AMDGPU_HW_IP_COMPUTE, TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 0u, 0u, 0, 0 },
        { "COMPUTE TC_L2->TC_L2 WRC=0 STREAM",      TS_AMDGPU_HW_IP_COMPUTE, TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 1u, 1u, 0, 0 },
        { "COMPUTE TC_L2->TC_L2 WRC=0 BYPASS",      TS_AMDGPU_HW_IP_COMPUTE, TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 3u, 3u, 0, 0 },
        { "GFX ME  MEM  ->MEM   WRC=1 LRU",         TS_AMDGPU_HW_IP_GFX,     TS_COPY_SRC_MEM,   TS_COPY_DST_MEM,   1, 0u, 0u, 0, 0 },
        { "GFX ME  TC_L2->TC_L2 WRC=1 LRU",         TS_AMDGPU_HW_IP_GFX,     TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 1, 0u, 0u, 0, 0 },
        { "GFX ME  TC_L2->TC_L2 WRC=0 LRU",         TS_AMDGPU_HW_IP_GFX,     TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 0u, 0u, 0, 0 },
        { "GFX PFP TC_L2->TC_L2 WRC=1 SYNCED",      TS_AMDGPU_HW_IP_GFX,     TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 1, 0u, 0u, 1, 1 },
        { "GFX PFP TC_L2->TC_L2 WRC=0 SYNCED",      TS_AMDGPU_HW_IP_GFX,     TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 0u, 0u, 1, 1 },
        { "GFX PFP TC_L2->TC_L2 WRC=0 OVERLAP",     TS_AMDGPU_HW_IP_GFX,     TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 0u, 0u, 1, 0 },
        { "GFX PFP TC_L2->TC_L2 WRC=0 BYPASS SYNC", TS_AMDGPU_HW_IP_GFX,     TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 3u, 3u, 1, 1 },
    };

    printf("  %-41s | %10s | %10s | err\n", "Configuration", "L2-Warm us", "DRAM-Cold");
    for (size_t c = 0; c < sizeof(cp_cfgs) / sizeof(cp_cfgs[0]); c++) {
        int e1 = 0, e2 = 0;
        double warm = run_timed_copy_data(&g, ib_bo, ts_bo, cp_cfgs[c].ip,
                                          g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                          src_cpu, dst_cpu, offs, 64, 8u, 1,
                                          cp_cfgs[c].src_sel, cp_cfgs[c].dst_sel, cp_cfgs[c].wrc_all,
                                          cp_cfgs[c].src_cp, cp_cfgs[c].dst_cp, cp_cfgs[c].pfp, cp_cfgs[c].pfp_sync, &e1);
        double cold = run_timed_copy_data(&g, ib_bo, ts_bo, cp_cfgs[c].ip,
                                          g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                          src_cpu, dst_cpu, offs, 64, 8u, 0,
                                          cp_cfgs[c].src_sel, cp_cfgs[c].dst_sel, cp_cfgs[c].wrc_all,
                                          cp_cfgs[c].src_cp, cp_cfgs[c].dst_cp, cp_cfgs[c].pfp, cp_cfgs[c].pfp_sync, &e2);
        printf("  %-41s | %8.2f us | %8.2f us | %d/%d\n",
               cp_cfgs[c].name, warm, cold, e1, e2);
    }

    bench_write_and_ib_cache_policy(&g, ib_bo, sub_ib_bo, ts_bo, dst_bo);

    /* =====================================================================
     * SECTION 3: HEAD-TO-HEAD SCATTER/GATHER CROSSOVER MATRIX (IB vs SHADER)
     * ===================================================================== */
    static const uint32_t elem_sizes[] = { 4u, 8u, 16u, 64u, 256u, 1024u, 4096u };
    static const int counts[]          = { 1, 4, 16, 64, 256 };

    for (int warm_mode = 1; warm_mode >= 0; warm_mode--) {
        printf("\n=== SECTION 3%s: SCATTER/GATHER CROSSOVER MATRIX (%s, GPU EOP us) ===\n",
               warm_mode ? "A" : "B", warm_mode ? "L2-WARM CACHED" : "DRAM-COLD");
        printf("  %-10s | %9s | %9s | %9s | %9s | %9s | Winner\n",
               "B x N", "DMA_MEM_S", "DMA_L2_C", "DMA_L2_G", "COPY_L2", "SHADER");
        for (size_t si = 0; si < sizeof(elem_sizes) / sizeof(elem_sizes[0]); si++) {
            uint32_t B = elem_sizes[si];
            for (size_t ni = 0; ni < sizeof(counts) / sizeof(counts[0]); ni++) {
                int N = counts[ni];
                int e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0;
                make_scatter_offsets(offs, N, 1536u * 1024u, B);

                double t_dma_mem = run_timed_dma(&g, ib_bo, ts_bo, TS_AMDGPU_HW_IP_COMPUTE,
                                                 g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                                 src_cpu, dst_cpu, offs, N, B, warm_mode, 1,
                                                 TS_DMA_SRC_MEM, TS_DMA_DST_MEM, TS_DMA_CP_LRU, TS_DMA_CP_LRU, &e0);
                double t_dma_c   = run_timed_dma(&g, ib_bo, ts_bo, TS_AMDGPU_HW_IP_COMPUTE,
                                                 g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                                 src_cpu, dst_cpu, offs, N, B, warm_mode, 0,
                                                 TS_DMA_SRC_L2, TS_DMA_DST_L2, TS_DMA_CP_LRU, TS_DMA_CP_LRU, &e1);
                double t_dma_g   = run_timed_dma(&g, ib_bo, ts_bo, TS_AMDGPU_HW_IP_GFX,
                                                 g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                                 src_cpu, dst_cpu, offs, N, B, warm_mode, 0,
                                                 TS_DMA_SRC_L2, TS_DMA_DST_L2, TS_DMA_CP_LRU, TS_DMA_CP_LRU, &e2);
                double t_copy    = -1.0;
                if (B <= 64u) {
                    t_copy = run_timed_copy_data(&g, ib_bo, ts_bo, TS_AMDGPU_HW_IP_GFX,
                                                 g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                                 src_cpu, dst_cpu, offs, N, B, warm_mode,
                                                 TS_COPY_SRC_TC_L2, TS_COPY_DST_TC_L2, 0, 0u, 0u, 1, 1, &e3);
                }
                double t_shd     = run_timed_shader_gather(&g, ib_bo, ts_bo, code_bo, karg_bo, idx_bo,
                                                           g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, g.bos[scratch_bo].gpu_va,
                                                           src_cpu, dst_cpu, offs, N, B, warm_mode, &e4);

                const char *win = "DMA_L2_G";
                double best = t_dma_g;
                if (t_dma_c > 0.0 && t_dma_c < best) { best = t_dma_c; win = "DMA_L2_C"; }
                if (t_dma_mem > 0.0 && t_dma_mem < best) { best = t_dma_mem; win = "DMA_MEM_S"; }
                if (t_copy > 0.0 && t_copy < best) { best = t_copy; win = "COPY_PFP"; }
                if (t_shd > 0.0 && t_shd < best) { best = t_shd; win = "SHADER"; }

                char tag[16];
                snprintf(tag, sizeof(tag), "%4uB x%3d", B, N);
                if (t_copy > 0.0) {
                    printf("  %-10s | %7.2f   | %7.2f   | %7.2f   | %7.2f   | %7.2f   | %-9s (%.2fx vs shd) err=%d/%d/%d/%d/%d\n",
                           tag, t_dma_mem, t_dma_c, t_dma_g, t_copy, t_shd, win, t_shd / best, e0, e1, e2, e3, e4);
                } else {
                    printf("  %-10s | %7.2f   | %7.2f   | %7.2f   |       -   | %7.2f   | %-9s (%.2fx vs shd) err=%d/%d/%d/-/%d\n",
                           tag, t_dma_mem, t_dma_c, t_dma_g, t_shd, win, t_shd / best, e0, e1, e2, e4);
                }
            }
        }
    }

    ts_igpu_close(&g);
    return 0;
}
