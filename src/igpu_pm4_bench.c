/*
 * igpu_pm4_bench.c — Direct-hardware AMD GFX9/GFX10/GFX11 PM4 packet,
 *                    invalidation (CP_COHER_CNTL / GCR_CNTL), DMA_DATA,
 *                    WAIT_REG_MEM ring-trap doorbell, and noop wave dispatch probe.
 *
 * Zero external libraries; works across GFX9 (Vega wave64), GFX10 (RDNA 2),
 * and GFX11 (RDNA 3) directly over /dev/dri/renderD*.
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

static int cmp_dbl(const void *a, const void *b)
{
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) - (va < vb);
}

static void print_dist(const char *label, double *vals, int n, const char *unit)
{
    double sum = 0.0;
    qsort(vals, (size_t)n, sizeof(double), cmp_dbl);
    for (int i = 0; i < n; i++)
        sum += vals[i];
    printf("  %-40s: min=%7.2f  p50=%7.2f  p90=%7.2f  p99=%7.2f  mean=%7.2f %s\n",
           label, vals[0], vals[n / 2],
           vals[(int)((double)n * 0.90)], vals[(int)((double)n * 0.99)],
           sum / (double)n, unit);
}

static double submit_and_measure_ns(ts_igpu_t *g, int ib_bo, int ts_bo, uint32_t ib_dw)
{
    volatile uint64_t *ts64 = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    ts64[0] = 0ULL;
    ts64[1] = 0ULL;
    ts_mfence();
    if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib_dw,
                       TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC) != 0)
        return -1.0;
    if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u) != 0)
        return -1.0;
    ts_lfence();
    if (ts64[1] < ts64[0] || rt_ghz <= 0.0)
        return -1.0;
    return (double)(ts64[1] - ts64[0]) / rt_ghz;
}

static void bench_pm4_and_inval(ts_igpu_t *g, int ib_bo, int ts_bo, int data_bo)
{
    uint32_t gfx   = g->compute_ip.hw_ip_version_major;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    uint64_t d_va  = g->bos[data_bo].gpu_va;
    ts_pm4_ib_t ib;
    const int N = 256;

    printf("\n=== SECTION 1: PM4 PACKET & CACHE-INVALIDATION COSTS (GC %u.%u, N=%d/IB) ===\n",
           gfx, g->compute_ip.hw_ip_version_minor, N);

    /* Baseline: empty RELEASE_TS -> RELEASE_TS */
    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_release_ts(&ib, ts_va + 0ULL);
    ts_pm4_release_ts(&ib, ts_va + 8ULL);
    ts_pm4_pad(&ib, align);
    double base_ns = submit_and_measure_ns(g, ib_bo, ts_bo, ib.pos);
    printf("  %-44s: %7.1f ns total (EOP bracket baseline)\n", "RELEASE_TS -> RELEASE_TS (0 packets)", base_ns);

    struct { const char *name; int kind; uint32_t gcr; uint64_t range_bytes; } tests[] = {
        { "PKT3_NOP (1 DW)",                         0, 0u,                 0ULL },
        { "PKT3_WRITE_DATA (32-bit, WR_CONFIRM)",    1, 0u,                 0ULL },
        { "PKT3_COPY_DATA (64-bit mem->mem, WR_CFM)",2, 0u,                 0ULL },
        { "PKT3_EVENT_WRITE (CS_PARTIAL_FLUSH)",     3, 0u,                 0ULL },
        { "ACQUIRE_MEM GL0/GL1_INV (L0/L1/K$)",      4, TS_GCR_GL0_GL1_INV, 0ULL },
        { "ACQUIRE_MEM ICACHE_INV (I$+L0/L1)",       4, TS_GCR_ICACHE_INV,  0ULL },
        { "ACQUIRE_MEM GL2_WB (L2 writeback only)",  4, TS_GCR_GL2_WB,      0ULL },
        { "ACQUIRE_MEM GL2_WB_INV (full L2 WB+INV)", 4, TS_GCR_GL2_WB_INV,  0ULL },
        { "ACQUIRE_MEM ALL_INV (I$+K$+L1+L2 WB+INV)",4, TS_GCR_ALL_INV,     0ULL },
        { "ACQUIRE_MEM GL2_WB_INV (range 4 KiB)",    4, TS_GCR_GL2_WB_INV,  4096ULL },
        { "ACQUIRE_MEM GL2_WB_INV (range 64 KiB)",   4, TS_GCR_GL2_WB_INV,  65536ULL },
    };

    for (size_t t = 0; t < sizeof(tests) / sizeof(tests[0]); t++) {
        double samples[5];
        for (int r = 0; r < 5; r++) {
            ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
            ts_pm4_release_ts(&ib, ts_va + 0ULL);
            for (int i = 0; i < N; i++) {
                switch (tests[t].kind) {
                case 0:
                    ts_pm4_emit(&ib, TS_PM4_NOP_1DW);
                    break;
                case 1:
                    ts_pm4_write_data32(&ib, d_va + (uint64_t)(i & 63) * 64ULL, (uint32_t)i);
                    break;
                case 2:
                    ts_pm4_copy_data(&ib, 0, TS_COPY_SRC_MEM, TS_COPY_DST_MEM,
                                     d_va + (uint64_t)(i & 63) * 64ULL,
                                     d_va + 4096ULL + (uint64_t)(i & 63) * 64ULL,
                                     1, 1, 0u, 0u, 0);
                    break;
                case 3:
                    ts_pm4_cs_flush(&ib);
                    break;
                case 4:
                    ts_pm4_acquire_mem_range_gfx(&ib, gfx, d_va, tests[t].range_bytes, tests[t].gcr);
                    break;
                }
            }
            ts_pm4_release_ts(&ib, ts_va + 8ULL);
            ts_pm4_pad(&ib, align);
            double ns = submit_and_measure_ns(g, ib_bo, ts_bo, ib.pos);
            samples[r] = (ns > base_ns) ? ((ns - base_ns) / (double)N) : 0.0;
        }
        qsort(samples, 5, sizeof(double), cmp_dbl);
        printf("  %-44s: med=%7.1f ns/pkt (min=%6.1f, max=%6.1f)\n",
               tests[t].name, samples[2], samples[0], samples[4]);
    }
}

static void bench_dma_data(ts_igpu_t *g, int ib_bo, int ts_bo, int src_bo, int dst_bo, const char *dom_name)
{
    static const uint32_t sizes[] = { 4096u, 65536u, 262144u, 1048576u };
    uint32_t align  = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    uint64_t ts_va  = g->bos[ts_bo].gpu_va;
    uint64_t src_va = g->bos[src_bo].gpu_va;
    uint64_t dst_va = g->bos[dst_bo].gpu_va;
    volatile uint64_t *ts64 = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;

    printf("\n=== SECTION 2 (%s): ZERO-SHADER PKT3_DMA_DATA FILL & COPY BANDWIDTH ===\n", dom_name);
    memset(g->bos[src_bo].cpu_ptr, 0x5A, 1048576u);
    memset(g->bos[dst_bo].cpu_ptr, 0x00, 1048576u);

    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        uint32_t sz = sizes[i];
        double f_us_v[5], c_us_v[5];
        for (int r = 0; r < 5; r++) {
            ts_pm4_ib_t ib;
            ts64[0] = 0; ts64[1] = 0; ts64[2] = 0;
            ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
            ts_pm4_release_ts(&ib, ts_va + 0ULL);
            ts_pm4_dma_fill(&ib, dst_va, 0xAABBCCDDu, sz);
            ts_pm4_release_ts(&ib, ts_va + 8ULL);
            ts_pm4_dma_copy(&ib, dst_va, src_va, sz);
            ts_pm4_release_ts(&ib, ts_va + 16ULL);
            ts_pm4_pad(&ib, align);
            ts_mfence();
            if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos,
                               TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC) == 0 &&
                ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u) == 0) {
                ts_lfence();
                f_us_v[r] = (double)(ts64[1] - ts64[0]) / (rt_ghz * 1000.0);
                c_us_v[r] = (double)(ts64[2] - ts64[1]) / (rt_ghz * 1000.0);
            } else {
                f_us_v[r] = c_us_v[r] = -1.0;
            }
        }
        qsort(f_us_v, 5, sizeof(double), cmp_dbl);
        qsort(c_us_v, 5, sizeof(double), cmp_dbl);
        double f_us = f_us_v[2], c_us = c_us_v[2];
        printf("  PKT3_DMA_DATA %4u KiB (%s): fill=%7.2f us (%5.1f GB/s)  copy=%7.2f us (%5.1f GB/s)\n",
               sz >> 10, dom_name,
               f_us, f_us > 0.01 ? ((double)sz / (f_us * 1000.0)) : 0.0,
               c_us, c_us > 0.01 ? ((double)sz / (c_us * 1000.0)) : 0.0);
    }
}

static void bench_wait_reg_mem_doorbell(ts_igpu_t *g, int ib_bo, int ts_bo)
{
    enum { K = 256 };
    double rtt_us[K];
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    volatile uint32_t *m32 = (volatile uint32_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t va = g->bos[ts_bo].gpu_va;
    ts_pm4_ib_t ib;

    printf("\n=== SECTION 3: ZERO-IOCTL PKT3_WAIT_REG_MEM USERSPACE DOORBELL RTT (N=%d) ===\n", K);
    m32[0] = 0u; /* trigger */
    m32[16] = 0u; /* ack */

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    for (int i = 1; i <= K; i++) {
        ts_pm4_wait_reg_mem(&ib, va + 0ULL, (uint32_t)i, 0xFFFFFFFFu, 1u);
        ts_pm4_write_data32(&ib, va + 64ULL, (uint32_t)i);
    }
    ts_pm4_pad(&ib, align);
    ts_mfence();

    if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0) {
        fprintf(stderr, "  doorbell submit failed\n");
        return;
    }

    int ok = 1;
    for (int i = 1; i <= K; i++) {
        uint64_t t0 = ts_igpu_now_ns();
        __atomic_store_n(&m32[0], (uint32_t)i, __ATOMIC_RELEASE);
        uint64_t lim = t0 + 500000000ULL;
        while (__atomic_load_n(&m32[16], __ATOMIC_ACQUIRE) < (uint32_t)i) {
            if (ts_igpu_now_ns() >= lim) {
                fprintf(stderr, "  doorbell timeout at iter %d (ack=%u)\n", i, m32[16]);
                ok = 0;
                break;
            }
            ts_pause();
        }
        uint64_t t1 = ts_igpu_now_ns();
        if (!ok)
            break;
        rtt_us[i - 1] = (double)(t1 - t0) / 1000.0;
    }
    (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
    if (ok) {
        /* Skip first 4 warmup iterations (GPU wake/IB fetch) */
        print_dist("WAIT_REG_MEM -> WRITE_DATA doorbell RTT", rtt_us + 4, K - 4, "us");
    }
}

static void bench_noop_dispatch_bubbles(ts_igpu_t *g, int ib_bo, int code_bo, int ts_bo)
{
    uint32_t gfx   = g->compute_ip.hw_ip_version_major;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    uint64_t c_va  = g->bos[code_bo].gpu_va;
    static const int counts[] = { 1, 16, 64, 256 };
    ts_pm4_ib_t ib;

    (void)ts_igpu_emit_noop_kernel(gfx, (uint32_t *)g->bos[code_bo].cpu_ptr, 1024);

    printf("\n=== SECTION 4: DIRECT %s NOOP SHADER DISPATCH & INTRA-IB BUBBLES ===\n",
           gfx < 10u ? "GFX9 WAVE64" : "RDNA WAVE32");

    for (int mode = 0; mode < 2; mode++) {
        const char *mname = (mode == 0)
            ? "Back-to-back DISPATCH_DIRECT (1 setup, no per-dispatch flush)"
            : "Per-dispatch DISPATCH_DIRECT + CS_PARTIAL_FLUSH + GL0/L1 INV";
        printf("  [%s]\n", mname);
        for (size_t ci = 0; ci < sizeof(counts) / sizeof(counts[0]); ci++) {
            int cnt = counts[ci];
            double samples[5];
            for (int r = 0; r < 5; r++) {
                ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
                ts_pm4_acquire_mem_gfx(&ib, gfx, TS_GCR_ALL_INV);
                if (gfx < 10u)
                    ts_pm4_dispatch_w64_gfx9_setup(&ib, c_va, ts_va + 256ULL, 4u, 16u, 64u);
                else
                    ts_pm4_dispatch_w32_setup(&ib, c_va, ts_va + 256ULL, 4u, 32u);
                ts_pm4_release_ts(&ib, ts_va + 0ULL);
                for (int k = 0; k < cnt; k++) {
                    if (gfx < 10u)
                        ts_pm4_dispatch_w64_gfx9_go(&ib, 1u);
                    else
                        ts_pm4_dispatch_w32_go(&ib, 1u);
                    if (mode == 1) {
                        ts_pm4_cs_flush(&ib);
                        ts_pm4_acquire_mem_gfx(&ib, gfx, TS_GCR_GL0_GL1_INV);
                    }
                }
                if (mode == 0)
                    ts_pm4_cs_flush(&ib);
                ts_pm4_release_ts(&ib, ts_va + 8ULL);
                ts_pm4_pad(&ib, align);
                double ns = submit_and_measure_ns(g, ib_bo, ts_bo, ib.pos);
                samples[r] = ns / (double)cnt;
            }
            qsort(samples, 5, sizeof(double), cmp_dbl);
            printf("    N=%3d dispatches: med=%7.1f ns/dispatch (min=%6.1f, max=%6.1f)\n",
                   cnt, samples[2], samples[0], samples[4]);
        }
    }
}

int main(void)
{
    ts_igpu_t g;
    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_range(&g, 9u, 11u, "igpu_pm4_bench") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("Device: %s (0x%04x, GC %u.%u, %u CUs, wave%u, RT=%.3f MHz)\n",
           g.dev_path, g.dev_info.device_id,
           g.compute_ip.hw_ip_version_major, g.compute_ip.hw_ip_version_minor,
           g.dev_info.cu_active_number, g.dev_info.wave_front_size,
           (double)g.dev_info.gpu_counter_freq / 1000.0);

    int ib_bo = ts_igpu_bo_alloc(&g, 131072u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int code_bo = ts_igpu_bo_alloc(&g, 4096u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int ts_bo = ts_igpu_bo_alloc(&g, 4096u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC);
    int data_bo = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_NC);
    int vsrc_bo = ts_igpu_bo_alloc(&g, 1048576u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);
    int vdst_bo = ts_igpu_bo_alloc(&g, 1048576u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);
    int gsrc_bo = ts_igpu_bo_alloc(&g, 1048576u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);
    int gdst_bo = ts_igpu_bo_alloc(&g, 1048576u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);

    if (ib_bo < 0 || code_bo < 0 || ts_bo < 0 || data_bo < 0 ||
        vsrc_bo < 0 || vdst_bo < 0 || gsrc_bo < 0 || gdst_bo < 0) {
        fprintf(stderr, "BO allocation failed\n");
        ts_igpu_close(&g);
        return 1;
    }

    bench_pm4_and_inval(&g, ib_bo, ts_bo, data_bo);
    bench_dma_data(&g, ib_bo, ts_bo, vsrc_bo, vdst_bo, "VRAM");
    bench_dma_data(&g, ib_bo, ts_bo, gsrc_bo, gdst_bo, "GTT");
    bench_wait_reg_mem_doorbell(&g, ib_bo, ts_bo);
    bench_noop_dispatch_bubbles(&g, ib_bo, code_bo, ts_bo);

    ts_igpu_close(&g);
    return 0;
}
