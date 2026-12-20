/*
 * igpu_ring_trap.c — GFX1103 Ring Trap, Ring Scheduling, and Ring Reset Cost Research
 *
 * Measures:
 *   1. KMD Ring Scheduling Costs:
 *      - Single-IB vs Multi-IB chunks (1..16 IBs per AMDGPU_CS ioctl)
 *      - Context alloc/free & priority levels, IB flags (PREEMPT, PREAMBLE, MEM_SYNC, TC_WB)
 *      - Multi-context same-ring vs cross-ring scheduling
 *   2. Userspace Ring Trap (PKT3_WAIT_REG_MEM) for Faster Dynamic Ring Submission:
 *      - GFX Ring Trap + Dynamic Secondary IB (PKT3_INDIRECT_BUFFER CHAIN=0, PFP vs ME wait)
 *        CPU dynamically writes brand-new PM4 IBs before ringing the doorbell!
 *      - Compute Ring Trap + Dynamic Tail-Chain (PKT3_INDIRECT_BUFFER CHAIN=1) & Dynamic Dispatch
 *      - Graceful Ring Trap Exit (PKT3_COND_EXEC 0x22) + Re-arm vs Dual-Ring Ping-Pong Swap
 *   3. Ring Trap Contention & Cross-Ring Isolation (10 ms held ring trap):
 *      - Same-ring different-context blocking vs cross-ring (Compute 1, GFX 0) independence
 *      - GFX ring trap vs Compute ring independence & AMDGPU_IB_FLAG_PREEMPT behavior
 *   4. Hardware Wave Trap (s_trap) & Watchdog Ring Reset Costs (--test-reset):
 *      - GFX11 s_trap 1 (SOPP 0x10) behavior with TBA=0/TMA=0
 *      - Compute Ring & GFX Ring stuck-ring watchdog + MES per-queue reset latency,
 *        AMDGPU_CTX_OP_QUERY_STATE2 flags (GUILTY/INNOCENT/VRAMLOST), VRAM survival,
 *        and post-reset fresh-context recovery time.
 *
 * Zero external GPU libraries (raw Linux amdgpu DRM ioctls + pthread); raw C99.
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <errno.h>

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
    for (int i = 0; i < n; i++) sum += vals[i];
    printf("  %-44s: min=%7.2f  p50=%7.2f  p99=%7.2f  mean=%7.2f %s\n",
           label, vals[0], vals[n / 2], vals[(int)((double)n * 0.99)], sum / (double)n, unit);
}

/* Shader that writes kernarg[1] (32-bit dynamic value) to address kernarg[0] */
static int emit_dyn_stamp_shader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* s[0:1] = kernarg: +0x00 dst_va (64b), +0x08 value (32b) */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 0u, 6u, 0u, 0x08u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);
    ts_r3_vop1(&b, 1u, 1u, 6u);
    ts_r3_global(&b, 26u, 0u, 0u, 1u, 4u, 0, 0u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* Shader with s_trap 1 (GFX11 SOPP op 0x10) followed by stamp write */
static int emit_strap_shader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 4u, 0x57524150u); /* "TRAP" pre-stamp */
    ts_r3_vop1(&b, 1u, 1u, 4u);
    ts_r3_global(&b, 26u, 0u, 0u, 1u, 0u, 0, 1u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);

    /* Read shader cycles before s_trap, execute s_trap 1, read cycles after */
    ts_r3_sopk(&b, 17u, 8u, TS_R3_HWREG_SHADER_CYCLES);
    (void)ts_r3_sopp(&b, 16u, 1); /* s_trap 1 (GFX11 SOPP 0x10) */
    ts_r3_sopk(&b, 17u, 9u, TS_R3_HWREG_SHADER_CYCLES);

    ts_r3_sop2(&b, 1u, 10u, 9u, 8u);
    ts_r3_sop2_lit(&b, 22u, 10u, 10u, 0x000FFFFFu);
    ts_r3_vop1(&b, 1u, 2u, 10u);
    ts_r3_global(&b, 26u, 0u, 0u, 2u, 0u, 4, 1u, 1u, 0u);
    ts_r3_sop1_lit(&b, 0u, 5u, 0xAFFE0001u); /* post-trap survivor stamp */
    ts_r3_vop1(&b, 1u, 3u, 5u);
    ts_r3_global(&b, 26u, 0u, 0u, 3u, 0u, 8, 1u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

static void emit_wait_mem_ex(ts_pm4_ib_t *ib, int gfx_ring, int pfp_engine,
                             uint64_t poll_va, uint32_t ref, uint32_t mask, uint32_t poll_interval)
{
    /* func=3 (EQ), mem_space=1 (bit 4), engine=pfp (bit 8) */
    uint32_t ctrl = 0x00000013u | (pfp_engine ? (1u << 8) : 0u);
    ts_pm4_emit(ib, gfx_ring ? ts_pm4_hdr_gfx(TS_PM4_WAIT_REG_MEM, 6u)
                             : ts_pm4_hdr(TS_PM4_WAIT_REG_MEM, 6u));
    ts_pm4_emit(ib, ctrl);
    ts_pm4_emit(ib, (uint32_t)(poll_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(poll_va >> 32));
    ts_pm4_emit(ib, ref);
    ts_pm4_emit(ib, mask);
    ts_pm4_emit(ib, poll_interval);
}

/* =========================================================================
 * SECTION 1: KMD RING SCHEDULING COSTS
 * ========================================================================= */
static void bench_kmd_ring_scheduling(ts_igpu_t *g, int ib_bo, int code_bo, int data_bo)
{
    enum { N = 64 };
    double v[N];
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    ts_pm4_ib_t ib;

    printf("\n=== SECTION 1: KMD RING SCHEDULING COSTS ===\n");

    /* 1A. Context alloc + free cost & priority probing */
    {
        for (int i = 0; i < N; i++) {
            uint32_t c = 0;
            uint64_t t0 = ts_igpu_now_ns();
            (void)ts_igpu_ctx_alloc_prio(g, TS_AMDGPU_CTX_PRIORITY_NORMAL, &c);
            ts_igpu_ctx_free(g, c);
            uint64_t t1 = ts_igpu_now_ns();
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        print_dist("CTX_ALLOC + CTX_FREE (NORMAL)", v, N, "us");

        int32_t prios[4] = { TS_AMDGPU_CTX_PRIORITY_VERY_LOW, TS_AMDGPU_CTX_PRIORITY_LOW,
                             TS_AMDGPU_CTX_PRIORITY_NORMAL, TS_AMDGPU_CTX_PRIORITY_HIGH };
        const char *pnames[4] = { "VERY_LOW", "LOW", "NORMAL", "HIGH" };
        printf("  Context priorities allowed: ");
        for (int p = 0; p < 4; p++) {
            uint32_t c = 0;
            int rc = ts_igpu_ctx_alloc_prio(g, prios[p], &c);
            printf("%s=%s ", pnames[p], rc == 0 ? "OK" : strerror(errno));
            if (rc == 0) ts_igpu_ctx_free(g, c);
        }
        printf("\n");
    }

    /* 1B. Multi-IB chunks in ONE AMDGPU_CS ioctl (1, 2, 4, 8, 16 IBs) */
    {
        /* Build 16 tiny 1-dispatch IB slices at 256-byte offsets inside ib_bo */
        uint64_t offs[16];
        uint32_t dws[16];
        volatile uint32_t *d32 = (volatile uint32_t *)g->bos[data_bo].cpu_ptr;
        uint64_t data_va = g->bos[data_bo].gpu_va;
        uint64_t *ka = (uint64_t *)(void *)(d32 + 64);
        ka[0] = data_va + 128ULL;
        ((uint32_t *)ka)[2] = 0x11223344u;

        for (int k = 0; k < 16; k++) {
            offs[k] = (uint64_t)k * 256ULL;
            ts_pm4_reset(&ib, (uint8_t *)g->bos[ib_bo].cpu_ptr + offs[k], 256u);
            ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, data_va + 256ULL, 8u, 1u, 1u);
            ts_pm4_pad(&ib, align);
            dws[k] = ib.pos;
        }

        static const uint32_t n_ibs[] = { 1u, 2u, 4u, 8u, 16u };
        printf("\n  --- Multi-IB Chunks in 1 AMDGPU_CS (COMPUTE ring 0, warm) ---\n");
        for (size_t ni = 0; ni < sizeof(n_ibs) / sizeof(n_ibs[0]); ni++) {
            uint32_t m = n_ibs[ni];
            double cs_v[N], rtt_v[N];
            for (int w = 0; w < 4; w++) {
                uint64_t seq = 0;
                (void)ts_igpu_submit_multi_ib(g, g->ctx_id, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, offs, dws, m, 0u, &seq);
                (void)ts_igpu_wait_cs_seq(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, seq, 2000u);
            }
            for (int i = 0; i < N; i++) {
                uint64_t seq = 0;
                uint64_t t0 = ts_igpu_now_ns();
                (void)ts_igpu_submit_multi_ib(g, g->ctx_id, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, offs, dws, m, 0u, &seq);
                uint64_t t1 = ts_igpu_now_ns();
                (void)ts_igpu_wait_cs_seq(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, seq, 2000u);
                uint64_t t2 = ts_igpu_now_ns();
                cs_v[i]  = (double)(t1 - t0) / 1000.0;
                rtt_v[i] = (double)(t2 - t0) / 1000.0;
            }
            qsort(cs_v, N, sizeof(double), cmp_dbl);
            qsort(rtt_v, N, sizeof(double), cmp_dbl);
            printf("  %2u IB chunk(s)/CS: cs_p50=%6.2f us  rtt_p50=%6.2f us (%5.2f us/IB)\n",
                   m, cs_v[N / 2], rtt_v[N / 2], rtt_v[N / 2] / (double)m);
        }
    }

    /* 1C. IB flags scheduling cost */
    {
        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, 4096u);
        ts_pm4_emit(&ib, TS_PM4_NOP_1DW);
        ts_pm4_pad(&ib, align);

        struct { const char *name; uint32_t ip; uint32_t flags; } fcfgs[] = {
            { "COMPUTE flags=0 (baseline)",            TS_AMDGPU_HW_IP_COMPUTE, 0u },
            { "COMPUTE flags=PREEMPT",                 TS_AMDGPU_HW_IP_COMPUTE, TS_AMDGPU_IB_FLAG_PREEMPT },
            { "COMPUTE flags=EMIT_MEM_SYNC",           TS_AMDGPU_HW_IP_COMPUTE, TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC },
            { "COMPUTE flags=TC_WB_NOT_INVALIDATE",    TS_AMDGPU_HW_IP_COMPUTE, TS_AMDGPU_IB_FLAG_TC_WB_NOT_INVALIDATE },
            { "GFX     flags=0 (baseline)",            TS_AMDGPU_HW_IP_GFX,     0u },
            { "GFX     flags=PREEMPT",                 TS_AMDGPU_HW_IP_GFX,     TS_AMDGPU_IB_FLAG_PREEMPT },
        };
        printf("\n  --- IB Submission Flag Overhead (NOP IB, warm p50) ---\n");
        for (size_t c = 0; c < sizeof(fcfgs) / sizeof(fcfgs[0]); c++) {
            double cs_v[N], rtt_v[N];
            for (int w = 0; w < 4; w++) {
                (void)ts_igpu_submit(g, fcfgs[c].ip, 0u, ib_bo, ib.pos, fcfgs[c].flags);
                (void)ts_igpu_wait_cs(g, fcfgs[c].ip, 0u, 2000u);
            }
            for (int i = 0; i < N; i++) {
                uint64_t t0 = ts_igpu_now_ns();
                (void)ts_igpu_submit(g, fcfgs[c].ip, 0u, ib_bo, ib.pos, fcfgs[c].flags);
                uint64_t t1 = ts_igpu_now_ns();
                (void)ts_igpu_wait_cs(g, fcfgs[c].ip, 0u, 2000u);
                uint64_t t2 = ts_igpu_now_ns();
                cs_v[i]  = (double)(t1 - t0) / 1000.0;
                rtt_v[i] = (double)(t2 - t0) / 1000.0;
            }
            qsort(cs_v, N, sizeof(double), cmp_dbl);
            qsort(rtt_v, N, sizeof(double), cmp_dbl);
            printf("  %-38s: cs_p50=%6.2f us  rtt_p50=%6.2f us\n",
                   fcfgs[c].name, cs_v[N / 2], rtt_v[N / 2]);
        }
    }

    /* 1D. Multi-context scheduling (2 contexts alternating on same ring vs 2 rings) */
    {
        uint32_t ctx_b = 0;
        if (ts_igpu_ctx_alloc_prio(g, TS_AMDGPU_CTX_PRIORITY_NORMAL, &ctx_b) == 0) {
            ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, 4096u);
            ts_pm4_emit(&ib, TS_PM4_NOP_1DW);
            ts_pm4_pad(&ib, align);

            printf("\n  --- Multi-Context Ring Switching Overhead (2 contexts, 64 alternating submits) ---\n");
            for (int mode = 0; mode < 3; mode++) {
                /* 0: ctx A only on C0; 1: ctx A & B alternating on C0; 2: ctx A on C0 & ctx B on C1 */
                uint64_t t0 = ts_igpu_now_ns();
                for (int i = 0; i < N; i++) {
                    uint32_t cid  = (mode == 0) ? g->ctx_id : ((i & 1) ? ctx_b : g->ctx_id);
                    uint32_t ring = (mode == 2) ? (uint32_t)(i & 1) : 0u;
                    uint64_t seq = 0;
                    (void)ts_igpu_submit_ctx_at(g, cid, TS_AMDGPU_HW_IP_COMPUTE, ring, ib_bo, 0ULL, ib.pos, 0u, &seq);
                    (void)ts_igpu_wait_cs_ctx(g, cid, TS_AMDGPU_HW_IP_COMPUTE, ring, seq, 2000u, NULL);
                }
                uint64_t t1 = ts_igpu_now_ns();
                const char *lbl[3] = {
                    "Single ctx  on Compute Ring 0",
                    "2 contexts  alternating on Compute Ring 0",
                    "2 contexts  on Compute Ring 0 & Ring 1"
                };
                printf("  %-44s: %6.2f us/submit (seq RTT)\n", lbl[mode], (double)(t1 - t0) / 1000.0 / N);
            }
            ts_igpu_ctx_free(g, ctx_b);
        }
    }
}

/* =========================================================================
 * SECTION 2: USERSPACE RING TRAP — FASTER DYNAMIC IB SUBMISSION
 * ========================================================================= */
static void bench_ring_trap_submission(ts_igpu_t *g, int ib_bo, int dyn_ib_bo,
                                       int code_bo, int data_bo)
{
    enum { N = 64 };
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    volatile uint32_t *d32 = (volatile uint32_t *)g->bos[data_bo].cpu_ptr;
    uint64_t data_va = g->bos[data_bo].gpu_va;
    ts_pm4_ib_t ib, sub;
    double v[N];

    printf("\n=== SECTION 2: USERSPACE RING TRAP (DYNAMIC IB SUBMISSION WITHOUT KMD SCHEDULING) ===\n");

    /* 2A. GFX Ring Trap + Dynamic Secondary IB2 (PKT3_INDIRECT_BUFFER CHAIN=0)
     * CPU dynamically constructs a brand-new IB2 for EACH step k AFTER the outer IB is
     * already running on the GPU, then rings doorbell k!
     * Uses WAIT_REG_MEM(ENGINE=PFP) so PFP parks and only fetches IB2 AFTER CPU writes it! */
    {
        d32[0] = 0; /* doorbell */
        d32[1] = 0; /* ack */
        d32[2] = 0; /* dynamic shader output target */

        /* Pre-compute exact secondary IB2 size (fixed 32 dwords = 128 bytes per slot) */
        const uint32_t SLOT_BYTES = 256u;
        const uint32_t SUB_DW = 32u;
        memset(g->bos[dyn_ib_bo].cpu_ptr, 0, (size_t)(N + 2) * SLOT_BYTES);

        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
        for (uint32_t k = 1u; k <= N; k++) {
            uint64_t slot_va = g->bos[dyn_ib_bo].gpu_va + (uint64_t)k * SLOT_BYTES;
            /* Park PFP at doorbell == k */
            emit_wait_mem_ex(&ib, 1, 1, data_va + 0ULL, k, 0xFFFFFFFFu, 1u);
            /* Execute dynamically written IB2 (CHAIN=0, BYPASS/UC so PFP sees fresh CPU writes) */
            ts_pm4_indirect_buffer(&ib, 1, slot_va, SUB_DW, 0, 3u /* BYPASS */);
            /* Sync ME & write ack = k */
            ts_pm4_write_data_ex(&ib, 1, data_va + 4ULL, k, 5u, 1, 0u);
        }
        ts_pm4_pad(&ib, align);

        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_GFX, 0u, ib_bo, ib.pos, 0u) == 0) {
            int ok_cnt = 0;
            uint64_t lim = ts_igpu_now_ns() + 2000000000ULL;
            for (uint32_t k = 1u; k <= N; k++) {
                uint32_t expected = 0xD0000000u + k;
                /* Dynamically build brand-new IB2 on CPU right now! */
                uint8_t *slot_cpu = (uint8_t *)g->bos[dyn_ib_bo].cpu_ptr + (size_t)k * SLOT_BYTES;
                ts_pm4_reset(&sub, slot_cpu, SLOT_BYTES);
                ts_pm4_write_data_ex(&sub, 1, data_va + 8ULL, expected, 5u, 1, 0u);
                while (sub.pos < SUB_DW)
                    ts_pm4_emit(&sub, TS_PM4_NOP_1DW);
                ts_mfence();

                uint64_t t0 = ts_igpu_now_ns();
                __atomic_store_n(&d32[0], k, __ATOMIC_RELEASE);
                while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != k && ts_igpu_now_ns() < lim)
                    ts_pause();
                uint64_t t1 = ts_igpu_now_ns();
                if (d32[2] == expected) ok_cnt++;
                if (k >= 2) v[k - 2] = (double)(t1 - t0) / 1000.0;
            }
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_GFX, 0u, 2000u);
            print_dist("GFX Ring Trap -> Dynamic IB2 (WRITE_DATA)", v, N - 1, "us");
            printf("    Dynamic IB2 payload verification: %d / %d PASS\n", ok_cnt, N);
        }
    }

    /* 2B. GFX Ring Trap -> Dynamic IB2 launching a REAL RDNA 3 SHADER with dynamic kernarg! */
    {
        d32[0] = 0; d32[1] = 0; d32[2] = 0;
        const uint32_t SLOT_BYTES = 512u;
        const uint32_t SUB_DW = 64u;
        memset(g->bos[dyn_ib_bo].cpu_ptr, 0, (size_t)(N + 2) * SLOT_BYTES);

        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
        for (uint32_t k = 1u; k <= N; k++) {
            uint64_t slot_va = g->bos[dyn_ib_bo].gpu_va + (uint64_t)k * SLOT_BYTES;
            emit_wait_mem_ex(&ib, 1, 1, data_va + 0ULL, k, 0xFFFFFFFFu, 1u);
            ts_pm4_indirect_buffer(&ib, 1, slot_va, SUB_DW, 0, 3u);
            ts_pm4_write_data_ex(&ib, 1, data_va + 4ULL, k, 5u, 1, 0u);
        }
        ts_pm4_pad(&ib, align);

        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_GFX, 0u, ib_bo, ib.pos, 0u) == 0) {
            int ok_cnt = 0;
            uint64_t lim = ts_igpu_now_ns() + 2000000000ULL;
            for (uint32_t k = 1u; k <= N; k++) {
                uint32_t expected = 0x5AD00000u + k;
                /* Write dynamic kernarg at data_va + 512 + k*64 (uncached BO!) */
                uint64_t ka_off = 512ULL + (uint64_t)k * 64ULL;
                uint64_t *ka = (uint64_t *)((uint8_t *)g->bos[data_bo].cpu_ptr + ka_off);
                ka[0] = data_va + 8ULL;
                ((uint32_t *)ka)[2] = expected;

                /* Build brand-new dynamic IB2 with full dispatch setup + go + flush */
                uint8_t *slot_cpu = (uint8_t *)g->bos[dyn_ib_bo].cpu_ptr + (size_t)k * SLOT_BYTES;
                ts_pm4_reset(&sub, slot_cpu, SLOT_BYTES);
                ts_pm4_dispatch_w32(&sub, g->bos[code_bo].gpu_va, data_va + ka_off, 8u, 1u, 1u);
                while (sub.pos < SUB_DW)
                    ts_pm4_emit(&sub, TS_PM4_NOP_1DW);
                ts_mfence();

                uint64_t t0 = ts_igpu_now_ns();
                __atomic_store_n(&d32[0], k, __ATOMIC_RELEASE);
                while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != k && ts_igpu_now_ns() < lim)
                    ts_pause();
                uint64_t t1 = ts_igpu_now_ns();
                if (d32[2] == expected) ok_cnt++;
                if (k >= 2) v[k - 2] = (double)(t1 - t0) / 1000.0;
            }
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_GFX, 0u, 2000u);
            print_dist("GFX Ring Trap -> Dynamic IB2 (RDNA3 SHADER)", v, N - 1, "us");
            printf("    Dynamic IB2 shader verification:  %d / %d PASS\n", ok_cnt, N);
        }
    }

    /* 2C. Compute Ring Trap with Dynamic Tail-Chaining (PKT3_INDIRECT_BUFFER CHAIN=1)
     * Build a chain of N dynamic IB1 slices on COMPUTE ring 0:
     *   slice[0] -> WAIT(db==1) -> dynamic dispatch -> ack(1) -> CHAIN to slice[1] -> ... -> slice[N-1]
     * CPU writes slice[k+1] dynamically BEFORE ringing doorbell k! */
    {
        d32[0] = 0; d32[1] = 0; d32[2] = 0;
        const uint32_t SLOT_BYTES = 512u;
        const uint32_t CHAIN_DW = 64u;
        memset(g->bos[dyn_ib_bo].cpu_ptr, 0, (size_t)(N + 2) * SLOT_BYTES);

        /* Pre-write slice 0 (entry point) */
        {
            uint8_t *s0 = (uint8_t *)g->bos[dyn_ib_bo].cpu_ptr;
            ts_pm4_reset(&sub, s0, SLOT_BYTES);
            ts_pm4_acquire_mem(&sub, TS_GCR_ALL_INV);
            emit_wait_mem_ex(&sub, 0, 0, data_va + 0ULL, 1u, 0xFFFFFFFFu, 1u);
            while (sub.pos + 4u < CHAIN_DW) ts_pm4_emit(&sub, TS_PM4_NOP_1DW);
            ts_pm4_indirect_buffer(&sub, 0, g->bos[dyn_ib_bo].gpu_va + SLOT_BYTES, CHAIN_DW, 1 /* CHAIN */, 3u);
            ts_mfence();
        }

        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, dyn_ib_bo, CHAIN_DW, 0u) == 0) {
            int ok_cnt = 0;
            uint64_t lim = ts_igpu_now_ns() + 2000000000ULL;
            for (uint32_t k = 1u; k <= N; k++) {
                uint32_t expected = 0xC1A10000u + k;
                uint64_t ka_off = 512ULL + (uint64_t)k * 64ULL;
                uint64_t *ka = (uint64_t *)((uint8_t *)g->bos[data_bo].cpu_ptr + ka_off);
                ka[0] = data_va + 8ULL;
                ((uint32_t *)ka)[2] = expected;

                /* Dynamically author slice k right before ringing doorbell k! */
                uint8_t *sk = (uint8_t *)g->bos[dyn_ib_bo].cpu_ptr + (size_t)k * SLOT_BYTES;
                ts_pm4_reset(&sub, sk, SLOT_BYTES);
                ts_pm4_dispatch_w32(&sub, g->bos[code_bo].gpu_va, data_va + ka_off, 8u, 1u, 1u);
                ts_pm4_write_data32(&sub, data_va + 4ULL, k);
                if (k < N) {
                    emit_wait_mem_ex(&sub, 0, 0, data_va + 0ULL, k + 1u, 0xFFFFFFFFu, 1u);
                    while (sub.pos + 4u < CHAIN_DW) ts_pm4_emit(&sub, TS_PM4_NOP_1DW);
                    ts_pm4_indirect_buffer(&sub, 0, g->bos[dyn_ib_bo].gpu_va + (uint64_t)(k + 1u) * SLOT_BYTES,
                                           CHAIN_DW, 1 /* CHAIN */, 3u);
                } else {
                    while (sub.pos < CHAIN_DW) ts_pm4_emit(&sub, TS_PM4_NOP_1DW);
                }
                ts_mfence();

                uint64_t t0 = ts_igpu_now_ns();
                __atomic_store_n(&d32[0], k, __ATOMIC_RELEASE);
                while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != k && ts_igpu_now_ns() < lim)
                    ts_pause();
                uint64_t t1 = ts_igpu_now_ns();
                if (d32[2] == expected) ok_cnt++;
                if (k >= 2) v[k - 2] = (double)(t1 - t0) / 1000.0;
            }
            int wrc = ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
            if (wrc == 0 && ok_cnt == N) {
                print_dist("COMPUTE Ring Trap -> Dynamic CHAIN=1 SHADER", v, N - 1, "us");
                printf("    Dynamic CHAIN=1 shader verification: %d / %d PASS\n", ok_cnt, N);
            } else {
                printf("  COMPUTE Dynamic CHAIN=1: ok=%d/%d wait_rc=%d\n", ok_cnt, N, wrc);
            }
        }
    }

    /* 2D. Graceful Early-Exit via PKT3_COND_EXEC (0x22) + Ring Trap Re-Arm vs Dual-Ring Ping-Pong */
    {
        /* Build a 64-slot trapped IB where every slot checks cond_va != 0 via PKT3_COND_EXEC
         * before waiting on the doorbell; setting cond_va = 0 immediately skips all remaining slots
         * and drains the trapped IB cleanly in < 2 us! */
        double exit_rearm_us[16], pingpong_us[16];
        for (int it = 0; it < 16; it++) {
            d32[0] = 0; d32[1] = 0; d32[3] = 1u; /* cond = 1 (keep running) */
            ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
            for (uint32_t k = 1u; k <= 32u; k++) {
                /* If d32[3] == 0, skip the next 12 dwords (WAIT_REG_MEM(7) + WRITE_DATA(5)) */
                ts_pm4_cond_exec(&ib, 0, data_va + 12ULL, 12u);
                emit_wait_mem_ex(&ib, 0, 0, data_va + 0ULL, k, 0xFFFFFFFFu, 1u);
                ts_pm4_write_data32(&ib, data_va + 4ULL, k);
            }
            ts_pm4_pad(&ib, align);

            (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
            /* Do 1 step to confirm trapped ring is active */
            __atomic_store_n(&d32[0], 1u, __ATOMIC_RELEASE);
            while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != 1u) ts_pause();

            /* Now gracefully abort remaining 31 slots & re-arm ring 0! */
            uint64_t t0 = ts_igpu_now_ns();
            __atomic_store_n(&d32[3], 0u, __ATOMIC_RELEASE); /* cond = 0 -> skip remaining 30 slots */
            __atomic_store_n(&d32[0], 2u, __ATOMIC_RELEASE); /* release current slot 2 */
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
            /* Re-arm */
            d32[0] = 0; d32[1] = 0; d32[3] = 1u;
            (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
            __atomic_store_n(&d32[0], 1u, __ATOMIC_RELEASE);
            while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != 1u) ts_pause();
            uint64_t t1 = ts_igpu_now_ns();
            exit_rearm_us[it] = (double)(t1 - t0) / 1000.0;

            /* Clean exit of re-armed IB */
            __atomic_store_n(&d32[3], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&d32[0], 2u, __ATOMIC_RELEASE);
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
        }
        print_dist("Graceful COND_EXEC Exit + Re-Arm (1 Ring)", exit_rearm_us, 16, "us");

        /* Dual-Ring Ping-Pong Swap (pre-arm Ring 1 BEFORE exiting Ring 0 -> zero KMD stall!) */
        for (int it = 0; it < 16; it++) {
            d32[0] = 0; d32[1] = 0; d32[3] = 1u; /* ring 0 doorbell/ack/cond */
            d32[4] = 0; d32[5] = 0; d32[7] = 1u; /* ring 1 doorbell/ack/cond */
            ts_pm4_ib_t ib0, ib1;
            ts_pm4_reset(&ib0, (uint8_t *)g->bos[ib_bo].cpu_ptr + 0u, 4096u);
            ts_pm4_reset(&ib1, (uint8_t *)g->bos[ib_bo].cpu_ptr + 4096u, 4096u);
            for (uint32_t k = 1u; k <= 8u; k++) {
                ts_pm4_cond_exec(&ib0, 0, data_va + 12ULL, 12u);
                emit_wait_mem_ex(&ib0, 0, 0, data_va + 0ULL, k, 0xFFFFFFFFu, 1u);
                ts_pm4_write_data32(&ib0, data_va + 4ULL, k);
                ts_pm4_cond_exec(&ib1, 0, data_va + 28ULL, 12u);
                emit_wait_mem_ex(&ib1, 0, 0, data_va + 16ULL, k, 0xFFFFFFFFu, 1u);
                ts_pm4_write_data32(&ib1, data_va + 20ULL, k);
            }
            ts_pm4_pad(&ib0, align);
            ts_pm4_pad(&ib1, align);

            uint64_t seq0 = 0, seq1 = 0;
            (void)ts_igpu_submit_at(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, 0ULL, ib0.pos, 0u, &seq0);
            (void)ts_igpu_submit_at(g, TS_AMDGPU_HW_IP_COMPUTE, 1u, ib_bo, 4096ULL, ib1.pos, 0u, &seq1);
            /* Warm both rings to slot 1 */
            __atomic_store_n(&d32[0], 1u, __ATOMIC_RELEASE);
            while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != 1u) ts_pause();
            __atomic_store_n(&d32[4], 1u, __ATOMIC_RELEASE);
            while (__atomic_load_n(&d32[5], __ATOMIC_ACQUIRE) != 1u) ts_pause();

            /* Measure handoff latency from Ring 0 exit -> Ring 1 active step 2! */
            uint64_t t0 = ts_igpu_now_ns();
            __atomic_store_n(&d32[3], 0u, __ATOMIC_RELEASE); /* tell ring 0 to drain async */
            __atomic_store_n(&d32[0], 2u, __ATOMIC_RELEASE);
            __atomic_store_n(&d32[4], 2u, __ATOMIC_RELEASE); /* immediately step ring 1! */
            while (__atomic_load_n(&d32[5], __ATOMIC_ACQUIRE) != 2u) ts_pause();
            uint64_t t1 = ts_igpu_now_ns();
            pingpong_us[it] = (double)(t1 - t0) / 1000.0;

            __atomic_store_n(&d32[7], 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&d32[4], 3u, __ATOMIC_RELEASE);
            (void)ts_igpu_wait_cs_seq(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, seq0, 1000u);
            (void)ts_igpu_wait_cs_seq(g, TS_AMDGPU_HW_IP_COMPUTE, 1u, seq1, 1000u);
        }
        print_dist("Dual-Ring Ping-Pong Handoff (R0 -> R1)", pingpong_us, 16, "us");
    }
}

/* =========================================================================
 * SECTION 3: RING TRAP CONTENTION & CROSS-RING ISOLATION
 * ========================================================================= */
typedef struct release_arg {
    volatile uint32_t *doorbell;
    uint32_t           release_val;
    uint32_t           hold_ms;
} release_arg_t;

static void *delayed_release_thread(void *p)
{
    release_arg_t *a = (release_arg_t *)p;
    struct timespec ts = { 0, (long)a->hold_ms * 1000000L };
    nanosleep(&ts, NULL);
    __atomic_store_n(a->doorbell, a->release_val, __ATOMIC_RELEASE);
    return NULL;
}

static void bench_ring_trap_isolation(ts_igpu_t *g, int ib_bo, int data_bo)
{
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    volatile uint32_t *d32 = (volatile uint32_t *)g->bos[data_bo].cpu_ptr;
    uint64_t data_va = g->bos[data_bo].gpu_va;
    uint32_t ctx_b = 0;

    printf("\n=== SECTION 3: RING TRAP CONTENTION & CROSS-RING ISOLATION (15 ms HELD TRAP) ===\n");
    if (ts_igpu_ctx_alloc_prio(g, TS_AMDGPU_CTX_PRIORITY_NORMAL, &ctx_b) != 0)
        return;

    struct {
        const char *name;
        uint32_t trap_ip, trap_ring;
        uint32_t probe_ip, probe_ring;
        uint32_t probe_flags;
    } iso_cases[] = {
        { "Trap COMPUTE R0 | Probe ctxB COMPUTE R0 (same)",   TS_AMDGPU_HW_IP_COMPUTE, 0u, TS_AMDGPU_HW_IP_COMPUTE, 0u, 0u },
        { "Trap COMPUTE R0 | Probe ctxB COMPUTE R1 (other)",  TS_AMDGPU_HW_IP_COMPUTE, 0u, TS_AMDGPU_HW_IP_COMPUTE, 1u, 0u },
        { "Trap COMPUTE R0 | Probe ctxB GFX     R0 (other)",  TS_AMDGPU_HW_IP_COMPUTE, 0u, TS_AMDGPU_HW_IP_GFX,     0u, 0u },
        { "Trap GFX     R0 | Probe ctxB COMPUTE R0 (other)",  TS_AMDGPU_HW_IP_GFX,     0u, TS_AMDGPU_HW_IP_COMPUTE, 0u, 0u },
        { "Trap GFX     R0 | Probe ctxB GFX     R0 (same)",   TS_AMDGPU_HW_IP_GFX,     0u, TS_AMDGPU_HW_IP_GFX,     0u, 0u },
        { "Trap GFX     R0 | Probe ctxB GFX     R0 PREEMPT",  TS_AMDGPU_HW_IP_GFX,     0u, TS_AMDGPU_HW_IP_GFX,     0u, TS_AMDGPU_IB_FLAG_PREEMPT },
    };

    for (size_t c = 0; c < sizeof(iso_cases) / sizeof(iso_cases[0]); c++) {
        int trap_gfx  = (iso_cases[c].trap_ip == TS_AMDGPU_HW_IP_GFX);
        int probe_gfx = (iso_cases[c].probe_ip == TS_AMDGPU_HW_IP_GFX);
        ts_pm4_ib_t ib_trap, ib_probe;

        d32[0] = 0; /* trapped ready flag */
        d32[1] = 0; /* doorbell to release */
        d32[2] = 0; /* probe done */

        /* Trap IB at offset 0: write ready=1 -> WAIT_REG_MEM(d32[1] == 1) */
        ts_pm4_reset(&ib_trap, (uint8_t *)g->bos[ib_bo].cpu_ptr + 0u, 4096u);
        ts_pm4_write_data_ex(&ib_trap, trap_gfx, data_va + 0ULL, 1u, 5u, 1, 0u);
        emit_wait_mem_ex(&ib_trap, trap_gfx, 0, data_va + 4ULL, 1u, 0xFFFFFFFFu, 10u);
        ts_pm4_pad(&ib_trap, align);

        /* Probe IB at offset 4096: write probe_done=0x7777 */
        ts_pm4_reset(&ib_probe, (uint8_t *)g->bos[ib_bo].cpu_ptr + 4096u, 4096u);
        ts_pm4_write_data_ex(&ib_probe, probe_gfx, data_va + 8ULL, 0x7777u, 5u, 1, 0u);
        ts_pm4_pad(&ib_probe, align);

        uint64_t seq_trap = 0, seq_probe = 0;
        (void)ts_igpu_submit_ctx_at(g, g->ctx_id, iso_cases[c].trap_ip, iso_cases[c].trap_ring,
                                    ib_bo, 0ULL, ib_trap.pos, 0u, &seq_trap);

        /* Wait until GPU is ACTUALLY parked inside the trap */
        uint64_t lim = ts_igpu_now_ns() + 500000000ULL;
        while (__atomic_load_n(&d32[0], __ATOMIC_ACQUIRE) != 1u && ts_igpu_now_ns() < lim)
            ts_pause();

        /* Spawn thread to release trap after 15 ms */
        release_arg_t rarg = { &d32[1], 1u, 15u };
        pthread_t th;
        pthread_create(&th, NULL, delayed_release_thread, &rarg);

        /* Submit probe from ctx_b while trap is held! */
        uint64_t t0 = ts_igpu_now_ns();
        int src = ts_igpu_submit_ctx_at(g, ctx_b, iso_cases[c].probe_ip, iso_cases[c].probe_ring,
                                        ib_bo, 4096ULL, ib_probe.pos, iso_cases[c].probe_flags, &seq_probe);
        uint64_t t_sub = ts_igpu_now_ns();
        int wrc = (src == 0) ? ts_igpu_wait_cs_ctx(g, ctx_b, iso_cases[c].probe_ip, iso_cases[c].probe_ring,
                                                   seq_probe, 2000u, NULL) : -1;
        uint64_t t_done = ts_igpu_now_ns();

        pthread_join(th, NULL);
        (void)ts_igpu_wait_cs_ctx(g, g->ctx_id, iso_cases[c].trap_ip, iso_cases[c].trap_ring,
                                  seq_trap, 2000u, NULL);

        double sub_us  = (double)(t_sub - t0) / 1000.0;
        double wait_us = (double)(t_done - t0) / 1000.0;
        const char *verdict = (wait_us > 10000.0) ? "BLOCKED (serialized!)" : "INDEPENDENT (non-blocking!)";
        printf("  %-49s: cs=%6.1f us  rtt=%8.1f us  [%s] rc=%d/%d\n",
               iso_cases[c].name, sub_us, wait_us, verdict, src, wrc);
    }

    ts_igpu_ctx_free(g, ctx_b);
}

/* =========================================================================
 * SECTION 4: HARDWARE WAVE TRAP (s_trap) & WATCHDOG RING RESET COSTS
 * ========================================================================= */
static void decode_ctx_flags(uint64_t f, char *buf, size_t n)
{
    snprintf(buf, n, "0x%" PRIx64 " [%s%s%s%s]", f,
             (f & TS_AMDGPU_CTX_QUERY2_FLAGS_RESET) ? "RESET " : "",
             (f & TS_AMDGPU_CTX_QUERY2_FLAGS_GUILTY) ? "GUILTY " : "",
             (f & TS_AMDGPU_CTX_QUERY2_FLAGS_VRAMLOST) ? "VRAMLOST " : "",
             (f & TS_AMDGPU_CTX_QUERY2_FLAGS_RESET_IN_PROGRESS) ? "IN_PROG " : "");
}

static void test_ring_reset_on_ip(ts_igpu_t *g, int ib_bo, int data_bo, int vram_bo,
                                  uint32_t target_ip, const char *label)
{
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    int is_gfx = (target_ip == TS_AMDGPU_HW_IP_GFX);
    uint32_t other_ip   = is_gfx ? TS_AMDGPU_HW_IP_COMPUTE : TS_AMDGPU_HW_IP_GFX;
    uint32_t other_ring = 0u;
    int other_gfx = (other_ip == TS_AMDGPU_HW_IP_GFX);

    volatile uint32_t *d32  = (volatile uint32_t *)g->bos[data_bo].cpu_ptr;
    volatile uint32_t *vram = (volatile uint32_t *)g->bos[vram_bo].cpu_ptr;
    uint64_t data_va = g->bos[data_bo].gpu_va;
    uint32_t ctx_guilty = 0, ctx_inno = 0;

    printf("\n  --- %s Watchdog Ring Reset (stuck WAIT_REG_MEM) ---\n", label);
    vram[0] = 0x55AA1234u;
    vram[1] = 0xCAFE5678u;
    d32[0]  = 0u; /* never set to 0xDEAD! */
    d32[1]  = 0u; /* started marker */
    d32[2]  = 0u; /* innocent probe marker */

    (void)ts_igpu_ctx_alloc_prio(g, TS_AMDGPU_CTX_PRIORITY_NORMAL, &ctx_guilty);
    (void)ts_igpu_ctx_alloc_prio(g, TS_AMDGPU_CTX_PRIORITY_NORMAL, &ctx_inno);

    ts_pm4_ib_t ib_hang, ib_ok;
    ts_pm4_reset(&ib_hang, (uint8_t *)g->bos[ib_bo].cpu_ptr + 0u, 4096u);
    ts_pm4_write_data_ex(&ib_hang, is_gfx, data_va + 4ULL, 1u, 5u, 1, 0u);
    emit_wait_mem_ex(&ib_hang, is_gfx, 0, data_va + 0ULL, 0xDEADBEEFu, 0xFFFFFFFFu, 10u);
    ts_pm4_pad(&ib_hang, align);

    ts_pm4_reset(&ib_ok, (uint8_t *)g->bos[ib_bo].cpu_ptr + 4096u, 4096u);
    ts_pm4_write_data_ex(&ib_ok, other_gfx, data_va + 8ULL, 0x9999u, 5u, 1, 0u);
    ts_pm4_pad(&ib_ok, align);

    uint64_t seq_h = 0;
    uint64_t t_submit = ts_igpu_now_ns();
    int src = ts_igpu_submit_ctx_at(g, ctx_guilty, target_ip, 0u, ib_bo, 0ULL, ib_hang.pos, 0u, &seq_h);
    if (src != 0) {
        printf("  Failed to submit hang IB (errno=%d)\n", errno);
        ts_igpu_ctx_free(g, ctx_guilty);
        ts_igpu_ctx_free(g, ctx_inno);
        return;
    }

    /* Wait until GPU enters the hang */
    uint64_t lim = ts_igpu_now_ns() + 500000000ULL;
    while (__atomic_load_n(&d32[1], __ATOMIC_ACQUIRE) != 1u && ts_igpu_now_ns() < lim)
        ts_pause();
    uint64_t t_entered = ts_igpu_now_ns();

    /* While target ring is hung, probe the OTHER IP ring from ctx_inno */
    uint64_t seq_o = 0;
    uint64_t to0 = ts_igpu_now_ns();
    int o_sub = ts_igpu_submit_ctx_at(g, ctx_inno, other_ip, other_ring, ib_bo, 4096ULL, ib_ok.pos, 0u, &seq_o);
    int o_wait = (o_sub == 0) ? ts_igpu_wait_cs_ctx(g, ctx_inno, other_ip, other_ring, seq_o, 1000u, NULL) : -1;
    uint64_t to1 = ts_igpu_now_ns();
    printf("  Other-IP (%s) probe during hang: rc=%d/%d  rtt=%.1f us  marker=0x%x\n",
           other_gfx ? "GFX" : "COMPUTE", o_sub, o_wait, (double)(to1 - to0) / 1000.0, d32[2]);

    /* Now wait for kernel watchdog + queue/ring reset (up to 15s) */
    uint64_t status = 0;
    int wrc = ts_igpu_wait_cs_ctx(g, ctx_guilty, target_ip, 0u, seq_h, 15000u, &status);
    int werr = (wrc < 0) ? errno : 0;
    uint64_t t_reset_done = ts_igpu_now_ns();

    uint64_t fg = 0, fi = 0;
    (void)ts_igpu_ctx_query_state2(g, ctx_guilty, &fg);
    (void)ts_igpu_ctx_query_state2(g, ctx_inno, &fi);
    char bg[128], bi[128];
    decode_ctx_flags(fg, bg, sizeof(bg));
    decode_ctx_flags(fi, bi, sizeof(bi));

    /* Check if guilty context rejects new submits */
    ts_pm4_ib_t ib_post;
    ts_pm4_reset(&ib_post, (uint8_t *)g->bos[ib_bo].cpu_ptr + 8192u, 4096u);
    ts_pm4_write_data_ex(&ib_post, is_gfx, data_va + 12ULL, 0xAAAAu, 5u, 1, 0u);
    ts_pm4_pad(&ib_post, align);
    uint64_t seq_post = 0;
    int guilty_post_rc = ts_igpu_submit_ctx_at(g, ctx_guilty, target_ip, 0u, ib_bo, 8192ULL, ib_post.pos, 0u, &seq_post);
    int guilty_post_err = (guilty_post_rc != 0) ? errno : 0;

    /* Measure fresh-context recovery time on the SAME reset ring! */
    d32[3] = 0;
    uint64_t tr0 = ts_igpu_now_ns();
    uint32_t ctx_fresh = 0;
    int frc = ts_igpu_ctx_alloc_prio(g, TS_AMDGPU_CTX_PRIORITY_NORMAL, &ctx_fresh);
    uint64_t seq_f = 0;
    int fsub = (frc == 0) ? ts_igpu_submit_ctx_at(g, ctx_fresh, target_ip, 0u, ib_bo, 8192ULL, ib_post.pos, 0u, &seq_f) : -1;
    int fwait = (fsub == 0) ? ts_igpu_wait_cs_ctx(g, ctx_fresh, target_ip, 0u, seq_f, 3000u, NULL) : -1;
    uint64_t tr1 = ts_igpu_now_ns();

    int vram_intact = (vram[0] == 0x55AA1234u && vram[1] == 0xCAFE5678u);
    printf("  Watchdog + Reset total wall time: %.2f ms (enter=%.1f us, wait_rc=%d, errno=%d [%s], status=%" PRIu64 ")\n",
           (double)(t_reset_done - t_submit) / 1e6, (double)(t_entered - t_submit) / 1e3,
           wrc, werr, werr ? strerror(werr) : "OK", status);
    printf("  CTX_QUERY_STATE2 guilty  : %s\n", bg);
    printf("  CTX_QUERY_STATE2 innocent: %s\n", bi);
    printf("  Guilty ctx post-reset CS : rc=%d (errno=%d [%s])\n",
           guilty_post_rc, guilty_post_err, guilty_post_err ? strerror(guilty_post_err) : "OK");
    printf("  VRAM sentinel survival   : %s (0x%08x 0x%08x)\n",
           vram_intact ? "INTACT (per-queue soft reset!)" : "LOST (full reset!)", vram[0], vram[1]);
    printf("  Fresh-ctx recovery on %s: %.2f us (rc=%d/%d/%d, marker=0x%x)\n",
           label, (double)(tr1 - tr0) / 1000.0, frc, fsub, fwait, d32[3]);

    ts_igpu_ctx_free(g, ctx_fresh);
    ts_igpu_ctx_free(g, ctx_guilty);
    ts_igpu_ctx_free(g, ctx_inno);
}

static void bench_hw_trap_and_reset(ts_igpu_t *g, int ib_bo, int code_bo, int data_bo, int vram_bo)
{
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    volatile uint32_t *d32 = (volatile uint32_t *)g->bos[data_bo].cpu_ptr;
    uint64_t data_va = g->bos[data_bo].gpu_va;

    printf("\n=== SECTION 4: HARDWARE WAVE TRAP (s_trap 1) & WATCHDOG RING RESET COSTS ===\n");

    /* 4A. Test GFX11 s_trap 1 (SOPP op 0x10) with TBA=0 / TMA=0 on a dedicated context */
    {
        uint32_t ctx_t = 0;
        (void)ts_igpu_ctx_alloc_prio(g, TS_AMDGPU_CTX_PRIORITY_NORMAL, &ctx_t);
        (void)emit_strap_shader((uint32_t *)g->bos[code_bo].cpu_ptr, 1024);
        d32[0] = 0; d32[1] = 0; d32[2] = 0;

        ts_pm4_ib_t ib;
        ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, 4096u);
        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
        ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, data_va, 8u, 1u, 1u);
        ts_pm4_pad(&ib, align);

        uint64_t seq = 0;
        uint64_t t0 = ts_igpu_now_ns();
        (void)ts_igpu_submit_ctx_at(g, ctx_t, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, 0ULL, ib.pos, 0u, &seq);
        uint64_t status = 0;
        int wrc = ts_igpu_wait_cs_ctx(g, ctx_t, TS_AMDGPU_HW_IP_COMPUTE, 0u, seq, 15000u, &status);
        int werr = (wrc < 0) ? errno : 0;
        uint64_t t1 = ts_igpu_now_ns();
        uint64_t ft = 0;
        (void)ts_igpu_ctx_query_state2(g, ctx_t, &ft);
        char bt[128];
        decode_ctx_flags(ft, bt, sizeof(bt));
        printf("  GFX11 s_trap 1 (TBA=0/TMA=0): wall=%.2f ms  rc=%d errno=%d [%s]\n",
               (double)(t1 - t0) / 1e6, wrc, werr, werr ? strerror(werr) : "OK");
        printf("    pre_stamp=0x%08x  trap_cycles=%u  post_stamp=0x%08x  ctx_state=%s\n",
               d32[0], d32[1], d32[2], bt);
        ts_igpu_ctx_free(g, ctx_t);
    }

    /* 4B. Compute Ring Watchdog Queue Reset */
    test_ring_reset_on_ip(g, ib_bo, data_bo, vram_bo, TS_AMDGPU_HW_IP_COMPUTE, "COMPUTE Ring 0");

    /* 4C. GFX Ring Watchdog Queue Reset */
    test_ring_reset_on_ip(g, ib_bo, data_bo, vram_bo, TS_AMDGPU_HW_IP_GFX, "GFX Ring 0");
}

int main(int argc, char **argv)
{
    int do_reset = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--test-reset") == 0)
            do_reset = 1;
    }

    ts_igpu_t g;
    uint32_t vm_ib  = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_ib_uc = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_UC;
    uint32_t vm_uc  = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC;
    uint32_t vm_def = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint64_t gtt_av = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint64_t vram_av = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_ring_trap") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("=== GFX1103 RING TRAP, RING SCHEDULING & RING RESET RESEARCH SUITE ===\n");
    printf("  Device: 0x%04x, CUs=%u, compute_rings=0x%x, clock=%.3f MHz\n",
           g.dev_info.device_id, g.dev_info.cu_active_number,
           g.compute_ip.available_rings, (double)g.dev_info.gpu_counter_freq / 1000.0);

    int ib_bo     = ts_igpu_bo_alloc(&g, 128u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int dyn_ib_bo = ts_igpu_bo_alloc(&g, 128u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib_uc);
    int code_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int data_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int vram_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);

    if (ib_bo < 0 || dyn_ib_bo < 0 || code_bo < 0 || data_bo < 0 || vram_bo < 0) {
        fprintf(stderr, "BO allocation failed\n");
        ts_igpu_close(&g);
        return 1;
    }

    (void)emit_dyn_stamp_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);

    bench_kmd_ring_scheduling(&g, ib_bo, code_bo, data_bo);
    bench_ring_trap_submission(&g, ib_bo, dyn_ib_bo, code_bo, data_bo);
    bench_ring_trap_isolation(&g, ib_bo, data_bo);

    if (do_reset) {
        bench_hw_trap_and_reset(&g, ib_bo, code_bo, data_bo, vram_bo);
    } else {
        printf("\n  (Pass --test-reset to also run Section 4: s_trap & Compute/GFX watchdog ring reset tests)\n");
    }

    ts_igpu_close(&g);
    return 0;
}
