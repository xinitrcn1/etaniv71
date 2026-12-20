/*
 * igpu_kmd_overhead.c — Decompose Linux amdgpu DRM kernel submission overhead
 *                       under Docker (seccomp-bpf, AMDGPU_CS ioctl, BO list
 *                       reservation, drm_sched wakeup, GPU exec, IRQ/WAIT_CS).
 *
 * Zero external libraries; compiles cleanly under both gcc and xspe tools/xcc.
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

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
    int i;
    qsort(vals, (size_t)n, sizeof(double), cmp_dbl);
    for (i = 0; i < n; i++)
        sum += vals[i];
    printf("  %-38s: min=%7.2f  p50=%7.2f  p90=%7.2f  p99=%7.2f  mean=%7.2f %s\n",
           label, vals[0], vals[n / 2],
           vals[(int)((double)n * 0.90)], vals[(int)((double)n * 0.99)],
           sum / (double)n, unit);
}

static void print_docker_seccomp(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    printf("=== ENVIRONMENT (/proc/self/status) ===\n");
    if (f == NULL) {
        printf("  (cannot open /proc/self/status)\n");
        return;
    }
    while (fgets(line, (int)sizeof(line), f) != NULL) {
        if (strncmp(line, "Seccomp", 7) == 0 ||
            strncmp(line, "NoNewPrivs", 10) == 0 ||
            strncmp(line, "CapEff", 6) == 0) {
            printf("  %s", line);
        }
    }
    fclose(f);
}

/* Calibrate CPU CLOCK_MONOTONIC <-> MEC EOP 99.81 MHz clock to <0.5 us.
 * Submits 32 warm 1-packet [RELEASE_TS(va+0)] IBs while CPU spins tightly on
 * d64[0] != 0. The minimum (t_seen - gts/rt_ghz) sample has minimal write-to-CPU
 * visibility jitter (~0.4 us), pinning the exact CPU<->EOP clock offset cleanly. */
static int calibrate_cpu_eop_clock(ts_igpu_t *g, int ib_bo, int out_bo,
                                   uint64_t *out_cpu_ns0, uint64_t *out_gpu_ts0,
                                   double *out_min_rtt_us)
{
    volatile uint64_t *d64 = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    uint64_t va = g->bos[out_bo].gpu_va;
    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    ts_pm4_ib_t ib;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double best_offset = 1e30;
    uint64_t best_cpu = 0, best_gpu = 0;
    uint64_t best_rtt = UINT64_MAX;
    int k;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_release_ts(&ib, va + 0ULL);
    ts_pm4_pad(&ib, align);

    for (k = 0; k < 32; k++) {
        __atomic_store_n(&d64[0], 0ULL, __ATOMIC_RELEASE);
        uint64_t t0 = ts_igpu_now_ns();
        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0)
            return -1;
        uint64_t lim = ts_igpu_now_ns() + 500000000ULL;
        while (__atomic_load_n(&d64[0], __ATOMIC_ACQUIRE) == 0ULL && ts_igpu_now_ns() < lim)
            ts_pause();
        uint64_t t1 = ts_igpu_now_ns();
        uint64_t gts = d64[0];
        if (k >= 4 && gts != 0ULL) {
            /* t1 is right after GPU wrote gts (~400 ns GTT visibility); minimum
             * (t1 - gts/rt_ghz) corresponds to the tightest zero-stall visibility! */
            double off = (double)t1 - ((double)gts / rt_ghz);
            if (off < best_offset) {
                best_offset = off;
                best_cpu = t1 - 400ULL; /* subtract ~400 ns GTT write->CPU visibility */
                best_gpu = gts;
            }
            if ((t1 - t0) < best_rtt)
                best_rtt = t1 - t0;
        }
    }
    (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
    *out_cpu_ns0    = best_cpu;
    *out_gpu_ts0    = best_gpu;
    *out_min_rtt_us = (double)best_rtt / 1000.0;
    return best_gpu != 0ULL ? 0 : -1;
}

static void bench_syscall_baselines(const ts_igpu_t *g)
{
    enum { N = 2000 };
    double v[N];
    int i;

    printf("\n=== SECTION 1: SYSCALL & DRM IOCTL BASELINES (UNDER DOCKER SECCOMP) ===\n");

    for (i = 0; i < N; i++) {
        uint64_t t0 = ts_igpu_now_ns();
        uint64_t t1 = ts_igpu_now_ns();
        v[i] = (double)(t1 - t0);
    }
    print_dist("clock_gettime(MONOTONIC) [vDSO/sys]", v, N, "ns");

    for (i = 0; i < N; i++) {
        uint64_t t0 = ts_igpu_now_ns();
        volatile pid_t p = getpid();
        (void)p;
        uint64_t t1 = ts_igpu_now_ns();
        v[i] = (double)(t1 - t0);
    }
    print_dist("getpid() [kernel + seccomp-bpf]", v, N, "ns");

    for (i = 0; i < N; i++) {
        struct ts_drm_version ver;
        char name[32];
        memset(&ver, 0, sizeof(ver));
        ver.name_len = sizeof(name) - 1u;
        ver.name = name;
        uint64_t t0 = ts_igpu_now_ns();
        (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_VERSION, &ver);
        uint64_t t1 = ts_igpu_now_ns();
        v[i] = (double)(t1 - t0);
    }
    print_dist("DRM_IOCTL_VERSION [DRM core ioctl]", v, N, "ns");

    for (i = 0; i < N; i++) {
        uint64_t gts = 0;
        uint64_t t0 = ts_igpu_now_ns();
        (void)ts_igpu_query_timestamp(g, &gts);
        uint64_t t1 = ts_igpu_now_ns();
        v[i] = (double)(t1 - t0);
    }
    print_dist("AMDGPU_INFO(TIMESTAMP) [KMD + reg]", v, N, "ns");
}

static void bench_stage_decomposition(ts_igpu_t *g, int ib_bo, int code_bo, int out_bo,
                                      uint64_t cpu_ns0, uint64_t gpu_ts0,
                                      int cold_sleep_us, int use_wait_cs, const char *title)
{
    enum { N = 128 };
    double cs_ioctl_us[N], sched_to_gpu_us[N], gpu_exec_us[N], tail_us[N], total_us[N];
    volatile uint64_t *d64 = (volatile uint64_t *)g->bos[out_bo].cpu_ptr;
    volatile uint32_t *d32 = (volatile uint32_t *)g->bos[out_bo].cpu_ptr;
    uint64_t va = g->bos[out_bo].gpu_va;
    double rt_ghz = (double)g->dev_info.gpu_counter_freq / 1e6;
    ts_pm4_ib_t ib;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    int i;

    (void)ts_igpu_emit_noop_kernel(g->compute_ip.hw_ip_version_major,
                                   (uint32_t *)g->bos[code_bo].cpu_ptr, 1024);

    /* IB: RELEASE_TS(t_gpu0) -> 1 noop shader -> CS_FLUSH -> RELEASE_TS(t_gpu1)
     * CPU spin mode waits directly on d64[1] != 0 (the EOP end timestamp itself!). */
    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_release_ts(&ib, va + 0ULL);
    ts_pm4_dispatch_gfx(&ib, g->compute_ip.hw_ip_version_major,
                        g->bos[code_bo].gpu_va, va + 64ULL, 4u, 1u, 1u);
    ts_pm4_release_ts(&ib, va + 8ULL);
    ts_pm4_pad(&ib, align);

    /* Warmup 4 submits */
    for (i = 0; i < 4; i++) {
        d64[0] = 0ULL; d64[1] = 0ULL;
        (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
        (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
    }

    for (i = 0; i < N; i++) {
        if (cold_sleep_us > 0)
            ts_sleep_us((uint64_t)cold_sleep_us);

        __atomic_store_n(&d64[0], 0ULL, __ATOMIC_RELEASE);
        __atomic_store_n(&d64[1], 0ULL, __ATOMIC_RELEASE);

        uint64_t t_enter = ts_igpu_now_ns();
        (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
        uint64_t t_cs_ret = ts_igpu_now_ns();

        uint64_t t_done;
        if (use_wait_cs) {
            (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
            t_done = ts_igpu_now_ns();
        } else {
            uint64_t lim = ts_igpu_now_ns() + 500000000ULL;
            while (__atomic_load_n(&d64[1], __ATOMIC_ACQUIRE) == 0ULL && ts_igpu_now_ns() < lim)
                ts_pause();
            t_done = ts_igpu_now_ns();
        }
        (void)d32;

        uint64_t g0 = d64[0];
        uint64_t g1 = d64[1];
        /* Convert GPU timestamps into CPU CLOCK_MONOTONIC ns */
        double g0_cpu_ns = (double)cpu_ns0 + ((double)((int64_t)(g0 - gpu_ts0)) / rt_ghz);
        double g1_cpu_ns = (double)cpu_ns0 + ((double)((int64_t)(g1 - gpu_ts0)) / rt_ghz);

        cs_ioctl_us[i]     = (double)(t_cs_ret - t_enter) / 1000.0;
        sched_to_gpu_us[i] = (g0_cpu_ns - (double)t_enter) / 1000.0;
        gpu_exec_us[i]     = (double)(g1 - g0) / (rt_ghz * 1000.0);
        tail_us[i]         = ((double)t_done - g1_cpu_ns) / 1000.0;
        total_us[i]        = (double)(t_done - t_enter) / 1000.0;
    }

    if (!use_wait_cs)
        (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);

    printf("\n=== %s (N=%d) ===\n", title, N);
    print_dist("1. AMDGPU_CS ioctl() in kernel", cs_ioctl_us, N, "us");
    print_dist("2. Submit enter -> GPU IB start", sched_to_gpu_us, N, "us");
    print_dist("3. GPU IB exec (1 noop shader)", gpu_exec_us, N, "us");
    print_dist(use_wait_cs ? "4. GPU EOP -> WAIT_CS return (IRQ)" : "4. GPU EOP -> CPU spin visibility",
               tail_us, N, "us");
    print_dist("TOTAL CPU->GPU->CPU round-trip", total_us, N, "us");
}

static void bench_bo_reservation_cost(void)
{
    static const int bo_counts[] = { 0, 1, 2, 4, 8, 12 };
    enum { N = 128 };
    double cs_us[N];

    printf("\n=== SECTION 3: AMDGPU_CS KERNEL COST VS BO_HANDLES RESERVATION COUNT ===\n");
    for (size_t ci = 0; ci < sizeof(bo_counts) / sizeof(bo_counts[0]); ci++) {
        int nbos = bo_counts[ci];
        ts_igpu_t g;
        if (ts_igpu_open(&g, NULL) != 0) return;

        int ib_bo = ts_igpu_bo_alloc(&g, 4096u, TS_AMDGPU_GEM_DOMAIN_GTT,
            TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
            TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
        /* Allocate nbos non-VM_ALWAYS_VALID BOs so AMDGPU_CHUNK_ID_BO_HANDLES is submitted */
        for (int b = 0; b < nbos; b++) {
            (void)ts_igpu_bo_alloc(&g, 4096u, TS_AMDGPU_GEM_DOMAIN_GTT,
                TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED,
                TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE);
        }

        ts_pm4_ib_t ib;
        ts_pm4_reset(&ib, g.bos[ib_bo].cpu_ptr, 4096u);
        ts_pm4_emit(&ib, TS_PM4_NOP_1DW);
        ts_pm4_pad(&ib, 32u);

        for (int i = 0; i < 4; i++) {
            (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
            (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
        }
        for (int i = 0; i < N; i++) {
            uint64_t t0 = ts_igpu_now_ns();
            (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
            uint64_t t1 = ts_igpu_now_ns();
            cs_us[i] = (double)(t1 - t0) / 1000.0;
            if ((i & 15) == 15)
                (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);
        }
        (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 1000u);

        char label[64];
        if (nbos == 0)
            snprintf(label, sizeof(label), "0 BO_HANDLES (VM_ALWAYS_VALID only)");
        else
            snprintf(label, sizeof(label), "%2d BO_HANDLES (ttm_eu_reserve_buffers)", nbos);
        print_dist(label, cs_us, N, "us");
        ts_igpu_close(&g);
    }
}

static void bench_ip_ring_overhead(ts_igpu_t *g, int ib_bo)
{
    enum { N = 128 };
    double cs_us[N], rtt_us[N];
    ts_pm4_ib_t ib;
    int i;

    printf("\n=== SECTION 4: COMPUTE RING VS GFX RING KERNEL SUBMIT OVERHEAD ===\n");
    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, 4096u);
    ts_pm4_emit(&ib, TS_PM4_NOP_1DW);
    ts_pm4_pad(&ib, 32u);

    uint32_t ips[2] = { TS_AMDGPU_HW_IP_COMPUTE, TS_AMDGPU_HW_IP_GFX };
    const char *names[2] = { "AMDGPU_HW_IP_COMPUTE (NOP IB)", "AMDGPU_HW_IP_GFX     (NOP IB)" };

    for (int k = 0; k < 2; k++) {
        for (i = 0; i < 4; i++) {
            (void)ts_igpu_submit(g, ips[k], 0u, ib_bo, ib.pos, 0u);
            (void)ts_igpu_wait_cs(g, ips[k], 0u, 1000u);
        }
        for (i = 0; i < N; i++) {
            uint64_t t0 = ts_igpu_now_ns();
            (void)ts_igpu_submit(g, ips[k], 0u, ib_bo, ib.pos, 0u);
            uint64_t t1 = ts_igpu_now_ns();
            (void)ts_igpu_wait_cs(g, ips[k], 0u, 1000u);
            uint64_t t2 = ts_igpu_now_ns();
            cs_us[i]  = (double)(t1 - t0) / 1000.0;
            rtt_us[i] = (double)(t2 - t0) / 1000.0;
        }
        char l1[64], l2[64];
        snprintf(l1, sizeof(l1), "%s cs_ioctl", names[k]);
        snprintf(l2, sizeof(l2), "%s cs+wait ", names[k]);
        print_dist(l1, cs_us, N, "us");
        print_dist(l2, rtt_us, N, "us");
    }
}

int main(void)
{
    ts_igpu_t g;
    uint64_t cpu_ns0 = 0, gpu_ts0 = 0;
    double cal_rtt_us = 0.0;

    print_docker_seccomp();
    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_range(&g, 9u, 11u, "igpu_kmd_overhead") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    int ib_bo = ts_igpu_bo_alloc(&g, 65536u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int code_bo = ts_igpu_bo_alloc(&g, 4096u, TS_AMDGPU_GEM_DOMAIN_VRAM,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_NC);
    int out_bo = ts_igpu_bo_alloc(&g, 4096u, TS_AMDGPU_GEM_DOMAIN_GTT,
        TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC);

    if (ib_bo < 0 || code_bo < 0 || out_bo < 0) {
        ts_igpu_close(&g);
        return 1;
    }

    if (calibrate_cpu_eop_clock(&g, ib_bo, out_bo, &cpu_ns0, &gpu_ts0, &cal_rtt_us) != 0) {
        fprintf(stderr, "EOP clock calibration failed\n");
        ts_igpu_close(&g);
        return 1;
    }
    printf("  GPU node: %s (0x%04x, GC %u.%u, RT=%.3f MHz, EOP clock-sync bracket=%.2f us)\n",
           g.dev_path, g.dev_info.device_id,
           g.compute_ip.hw_ip_version_major, g.compute_ip.hw_ip_version_minor,
           (double)g.dev_info.gpu_counter_freq / 1000.0, cal_rtt_us);

    bench_syscall_baselines(&g);

    bench_stage_decomposition(&g, ib_bo, code_bo, out_bo, cpu_ns0, gpu_ts0,
                              0, 1, "SECTION 2A: WARM SUBMIT + WAIT_CS DECOMPOSITION");
    bench_stage_decomposition(&g, ib_bo, code_bo, out_bo, cpu_ns0, gpu_ts0,
                              0, 0, "SECTION 2B: WARM SUBMIT + CPU SPIN DECOMPOSITION");
    bench_stage_decomposition(&g, ib_bo, code_bo, out_bo, cpu_ns0, gpu_ts0,
                              2000, 1, "SECTION 2C: COLD (2ms IDLE) SUBMIT + WAIT_CS DECOMPOSITION");

    bench_bo_reservation_cost();
    bench_ip_ring_overhead(&g, ib_bo);

    ts_igpu_close(&g);
    return 0;
}
