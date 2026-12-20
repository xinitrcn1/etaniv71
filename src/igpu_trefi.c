/*
 * igpu_trefi.c — Measure DRAM refresh rate (tREFI) directly on an AMD RDNA 3 iGPU
 *
 * Dispatches a hand-assembled GFX11 wave32 compute shader directly through
 * Linux amdgpu DRM ioctls + compute-ring PM4 packets (zero libdrm, Mesa,
 * Vulkan, ROCm, or shader compiler). The GPU CU polls a single uncached
 * (GLC|SLC|DLC + AMDGPU_VM_MTYPE_UC) DRAM address in a tight loop, recording
 * latency spikes with 64-bit hardware realtime clock timestamps.
 *
 * Compiles cleanly under both gcc/clang and xspe's tools/xcc (--standalone).
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <math.h>

#define IGPU_DEFAULT_PROBES     2000000
#define IGPU_DEFAULT_CALIB      100000
#define IGPU_DEFAULT_WARMUP     20000u
#define IGPU_CHUNK_PROBES       500000u
#define IGPU_DEFAULT_TREFI_US   3.9
#define IGPU_DEFAULT_MULT       1.6
#define IGPU_DEFAULT_DEBOUNCE   0.4
#define IGPU_OUT_HDR_BYTES      4096u
#define IGPU_MAX_RECORDS        500000u
#define IGPU_OUT_BO_BYTES       (IGPU_OUT_HDR_BYTES + (size_t)IGPU_MAX_RECORDS * sizeof(ts_igpu_record_t))

static int cmp_u32(const void *a, const void *b)
{
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va > vb) - (va < vb);
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  -d, --device PATH    DRM render node (default: auto /dev/dri/renderD128..191)\n"
            "      --domain DOM     Probe BO domain: vram or gtt (default: vram)\n"
            "      --clock MODE     Latency timer: cycles or realtime (default: realtime)\n"
            "  -n, --probes N       Total GPU probes (default: %d)\n"
            "      --calib N        Calibration GPU probes (default: %d)\n"
            "      --warmup N       Warmup GPU iterations per dispatch (default: %u)\n"
            "  -T, --threshold N    Manual latency spike threshold (default: auto)\n"
            "  -t, --trefi-us F     Expected tREFI in us (default: %.2f; DDR4: 7.8)\n"
            "  -m, --thresh-mult F  Auto threshold multiplier of median (default: %.1f)\n"
            "      --debounce-us F  Merge spikes closer than F us (default: %.1f, 0=off)\n"
            "      --capture-all    Single-pass capture (<= %u) with local-median detrend\n"
            "  -O, --offset N       Byte offset inside probe BO (default: 0)\n"
            "      --csv            Emit spike CSV (rt_ts,latency) to stdout\n"
            "  -h, --help           Show this help\n",
            prog, IGPU_DEFAULT_PROBES, IGPU_DEFAULT_CALIB, IGPU_DEFAULT_WARMUP,
            IGPU_DEFAULT_TREFI_US, IGPU_DEFAULT_MULT, IGPU_DEFAULT_DEBOUNCE,
            IGPU_MAX_RECORDS);
}

static int run_gpu_dispatch(ts_igpu_t *gpu,
                            int ib_bo,
                            int code_bo,
                            int out_bo,
                            uint64_t probe_va,
                            uint32_t n_probes,
                            uint32_t threshold,
                            uint32_t max_records,
                            uint32_t warmup,
                            ts_igpu_meta_t *out_meta)
{
    uint8_t *out_cpu = (uint8_t *)gpu->bos[out_bo].cpu_ptr;
    uint64_t out_va  = gpu->bos[out_bo].gpu_va;
    ts_igpu_trefi_args_t *args = (ts_igpu_trefi_args_t *)(out_cpu + 0x000u);
    volatile ts_igpu_meta_t *meta = (volatile ts_igpu_meta_t *)(out_cpu + 0x100u);
    ts_pm4_ib_t ib;
    uint32_t align;

    memset(args, 0, sizeof(*args));
    memset((void *)meta, 0, sizeof(*meta));

    args->probe_va    = probe_va;
    args->out_va      = out_va + IGPU_OUT_HDR_BYTES;
    args->n_probes    = n_probes;
    args->threshold   = threshold;
    args->max_records = max_records;
    args->warmup      = warmup;
    args->meta_va     = out_va + 0x100ULL;

    ts_pm4_reset(&ib, gpu->bos[ib_bo].cpu_ptr, gpu->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
    ts_pm4_dispatch_w32(&ib, gpu->bos[code_bo].gpu_va, out_va, 12u, 1u, 1u);
    ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    align = gpu->compute_ip.ib_size_alignment > 0 ? gpu->compute_ip.ib_size_alignment : 32u;
    ts_pm4_pad(&ib, align);

    ts_mfence();
    if (ts_igpu_submit(gpu, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos,
                       TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC) != 0)
        return -1;
    if (ts_igpu_wait_cs(gpu, TS_AMDGPU_HW_IP_COMPUTE, 0u, 10000ULL) != 0)
        return -1;
    ts_lfence();

    out_meta->magic       = meta->magic;
    out_meta->n_recorded  = meta->n_recorded;
    out_meta->ts_start    = meta->ts_start;
    out_meta->ts_end      = meta->ts_end;
    out_meta->probes_done = meta->probes_done;
    out_meta->flags       = meta->flags;

    if (out_meta->magic != 0x52444E33ULL) {
        fprintf(stderr, "igpu_trefi: bad kernel magic 0x%" PRIx64 " (expected 0x52444e33)\n",
                out_meta->magic);
        return -1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *dev_path = NULL;
    int use_vram = 1;
    int use_realtime_lat = 1;
    int n_probes = IGPU_DEFAULT_PROBES;
    int n_calib = IGPU_DEFAULT_CALIB;
    uint32_t warmup = IGPU_DEFAULT_WARMUP;
    uint32_t manual_threshold = 0;
    double trefi_us = IGPU_DEFAULT_TREFI_US;
    double thresh_mult = IGPU_DEFAULT_MULT;
    double debounce_us = IGPU_DEFAULT_DEBOUNCE;
    int capture_all = 0;
    uint64_t probe_offset = 0;
    int emit_csv = 0;
    int i;

    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if ((strcmp(arg, "-d") == 0 || strcmp(arg, "--device") == 0) && i + 1 < argc) {
            dev_path = argv[++i];
        } else if (strcmp(arg, "--domain") == 0 && i + 1 < argc) {
            const char *dom = argv[++i];
            if (strcmp(dom, "vram") == 0)      use_vram = 1;
            else if (strcmp(dom, "gtt") == 0)  use_vram = 0;
            else { fprintf(stderr, "Unknown domain: %s\n", dom); return 1; }
        } else if (strcmp(arg, "--clock") == 0 && i + 1 < argc) {
            const char *clk = argv[++i];
            if (strcmp(clk, "realtime") == 0)    use_realtime_lat = 1;
            else if (strcmp(clk, "cycles") == 0) use_realtime_lat = 0;
            else { fprintf(stderr, "Unknown clock mode: %s\n", clk); return 1; }
        } else if ((strcmp(arg, "-n") == 0 || strcmp(arg, "--probes") == 0) && i + 1 < argc) {
            n_probes = atoi(argv[++i]);
        } else if (strcmp(arg, "--calib") == 0 && i + 1 < argc) {
            n_calib = atoi(argv[++i]);
        } else if (strcmp(arg, "--warmup") == 0 && i + 1 < argc) {
            int w = atoi(argv[++i]);
            warmup = w > 0 ? (uint32_t)w : 0u;
        } else if ((strcmp(arg, "-T") == 0 || strcmp(arg, "--threshold") == 0) && i + 1 < argc) {
            manual_threshold = (uint32_t)strtoull(argv[++i], NULL, 0);
        } else if ((strcmp(arg, "-t") == 0 || strcmp(arg, "--trefi-us") == 0) && i + 1 < argc) {
            trefi_us = atof(argv[++i]);
        } else if ((strcmp(arg, "-m") == 0 || strcmp(arg, "--thresh-mult") == 0) && i + 1 < argc) {
            thresh_mult = atof(argv[++i]);
        } else if (strcmp(arg, "--debounce-us") == 0 && i + 1 < argc) {
            debounce_us = atof(argv[++i]);
        } else if (strcmp(arg, "--capture-all") == 0) {
            capture_all = 1;
        } else if ((strcmp(arg, "-O") == 0 || strcmp(arg, "--offset") == 0) && i + 1 < argc) {
            probe_offset = (uint64_t)strtoull(argv[++i], NULL, 0);
        } else if (strcmp(arg, "--csv") == 0) {
            emit_csv = 1;
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", arg);
            usage(argv[0]);
            return 1;
        }
    }

    if (capture_all && (uint32_t)n_probes > IGPU_MAX_RECORDS)
        n_probes = (int)IGPU_MAX_RECORDS;

    if (n_probes <= 0 || n_calib <= 0 || (uint32_t)n_calib > IGPU_MAX_RECORDS) {
        fprintf(stderr, "Invalid --probes or --calib (max calib=%u)\n", IGPU_MAX_RECORDS);
        return 1;
    }

    ts_igpu_t gpu;
    if (ts_igpu_open(&gpu, dev_path) != 0)
        return 1;

    if (ts_igpu_require_gc_major(&gpu, 11u, "igpu_trefi") != 0) {
        ts_igpu_close(&gpu);
        return 1;
    }

    double rt_khz = (double)gpu.dev_info.gpu_counter_freq;
    double rt_ghz = rt_khz / 1e6; /* ticks per ns */
    double expected_trefi_ticks = trefi_us * 1000.0 * rt_ghz;

    fprintf(stderr, "=== iGPU RDNA 3 DRAM tREFI PROBE ===\n");
    fprintf(stderr, "  Device:      %s (0x%04x, GC %u.%u, %u CUs, fusion=%d)\n",
            gpu.dev_path, gpu.dev_info.device_id,
            gpu.compute_ip.hw_ip_version_major, gpu.compute_ip.hw_ip_version_minor,
            gpu.dev_info.cu_active_number,
            (gpu.dev_info.ids_flags & TS_AMDGPU_IDS_FLAGS_FUSION) ? 1 : 0);
    fprintf(stderr, "  RT clock:    %.3f MHz (%.2f ns/tick)\n", rt_khz / 1000.0, 1.0 / rt_ghz);
    fprintf(stderr, "  Lat timer:   %s\n", use_realtime_lat ? "realtime (100 MHz const)" : "HW_REG_SHADER_CYCLES");
    fprintf(stderr, "  Domain:      %s (AMDGPU_VM_MTYPE_UC + GLC|SLC|DLC)\n", use_vram ? "VRAM" : "GTT");
    fprintf(stderr, "  Expected T:  %.2f us = %.1f RT ticks\n", trefi_us, expected_trefi_ticks);

    int ib_bo = ts_igpu_bo_alloc(&gpu, 65536u,
                                 TS_AMDGPU_GEM_DOMAIN_GTT,
                                 TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED |
                                     TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
                                 TS_AMDGPU_VM_PAGE_READABLE |
                                     TS_AMDGPU_VM_PAGE_EXECUTABLE |
                                     TS_AMDGPU_VM_MTYPE_NC);
    int code_bo = ts_igpu_bo_alloc(&gpu, 4096u,
                                   TS_AMDGPU_GEM_DOMAIN_VRAM,
                                   TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED |
                                       TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
                                   TS_AMDGPU_VM_PAGE_READABLE |
                                       TS_AMDGPU_VM_PAGE_EXECUTABLE |
                                       TS_AMDGPU_VM_MTYPE_NC);
    int probe_bo = ts_igpu_bo_alloc(&gpu, TS_SIZE_2M,
                                    use_vram ? TS_AMDGPU_GEM_DOMAIN_VRAM : TS_AMDGPU_GEM_DOMAIN_GTT,
                                    TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED |
                                        TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
                                    TS_AMDGPU_VM_PAGE_READABLE |
                                        TS_AMDGPU_VM_PAGE_WRITEABLE |
                                        TS_AMDGPU_VM_MTYPE_UC);
    int out_bo = ts_igpu_bo_alloc(&gpu, IGPU_OUT_BO_BYTES,
                                  TS_AMDGPU_GEM_DOMAIN_GTT,
                                  TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED |
                                      TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
                                  TS_AMDGPU_VM_PAGE_READABLE |
                                      TS_AMDGPU_VM_PAGE_WRITEABLE |
                                      TS_AMDGPU_VM_MTYPE_NC);

    if (ib_bo < 0 || code_bo < 0 || probe_bo < 0 || out_bo < 0) {
        ts_igpu_close(&gpu);
        return 1;
    }

    if (probe_offset + 4u > gpu.bos[probe_bo].size) {
        fprintf(stderr, "Offset %" PRIu64 " exceeds probe BO size %zu\n",
                probe_offset, gpu.bos[probe_bo].size);
        ts_igpu_close(&gpu);
        return 1;
    }

    /* Fill probe target with sentinel word */
    memset(gpu.bos[probe_bo].cpu_ptr, 0x42, 4096u);
    *(volatile uint32_t *)((uint8_t *)gpu.bos[probe_bo].cpu_ptr + probe_offset) = 0x5441494Cu;

    /* Assemble RDNA 3 shader directly into code_bo */
    memset(gpu.bos[code_bo].cpu_ptr, 0, 4096u);
    int code_dw = ts_rdna3_emit_trefi_kernel((uint32_t *)gpu.bos[code_bo].cpu_ptr, 1024, use_realtime_lat);
    fprintf(stderr, "  Shader:      %d dwords (%d bytes) @ va=0x%" PRIx64 "\n",
            code_dw, code_dw * 4, gpu.bos[code_bo].gpu_va);

    uint64_t probe_va = gpu.bos[probe_bo].gpu_va + probe_offset;
    const ts_igpu_record_t *recs =
        (const ts_igpu_record_t *)((const uint8_t *)gpu.bos[out_bo].cpu_ptr + IGPU_OUT_HDR_BYTES);

    const char *unit = use_realtime_lat ? "ticks" : "cyc";
    ts_igpu_record_t *spikes = (ts_igpu_record_t *)malloc((size_t)IGPU_MAX_RECORDS * sizeof(ts_igpu_record_t));
    if (spikes == NULL) {
        perror("malloc spikes");
        ts_igpu_close(&gpu);
        return 1;
    }

    uint32_t n_spikes = 0;
    uint64_t total_rt_ticks = 0;
    uint64_t total_done = 0;

    if (capture_all) {
        ts_igpu_meta_t pmeta;
        fprintf(stderr, "\n=== SINGLE-PASS iGPU CAPTURE (%d probes, local-median detrend) ===\n", n_probes);
        if (run_gpu_dispatch(&gpu, ib_bo, code_bo, out_bo, probe_va,
                             (uint32_t)n_probes, 0u, (uint32_t)n_probes, warmup, &pmeta) != 0) {
            free(spikes);
            ts_igpu_close(&gpu);
            return 1;
        }
        uint32_t n_rec = (uint32_t)pmeta.n_recorded;
        total_done = pmeta.probes_done;
        total_rt_ticks = (pmeta.ts_end >= pmeta.ts_start) ? (pmeta.ts_end - pmeta.ts_start) : 0ULL;

        /* Extract spikes exceeding thresh_mult * local 9-sample median */
        for (uint32_t k = 9u; k < n_rec; k++) {
            uint32_t win[9];
            for (int w = 0; w < 9; w++)
                win[w] = recs[k - 9u + (uint32_t)w].latency;
            qsort(win, 9u, sizeof(uint32_t), cmp_u32);
            uint32_t base = win[4];
            uint32_t thr  = (manual_threshold > 0u) ? manual_threshold
                                                    : (uint32_t)(thresh_mult * (double)base);
            if (recs[k].latency > thr && n_spikes < IGPU_MAX_RECORDS)
                spikes[n_spikes++] = recs[k];
        }
    } else {
        /* ---- Phase 1: Calibration ---- */
        ts_igpu_meta_t cmeta;
        fprintf(stderr, "\n=== CALIBRATING ON iGPU (%d probes) ===\n", n_calib);
        if (run_gpu_dispatch(&gpu, ib_bo, code_bo, out_bo, probe_va,
                             (uint32_t)n_calib, 0u, (uint32_t)n_calib, warmup, &cmeta) != 0) {
            free(spikes);
            ts_igpu_close(&gpu);
            return 1;
        }

        uint32_t n_cal_rec = (uint32_t)cmeta.n_recorded;
        if (n_cal_rec < 100u) {
            fprintf(stderr, "Calibration recorded too few samples (%u)\n", n_cal_rec);
            free(spikes);
            ts_igpu_close(&gpu);
            return 1;
        }

        uint32_t *cal_lats = (uint32_t *)malloc((size_t)n_cal_rec * sizeof(uint32_t));
        if (cal_lats == NULL) {
            perror("malloc cal_lats");
            free(spikes);
            ts_igpu_close(&gpu);
            return 1;
        }
        for (uint32_t k = 0; k < n_cal_rec; k++)
            cal_lats[k] = recs[k].latency;
        qsort(cal_lats, (size_t)n_cal_rec, sizeof(uint32_t), cmp_u32);

        uint32_t median = cal_lats[n_cal_rec / 2u];
        uint32_t p90    = cal_lats[(uint32_t)((double)n_cal_rec * 0.90)];
        uint32_t p99    = cal_lats[(uint32_t)((double)n_cal_rec * 0.99)];
        uint32_t p999   = cal_lats[(uint32_t)((double)n_cal_rec * 0.999)];
        uint32_t p9999  = cal_lats[(uint32_t)((double)n_cal_rec * 0.9999)];
        uint32_t threshold = (manual_threshold > 0u)
                                 ? manual_threshold
                                 : (uint32_t)(thresh_mult * (double)median);

        double cal_ms = (double)(cmeta.ts_end - cmeta.ts_start) / rt_khz;
        double ns_per_probe = (cal_ms * 1e6) / (double)cmeta.probes_done;

        fprintf(stderr, "  %u samples (%.2f ms, %.1f ns/probe, loaded=0x%08x):\n",
                n_cal_rec, cal_ms, ns_per_probe, recs[0].loaded_val);
        fprintf(stderr, "  median=%u p90=%u p99=%u p99.9=%u p99.99=%u %s\n",
                median, p90, p99, p999, p9999, unit);
        if (use_realtime_lat) {
            fprintf(stderr, "  median=%.1fns p90=%.1fns p99=%.1fns p99.9=%.1fns p99.99=%.1fns\n",
                    (double)median / rt_ghz, (double)p90 / rt_ghz,
                    (double)p99 / rt_ghz, (double)p999 / rt_ghz, (double)p9999 / rt_ghz);
        }

        int cal_above = 0;
        for (uint32_t k = 0; k < n_cal_rec; k++) {
            if (cal_lats[k] > threshold)
                cal_above++;
        }
        fprintf(stderr, "  Threshold: %u %s (%.2fx median) -> calib spikes: %d (%.3f%%)\n",
                threshold, unit, (median > 0u) ? ((double)threshold / (double)median) : 0.0,
                cal_above, 100.0 * (double)cal_above / (double)n_cal_rec);
        free(cal_lats);

        /* ---- Phase 2: Probing on iGPU (chunked to stay well under GPU TDR) ---- */
        uint32_t remaining = (uint32_t)n_probes;
        fprintf(stderr, "\n=== PROBING ON iGPU (%d probes) ===\n", n_probes);
        while (remaining > 0u && n_spikes < IGPU_MAX_RECORDS) {
            uint32_t chunk = (remaining > IGPU_CHUNK_PROBES) ? IGPU_CHUNK_PROBES : remaining;
            uint32_t room  = IGPU_MAX_RECORDS - n_spikes;
            ts_igpu_meta_t pmeta;

            if (run_gpu_dispatch(&gpu, ib_bo, code_bo, out_bo, probe_va,
                                 chunk, threshold, room, warmup, &pmeta) != 0) {
                free(spikes);
                ts_igpu_close(&gpu);
                return 1;
            }
            uint32_t got = (uint32_t)pmeta.n_recorded;
            if (got > room)
                got = room;
            if (got > 0u)
                memcpy(spikes + n_spikes, recs, (size_t)got * sizeof(ts_igpu_record_t));
            n_spikes       += got;
            total_done     += pmeta.probes_done;
            total_rt_ticks += (pmeta.ts_end >= pmeta.ts_start) ? (pmeta.ts_end - pmeta.ts_start) : 0ULL;
            remaining      -= chunk;
        }
    }

    /* Optional debounce: collapse adjacent probes belonging to one refresh stall */
    if (debounce_us > 0.0 && n_spikes > 1u) {
        uint64_t min_gap = (uint64_t)(debounce_us * 1000.0 * rt_ghz);
        uint32_t out_n = 1u;
        for (uint32_t k = 1u; k < n_spikes; k++) {
            if (spikes[k].rt_ts >= spikes[out_n - 1u].rt_ts + min_gap)
                spikes[out_n++] = spikes[k];
        }
        fprintf(stderr, "  Debounced (%.2f us): %u -> %u events\n", debounce_us, n_spikes, out_n);
        n_spikes = out_n;
    }

    double probe_s = (double)total_rt_ticks / (rt_khz * 1000.0);
    fprintf(stderr, "  Duration: %.3f s (%.1f ns/probe)\n",
            probe_s, (probe_s * 1e9) / (double)(total_done > 0 ? total_done : 1));
    fprintf(stderr, "  Spikes:   %u (%.4f%%)\n",
            n_spikes, 100.0 * (double)n_spikes / (double)(total_done > 0 ? total_done : 1));

    if (emit_csv) {
        printf("gpu_rt_ts,latency\n");
        for (uint32_t k = 0; k < n_spikes; k++)
            printf("%" PRIu64 ",%u\n", spikes[k].rt_ts, spikes[k].latency);
    }

    /* ---- Phase 3: Periodicity Analysis ---- */
    fprintf(stderr, "\n=== iGPU PERIODICITY ANALYSIS ===\n");
    if (n_spikes < 10u) {
        fprintf(stderr, "  Too few spikes (%u) for analysis\n", n_spikes);
        fprintf(stderr, "  VERDICT: INSUFFICIENT DATA\n");
        free(spikes);
        ts_igpu_close(&gpu);
        return 0;
    }

    uint32_t n_iv = n_spikes - 1u;
    double *intervals = (double *)malloc((size_t)n_iv * sizeof(double));
    if (intervals == NULL) {
        perror("malloc intervals");
        free(spikes);
        ts_igpu_close(&gpu);
        return 1;
    }

    uint32_t valid_iv = 0;
    for (uint32_t k = 0; k < n_iv; k++) {
        if (spikes[k + 1u].rt_ts > spikes[k].rt_ts) {
            double dt = (double)(spikes[k + 1u].rt_ts - spikes[k].rt_ts);
            /* Filter out inter-chunk dispatch gaps (> 500 us) */
            if (dt < 500.0 * 1000.0 * rt_ghz)
                intervals[valid_iv++] = dt;
        }
    }

    double T = expected_trefi_ticks;
    int count_1T = 0, count_2T = 0, count_3T = 0, count_other = 0;
    for (uint32_t k = 0; k < valid_iv; k++) {
        double iv = intervals[k];
        if (iv >= T * 0.85 && iv <= T * 1.15)       count_1T++;
        else if (iv >= T * 1.85 && iv <= T * 2.15)  count_2T++;
        else if (iv >= T * 2.85 && iv <= T * 3.15)  count_3T++;
        else                                        count_other++;
    }

    double denom = (valid_iv > 0u) ? (double)valid_iv : 1.0;
    double frac_1T = (double)count_1T / denom;
    double frac_2T = (double)count_2T / denom;
    double frac_3T = (double)count_3T / denom;
    double frac_h  = (double)(count_1T + count_2T + count_3T) / denom;

    fprintf(stderr, "  Expected tREFI: %.1f RT ticks (%.2f us)\n", T, trefi_us);
    fprintf(stderr, "  Intervals:      %u valid\n", valid_iv);
    fprintf(stderr, "  1T (+-15%%):     %d (%.1f%%)\n", count_1T, frac_1T * 100.0);
    fprintf(stderr, "  2T (+-15%%):     %d (%.1f%%)\n", count_2T, frac_2T * 100.0);
    fprintf(stderr, "  3T (+-15%%):     %d (%.1f%%)\n", count_3T, frac_3T * 100.0);
    fprintf(stderr, "  Other:          %d (%.1f%%)\n", count_other, 100.0 * (double)count_other / denom);
    fprintf(stderr, "  Harmonic total: %.1f%%\n", frac_h * 100.0);

    /* Fine histogram around 1T */
    {
        enum { HBINS = 200 };
        int hist[HBINS];
        double lo = T * 0.5, hi = T * 1.5;
        double bw = (hi - lo) / (double)HBINS;
        int pk = 0, pcnt = 0;
        memset(hist, 0, sizeof(hist));
        for (uint32_t k = 0; k < valid_iv; k++) {
            if (intervals[k] >= lo && intervals[k] < hi) {
                int b = (int)((intervals[k] - lo) / bw);
                if (b >= 0 && b < HBINS)
                    hist[b]++;
            }
        }
        for (int b = 0; b < HBINS; b++) {
            if (hist[b] > pcnt) { pcnt = hist[b]; pk = b; }
        }
        double pk_ticks = lo + ((double)pk + 0.5) * bw;
        double pk_us    = pk_ticks / (rt_ghz * 1000.0);
        fprintf(stderr, "\n  Histogram peak (near 1T): %.1f RT ticks (%.2f us), count=%d\n",
                pk_ticks, pk_us, pcnt);
        fprintf(stderr, "  Deviation from %.2f us:   %.1f%%\n",
                trefi_us, fabs(pk_ticks - T) / T * 100.0);
    }

    /* Wide scan [1.0 .. 16.0 us] in 0.05 us bins */
    {
        enum { WBINS = 300 };
        int wide[WBINS];
        double w_lo = 1.0, w_step = 0.05;
        int wpk = 0, wcnt = 0;
        memset(wide, 0, sizeof(wide));
        for (uint32_t k = 0; k < valid_iv; k++) {
            double us = intervals[k] / (rt_ghz * 1000.0);
            if (us >= w_lo && us < w_lo + WBINS * w_step) {
                int b = (int)((us - w_lo) / w_step);
                if (b >= 0 && b < WBINS)
                    wide[b]++;
            }
        }
        for (int b = 0; b < WBINS; b++) {
            if (wide[b] > wcnt) { wcnt = wide[b]; wpk = b; }
        }
        fprintf(stderr, "  Wide scan [1.0..16.0 us]: peak at %.2f us (count=%d)\n",
                w_lo + ((double)wpk + 0.5) * w_step, wcnt);
    }

    /* Spike latency summary */
    uint32_t lmin = UINT32_MAX, lmax = 0;
    double lsum = 0.0;
    for (uint32_t k = 0; k < n_spikes; k++) {
        if (spikes[k].latency < lmin) lmin = spikes[k].latency;
        if (spikes[k].latency > lmax) lmax = spikes[k].latency;
        lsum += (double)spikes[k].latency;
    }
    fprintf(stderr, "\n  Spike latency: min=%u avg=%.1f max=%u %s\n",
            lmin, lsum / (double)n_spikes, lmax, unit);
    if (use_realtime_lat) {
        fprintf(stderr, "  Spike latency: min=%.1f avg=%.1f max=%.1f ns\n",
                (double)lmin / rt_ghz, (lsum / (double)n_spikes) / rt_ghz, (double)lmax / rt_ghz);
    }

    fprintf(stderr, "\n");
    if (frac_h > 0.30) {
        fprintf(stderr, "  VERDICT: PERIODIC -- %.0f%% of iGPU intervals at tREFI harmonics!\n",
                frac_h * 100.0);
    } else if (frac_h > 0.15) {
        fprintf(stderr, "  VERDICT: WEAK SIGNAL -- %.0f%% at harmonics (borderline)\n",
                frac_h * 100.0);
    } else {
        fprintf(stderr, "  VERDICT: NO PERIODIC SIGNAL -- %.0f%% at harmonics\n",
                frac_h * 100.0);
    }

    free(intervals);
    free(spikes);
    ts_igpu_close(&gpu);
    return 0;
}
