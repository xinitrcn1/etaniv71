/*
 * igpu_probe.c — Direct AMD iGPU PM4 writer & DRAM buffer probe (raw C99)
 *
 * Talks directly to /dev/dri/renderD* via Linux amdgpu DRM ioctls and GFX9/10/11
 * compute-ring PM4 packets (no libdrm, Mesa, Vulkan, or ROCm). Compiles cleanly
 * under both gcc/clang and xspe's tools/xcc.
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <math.h>

static int cmp_u64(const void *a, const void *b)
{
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  -d, --device PATH    DRM render node (default: auto /dev/dri/renderD128..191)\n"
            "      --domain DOM     Target BO domain: gtt or vram (default: gtt)\n"
            "      --uncached       Map target BO with AMDGPU_VM_MTYPE_UC (bypass GPU L2)\n"
            "  -w, --writes N       Number of GPU PM4 write+flush iterations (default: 256)\n"
            "  -n, --probes N       CPU clflush probes on mapped iGPU BO (0 to skip, default: 500000)\n"
            "  -t, --trefi-us F     Expected tREFI in us for BO probe (default: 3.9)\n"
            "  -m, --thresh-mult F  Spike threshold multiplier of median (default: 3.5)\n"
            "  -c, --core N         Pin CPU thread to core N\n"
            "  -h, --help           Show this help\n",
            prog);
}

int main(int argc, char **argv)
{
    const char *dev_path = NULL;
    int use_vram = 0;
    int uncached = 0;
    uint32_t n_writes = 256u;
    int n_probes = 500000;
    double trefi_us = 3.9;
    double thresh_mult = 3.5;
    int pin_core = -1;
    int i;

    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if ((strcmp(arg, "-d") == 0 || strcmp(arg, "--device") == 0) && i + 1 < argc) {
            dev_path = argv[++i];
        } else if (strcmp(arg, "--domain") == 0 && i + 1 < argc) {
            const char *dom = argv[++i];
            if (strcmp(dom, "vram") == 0)      use_vram = 1;
            else if (strcmp(dom, "gtt") == 0)  use_vram = 0;
            else {
                fprintf(stderr, "Unknown domain: %s (expected gtt or vram)\n", dom);
                return 1;
            }
        } else if (strcmp(arg, "--uncached") == 0) {
            uncached = 1;
        } else if ((strcmp(arg, "-w") == 0 || strcmp(arg, "--writes") == 0) && i + 1 < argc) {
            int w = atoi(argv[++i]);
            if (w < 1) w = 1;
            if (w > 2048) w = 2048;
            n_writes = (uint32_t)w;
        } else if ((strcmp(arg, "-n") == 0 || strcmp(arg, "--probes") == 0) && i + 1 < argc) {
            n_probes = atoi(argv[++i]);
        } else if ((strcmp(arg, "-t") == 0 || strcmp(arg, "--trefi-us") == 0) && i + 1 < argc) {
            trefi_us = atof(argv[++i]);
        } else if ((strcmp(arg, "-m") == 0 || strcmp(arg, "--thresh-mult") == 0) && i + 1 < argc) {
            thresh_mult = atof(argv[++i]);
        } else if ((strcmp(arg, "-c") == 0 || strcmp(arg, "--core") == 0) && i + 1 < argc) {
            pin_core = atoi(argv[++i]);
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", arg);
            usage(argv[0]);
            return 1;
        }
    }

    if (pin_core >= 0) {
        if (ts_pin_to_core(pin_core) != 0)
            perror("pin_to_core");
    }

    ts_igpu_t gpu;
    if (ts_igpu_open(&gpu, dev_path) != 0)
        return 1;

    if (gpu.compute_ip.hw_ip_version_major < 9u ||
        gpu.compute_ip.hw_ip_version_major > 11u) {
        fprintf(stderr, "igpu_probe: refusing to run on GC %u.%u (supports GFX9-GFX11 PM4)\n",
                gpu.compute_ip.hw_ip_version_major, gpu.compute_ip.hw_ip_version_minor);
        ts_igpu_close(&gpu);
        return 1;
    }

    fprintf(stderr, "=== AMDGPU DIRECT DEVICE ===\n");
    fprintf(stderr, "  Node:        %s (fd=%d, ctx=%u)\n", gpu.dev_path, gpu.fd, gpu.ctx_id);
    fprintf(stderr, "  Device ID:   0x%04x (family=%u, rev=%u, ext_rev=0x%x, fusion=%d)\n",
            gpu.dev_info.device_id, gpu.dev_info.family,
            gpu.dev_info.chip_rev, gpu.dev_info.external_rev,
            (gpu.dev_info.ids_flags & TS_AMDGPU_IDS_FLAGS_FUSION) ? 1 : 0);
    fprintf(stderr, "  Compute IP:  GC %u.%u, CUs=%u, wave=%u, rings=0x%x, ib_align=%u/%u\n",
            gpu.compute_ip.hw_ip_version_major, gpu.compute_ip.hw_ip_version_minor,
            gpu.dev_info.cu_active_number, gpu.dev_info.wave_front_size,
            gpu.compute_ip.available_rings,
            gpu.compute_ip.ib_start_alignment, gpu.compute_ip.ib_size_alignment);
    fprintf(stderr, "  GPU clock:   %u kHz (%.2f MHz)\n",
            gpu.dev_info.gpu_counter_freq, (double)gpu.dev_info.gpu_counter_freq / 1000.0);
    fprintf(stderr, "  Memory:      VRAM=%" PRIu64 " MiB (visible=%" PRIu64 " MiB), GTT=%" PRIu64 " MiB\n",
            gpu.mem_info.vram.total_heap_size >> 20,
            gpu.mem_info.cpu_accessible_vram.total_heap_size >> 20,
            gpu.mem_info.gtt.total_heap_size >> 20);

    uint64_t kmd_ts0 = 0, kmd_ts1 = 0;
    (void)ts_igpu_query_timestamp(&gpu, &kmd_ts0);

    /* Allocate 64 KiB command IB BO in GTT */
    int ib_bo = ts_igpu_bo_alloc(&gpu, 65536u,
                                 TS_AMDGPU_GEM_DOMAIN_GTT,
                                 TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED |
                                     TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
                                 TS_AMDGPU_VM_PAGE_READABLE |
                                     TS_AMDGPU_VM_PAGE_EXECUTABLE |
                                     TS_AMDGPU_VM_MTYPE_NC);
    if (ib_bo < 0) {
        ts_igpu_close(&gpu);
        return 1;
    }

    /* Allocate 2 MiB target BO in VRAM or GTT */
    uint64_t target_dom   = use_vram ? TS_AMDGPU_GEM_DOMAIN_VRAM : TS_AMDGPU_GEM_DOMAIN_GTT;
    uint64_t target_flags = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED |
                            TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint32_t target_vm    = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE |
                            (uncached ? TS_AMDGPU_VM_MTYPE_UC : TS_AMDGPU_VM_MTYPE_NC);

    int data_bo = ts_igpu_bo_alloc(&gpu, TS_SIZE_2M, target_dom, target_flags, target_vm);
    if (data_bo < 0) {
        ts_igpu_close(&gpu);
        return 1;
    }

    fprintf(stderr, "  IB BO:       handle=%u va=0x%" PRIx64 " cpu=%p (%zu bytes)\n",
            gpu.bos[ib_bo].handle, gpu.bos[ib_bo].gpu_va, gpu.bos[ib_bo].cpu_ptr, gpu.bos[ib_bo].size);
    fprintf(stderr, "  Target BO:   handle=%u va=0x%" PRIx64 " cpu=%p (%zu bytes, %s%s)\n",
            gpu.bos[data_bo].handle, gpu.bos[data_bo].gpu_va, gpu.bos[data_bo].cpu_ptr,
            gpu.bos[data_bo].size, use_vram ? "VRAM" : "GTT", uncached ? ", UC" : ", NC");

    /* Clear target header region from CPU before GPU writes */
    volatile uint32_t *data32 = (volatile uint32_t *)gpu.bos[data_bo].cpu_ptr;
    volatile uint64_t *data64 = (volatile uint64_t *)gpu.bos[data_bo].cpu_ptr;
    memset(gpu.bos[data_bo].cpu_ptr, 0, 4096u);

    /*
     * Target BO layout:
     *   +0x000 (16 B): 4-dword magic pattern written by PKT3_WRITE_DATA
     *   +0x040 (8 B):  64-bit EOP sentinel written by PKT3_RELEASE_MEM (DATA_SEL=2)
     *   +0x080 (8 B):  GPU start timestamp (PKT3_RELEASE_MEM DATA_SEL=3)
     *   +0x088 (8 B):  GPU end timestamp   (PKT3_RELEASE_MEM DATA_SEL=3)
     *   +0x1000 ...:   n_writes direct GPU-written dwords (64-byte stride = 1 cache line each)
     */
    const uint32_t magic[4] = { 0x5441494Cu, 0x534C4159u, 0xCAFEBABEu, 0xDEADBEEFu };
    const uint64_t sentinel = 0x1122334455667788ULL;
    uint64_t base_va = gpu.bos[data_bo].gpu_va;

    ts_pm4_ib_t ib;
    ts_pm4_reset(&ib, gpu.bos[ib_bo].cpu_ptr, gpu.bos[ib_bo].size);

    ts_pm4_write_data_n(&ib, base_va + 0x000ULL, magic, 4u);
    ts_pm4_release_ts(&ib, base_va + 0x080ULL);

    for (uint32_t k = 0; k < n_writes; k++) {
        uint64_t dst = base_va + 0x1000ULL + (uint64_t)k * 64ULL;
        ts_pm4_write_data32(&ib, dst, 0xA5000000u | k);
        ts_pm4_acquire_mem_gfx(&ib, gpu.compute_ip.hw_ip_version_major, TS_GCR_GL2_WB_INV);
    }

    ts_pm4_release_ts(&ib, base_va + 0x088ULL);
    ts_pm4_release_data64(&ib, base_va + 0x040ULL, sentinel);
    ts_pm4_pad(&ib, gpu.compute_ip.ib_size_alignment > 0 ? gpu.compute_ip.ib_size_alignment : 32u);

    uint32_t ib_dwords = ib.pos;
    ts_mfence();

    fprintf(stderr, "\n=== DIRECT PM4 COMPUTE-RING WRITE ===\n");
    fprintf(stderr, "  Submitting %u dwords (%u bytes) to AMDGPU_HW_IP_COMPUTE ring 0...\n",
            ib_dwords, ib_dwords * 4u);

    uint64_t host_t0 = ts_igpu_now_ns();
    if (ts_igpu_submit(&gpu, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib_dwords,
                       TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC) != 0) {
        ts_igpu_close(&gpu);
        return 1;
    }
    if (ts_igpu_wait_cs(&gpu, TS_AMDGPU_HW_IP_COMPUTE, 0u, 5000ULL) != 0) {
        ts_igpu_close(&gpu);
        return 1;
    }
    uint64_t host_t1 = ts_igpu_now_ns();
    (void)ts_igpu_query_timestamp(&gpu, &kmd_ts1);
    ts_lfence();

    /* Verify GPU writes */
    int mismatches = 0;
    for (int j = 0; j < 4; j++) {
        if (data32[j] != magic[j])
            mismatches++;
    }
    if (data64[0x040u / 8u] != sentinel)
        mismatches++;
    for (uint32_t k = 0; k < n_writes; k++) {
        uint32_t got = data32[(0x1000u + k * 64u) / 4u];
        if (got != (0xA5000000u | k))
            mismatches++;
    }

    uint64_t gpu_ts0 = data64[0x080u / 8u];
    uint64_t gpu_ts1 = data64[0x088u / 8u];
    double gpu_khz = (double)gpu.dev_info.gpu_counter_freq;
    double gpu_us  = (gpu_khz > 0.0 && gpu_ts1 >= gpu_ts0)
                         ? ((double)(gpu_ts1 - gpu_ts0) * 1000.0 / gpu_khz)
                         : 0.0;

    uint64_t gpu_dt = (gpu_ts1 >= gpu_ts0) ? (gpu_ts1 - gpu_ts0) : (uint64_t)0;
    uint64_t kmd_dt = (kmd_ts1 >= kmd_ts0) ? (kmd_ts1 - kmd_ts0) : (uint64_t)0;

    fprintf(stderr, "  Verification: %s (magic=0x%08x 0x%08x 0x%08x 0x%08x, sentinel=0x%016" PRIx64 ", %u writes, mismatches=%d)\n",
            mismatches == 0 ? "PASS" : "FAIL",
            data32[0], data32[1], data32[2], data32[3],
            data64[0x040u / 8u], n_writes, mismatches);
    fprintf(stderr, "  Host submit+wait: %.1f us\n", (double)(host_t1 - host_t0) / 1000.0);
    fprintf(stderr, "  GPU EOP clock:    t0=%" PRIu64 " t1=%" PRIu64 " delta=%" PRIu64 " ticks (%.2f us, %.1f ns/write+flush)\n",
            gpu_ts0, gpu_ts1, gpu_dt,
            gpu_us, (gpu_us * 1000.0) / (double)n_writes);
    fprintf(stderr, "  KMD timestamp:    %" PRIu64 " -> %" PRIu64 " (delta=%" PRIu64 " ticks)\n",
            kmd_ts0, kmd_ts1, kmd_dt);

    if (mismatches != 0) {
        ts_igpu_close(&gpu);
        return 2;
    }

    /* Optional CPU clflush probe directly on the mapped iGPU BO */
    if (n_probes > 0) {
        double tsc_ghz = ts_calibrate_tsc_ghz();
        volatile uint8_t *probe_addr = (volatile uint8_t *)gpu.bos[data_bo].cpu_ptr + 0x1000u;
        uint64_t *lats = (uint64_t *)malloc((size_t)n_probes * sizeof(uint64_t));
        uint64_t *spike_ts = (uint64_t *)malloc((size_t)n_probes * sizeof(uint64_t));

        if (lats != NULL && spike_ts != NULL) {
            int k, n_spikes = 0;
            uint64_t median, p90, p99, p999, thresh;

            fprintf(stderr, "\n=== CPU CLFLUSH PROBE ON MAPPED iGPU BO (%s) ===\n",
                    use_vram ? "VRAM" : "GTT");
            fprintf(stderr, "  TSC: %.3f GHz, probes=%d\n", tsc_ghz, n_probes);

            for (k = 0; k < 2000; k++)
                (void)ts_timed_load_u8(probe_addr, NULL);
            for (k = 0; k < n_probes; k++)
                lats[k] = ts_timed_load_u8(probe_addr, &spike_ts[k]);

            uint64_t *sorted = (uint64_t *)malloc((size_t)n_probes * sizeof(uint64_t));
            if (sorted != NULL) {
                memcpy(sorted, lats, (size_t)n_probes * sizeof(uint64_t));
                qsort(sorted, (size_t)n_probes, sizeof(uint64_t), cmp_u64);
                median = sorted[n_probes / 2];
                p90    = sorted[(int)((double)n_probes * 0.90)];
                p99    = sorted[(int)((double)n_probes * 0.99)];
                p999   = sorted[(int)((double)n_probes * 0.999)];
                thresh = (uint64_t)(thresh_mult * (double)median);
                free(sorted);

                int count_1T = 0, count_2T = 0, count_3T = 0;
                uint64_t prev_ts = 0;
                double T = trefi_us * 1000.0 * tsc_ghz;
                for (k = 0; k < n_probes; k++) {
                    if (lats[k] > thresh) {
                        if (n_spikes > 0) {
                            double iv = (double)(spike_ts[k] - prev_ts);
                            if (iv >= T * 0.85 && iv <= T * 1.15)      count_1T++;
                            else if (iv >= T * 1.85 && iv <= T * 2.15) count_2T++;
                            else if (iv >= T * 2.85 && iv <= T * 3.15) count_3T++;
                        }
                        prev_ts = spike_ts[k];
                        n_spikes++;
                    }
                }
                int n_iv = n_spikes > 1 ? (n_spikes - 1) : 1;
                fprintf(stderr, "  Latency: median=%" PRIu64 " (%.1fns) p90=%" PRIu64 " (%.1fns) "
                        "p99=%" PRIu64 " (%.1fns) p99.9=%" PRIu64 " (%.1fns)\n",
                        median, (double)median / tsc_ghz,
                        p90, (double)p90 / tsc_ghz,
                        p99, (double)p99 / tsc_ghz,
                        p999, (double)p999 / tsc_ghz);
                fprintf(stderr, "  Spikes (>%" PRIu64 " cyc): %d (%.3f%%), harmonics @ %.2f us: "
                        "1T=%d 2T=%d 3T=%d (%.1f%%)\n",
                        thresh, n_spikes, 100.0 * (double)n_spikes / (double)n_probes,
                        trefi_us, count_1T, count_2T, count_3T,
                        100.0 * (double)(count_1T + count_2T + count_3T) / (double)n_iv);
            }
        }
        free(lats);
        free(spike_ts);
    }

    ts_igpu_close(&gpu);
    return 0;
}
