/* ngpu_probe.c -- NVIDIA host/device latency probe via raw RM ioctls + a GPFIFO channel.
 *
 * Standalone companion to etaniv71's igpu_probe and the CUDA driver-API ngpu_probe, bypassing
 * CUDA entirely: no libcuda, no cuInit, no kernel-module headers. The probe talks to the
 * hardware directly (see ts_ngpu.h for the full citation):
 *
 *   - RM client/device/subdevice allocation and arch query over /dev/nvidiactl ioctls
 *   - a FERMI_VASPACE_A with sysmem/VRAM allocations DMA-mapped into it
 *   - a GPFIFO channel (PASCAL/AMPERE_CHANNEL_GPFIFO_A) under a TSG; the USERD (Pascal: the
 *     channel's BAR1 page; Turing+: a sysmem USERD) and USERMODE doorbell are plain MMIO stores
 *   - QMD launch descriptors (v1.07 Pascal / v3.00 Ampere-Ada) and compute pushbuffers
 *     (cache invalidate + SEND_PCAS_A + signalling + semaphore release)
 *
 * The measurement kernels are raw SASS blobs (tools/ngpu/gen_sass.sh) embedded in
 * ts_ngpu_sass.h -- the same PTX kernel bodies the CUDA probe JITs, assembled for sm_86
 * (CUDA 13 ptxas) and sm_61 (CUDA 12 ptxas) and launched through the QMD program address.
 * Kernel parameters travel in the QMD constant bank 0 at the cubin's EIATTR_PARAM_CBANK
 * offset (0x160 on sm_86, 0x140 on sm_61); the canaries below verify that at runtime.
 * The load/store buffers are VRAM (NV01_MEMORY_LOCAL_USER) like the CUDA probe's cuMemAlloc
 * memory, so the numbers compare directly; ngpu_init refills them with 1s (RM scrubs fresh
 * VRAM to zero, which would collapse the dependent chain onto one line).
 *
 * Measured (same labels and semantics as the CUDA probe):
 *   gpu_spin_kernel_ns           spin-kernel GPU duration (start/end globaltimer)
 *   gpu_load_dep_ns              dependent global-load chain latency (per load)
 *   gpu_store_membar_ns          store + membar.gl per-store latency
 *   gpu_store_plain_ns           plain store throughput (per store, no barrier)
 *   host_launch_sync_ns          raw kick + completion-wait round trip
 *   host_launch_only_ns          raw kick rate with a deep queue (no wait)
 *   host_clflush_mapped_ns       clflush+lfence per line on the sysmem mapping
 *
 * All kernels are single-threaded with bounded loops: nothing can hang. Every wait is
 * bounded; on timeout the probe prints GPGET/GPPUT/semaphore state and exits. Bootstrap
 * failures name the step. On exit the process closes its fds and lets the driver reclaim
 * the channel (no teardown ioctls that could block on a bad channel).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/types.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TS_NGPU_HAVE_CLFLUSH 1
#endif

#include "tailslayer/ts_ngpu.h"
#include "tailslayer/ts_ngpu_sass.h"

/* ---- control-BO layout (one sysmem BO: GPFIFO + sems + PBs + QMD + cb0 + code + I/O) ---- */

#define CTRL_BYTES   0x80000u            /* 512 KiB */
#define GP_ENTRIES   1024u
#define OFF_GP       0x0000u             /* GPFIFO entries: GP_ENTRIES * 8 */
#define OFF_SEM      0x2000u             /* channel semaphore (u32), PB-processed ack */
#define OFF_PB_INIT  0x2100u             /* init PB: compute-bind + sem release */
#define OFF_PB       0x3000u             /* launch PB slots: 512 * 0x100 */
#define PB_SLOTS     512u
#define PB_SLOT_SZ   0x100u
#define OFF_CB0      0x31000u            /* constant bank 0 (1 KiB, zeroed) */
#define CB0_BYTES    0x400u
#define OFF_CODE     0x32000u            /* SASS blobs (5 * 0x800 = 0x2800) */
#define OFF_OUT      0x35000u            /* loads/stores kernel result area (u64[8]) */
#define OFF_ARGS     0x35100u            /* args struct: {u64 buf; u64 out; u32 n; u32 pad} */
#define OFF_GTOUT    0x35200u            /* spin-kernel result area */
#define OFF_QSEM     0x35400u            /* kernel-completion semaphore (u64) */
#define OFF_QMD      0x40000u            /* QMD slots: 512 * 0x100 (one per PB slot) */

#define INIT_WAIT_MS   3000u
#define LAUNCH_WAIT_MS 2000u
#define DRAIN_WAIT_MS  8000u

/* ---- device state ---- */

typedef struct {
    int ctl_fd, dev_fd;
    uint32_t h_client, h_device, h_subdevice;
    uint32_t h_vaspace, h_virt, h_tsg, h_ctxshare, h_channel, h_compute;
    uint32_t h_userd, h_usermode, h_ctrl;
    uint32_t sm, compute_class, channel_class, gpfifo_fmt, qmd_major, usermode_class;
    uint32_t smem_max_kib, spa, work_token;
    uint32_t arch, impl;
    uint64_t ctrl_va;
    uint8_t *ctrl_map, *userd_map, *um_map;
    int userd_fd, um_fd;
    uint32_t gp_put;
    uint32_t seq;                        /* monotonic semaphore payloads */
    char driver_version[64];
    char gpu_name[80];
    uint32_t vendor_id, device_id;
    uint64_t vram_kib;
    uint32_t minor;
} ngpu_dev;

static ngpu_dev D;

/* kernel slots, filled at boot from the generated entry tables */
typedef struct {
    const ts_ngpu_sass_entry *ent;
    uint64_t code_va;
} ngpu_kernel;
static ngpu_kernel K_GT, K_LOADS, K_STORES, K_STORES_PLAIN, K_INIT;

/* data buffers: VRAM, GPU-only (like the CUDA probe's cuMemAlloc memory) */
static uint32_t h_buf_loads, h_buf_stores;
static uint64_t va_buf_loads, va_buf_stores;

/* host-mapped sysmem BO for the clflush & PCIe sysmem measurements */
static uint32_t h_clflush;
static uint64_t va_buf_sysmem;
static uint8_t *clflush_map;
static int clflush_fd;

static uint32_t pb_slot;                 /* rotating launch-PB slot */

/* ---- small helpers ---- */

static uint64_t now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void fail(const char *what, int step, long err)
{
    fprintf(stderr, "ngpu_probe: FAIL %s (step %d, err %ld)\n", what, step, err);
    fprintf(stderr, "ngpu_probe: leaving cleanup to driver fd-close; exiting\n");
    exit(1);
}

static void mem_fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static void write32(void *p, uint32_t v) { *(volatile uint32_t *)p = v; }
static void write64(void *p, uint64_t v) { *(volatile uint64_t *)p = v; }
static uint32_t read32(void *p) { return *(volatile uint32_t *)p; }
static uint64_t read64(void *p) { return *(volatile uint64_t *)p; }

/* ---- RM ioctl layer (NV_ESC numbers and wire structs in ts_ngpu.h) ---- */

static int rm_ioctl(void *arg, unsigned long req)
{
    int rc;
    do {
        rc = ioctl(D.ctl_fd, req, arg);
    } while (rc == -1 && (errno == EINTR || errno == EAGAIN));
    return rc;
}

static uint32_t next_handle = 0xD0000001u;

/* NV_ESC_RM_ALLOC (NVOS64): allocate HCLASS under HPARENT; returns the new handle or fails. */
static uint32_t rm_alloc_new(uint32_t hparent, uint32_t hclass, void *params, uint32_t psize, int step)
{
    struct ts_nv_os64_parameters p;
    memset(&p, 0, sizeof p);
    p.h_root = D.h_client;
    p.h_object_parent = hparent;
    p.h_object_new = (hclass == TS_NGPU_NV01_ROOT_CLIENT) ? 0u : next_handle++;
    p.h_class = hclass;
    p.p_alloc_parms = psize ? (uintptr_t)params : 0;
    p.params_size = psize;
    if (rm_ioctl(&p, TS_NGPU_IOCTL_RM_ALLOC) != 0)
        fail("RM_ALLOC ioctl", step, errno);
    if ((long)(int32_t)p.status != 0)
        fail("RM_ALLOC status", step, (long)(int32_t)p.status);
    return p.h_object_new;
}

static long rm_control(uint32_t hobject, uint32_t cmd, void *params, uint32_t psize)
{
    struct ts_nv_os54_parameters p;
    memset(&p, 0, sizeof p);
    p.h_client = D.h_client;
    p.h_object = hobject;
    p.cmd = cmd;
    p.params = psize ? (uintptr_t)params : 0;
    p.params_size = psize;
    if (rm_ioctl(&p, TS_NGPU_IOCTL_RM_CONTROL) != 0)
        return -1 - (long)errno;
    return (long)(int32_t)p.status;
}

/* NV_ESC_RM_MAP_MEMORY (NVOS33 with fd): register MEM for CPU mapping through MAP-FD. */
static long rm_map_memory(uint32_t hdev_or_sub, uint32_t hmem, uint64_t offset, uint64_t length,
                          uint32_t flags, int map_fd, uint64_t *lin)
{
    struct ts_nv_ioctl_nvos33_with_fd p;
    long st;
    memset(&p, 0, sizeof p);
    p.params.h_client = D.h_client;
    p.params.h_device = hdev_or_sub;
    p.params.h_memory = hmem;
    p.params.offset = offset;
    p.params.length = length;
    p.params.flags = flags;
    p.fd = map_fd;
    st = (rm_ioctl(&p, TS_NGPU_IOCTL_RM_MAP_MEMORY) == 0)
             ? (long)(int32_t)p.params.status : -1 - (long)errno;
    if (st == 0 && lin)
        *lin = p.params.p_linear_address;
    return st;
}

static uint64_t va_cursor;               /* bump VA cursor for FIXED_TRUE fallback (Pascal) */

/* NV_ESC_RM_MAP_MEMORY_DMA (NVOS46): map MEM into the VA space (HDMA) -> GPU VA. */
static long rm_map_dma(uint32_t hdma, uint32_t hmem, uint64_t offset, uint64_t length,
                       uint32_t flags, uint64_t *dma_off)
{
    struct ts_nv_os46_parameters p;
    long st;
    memset(&p, 0, sizeof p);
    p.h_client = D.h_client;
    p.h_device = D.h_device;
    p.h_dma = hdma;
    p.h_memory = hmem;
    p.offset = offset;
    p.length = length;
    if (!D.usermode_class && va_cursor != 0) {
        p.flags = flags | 0x00008000u; /* NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE */
        p.dma_offset = va_cursor;
    } else {
        p.flags = flags;
        p.dma_offset = 0;
    }
    st = (rm_ioctl(&p, TS_NGPU_IOCTL_RM_MAP_MEMORY_DMA) == 0)
             ? (long)(int32_t)p.status : -1 - (long)errno;
    if (st == 0) {
        if (dma_off)
            *dma_off = p.dma_offset;
        if (!D.usermode_class && va_cursor != 0)
            va_cursor = (va_cursor + length + 0xFFFFFull) & ~0xFFFFFull;
    }
    return st;
}

/* A fresh /dev/nvidiactl fd for one RM_MAP_MEMORY + mmap pair (the xspe pattern). */
static int open_map_fd(void)
{
    int fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (fd < 0)
        fail("open /dev/nvidiactl for mapping", 0, errno);
    return fd;
}

/* ---- GPFIFO submit, semaphore waits, QMD launch ---- */

/* Write a GPFIFO entry for [ctrl_va + PB_OFF, PB_BYTES), advance GPPUT, ring the doorbell.
 * Turing+ writes the USERMODE page after GPPUT; on Pascal the GPPUT write is the doorbell. */
static void submit_pb(uint32_t pb_off, uint32_t pb_bytes)
{
    uint32_t slot = D.gp_put;
    uint32_t next = (slot + 1 == GP_ENTRIES) ? 0 : slot + 1;
    uint64_t gp = ts_ngpu_gpfifo_encode(D.gpfifo_fmt, D.ctrl_va + pb_off, pb_bytes, 0);
    if (!gp)
        fail("GPFIFO encode", 0, 0);
    write64(D.ctrl_map + OFF_GP + (size_t)slot * 8u, gp);
    mem_fence();
    write32(D.userd_map + TS_NGPU_USERD_GPPUT, next);
    mem_fence();
    if (D.um_map)
        write32(D.um_map + TS_NGPU_NVC361_NOTIFY_CHANNEL_PENDING, D.work_token);
    D.gp_put = next;
}

/* Dump the QMD, cb0 head and code head on a timeout, to decode what the GPU saw. */
static void dump_state(void)
{
    const uint32_t *q = (const uint32_t *)(D.ctrl_map + OFF_QMD);
    const uint32_t *cb = (const uint32_t *)(D.ctrl_map + OFF_CB0);
    const uint32_t *code = (const uint32_t *)(D.ctrl_map + OFF_CODE);
    int i;
    fprintf(stderr, "ngpu_probe: ctrl_va=%#llx qmd_va=%#llx code_va=%#llx buf_loads=%#llx\n",
            (unsigned long long)D.ctrl_va,
            (unsigned long long)(D.ctrl_va + OFF_QMD),
            (unsigned long long)(K_INIT.ent ? K_INIT.code_va : 0),
            (unsigned long long)va_buf_loads);
    fprintf(stderr, "ngpu_probe: QMD:");
    for (i = 0; i < 64; i++)
        fprintf(stderr, " %08x", q[i]);
    fprintf(stderr, "\nngpu_probe: CB0[0x000..0x07f]:");
    for (i = 0; i < 32; i++)
        fprintf(stderr, " %08x", cb[i]);
    fprintf(stderr, "\nngpu_probe: CB0[param %#x]:", (unsigned)K_INIT.ent->param_base);
    for (i = (int)(K_INIT.ent->param_base / 4) - 4; i < (int)(K_INIT.ent->param_base / 4) + 8; i++)
        fprintf(stderr, " %08x", cb[i]);
    fprintf(stderr, "\nngpu_probe: CODE:");
    for (i = 0; i < 8; i++)
        fprintf(stderr, " %08x", code[i]);
    fprintf(stderr, "\n");
}

static void wait_sem32(uint32_t want, uint32_t timeout_ms, const char *what)
{
    uint64_t limit = now_ns() + (uint64_t)timeout_ms * 1000000ull;
    while (read32(D.ctrl_map + OFF_SEM) < want) {
        if (now_ns() >= limit) {
            fprintf(stderr,
                    "ngpu_probe: TIMEOUT %s (want %u sem %u gpget %u gpput %u qsem %llu)\n",
                    what, want, read32(D.ctrl_map + OFF_SEM),
                    read32(D.userd_map + TS_NGPU_USERD_GPGET),
                    read32(D.userd_map + TS_NGPU_USERD_GPPUT),
                    (unsigned long long)read64(D.ctrl_map + OFF_QSEM));
            dump_state();
            exit(1);
        }
    }
}

static void wait_sem64(uint64_t want, uint32_t timeout_ms, const char *what)
{
    uint64_t limit = now_ns() + (uint64_t)timeout_ms * 1000000ull;
    while (read64(D.ctrl_map + OFF_QSEM) < want) {
        if (now_ns() >= limit) {
            fprintf(stderr,
                    "ngpu_probe: TIMEOUT %s qsem (want %llu qsem %llu sem %u gpget %u gpput %u)\n",
                    what, (unsigned long long)want, (unsigned long long)read64(D.ctrl_map + OFF_QSEM),
                    read32(D.ctrl_map + OFF_SEM),
                    read32(D.userd_map + TS_NGPU_USERD_GPGET),
                    read32(D.userd_map + TS_NGPU_USERD_GPPUT));
            exit(1);
        }
    }
}

/* One QMD launch of kernel K with the constant bank 0 contents as left by the caller:
 * per-slot QMD (release = absolute payload D.seq) + PB (optional invalidate + PCAS + sem release),
 * submitted as one GPFIFO entry. Each rotating PB slot owns its own 256-byte QMD so deep-queue
 * bursts never overwrite an in-flight QMD. */
static void launch_ex(const ngpu_kernel *k, int invalidate_caches)
{
    uint32_t slot = pb_slot;
    uint32_t qmd_off = OFF_QMD + slot * 0x100u;
    uint8_t *q = D.ctrl_map + qmd_off;
    uint8_t *pb = D.ctrl_map + OFF_PB + (size_t)slot * PB_SLOT_SZ;
    uint32_t pay = ++D.seq;
    uint32_t n = 0;
    memset(q, 0, 256);
    ts_ngpu_qmd_init(q, D.qmd_major, D.compute_class, D.sm, k->code_va,
                     1, 1, 1, 1, 1, 1, k->ent->gprs, D.smem_max_kib);
    if (!invalidate_caches) {
        if (D.qmd_major == 1) {
            TS_NGPU_QMD_PUT(q, 0, 255, 250, 0);
        } else {
            TS_NGPU_QMD_PUT(q, 0, 191, 186, 0);
        }
    }
    ts_ngpu_qmd_set_cbuf(q, D.qmd_major, 0, D.ctrl_va + OFF_CB0, CB0_BYTES);
    ts_ngpu_qmd_set_release(q, D.qmd_major, 0, D.ctrl_va + OFF_QSEM, pay);
    ts_ngpu_qmd_set_shared(q, D.qmd_major, 0, 1);
    if (invalidate_caches) {
        n += ts_ngpu_pb_qmd_launch(pb + n, D.ctrl_va + qmd_off, D.qmd_major);
    } else {
        uint32_t *w = (uint32_t *)(pb + n);
        w[0] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SEND_PCAS_A, TS_NGPU_COMPUTE_SUBCH, 1);
        w[1] = (uint32_t)((D.ctrl_va + qmd_off) >> 8);
        if (D.qmd_major == 1 || D.qmd_major == 2) {
            w[2] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SEND_SIGNALING_PCAS_B,
                                     TS_NGPU_COMPUTE_SUBCH, 1);
            w[3] = 0x00000002u; /* SCHEDULE without INVALIDATE */
        } else {
            w[2] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SEND_SIGNALING_PCAS2_B,
                                     TS_NGPU_COMPUTE_SUBCH, 1);
            w[3] = 0x00000002u; /* NVRM_PCAS2_SCHEDULE (no invalidate/copy) */
        }
        n += 16;
    }
    n += ts_ngpu_pb_sem_release(pb + n, D.ctrl_va + OFF_SEM, pay);
    submit_pb(OFF_PB + slot * PB_SLOT_SZ, n);
    pb_slot = (slot + 1 == PB_SLOTS) ? 0 : slot + 1;
}

static void launch(const ngpu_kernel *k)
{
    launch_ex(k, 1);
}

/* Pushbuffer-only semaphore release (no QMD, no kernel): measures pure host->FE->host RTT. */
static void launch_sem_only(void)
{
    uint32_t slot = pb_slot;
    uint8_t *pb = D.ctrl_map + OFF_PB + (size_t)slot * PB_SLOT_SZ;
    uint32_t pay = ++D.seq;
    uint32_t n = ts_ngpu_pb_sem_release(pb, D.ctrl_va + OFF_SEM, pay);
    submit_pb(OFF_PB + slot * PB_SLOT_SZ, n);
    pb_slot = (slot + 1 == PB_SLOTS) ? 0 : slot + 1;
}

/* cb0 helpers: write VAL (n bytes) at CB0 byte OFF. */
static void cb0_set(uint32_t off, const void *v, uint32_t n)
{
    memcpy(D.ctrl_map + OFF_CB0 + off, v, n);
}

/* ---- bootstrap: RM client/device/subdevice, VA space, channel, doorbells, init PB ---- */

static void boot(void)
{
    struct ts_nv_ioctl_card_info_table ct;
    struct ts_nv_ioctl_rm_api_version ver;
    struct ts_nv_ioctl_register_fd rfd;
    struct ts_nv0080_alloc_parameters dev_p;
    struct ts_nv2080_alloc_parameters sub_p;
    struct ts_nv_rm_mc_arch_info arch;
    struct ts_nv_vaspace_alloc_params vas;
    struct ts_nv_memory_virtual_allocation_params virt;
    struct ts_nv_memory_allocation_params mem;
    struct ts_nv_channel_group_alloc_params tsg_p;
    struct ts_nv_ctxshare_alloc_params ctx_p;
    struct ts_nv_channel_alloc_params chan;
    struct ts_nv2080_ctrl_fb_get_info_v2_params fb;
    const ts_ngpu_sm_row *row;
    int i, fd, st;
    uint64_t lin, va_lo, va_hi;
    char devname[32];

    D.ctl_fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (D.ctl_fd < 0)
        fail("open /dev/nvidiactl", 1, errno);

    memset(&ver, 0, sizeof ver);
    ver.cmd = 50; /* NV_RM_API_VERSION_CMD_QUERY */
    if (rm_ioctl(&ver, TS_NGPU_IOCTL_CHECK_VERSION_STR) == 0) {
        memcpy(D.driver_version, ver.version_string, sizeof D.driver_version - 1);
        D.driver_version[sizeof D.driver_version - 1] = 0;
    } else {
        strcpy(D.driver_version, "?");
    }

    memset(&ct, 0, sizeof ct);
    if (rm_ioctl(&ct, TS_NGPU_IOCTL_CARD_INFO) != 0)
        fail("CARD_INFO", 2, errno);
    D.minor = 0xFFFFFFFFu;
    for (i = 0; i < 32; i++) {
        if (!ct.cards[i].valid)
            continue;
        if (ct.cards[i].pci_info.vendor_id != TS_NGPU_PCI_VENDOR_NVIDIA)
            continue;
        D.minor = ct.cards[i].minor_number;
        D.vendor_id = ct.cards[i].pci_info.vendor_id;
        D.device_id = ct.cards[i].pci_info.device_id;
        break;
    }
    if (D.minor == 0xFFFFFFFFu)
        fail("no NVIDIA card in CARD_INFO", 3, 0);

    snprintf(devname, sizeof devname, "/dev/nvidia%u", D.minor);
    D.dev_fd = open(devname, O_RDWR | O_CLOEXEC);
    if (D.dev_fd < 0)
        fail("open /dev/nvidiaN", 4, errno);
    memset(&rfd, 0, sizeof rfd);
    rfd.ctl_fd = D.ctl_fd;
    if (ioctl(D.dev_fd, TS_NGPU_IOCTL_REGISTER_FD, &rfd) != 0)
        fail("REGISTER_FD", 5, errno);

    D.h_client = rm_alloc_new(0, TS_NGPU_NV01_ROOT_CLIENT, NULL, 0, 6);
    memset(&dev_p, 0, sizeof dev_p);
    D.h_device = rm_alloc_new(D.h_client, TS_NGPU_NV01_DEVICE_0, &dev_p, sizeof dev_p, 7);
    memset(&sub_p, 0, sizeof sub_p);
    D.h_subdevice = rm_alloc_new(D.h_device, TS_NGPU_NV20_SUBDEVICE_0, &sub_p, sizeof sub_p, 8);

    memset(&arch, 0, sizeof arch);
    st = (int)rm_control(D.h_subdevice, TS_NGPU_NV2080_CTRL_CMD_MC_GET_ARCH_INFO, &arch, sizeof arch);
    if (st != 0)
        fail("MC_GET_ARCH_INFO", 9, st);
    D.arch = arch.architecture;
    D.impl = arch.implementation;
    D.sm = ts_ngpu_arch_sm(arch.architecture, arch.implementation);
    row = ts_ngpu_sm_row_for(D.sm);
    if (!row) {
        fprintf(stderr, "ngpu_probe: unsupported SM (arch %#x impl %#x)\n",
                arch.architecture, arch.implementation);
        exit(4);
    }
    D.compute_class = row->compute_class;
    D.channel_class = row->channel_class;
    D.gpfifo_fmt = row->gpfifo_fmt;
    D.qmd_major = row->qmd_major;
    D.smem_max_kib = row->smem_max_kib;
    D.spa = row->spa;
    D.usermode_class = row->usermode_class;

    if (D.sm != 86 && !(D.sm == 61 && TS_NGPU_SASS_HAS_SM61)) {
        fprintf(stderr, "ngpu_probe: no SASS blobs for sm%u (built for sm86/sm61)\n", D.sm);
        exit(4);
    }

    /* GPU name + VRAM size (informational) */
    {
        struct {
            uint32_t flags;
            uint8_t  name[256];
        } gn;
        memset(&gn, 0, sizeof gn);
        memset(D.gpu_name, 0, sizeof D.gpu_name);
        if (rm_control(D.h_subdevice, 0x20800110u /* GPU_GET_NAME_STRING */, &gn, sizeof gn) == 0 && gn.name[0]) {
            memcpy(D.gpu_name, gn.name, sizeof D.gpu_name - 1);
            D.gpu_name[sizeof D.gpu_name - 1] = 0;
        } else {
            char sn[64];
            memset(sn, 0, sizeof sn);
            if (rm_control(D.h_subdevice, 0x20800111u /* GPU_GET_SHORT_NAME_STRING */, sn, sizeof sn) == 0 && sn[0]) {
                memcpy(D.gpu_name, sn, sizeof sn - 1);
                D.gpu_name[sizeof sn - 1] = 0;
            }
        }
    }
    memset(&fb, 0, sizeof fb);
    fb.fb_info_list_size = 1;
    fb.fb_info_list[0] = TS_NGPU_NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE;
    if (rm_control(D.h_subdevice, TS_NGPU_NV2080_CTRL_CMD_FB_GET_INFO_V2, &fb, sizeof fb) == 0)
        D.vram_kib = fb.fb_info_list[1];

    /* VA space + virtual range (Pascal keeps everything below 4 GiB: 32-bit PROGRAM_OFFSET) */
    memset(&vas, 0, sizeof vas);
    D.h_vaspace = rm_alloc_new(D.h_device, TS_NGPU_FERMI_VASPACE_A, &vas, sizeof vas, 11);
    va_lo = (!D.usermode_class) ? 0x10000000ull : 0x200000000ull;
    va_hi = (!D.usermode_class) ? 0xFDFFFFFFull : 0xFFFFFFFFFFull;
    va_cursor = va_lo;
    memset(&virt, 0, sizeof virt);
    virt.offset = va_lo;
    virt.limit = va_hi;
    virt.h_vaspace = D.h_vaspace;
    D.h_virt = rm_alloc_new(D.h_device, TS_NGPU_NV01_MEMORY_VIRTUAL, &virt, sizeof virt, 12);

    /* USERD (Turing+): 4 KiB VRAM (NV01_MEMORY_LOCAL_USER) mapped to CPU via BAR1.
     * Sysmem USERD can fail RM_ALLOC(channel) with NV_ERR_INVALID_ADDRESS (30) when the
     * Linux allocator hands out a physical page outside RM's USERD address window; VRAM
     * USERD matches libcuda and succeeds deterministically. Pascal uses the channel's BAR1 page. */
    if (D.usermode_class) {
        memset(&mem, 0, sizeof mem);
        mem.owner = D.h_client;
        mem.type = TS_NGPU_NVOS32_TYPE_IMAGE;
        mem.flags = TS_NGPU_NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        mem.attr = TS_NGPU_NVOS32_ATTR_PAGE_SIZE_4KB;
        mem.attr2 = 0;
        mem.size = 4096;
        mem.alignment = 4096;
        D.h_userd = rm_alloc_new(D.h_device, TS_NGPU_NV01_MEMORY_LOCAL_USER, &mem, sizeof mem, 13);
        fd = open(devname, O_RDWR | O_CLOEXEC);
        if (fd < 0)
            fail("open /dev/nvidiaN for userd", 14, errno);
        st = (int)rm_map_memory(D.h_device, D.h_userd, 0, 4096, 0, fd, &lin);
        if (st != 0)
            fail("MAP_MEMORY userd", 14, st);
        D.userd_map = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (D.userd_map == MAP_FAILED)
            fail("mmap userd", 15, errno);
        D.userd_fd = fd;
        memset(D.userd_map, 0, 4096);
    }

    /* control BO: GPFIFO + sems + PBs + QMD + cb0 + code + I/O, sysmem + DMA-mapped */
    memset(&mem, 0, sizeof mem);
    mem.owner = D.h_client;
    mem.type = TS_NGPU_NVOS32_TYPE_IMAGE;
    mem.flags = TS_NGPU_NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
    mem.attr = TS_NGPU_NVOS32_ATTR_PAGE_SIZE_4KB | TS_NGPU_NVOS32_ATTR_LOCATION_PCI
             | TS_NGPU_NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS | TS_NGPU_NVOS32_ATTR_COHERENCY_CACHED;
    mem.attr2 = TS_NGPU_NVOS32_ATTR2_GPU_CACHEABLE_NO;
    mem.size = CTRL_BYTES;
    mem.alignment = 4096;
    D.h_ctrl = rm_alloc_new(D.h_device, TS_NGPU_NV01_MEMORY_SYSTEM, &mem, sizeof mem, 16);
    fd = open_map_fd();
    st = (int)rm_map_memory(D.h_device, D.h_ctrl, 0, CTRL_BYTES, 0, fd, &lin);
    if (st != 0)
        fail("MAP_MEMORY ctrl", 17, st);
    D.ctrl_map = mmap(NULL, CTRL_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (D.ctrl_map == MAP_FAILED)
        fail("mmap ctrl", 18, errno);
    memset(D.ctrl_map, 0, CTRL_BYTES);
    st = (int)rm_map_dma(D.h_virt, D.h_ctrl, 0, CTRL_BYTES,
                         TS_NGPU_NVOS46_FLAGS_CACHE_SNOOP_ENABLE, &D.ctrl_va);
    if (st != 0 || D.ctrl_va == 0)
        fail("MAP_DMA ctrl", 19, st);

    /* TSG + context share + GPFIFO channel */
    memset(&tsg_p, 0, sizeof tsg_p);
    tsg_p.h_vaspace = D.h_vaspace;
    tsg_p.engine_type = TS_NGPU_NV2080_ENGINE_TYPE_GR0;
    D.h_tsg = rm_alloc_new(D.h_device, TS_NGPU_KEPLER_CHANNEL_GROUP_A, &tsg_p, sizeof tsg_p, 20);
    memset(&ctx_p, 0, sizeof ctx_p);
    ctx_p.h_vaspace = D.h_vaspace;
    ctx_p.flags = 0; /* NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_SYNC */
    D.h_ctxshare = rm_alloc_new(D.h_tsg, TS_NGPU_FERMI_CONTEXT_SHARE_A, &ctx_p, sizeof ctx_p, 21);
    memset(&chan, 0, sizeof chan);
    chan.gp_fifo_offset = D.ctrl_va;
    chan.gp_fifo_entries = GP_ENTRIES;
    chan.h_context_share = D.h_ctxshare;
    chan.h_vaspace = 0;
    chan.h_userd_memory[0] = D.h_userd; /* 0 on Pascal: RM assigns the BAR1 slot */
    chan.userd_offset[0] = 0;
    chan.engine_type = TS_NGPU_NV2080_ENGINE_TYPE_GR0;
    D.h_channel = rm_alloc_new(D.h_tsg, D.channel_class, &chan, sizeof chan, 22);

    /* Pascal USERD: the channel's BAR1 page, mapped from the channel handle via /dev/nvidiaN. */
    if (!D.usermode_class) {
        size_t ulen = 512;
        fd = open(devname, O_RDWR | O_CLOEXEC);
        if (fd < 0)
            fail("open /dev/nvidiaN for channel userd", 23, errno);
        st = (int)rm_map_memory(D.h_subdevice, D.h_channel, 0, ulen, 0, fd, &lin);
        if (st != 0) {
            ulen = 4096;
            st = (int)rm_map_memory(D.h_subdevice, D.h_channel, 0, ulen, 0, fd, &lin);
        }
        if (st != 0)
            fail("MAP_MEMORY channel userd", 23, st);
        D.userd_map = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (D.userd_map == MAP_FAILED)
            fail("mmap channel userd", 24, errno);
        D.userd_fd = fd;
    }

    /* compute engine object under the channel */
    D.h_compute = rm_alloc_new(D.h_channel, D.compute_class, NULL, 0, 25);

    /* schedule the TSG + work submit token (Volta+ USERMODE) */
    {
        unsigned char en[3] = { 1, 0, 0 };
        st = (int)rm_control(D.h_tsg, TS_NGPU_NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, en, sizeof en);
        if (st != 0)
            fail("GPFIFO_SCHEDULE", 26, st);
    }
    if (D.usermode_class) {
        uint32_t tok = 0;
        st = (int)rm_control(D.h_channel,
                             TS_NGPU_NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tok, 4);
        if (st != 0)
            fail("GET_WORK_SUBMIT_TOKEN", 27, st);
        D.work_token = tok;
    }

    /* USERMODE doorbell page (Turing+), mapped through /dev/nvidiaN */
    if (D.usermode_class) {
        D.h_usermode = rm_alloc_new(D.h_subdevice, D.usermode_class, NULL, 0, 28);
        fd = open(devname, O_RDWR | O_CLOEXEC);
        if (fd < 0)
            fail("open /dev/nvidiaN for usermode", 29, errno);
        st = (int)rm_map_memory(D.h_subdevice, D.h_usermode, 0,
                                TS_NGPU_NVC361_NV_USERMODE_SIZE, 0, fd, &lin);
        if (st != 0)
            fail("MAP_MEMORY usermode", 30, st);
        D.um_map = mmap(NULL, TS_NGPU_NVC361_NV_USERMODE_SIZE,
                        PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (D.um_map == MAP_FAILED)
            fail("mmap usermode", 31, errno);
        D.um_fd = fd;
    }

    /* init pushbuffer: compute bind + semaphore release (payload 1); wait for the GPU */
    {
        uint8_t *pb = D.ctrl_map + OFF_PB_INIT;
        uint32_t n = ts_ngpu_pb_compute_bind(pb, D.compute_class, D.spa);
        uint64_t gp;
        n += ts_ngpu_pb_sem_release(pb + n, D.ctrl_va + OFF_SEM, 1);
        D.seq = 1;
        D.gp_put = 0;
        gp = ts_ngpu_gpfifo_encode(D.gpfifo_fmt, D.ctrl_va + OFF_PB_INIT, n, 0);
        if (!gp)
            fail("init GPFIFO encode", 32, 0);
        write64(D.ctrl_map + OFF_GP, gp);
        mem_fence();
        write32(D.userd_map + TS_NGPU_USERD_GPPUT, 1);
        mem_fence();
        if (D.um_map)
            write32(D.um_map + TS_NGPU_NVC361_NOTIFY_CHANNEL_PENDING, D.work_token);
        D.gp_put = 1;
        wait_sem32(1, INIT_WAIT_MS, "init");
    }
}

/* ---- kernel/buffer setup ---- */

static void setup_kernels(const uint8_t *blob, size_t blob_len,
                          const ts_ngpu_sass_entry *ents, int nents)
{
    int i;
    if (blob_len > 5 * 0x800u)
        fail("SASS blob larger than the code area", 0, 0);
    memcpy(D.ctrl_map + OFF_CODE, blob, blob_len);
    for (i = 0; i < nents; i++) {
        const ts_ngpu_sass_entry *e = &ents[i];
        ngpu_kernel *slot = NULL;
        if (!strcmp(e->name, "ngpu_gt")) slot = &K_GT;
        else if (!strcmp(e->name, "ngpu_loads")) slot = &K_LOADS;
        else if (!strcmp(e->name, "ngpu_stores")) slot = &K_STORES;
        else if (!strcmp(e->name, "ngpu_stores_plain")) slot = &K_STORES_PLAIN;
        else if (!strcmp(e->name, "ngpu_init")) slot = &K_INIT;
        if (!slot)
            continue;
        slot->ent = e;
        slot->code_va = D.ctrl_va + OFF_CODE + e->slot;
    }
    if (!K_GT.ent || !K_LOADS.ent || !K_STORES.ent || !K_STORES_PLAIN.ent || !K_INIT.ent)
        fail("missing SASS kernel entries", 0, 0);
}

/* NV01_MEMORY_LOCAL_USER (VRAM) allocation, DMA-mapped into the VA space; GPU-only. */
static uint64_t alloc_vram(uint64_t bytes, uint32_t *hmem, int step)
{
    struct ts_nv_memory_allocation_params ap;
    uint64_t va = 0;
    memset(&ap, 0, sizeof ap);
    ap.owner = D.h_client;
    ap.type = TS_NGPU_NVOS32_TYPE_IMAGE;
    ap.flags = TS_NGPU_NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
    ap.attr = TS_NGPU_NVOS32_ATTR_PAGE_SIZE_4KB; /* VIDMEM location is the default */
    ap.attr2 = 0;
    ap.size = bytes;
    ap.alignment = 4096;
    *hmem = rm_alloc_new(D.h_device, TS_NGPU_NV01_MEMORY_LOCAL_USER, &ap, sizeof ap, step);
    if (rm_map_dma(D.h_virt, *hmem, 0, bytes, TS_NGPU_NVOS46_FLAGS_CACHE_SNOOP_ENABLE, &va) != 0
        || va == 0)
        fail("MAP_DMA vram", step, 0);
    return va;
}

/* ---- measurements (same labels and semantics as the CUDA driver-API probe) ---- */

static int cmp64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void report3(const char *label, uint64_t *v, int n)
{
    qsort(v, (size_t)n, sizeof *v, cmp64);
    printf("%-26s med=%-10llu min=%-10llu max=%llu  (n=%d)\n",
           label, (unsigned long long)v[n / 2], (unsigned long long)v[0],
           (unsigned long long)v[n - 1], n);
}

static void measure_all(void)
{
    uint64_t per[256];
    uint64_t ov[8];
    int i, r, n;
    struct { uint64_t buf, out; uint32_t n, pad; } args;

    /* --- GPU-side: spin-kernel duration --- */
    {
        uint64_t gtout = D.ctrl_va + OFF_GTOUT;
        uint32_t spin = 65536;
        uint32_t pb0 = K_GT.ent->param_base;
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0 + 0, &gtout, 8);
        cb0_set(pb0 + 8, &spin, 4);
        n = 0;
        for (r = 0; r < 256; r++) {
            launch(&K_GT);
            wait_sem32(D.seq, LAUNCH_WAIT_MS, "spin");
            wait_sem64(D.seq, LAUNCH_WAIT_MS, "spin");
            memcpy(ov, D.ctrl_map + OFF_GTOUT, 64);
            per[n++] = ov[1] - ov[0];
        }
        printf("  gt out raw:");
        for (i = 0; i < 8; i++)
            printf(" %016llx", (unsigned long long)ov[i]);
        printf("  (d=%u)\n", (unsigned)(ov[2] >> 32));
        printf("  gt raw: gt_delta=%llu ns, clk_delta=%llu cycles (eff_sclk=%.3f GHz)\n",
               (unsigned long long)(ov[1] - ov[0]), (unsigned long long)(ov[4] - ov[3]),
               (ov[1] > ov[0]) ? ((double)(ov[4] - ov[3]) / (double)(ov[1] - ov[0])) : 0.0);
        printf("  spin kernel: %u dependent-add iterations\n", spin);
        if ((unsigned)(ov[2] >> 32) != spin)
            printf("  WARNING: canary d=%u != %u (parameter routing?)\n",
                   (unsigned)(ov[2] >> 32), spin);
        report3("gpu_spin_kernel_ns", per, n);
    }

    /* --- GPU-side: dependent load chain (VRAM and PCIe sysmem) --- */
    {
        const uint32_t N = 16384;
        uint64_t args_va = D.ctrl_va + OFF_ARGS;
        uint32_t pb0 = K_LOADS.ent->param_base;
        args.buf = va_buf_loads;
        args.out = D.ctrl_va + OFF_OUT;
        args.n = N;
        args.pad = 0;
        memcpy(D.ctrl_map + OFF_ARGS, &args, sizeof args);
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0 + 0, &args_va, 8);
        n = 0;
        for (r = 0; r < 16; r++) {
            launch(&K_LOADS);
            wait_sem32(D.seq, LAUNCH_WAIT_MS, "loads");
            wait_sem64(D.seq, LAUNCH_WAIT_MS, "loads");
            memcpy(ov, D.ctrl_map + OFF_OUT, 64);
            per[n++] = (ov[1] - ov[0]) / N;
        }
        printf("  loads raw: delta=%llu ns, canary_n=%u (expect %u)\n",
               (unsigned long long)(ov[1] - ov[0]), (unsigned)(uint32_t)ov[2], N);
        if ((unsigned)(uint32_t)ov[2] != N)
            printf("  WARNING: canary_n=%u != %u (parameter routing?)\n",
                   (unsigned)(uint32_t)ov[2], N);
        report3("gpu_load_dep_ns", per, n);

        /* Same dependent load chain against 4 MiB snooped PCIe sysmem */
        args.buf = va_buf_sysmem;
        memcpy(D.ctrl_map + OFF_ARGS, &args, sizeof args);
        n = 0;
        for (r = 0; r < 16; r++) {
            launch(&K_LOADS);
            wait_sem32(D.seq, LAUNCH_WAIT_MS, "loads_sysmem");
            wait_sem64(D.seq, LAUNCH_WAIT_MS, "loads_sysmem");
            memcpy(ov, D.ctrl_map + OFF_OUT, 64);
            per[n++] = (ov[1] - ov[0]) / N;
        }
        report3("gpu_load_dep_sysmem_ns", per, n);
    }

    /* --- GPU-side: store + membar.gl, and plain stores (VRAM and PCIe sysmem) --- */
    {
        const uint32_t N = 8192;
        uint64_t args_va = D.ctrl_va + OFF_ARGS;
        uint32_t pb0s = K_STORES.ent->param_base;
        uint32_t pb0p = K_STORES_PLAIN.ent->param_base;
        args.buf = va_buf_stores;
        args.out = D.ctrl_va + OFF_OUT;
        args.n = N;
        args.pad = 0;
        memcpy(D.ctrl_map + OFF_ARGS, &args, sizeof args);
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0s + 0, &args_va, 8);
        n = 0;
        for (r = 0; r < 16; r++) {
            launch(&K_STORES);
            wait_sem32(D.seq, LAUNCH_WAIT_MS, "stores");
            wait_sem64(D.seq, LAUNCH_WAIT_MS, "stores");
            memcpy(ov, D.ctrl_map + OFF_OUT, 64);
            per[n++] = (ov[1] - ov[0]) / N;
        }
        report3("gpu_store_membar_ns", per, n);
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0p + 0, &args_va, 8);
        n = 0;
        for (r = 0; r < 16; r++) {
            launch(&K_STORES_PLAIN);
            wait_sem32(D.seq, LAUNCH_WAIT_MS, "stores_plain");
            wait_sem64(D.seq, LAUNCH_WAIT_MS, "stores_plain");
            memcpy(ov, D.ctrl_map + OFF_OUT, 64);
            per[n++] = (ov[1] - ov[0]) / N;
        }
        report3("gpu_store_plain_ns", per, n);

        /* Same store tests against PCIe sysmem */
        args.buf = va_buf_sysmem;
        memcpy(D.ctrl_map + OFF_ARGS, &args, sizeof args);
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0s + 0, &args_va, 8);
        n = 0;
        for (r = 0; r < 16; r++) {
            launch(&K_STORES);
            wait_sem32(D.seq, LAUNCH_WAIT_MS, "stores_sysmem");
            wait_sem64(D.seq, LAUNCH_WAIT_MS, "stores_sysmem");
            memcpy(ov, D.ctrl_map + OFF_OUT, 64);
            per[n++] = (ov[1] - ov[0]) / N;
        }
        report3("gpu_store_membar_sys_ns", per, n);
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0p + 0, &args_va, 8);
        n = 0;
        for (r = 0; r < 16; r++) {
            launch(&K_STORES_PLAIN);
            wait_sem32(D.seq, LAUNCH_WAIT_MS, "stores_plain_sysmem");
            wait_sem64(D.seq, LAUNCH_WAIT_MS, "stores_plain_sysmem");
            memcpy(ov, D.ctrl_map + OFF_OUT, 64);
            per[n++] = (ov[1] - ov[0]) / N;
        }
        report3("gpu_store_plain_sys_ns", per, n);
    }

    /* --- host-side: pure GPFIFO semaphore-only round trip (no QMD) --- */
    {
        const int ITER = 1024;
        uint64_t per5[5];
        int n = 0;
        for (r = 0; r < 5; r++) {
            uint64_t t0 = now_ns();
            for (i = 0; i < ITER; i++) {
                launch_sem_only();
                wait_sem32(D.seq, LAUNCH_WAIT_MS, "sem_only");
            }
            uint64_t t1 = now_ns();
            per5[n++] = (t1 - t0) / (uint64_t)ITER;
        }
        report3("host_sem_only_sync_ns", per5, n);
    }

    /* --- host-side: launch + completion-wait round trip (with and without cache invalidate) --- */
    {
        const int ITER = 1024;
        uint64_t per5[5];
        uint64_t gtout = D.ctrl_va + OFF_GTOUT;
        uint32_t spin = 64;
        uint32_t pb0 = K_GT.ent->param_base;
        int n = 0;
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0 + 0, &gtout, 8);
        cb0_set(pb0 + 8, &spin, 4);
        for (r = 0; r < 5; r++) {
            uint64_t t0 = now_ns();
            for (i = 0; i < ITER; i++) {
                launch(&K_GT);
                wait_sem32(D.seq, LAUNCH_WAIT_MS, "launch_sync");
                wait_sem64(D.seq, LAUNCH_WAIT_MS, "launch_sync");
            }
            uint64_t t1 = now_ns();
            per5[n++] = (t1 - t0) / (uint64_t)ITER;
        }
        report3("host_launch_sync_ns", per5, n);

        n = 0;
        for (r = 0; r < 5; r++) {
            uint64_t t0 = now_ns();
            for (i = 0; i < ITER; i++) {
                launch_ex(&K_GT, 0);
                wait_sem32(D.seq, LAUNCH_WAIT_MS, "launch_sync_noinv");
                wait_sem64(D.seq, LAUNCH_WAIT_MS, "launch_sync_noinv");
            }
            uint64_t t1 = now_ns();
            per5[n++] = (t1 - t0) / (uint64_t)ITER;
        }
        report3("host_launch_noinv_ns", per5, n);
    }

    /* --- host-side: launch-only rate (deep queue, no wait; t1 taken before the drain) --- */
    {
        const int BURST = 512;
        uint64_t per5[5];
        uint64_t gtout = D.ctrl_va + OFF_GTOUT;
        uint32_t spin = 64;
        uint32_t pb0 = K_GT.ent->param_base;
        int n = 0;
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(pb0 + 0, &gtout, 8);
        cb0_set(pb0 + 8, &spin, 4);
        for (r = 0; r < 5; r++) {
            uint64_t t0 = now_ns();
            for (i = 0; i < BURST; i++)
                launch(&K_GT);
            uint64_t t1 = now_ns();
            wait_sem32(D.seq, DRAIN_WAIT_MS, "burst");
            wait_sem64(D.seq, DRAIN_WAIT_MS, "burst");
            per5[n++] = (t1 - t0) / (uint64_t)BURST;
        }
        report3("host_launch_only_ns", per5, n);
    }

    /* --- host-side: clflush+lfence on the sysmem mapping --- */
    {
        uint64_t per5[5];
        int n = 0;
#ifdef TS_NGPU_HAVE_CLFLUSH
        for (r = 0; r < 5; r++) {
            uint64_t t0 = now_ns();
            for (i = 0; i < 65536; i++) {
                _mm_clflush((char *)clflush_map + (size_t)i * 64);
                _mm_lfence();
            }
            uint64_t t1 = now_ns();
            per5[n++] = (t1 - t0) / 65536;
        }
        report3("host_clflush_mapped_ns", per5, n);
#else
        (void)n;
        printf("host_clflush_mapped_ns      skipped (no clflush on this target)\n");
#endif
    }
}

int main(void)
{
    boot();

    if (D.sm == 86)
        setup_kernels(ts_ngpu_sass_sm86, sizeof ts_ngpu_sass_sm86,
                      ts_ngpu_sass_entries_sm86,
                      (int)(sizeof ts_ngpu_sass_entries_sm86 / sizeof ts_ngpu_sass_entries_sm86[0]));
    else
        setup_kernels(ts_ngpu_sass_sm61, sizeof ts_ngpu_sass_sm61,
                      ts_ngpu_sass_entries_sm61,
                      (int)(sizeof ts_ngpu_sass_entries_sm61 / sizeof ts_ngpu_sass_entries_sm61[0]));

    va_buf_loads = alloc_vram(4u << 20, &h_buf_loads, 40);
    va_buf_stores = alloc_vram(1u << 20, &h_buf_stores, 41);

    /* fill buf_loads with 1s, like the CUDA probe's cuMemsetD32(buf_loads, 1, ...) */
    {
        uint64_t buf = va_buf_loads;
        uint32_t words = 1u << 20;
        memset(D.ctrl_map + OFF_CB0, 0, CB0_BYTES);
        cb0_set(K_INIT.ent->param_base + 0, &buf, 8);
        cb0_set(K_INIT.ent->param_base + 8, &words, 4);
        launch(&K_INIT);
        wait_sem32(D.seq, DRAIN_WAIT_MS, "init-fill");
        wait_sem64(D.seq, DRAIN_WAIT_MS, "init-fill");
    }

    /* clflush + PCIe sysmem BO: 4 MiB sysmem, CPU-mapped and GPU DMA-mapped */
    {
        struct ts_nv_memory_allocation_params mem;
        int fd;
        uint64_t lin;
        uint32_t *w, wi;
        memset(&mem, 0, sizeof mem);
        mem.owner = D.h_client;
        mem.type = TS_NGPU_NVOS32_TYPE_IMAGE;
        mem.flags = TS_NGPU_NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
        mem.attr = TS_NGPU_NVOS32_ATTR_PAGE_SIZE_4KB | TS_NGPU_NVOS32_ATTR_LOCATION_PCI
                 | TS_NGPU_NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS | TS_NGPU_NVOS32_ATTR_COHERENCY_CACHED;
        mem.attr2 = TS_NGPU_NVOS32_ATTR2_GPU_CACHEABLE_NO;
        mem.size = 4u << 20;
        mem.alignment = 4096;
        h_clflush = rm_alloc_new(D.h_device, TS_NGPU_NV01_MEMORY_SYSTEM, &mem, sizeof mem, 42);
        fd = open_map_fd();
        if (rm_map_memory(D.h_device, h_clflush, 0, 4u << 20, 0, fd, &lin) != 0)
            fail("MAP_MEMORY clflush", 43, 0);
        clflush_map = mmap(NULL, 4u << 20, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (clflush_map == MAP_FAILED)
            fail("mmap clflush", 44, errno);
        clflush_fd = fd;
        w = (uint32_t *)clflush_map;
        for (wi = 0; wi < (1u << 20); wi++)
            w[wi] = 1u;
        if (rm_map_dma(D.h_virt, h_clflush, 0, 4u << 20,
                       TS_NGPU_NVOS46_FLAGS_CACHE_SNOOP_ENABLE, &va_buf_sysmem) != 0
            || va_buf_sysmem == 0)
            fail("MAP_DMA sysmem", 45, 0);
    }

    printf("ngpu_probe: %s\n", D.gpu_name[0] ? D.gpu_name : "NVIDIA GPU");
    printf("  rm=%s, sm%u (arch %#x impl %#x), compute=%#x channel=%#x qmd=v%d, vram=%llu MiB, /dev/nvidia%u\n",
           D.driver_version, D.sm, D.arch, D.impl, D.compute_class, D.channel_class,
           D.qmd_major, (unsigned long long)(D.vram_kib >> 10), D.minor);
    printf("  raw RM path: no libcuda; SASS sm_%u blobs; doorbell=%s; params cbuf0+%#x\n",
           D.sm, D.usermode_class ? "USERMODE" : "BAR1 USERD", K_GT.ent->param_base);

    measure_all();
    return 0;
}
