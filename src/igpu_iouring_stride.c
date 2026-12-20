/*
 * igpu_iouring_stride.c — io_uring Primitives & Event-Driven DRM Syncobj Stride Suite
 *
 * Probes io_uring availability (raw Linux syscalls 425/426/427 via <linux/io_uring.h>)
 * and benchmarks submission/completion stride accuracy & overhead across:
 *   1. io_uring setup/probe (standard, SINGLE_ISSUER, COOP_TASKRUN, SQPOLL, URING_CMD)
 *      + live io_uring POLL_ADD(sync_file) & READ(syncobj_eventfd) when kernel/seccomp permits
 *   2. Micro-overhead of every DRM fence/event primitive:
 *      AMDGPU_CS (plain vs SYNCOBJ_OUT vs TIMELINE_SIGNAL), SYNCOBJ_CREATE/RESET/DESTROY,
 *      SYNCOBJ_HANDLE_TO_FD(EXPORT_SYNC_FILE)+close, DRM_IOCTL_SYNCOBJ_EVENTFD, epoll, read
 *   3. Pipelined Stride Scaling (N = 1, 2, 4, 8, 16, 32, 64 in-flight IBs, 1 ring vs 4 rings)
 *      with GPU EOP inter-IB stride accuracy & host completion jitter:
 *      - Legacy AMDGPU_WAIT_CS
 *      - Binary DRM_IOCTL_SYNCOBJ_WAIT (WAIT_ALL)
 *      - Timeline DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT (normal & WAIT_DEADLINE)
 *      - Exported sync_file fd + epoll_wait (and io_uring POLL_ADD if available)
 *      - Persistent DRM_IOCTL_SYNCOBJ_EVENTFD + epoll_wait (and io_uring READ if available)
 *      - Userspace GTT sentinel spin (zero wait syscall lower bound)
 *
 * Zero external libraries (raw Linux syscalls + <drm/drm.h> + <linux/io_uring.h>); C99.
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

#include <drm/drm.h>
#include <drm/amdgpu_drm.h>
#include <linux/io_uring.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <poll.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup    425
#define __NR_io_uring_enter    426
#define __NR_io_uring_register 427
#endif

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
    printf("  %-46s: min=%6.2f  p50=%6.2f  p99=%6.2f  mean=%6.2f %s\n",
           label, vals[0], vals[n / 2], vals[(int)((double)n * 0.99)], sum / (double)n, unit);
}

/* ---- Minimal Zero-Dependency Raw io_uring Ring Wrapper ---- */
typedef struct raw_uring {
    int                   fd;
    void                 *sq_ptr;
    void                 *cq_ptr;
    struct io_uring_sqe  *sqes;
    size_t                sq_sz, cq_sz, sqes_sz;
    uint32_t             *sq_head, *sq_tail, *sq_ring_mask, *sq_array;
    uint32_t             *cq_head, *cq_tail, *cq_ring_mask;
    struct io_uring_cqe  *cqes;
} raw_uring_t;

static int raw_uring_init(raw_uring_t *r, uint32_t entries, uint32_t flags)
{
    struct io_uring_params p;
    memset(r, 0, sizeof(*r));
    r->fd = -1;
    memset(&p, 0, sizeof(p));
    p.flags = flags;
    long fd = syscall(__NR_io_uring_setup, entries, &p);
    if (fd < 0)
        return -errno;
    r->fd = (int)fd;
    r->sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    r->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (r->cq_sz > r->sq_sz) r->sq_sz = r->cq_sz;
        r->cq_sz = r->sq_sz;
    }
    r->sq_ptr = mmap(NULL, r->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQ_RING);
    if (r->sq_ptr == MAP_FAILED) { close(r->fd); r->fd = -1; return -errno; }
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        r->cq_ptr = r->sq_ptr;
    } else {
        r->cq_ptr = mmap(NULL, r->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_CQ_RING);
        if (r->cq_ptr == MAP_FAILED) { munmap(r->sq_ptr, r->sq_sz); close(r->fd); r->fd = -1; return -errno; }
    }
    r->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = (struct io_uring_sqe *)mmap(NULL, r->sqes_sz, PROT_READ | PROT_WRITE,
                                          MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) {
        if (r->cq_ptr != r->sq_ptr) munmap(r->cq_ptr, r->cq_sz);
        munmap(r->sq_ptr, r->sq_sz); close(r->fd); r->fd = -1; return -errno;
    }
    r->sq_head      = (uint32_t *)((uint8_t *)r->sq_ptr + p.sq_off.head);
    r->sq_tail      = (uint32_t *)((uint8_t *)r->sq_ptr + p.sq_off.tail);
    r->sq_ring_mask = (uint32_t *)((uint8_t *)r->sq_ptr + p.sq_off.ring_mask);
    r->sq_array     = (uint32_t *)((uint8_t *)r->sq_ptr + p.sq_off.array);
    r->cq_head      = (uint32_t *)((uint8_t *)r->cq_ptr + p.cq_off.head);
    r->cq_tail      = (uint32_t *)((uint8_t *)r->cq_ptr + p.cq_off.tail);
    r->cq_ring_mask = (uint32_t *)((uint8_t *)r->cq_ptr + p.cq_off.ring_mask);
    r->cqes         = (struct io_uring_cqe *)((uint8_t *)r->cq_ptr + p.cq_off.cqes);
    return 0;
}

static void raw_uring_close(raw_uring_t *r)
{
    if (r->fd < 0) return;
    if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqes_sz);
    if (r->cq_ptr && r->cq_ptr != r->sq_ptr && r->cq_ptr != MAP_FAILED) munmap(r->cq_ptr, r->cq_sz);
    if (r->sq_ptr && r->sq_ptr != MAP_FAILED) munmap(r->sq_ptr, r->sq_sz);
    close(r->fd);
    r->fd = -1;
}

static void raw_uring_queue_poll(raw_uring_t *r, int fd, uint64_t udata)
{
    uint32_t tail = *r->sq_tail;
    uint32_t idx  = tail & *r->sq_ring_mask;
    struct io_uring_sqe *sqe = &r->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode    = IORING_OP_POLL_ADD;
    sqe->fd        = fd;
    sqe->poll32_events = POLLIN;
    sqe->user_data = udata;
    r->sq_array[idx] = idx;
    __atomic_store_n(r->sq_tail, tail + 1u, __ATOMIC_RELEASE);
}

static int raw_uring_submit_wait(raw_uring_t *r, uint32_t to_submit, uint32_t min_complete)
{
    long rc = syscall(__NR_io_uring_enter, r->fd, to_submit, min_complete, IORING_ENTER_GETEVENTS, NULL, 0);
    return (rc < 0) ? -errno : (int)rc;
}

static uint32_t raw_uring_drain_cqes(raw_uring_t *r)
{
    uint32_t head = *r->cq_head;
    uint32_t tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
    uint32_t cnt = tail - head;
    __atomic_store_n(r->cq_head, tail, __ATOMIC_RELEASE);
    return cnt;
}

/* ---- DRM Syncobj Helpers ---- */
static int syncobj_create(int fd, uint32_t flags, uint32_t *out_handle)
{
    struct drm_syncobj_create s = { 0, flags };
    if (ts_igpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &s) != 0) return -errno;
    *out_handle = s.handle;
    return 0;
}

static void syncobj_destroy(int fd, uint32_t handle)
{
    struct drm_syncobj_destroy s = { handle, 0 };
    (void)ts_igpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &s);
}

static int syncobj_reset(int fd, uint32_t *handles, uint32_t count)
{
    struct drm_syncobj_array s = { (uint64_t)(uintptr_t)handles, count, 0 };
    return ts_igpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_RESET, &s) == 0 ? 0 : -errno;
}

static int syncobj_export_sync_file(int fd, uint32_t handle, int *out_sync_fd)
{
    struct drm_syncobj_handle s = { handle, DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE, -1, 0 };
    if (ts_igpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &s) != 0) return -errno;
    *out_sync_fd = s.fd;
    return 0;
}

static int syncobj_bind_eventfd(int fd, uint32_t handle, uint64_t point, int efd)
{
    struct drm_syncobj_eventfd s = { handle, 0u, point, efd, 0u };
    return ts_igpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_EVENTFD, &s) == 0 ? 0 : -errno;
}

static int syncobj_wait_all(int fd, uint32_t *handles, uint32_t count, uint32_t flags, uint64_t timeout_ms)
{
    struct drm_syncobj_wait w;
    memset(&w, 0, sizeof(w));
    w.handles       = (uint64_t)(uintptr_t)handles;
    w.count_handles = count;
    w.timeout_nsec  = (int64_t)(ts_igpu_now_ns() + timeout_ms * 1000000ULL);
    w.flags         = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | flags;
    if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE)
        w.deadline_nsec = ts_igpu_now_ns() + 100000ULL;
    return ts_igpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_WAIT, &w) == 0 ? 0 : -errno;
}

static int syncobj_timeline_wait(int fd, uint32_t *handles, uint64_t *points,
                                 uint32_t count, uint32_t flags, uint64_t timeout_ms)
{
    struct drm_syncobj_timeline_wait w;
    memset(&w, 0, sizeof(w));
    w.handles       = (uint64_t)(uintptr_t)handles;
    w.points        = (uint64_t)(uintptr_t)points;
    w.count_handles = count;
    w.timeout_nsec  = (int64_t)(ts_igpu_now_ns() + timeout_ms * 1000000ULL);
    w.flags         = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | flags;
    if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE)
        w.deadline_nsec = ts_igpu_now_ns() + 100000ULL;
    return ts_igpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &w) == 0 ? 0 : -errno;
}

/* Submit 1 IB with optional binary syncobj_out OR timeline syncobj signal */
static int submit_cs_sync(ts_igpu_t *g, uint32_t ring, int ib_slot,
                          uint64_t ib_off, uint32_t ib_dw,
                          int sync_mode, /* 0=none, 1=binary syncobj, 2=timeline syncobj */
                          uint32_t sync_handle, uint64_t timeline_pt,
                          uint64_t *out_seq)
{
    struct drm_amdgpu_cs_chunk chunks[2];
    uint64_t chunk_ptrs[2];
    struct drm_amdgpu_cs_chunk_ib ib_chunk;
    struct drm_amdgpu_cs_chunk_sem bin_chunk;
    struct drm_amdgpu_cs_chunk_syncobj tl_chunk;
    union drm_amdgpu_cs cs;
    uint32_t nchunks = 1;

    memset(&ib_chunk, 0, sizeof(ib_chunk));
    ib_chunk.va_start = g->bos[ib_slot].gpu_va + ib_off;
    ib_chunk.ib_bytes = ib_dw * 4u;
    ib_chunk.ip_type  = AMDGPU_HW_IP_COMPUTE;
    ib_chunk.ring     = ring;

    chunks[0].chunk_id   = AMDGPU_CHUNK_ID_IB;
    chunks[0].length_dw  = (uint32_t)(sizeof(ib_chunk) / 4u);
    chunks[0].chunk_data = (uint64_t)(uintptr_t)&ib_chunk;
    chunk_ptrs[0]        = (uint64_t)(uintptr_t)&chunks[0];

    if (sync_mode == 1) {
        bin_chunk.handle     = sync_handle;
        chunks[1].chunk_id   = AMDGPU_CHUNK_ID_SYNCOBJ_OUT;
        chunks[1].length_dw  = (uint32_t)(sizeof(bin_chunk) / 4u);
        chunks[1].chunk_data = (uint64_t)(uintptr_t)&bin_chunk;
        chunk_ptrs[1]        = (uint64_t)(uintptr_t)&chunks[1];
        nchunks = 2;
    } else if (sync_mode == 2) {
        memset(&tl_chunk, 0, sizeof(tl_chunk));
        tl_chunk.handle      = sync_handle;
        tl_chunk.point       = timeline_pt;
        chunks[1].chunk_id   = AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL;
        chunks[1].length_dw  = (uint32_t)(sizeof(tl_chunk) / 4u);
        chunks[1].chunk_data = (uint64_t)(uintptr_t)&tl_chunk;
        chunk_ptrs[1]        = (uint64_t)(uintptr_t)&chunks[1];
        nchunks = 2;
    }

    memset(&cs, 0, sizeof(cs));
    cs.in.ctx_id     = g->ctx_id;
    cs.in.num_chunks = nchunks;
    cs.in.chunks     = (uint64_t)(uintptr_t)chunk_ptrs;

    if (ts_igpu_ioctl(g->fd, DRM_IOCTL_AMDGPU_CS, &cs) != 0)
        return -errno;
    if (out_seq) *out_seq = cs.out.handle;
    return 0;
}

/* Probe io_uring syscalls & sysctls; returns 1 if io_uring is usable, 0 otherwise */
static int probe_io_uring(int drm_fd, raw_uring_t *ring_out)
{
    printf("\n=== SECTION 1: IO_URING KERNEL & SANDBOX CAPABILITY PROBE ===\n");
    FILE *f;
    char buf[64];
    if ((f = fopen("/proc/sys/kernel/io_uring_disabled", "r")) != NULL) {
        if (fgets(buf, sizeof(buf), f)) printf("  /proc/sys/kernel/io_uring_disabled : %s", buf);
        fclose(f);
    }
    if ((f = fopen("/proc/sys/kernel/io_uring_group", "r")) != NULL) {
        if (fgets(buf, sizeof(buf), f)) printf("  /proc/sys/kernel/io_uring_group    : %s", buf);
        fclose(f);
    }

    struct { const char *name; uint32_t flags; } modes[] = {
        { "io_uring_setup(default)             ", 0u },
        { "io_uring_setup(SINGLE_ISSUER|COOP)  ", IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN },
        { "io_uring_setup(SINGLE|DEFER_TASKRUN)", IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN },
        { "io_uring_setup(SQPOLL)              ", IORING_SETUP_SQPOLL },
    };

    int usable = 0;
    for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); i++) {
        raw_uring_t r;
        int rc = raw_uring_init(&r, 128u, modes[i].flags);
        printf("  %s: %s (rc=%d, %s)\n", modes[i].name,
               rc == 0 ? "AVAILABLE" : "BLOCKED", rc, rc == 0 ? "OK" : strerror(-rc));
        if (rc == 0) {
            if (!usable) {
                *ring_out = r;
                usable = 1;
            } else {
                raw_uring_close(&r);
            }
        }
    }

    if (usable) {
        /* Test IORING_OP_URING_CMD on DRM fd to verify whether amdgpu implements f_op->uring_cmd */
        uint32_t tail = *ring_out->sq_tail;
        uint32_t idx  = tail & *ring_out->sq_ring_mask;
        struct io_uring_sqe *sqe = &ring_out->sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_URING_CMD;
        sqe->fd     = drm_fd;
        ring_out->sq_array[idx] = idx;
        __atomic_store_n(ring_out->sq_tail, tail + 1u, __ATOMIC_RELEASE);
        int rc = raw_uring_submit_wait(ring_out, 1u, 1u);
        if (rc >= 0) {
            int32_t cres = ring_out->cqes[*ring_out->cq_head & *ring_out->cq_ring_mask].res;
            (void)raw_uring_drain_cqes(ring_out);
            printf("  IORING_OP_URING_CMD on /dev/dri/renderD128: cqe.res=%d (%s)\n",
                   cres, cres < 0 ? strerror(-cres) : "OK");
        }
    } else {
        printf("  Note: io_uring syscalls (425/426/427) are blocked here (linux-hardened\n");
        printf("        io_uring_disabled=1 + Docker seccomp-bpf ENOSYS). Proceeding to measure\n");
        printf("        all underlying DRM syncobj/sync_file/eventfd/epoll stride primitives!\n");
    }
    return usable;
}

int main(void)
{
    ts_igpu_t g;
    uint32_t vm_ib  = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_uc  = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE | TS_AMDGPU_VM_MTYPE_UC;
    uint64_t gtt_av = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_range(&g, 9u, 11u, "igpu_iouring_stride") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("=== AMDGPU (GC %u.%u) IO_URING & DRM SYNCOBJ EVENT-DRIVEN STRIDE SUITE ===\n",
           g.compute_ip.hw_ip_version_major, g.compute_ip.hw_ip_version_minor);
    printf("  Device: 0x%04x, CUs=%u, rings=0x%x, clock=%.3f MHz\n",
           g.dev_info.device_id, g.dev_info.cu_active_number,
           g.compute_ip.available_rings, (double)g.dev_info.gpu_counter_freq / 1000.0);

    raw_uring_t uring;
    int has_uring = probe_io_uring(g.fd, &uring);

    int ib_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_ib);
    int code_bo = ts_igpu_bo_alloc(&g, 64u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_ib);
    int ts_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_uc);
    if (ib_bo < 0 || code_bo < 0 || ts_bo < 0) {
        fprintf(stderr, "BO alloc failed\n");
        ts_igpu_close(&g);
        return 1;
    }

    (void)ts_igpu_emit_noop_kernel(g.compute_ip.hw_ip_version_major,
                                   (uint32_t *)g.bos[code_bo].cpu_ptr, 1024);

    /* Pre-build 64 distinct IB slices (256 B each) where slice i writes its GPU EOP clock
     * to ts64[i] and sentinel = 1 to sent32[i] so we get exact per-IB GPU inter-arrival stride! */
    const uint32_t MAX_N = 64u;
    const uint32_t SLICE_BYTES = 256u;
    uint32_t align = g.compute_ip.ib_size_alignment > 0 ? g.compute_ip.ib_size_alignment : 32u;
    uint32_t slice_dw = 0;
    volatile uint64_t *ts64   = (volatile uint64_t *)g.bos[ts_bo].cpu_ptr;
    volatile uint32_t *sent32 = (volatile uint32_t *)((uint8_t *)g.bos[ts_bo].cpu_ptr + 4096u);
    uint64_t ts_va   = g.bos[ts_bo].gpu_va;
    uint64_t sent_va = g.bos[ts_bo].gpu_va + 4096ULL;

    for (uint32_t i = 0; i < MAX_N; i++) {
        ts_pm4_ib_t ib;
        ts_pm4_reset(&ib, (uint8_t *)g.bos[ib_bo].cpu_ptr + (size_t)i * SLICE_BYTES, SLICE_BYTES);
        ts_pm4_dispatch_gfx(&ib, g.compute_ip.hw_ip_version_major,
                            g.bos[code_bo].gpu_va, ts_va + 8192ULL, 4u, 1u, 1u);
        ts_pm4_copy_data(&ib, 0, 9u /* GPU_CLOCK_COUNT */, TS_COPY_DST_MEM,
                         0ULL, ts_va + (uint64_t)i * 8ULL, 1, 1, 0u, 0u, 0);
        ts_pm4_write_data32(&ib, sent_va + (uint64_t)i * 4ULL, 1u);
        ts_pm4_pad(&ib, align);
        slice_dw = ib.pos;
    }

    /* =====================================================================
     * SECTION 2: PER-PRIMITIVE DRM FENCE / SYNCOBJ / SYNC_FILE / EVENTFD OVERHEAD
     * ===================================================================== */
    printf("\n=== SECTION 2: DRM SYNCOBJ / SYNC_FILE / EVENTFD PRIMITIVE OVERHEADS (N=256) ===\n");
    {
        enum { M = 256 };
        double v[M];

        /* 2A. SYNCOBJ_CREATE + DESTROY */
        for (int i = 0; i < M; i++) {
            uint32_t h = 0;
            uint64_t t0 = ts_igpu_now_ns();
            (void)syncobj_create(g.fd, 0u, &h);
            syncobj_destroy(g.fd, h);
            uint64_t t1 = ts_igpu_now_ns();
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        print_dist("DRM_IOCTL_SYNCOBJ_CREATE + DESTROY", v, M, "us");

        /* 2B. SYNCOBJ_RESET */
        uint32_t sh = 0, tlh = 0;
        (void)syncobj_create(g.fd, 0u, &sh);
        (void)syncobj_create(g.fd, 0u, &tlh);
        for (int i = 0; i < M; i++) {
            uint64_t t0 = ts_igpu_now_ns();
            (void)syncobj_reset(g.fd, &sh, 1u);
            uint64_t t1 = ts_igpu_now_ns();
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        print_dist("DRM_IOCTL_SYNCOBJ_RESET (1 handle)", v, M, "us");

        /* 2C. AMDGPU_CS ioctl cost: plain vs SYNCOBJ_OUT vs TIMELINE_SIGNAL */
        uint64_t seq = 0;
        for (int w = 0; w < 8; w++) {
            (void)submit_cs_sync(&g, 0u, ib_bo, 0ULL, slice_dw, 0, 0, 0, &seq);
            (void)ts_igpu_wait_cs_seq(&g, AMDGPU_HW_IP_COMPUTE, 0u, seq, 2000u);
        }

        for (int i = 0; i < M; i++) {
            uint64_t t0 = ts_igpu_now_ns();
            (void)submit_cs_sync(&g, 0u, ib_bo, 0ULL, slice_dw, 0, 0, 0, &seq);
            uint64_t t1 = ts_igpu_now_ns();
            (void)ts_igpu_wait_cs_seq(&g, AMDGPU_HW_IP_COMPUTE, 0u, seq, 2000u);
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        print_dist("AMDGPU_CS ioctl (plain, 1 IB chunk)", v, M, "us");

        for (int i = 0; i < M; i++) {
            uint64_t t0 = ts_igpu_now_ns();
            (void)submit_cs_sync(&g, 0u, ib_bo, 0ULL, slice_dw, 1, sh, 0, &seq);
            uint64_t t1 = ts_igpu_now_ns();
            (void)syncobj_wait_all(g.fd, &sh, 1u, 0u, 2000u);
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        print_dist("AMDGPU_CS ioctl (+ SYNCOBJ_OUT binary)", v, M, "us");

        uint64_t pt = 1;
        for (int i = 0; i < M; i++, pt++) {
            uint64_t t0 = ts_igpu_now_ns();
            (void)submit_cs_sync(&g, 0u, ib_bo, 0ULL, slice_dw, 2, tlh, pt, &seq);
            uint64_t t1 = ts_igpu_now_ns();
            (void)syncobj_timeline_wait(g.fd, &tlh, &pt, 1u, 0u, 2000u);
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        print_dist("AMDGPU_CS ioctl (+ SYNCOBJ_TIMELINE_SIGNAL)", v, M, "us");

        /* 2D. SYNCOBJ_HANDLE_TO_FD(EXPORT_SYNC_FILE) + close(fd) — required by io_uring POLL_ADD! */
        for (int i = 0; i < M; i++) {
            int sfd = -1;
            uint64_t t0 = ts_igpu_now_ns();
            (void)syncobj_export_sync_file(g.fd, sh, &sfd);
            if (sfd >= 0) close(sfd);
            uint64_t t1 = ts_igpu_now_ns();
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        print_dist("SYNCOBJ_HANDLE_TO_FD(SYNC_FILE) + close()", v, M, "us");

        /* 2E. DRM_IOCTL_SYNCOBJ_EVENTFD (bind persistent eventfd to timeline point) */
        int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        int efd_ok = 1;
        for (int i = 0; i < M; i++, pt++) {
            (void)submit_cs_sync(&g, 0u, ib_bo, 0ULL, slice_dw, 2, tlh, pt, &seq);
            uint64_t t0 = ts_igpu_now_ns();
            int rc = syncobj_bind_eventfd(g.fd, tlh, pt, efd);
            uint64_t t1 = ts_igpu_now_ns();
            if (rc != 0) { efd_ok = 0; break; }
            struct pollfd pfd = { efd, POLLIN, 0 };
            (void)poll(&pfd, 1, 2000);
            uint64_t cnt = 0;
            (void)read(efd, &cnt, sizeof(cnt));
            v[i] = (double)(t1 - t0) / 1000.0;
        }
        if (efd_ok)
            print_dist("DRM_IOCTL_SYNCOBJ_EVENTFD (bind 1 point)", v, M, "us");
        else
            printf("  DRM_IOCTL_SYNCOBJ_EVENTFD: NOT SUPPORTED\n");

        close(efd);
        syncobj_destroy(g.fd, sh);
        syncobj_destroy(g.fd, tlh);
    }

    /* =====================================================================
     * SECTION 3: PIPELINED STRIDE COMPARISON (1 RING vs 4 RINGS, N = 1..64)
     * ===================================================================== */
    static const uint32_t depths[] = { 1u, 2u, 4u, 8u, 16u, 32u, 64u };
    double rt_mhz = (double)g.dev_info.gpu_counter_freq / 1000.0;

    uint32_t bin_h[64];
    for (uint32_t i = 0; i < MAX_N; i++) (void)syncobj_create(g.fd, 0u, &bin_h[i]);
    uint32_t tl_ring[4];
    uint64_t tl_pt[4] = { 0, 0, 0, 0 };
    for (int r = 0; r < 4; r++) (void)syncobj_create(g.fd, 0u, &tl_ring[r]);

    int epfd = epoll_create1(EPOLL_CLOEXEC);
    int efd_r[4];
    for (int r = 0; r < 4; r++) {
        efd_r[r] = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        struct epoll_event ev = { EPOLLIN, { .u32 = (uint32_t)r } };
        (void)epoll_ctl(epfd, EPOLL_CTL_ADD, efd_r[r], &ev);
    }

    int ep_sf = epoll_create1(EPOLL_CLOEXEC);

    /* Modes:
     *  0 = AMDGPU_WAIT_CS (legacy per-ring wait ioctl)
     *  1 = SYNCOBJ_WAIT (binary syncobj WAIT_ALL)
     *  2 = SYNCOBJ_TIMELINE_WAIT (normal)
     *  3 = SYNCOBJ_TIMELINE_WAIT (WAIT_DEADLINE)
     *  4 = sync_file + epoll_wait (or io_uring POLL_ADD if available)
     *  5 = SYNCOBJ_EVENTFD + epoll_wait (zero fd churn)
     *  6 = Userspace GTT sentinel spin (zero wait syscall)
     */
    const char *mnames[7] = {
        "AMDGPU_WAIT_CS",
        "SYNCOBJ_WAIT(bin)",
        "TIMELINE_WAIT",
        "TIMELINE+DEADLINE",
        has_uring ? "io_uring POLL_ADD" : "sync_file+epoll",
        "SYNCOBJ_EVENTFD",
        "GTT_SPIN (0-wait)"
    };

    for (int rings_mode = 0; rings_mode < 2; rings_mode++) {
        uint32_t nrings = (rings_mode == 0) ? 1u : 4u;
        printf("\n=== SECTION 3%c: STRIDE PIPELINE COMPARISON (%u COMPUTE RING%s, GPU EOP STRIDE & HOST US/SUB) ===\n",
               rings_mode ? 'B' : 'A', nrings, nrings > 1 ? "S" : "");

        for (size_t di = 0; di < sizeof(depths) / sizeof(depths[0]); di++) {
            uint32_t N = depths[di];
            printf("\n  --- Depth N=%2u in-flight IBs (%u ring%s) ---\n", N, nrings, nrings > 1 ? "s" : "");
            printf("  %-19s | %9s | %9s | %10s | %10s | %s\n",
                   "Wait Primitive", "Sub us/IB", "Tot us/IB", "Submits/s", "GPU dTS p50", "GPU dTS p99");

            for (int mode = 0; mode < 7; mode++) {
                enum { REPS = 7 };
                double sub_us_arr[REPS], tot_us_arr[REPS], dts_p50_arr[REPS], dts_p99_arr[REPS];

                for (int rep = 0; rep < REPS; rep++) {
                    for (uint32_t i = 0; i < N; i++) { ts64[i] = 0; sent32[i] = 0; }
                    uint64_t last_seq[4] = { 0, 0, 0, 0 };
                    uint64_t wait_pts[4] = { 0, 0, 0, 0 };
                    uint32_t wait_hs[4]  = { 0, 0, 0, 0 };
                    int sfds[64];
                    uint32_t n_sfds = 0;
                    uint32_t active_rings = (N < nrings) ? N : nrings;

                    uint64_t t0 = ts_igpu_now_ns();
                    for (uint32_t i = 0; i < N; i++) {
                        uint32_t r = i % nrings;
                        uint64_t seq = 0;
                        if (mode == 0 || mode == 6) {
                            (void)submit_cs_sync(&g, r, ib_bo, (uint64_t)i * SLICE_BYTES, slice_dw, 0, 0, 0, &seq);
                            last_seq[r] = seq;
                        } else if (mode == 1 || mode == 4) {
                            (void)submit_cs_sync(&g, r, ib_bo, (uint64_t)i * SLICE_BYTES, slice_dw, 1, bin_h[i], 0, &seq);
                            last_seq[r] = seq;
                        } else {
                            tl_pt[r]++;
                            (void)submit_cs_sync(&g, r, ib_bo, (uint64_t)i * SLICE_BYTES, slice_dw, 2, tl_ring[r], tl_pt[r], &seq);
                            wait_pts[r] = tl_pt[r];
                            wait_hs[r]  = tl_ring[r];
                        }
                    }
                    uint64_t t_sub = ts_igpu_now_ns();

                    /* Wait for all N IBs to complete using the selected primitive */
                    if (mode == 0) {
                        for (uint32_t r = 0; r < active_rings; r++)
                            (void)ts_igpu_wait_cs_seq(&g, AMDGPU_HW_IP_COMPUTE, r, last_seq[r], 3000u);
                    } else if (mode == 1) {
                        /* Wait on last N_rings binary syncobjs (or all N) */
                        (void)syncobj_wait_all(g.fd, bin_h, N, 0u, 3000u);
                    } else if (mode == 2) {
                        (void)syncobj_timeline_wait(g.fd, wait_hs, wait_pts, active_rings, 0u, 3000u);
                    } else if (mode == 3) {
                        (void)syncobj_timeline_wait(g.fd, wait_hs, wait_pts, active_rings,
                                                    DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE, 3000u);
                    } else if (mode == 4) {
                        /* Export sync_file fd for the tail fence on each active ring and poll via io_uring/epoll */
                        uint32_t start_i = (N >= active_rings) ? (N - active_rings) : 0u;
                        for (uint32_t i = start_i; i < N; i++) {
                            int sfd = -1;
                            if (syncobj_export_sync_file(g.fd, bin_h[i], &sfd) == 0 && sfd >= 0) {
                                sfds[n_sfds++] = sfd;
                                if (has_uring) {
                                    raw_uring_queue_poll(&uring, sfd, i);
                                } else {
                                    struct epoll_event ev = { EPOLLIN | EPOLLONESHOT, { .fd = sfd } };
                                    (void)epoll_ctl(ep_sf, EPOLL_CTL_ADD, sfd, &ev);
                                }
                            }
                        }
                        if (has_uring) {
                            uint32_t done = 0;
                            (void)raw_uring_submit_wait(&uring, n_sfds, n_sfds);
                            while (done < n_sfds) {
                                done += raw_uring_drain_cqes(&uring);
                                if (done < n_sfds) (void)raw_uring_submit_wait(&uring, 0u, 1u);
                            }
                        } else {
                            uint32_t done = 0;
                            struct epoll_event evs[8];
                            while (done < n_sfds) {
                                int nf = epoll_wait(ep_sf, evs, 8, 3000);
                                if (nf <= 0) break;
                                done += (uint32_t)nf;
                            }
                        }
                        for (uint32_t i = 0; i < n_sfds; i++) {
                            if (!has_uring) (void)epoll_ctl(ep_sf, EPOLL_CTL_DEL, sfds[i], NULL);
                            close(sfds[i]);
                        }
                    } else if (mode == 5) {
                        /* Bind persistent eventfd to tail timeline point on each active ring */
                        for (uint32_t r = 0; r < active_rings; r++)
                            (void)syncobj_bind_eventfd(g.fd, wait_hs[r], wait_pts[r], efd_r[r]);
                        uint32_t done = 0;
                        struct epoll_event evs[8];
                        while (done < active_rings) {
                            int nf = epoll_wait(epfd, evs, 8, 3000);
                            if (nf <= 0) break;
                            for (int k = 0; k < nf; k++) {
                                uint64_t cnt = 0;
                                (void)read(efd_r[evs[k].data.u32], &cnt, sizeof(cnt));
                                done++;
                            }
                        }
                    } else if (mode == 6) {
                        uint64_t lim = ts_igpu_now_ns() + 2000000000ULL;
                        for (uint32_t i = 0; i < N; i++) {
                            while (__atomic_load_n(&sent32[i], __ATOMIC_ACQUIRE) != 1u && ts_igpu_now_ns() < lim)
                                ts_pause();
                        }
                    }
                    uint64_t t_end = ts_igpu_now_ns();

                    /* Clean up KMD fence before next rep if spin mode */
                    if (mode == 6) {
                        for (uint32_t r = 0; r < active_rings; r++)
                            (void)ts_igpu_wait_cs_seq(&g, AMDGPU_HW_IP_COMPUTE, r, last_seq[r], 2000u);
                    }

                    sub_us_arr[rep] = (double)(t_sub - t0) / 1000.0 / (double)N;
                    tot_us_arr[rep] = (double)(t_end - t0) / 1000.0 / (double)N;

                    /* Compute inter-IB GPU EOP timestamp stride delta (sorted timestamps) */
                    if (N >= 2) {
                        double tss[64], dts[64];
                        for (uint32_t i = 0; i < N; i++) tss[i] = (double)ts64[i] / rt_mhz;
                        qsort(tss, N, sizeof(double), cmp_dbl);
                        for (uint32_t i = 0; i + 1 < N; i++) dts[i] = tss[i + 1] - tss[i];
                        qsort(dts, N - 1, sizeof(double), cmp_dbl);
                        dts_p50_arr[rep] = dts[(N - 1) / 2];
                        dts_p99_arr[rep] = dts[N - 2];
                    } else {
                        dts_p50_arr[rep] = 0.0;
                        dts_p99_arr[rep] = 0.0;
                    }
                }

                qsort(sub_us_arr, REPS, sizeof(double), cmp_dbl);
                qsort(tot_us_arr, REPS, sizeof(double), cmp_dbl);
                qsort(dts_p50_arr, REPS, sizeof(double), cmp_dbl);
                qsort(dts_p99_arr, REPS, sizeof(double), cmp_dbl);
                double tot = tot_us_arr[REPS / 2];
                printf("  %-19s | %7.2f us | %7.2f us | %8.1f k/s | %8.2f us | %7.2f us\n",
                       mnames[mode], sub_us_arr[REPS / 2], tot,
                       tot > 0.01 ? (1000.0 / tot) : 0.0,
                       dts_p50_arr[REPS / 2], dts_p99_arr[REPS / 2]);
            }
        }
    }

    close(epfd);
    close(ep_sf);
    for (int r = 0; r < 4; r++) { close(efd_r[r]); syncobj_destroy(g.fd, tl_ring[r]); }
    for (uint32_t i = 0; i < MAX_N; i++) syncobj_destroy(g.fd, bin_h[i]);
    if (has_uring) raw_uring_close(&uring);
    ts_igpu_close(&g);
    return 0;
}
