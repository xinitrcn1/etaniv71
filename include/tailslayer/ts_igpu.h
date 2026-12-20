/*
 * ts_igpu.h — Direct AMD iGPU (amdgpu DRM KMD + PM4 compute ring) in raw C99
 *
 * Zero external library dependencies (no libdrm, Mesa, Vulkan, or ROCm).
 * Compiles with both standard C99 compilers (gcc/clang) and xspe's tools/xcc.
 *
 * UAPI layouts, ioctl numbers, and GFX9/GFX10/GFX11 compute PM4 packets follow
 * xspe's src/isa/rdna/kmd.lisp and src/isa/rdna/pm4.lisp (GPL-3.0-or-later)
 * and Linux uapi/drm/{drm,amdgpu_drm}.h (MIT).
 */

#ifndef TAILSLAYER_TS_IGPU_H
#define TAILSLAYER_TS_IGPU_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

/* ---- Linux DRM / AMDGPU UAPI structs (LP64) ---- */

struct ts_drm_version {
    int      version_major;
    int      version_minor;
    int      version_patchlevel;
    size_t   name_len;
    char    *name;
    size_t   date_len;
    char    *date;
    size_t   desc_len;
    char    *desc;
};

struct ts_drm_gem_close {
    uint32_t handle;
    uint32_t pad;
};

union ts_amdgpu_gem_create {
    struct {
        uint64_t bo_size;
        uint64_t alignment;
        uint64_t domains;
        uint64_t domain_flags;
    } in;
    struct {
        uint32_t handle;
        uint32_t _pad;
    } out;
};

union ts_amdgpu_gem_mmap {
    struct {
        uint32_t handle;
        uint32_t _pad;
    } in;
    struct {
        uint64_t addr_ptr;
    } out;
};

union ts_amdgpu_ctx {
    struct {
        uint32_t op;
        uint32_t flags;
        uint32_t ctx_id;
        int32_t  priority;
    } in;
    struct {
        uint32_t ctx_id;
        uint32_t _pad;
    } out_alloc;
    struct {
        uint64_t flags;
        uint32_t hangs;
        uint32_t reset_status;
    } out_state;
};

struct ts_amdgpu_bo_list_entry {
    uint32_t bo_handle;
    uint32_t bo_priority;
};

struct ts_amdgpu_bo_list_in {
    uint32_t operation;
    uint32_t list_handle;
    uint32_t bo_number;
    uint32_t bo_info_size;
    uint64_t bo_info_ptr;
};

struct ts_amdgpu_cs_chunk {
    uint32_t chunk_id;
    uint32_t length_dw;
    uint64_t chunk_data;
};

struct ts_amdgpu_cs_chunk_ib {
    uint32_t _pad;
    uint32_t flags;
    uint64_t va_start;
    uint32_t ib_bytes;
    uint32_t ip_type;
    uint32_t ip_instance;
    uint32_t ring;
};

union ts_amdgpu_cs {
    struct {
        uint32_t ctx_id;
        uint32_t bo_list_handle;
        uint32_t num_chunks;
        uint32_t flags;
        uint64_t chunks;
    } in;
    struct {
        uint64_t handle;
    } out;
};

struct ts_amdgpu_info {
    uint64_t return_pointer;
    uint32_t return_size;
    uint32_t query;
    uint32_t arg0;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t arg3;
};

struct ts_amdgpu_gem_va {
    uint32_t handle;
    uint32_t _pad;
    uint32_t operation;
    uint32_t flags;
    uint64_t va_address;
    uint64_t offset_in_bo;
    uint64_t map_size;
};

union ts_amdgpu_wait_cs {
    struct {
        uint64_t handle;
        uint64_t timeout;
        uint32_t ip_type;
        uint32_t ip_instance;
        uint32_t ring;
        uint32_t ctx_id;
    } in;
    struct {
        uint64_t status;
    } out;
};

struct ts_amdgpu_info_hw_ip {
    uint32_t hw_ip_version_major;
    uint32_t hw_ip_version_minor;
    uint64_t capabilities_flags;
    uint32_t ib_start_alignment;
    uint32_t ib_size_alignment;
    uint32_t available_rings;
    uint32_t ip_discovery_version;
};

struct ts_amdgpu_heap_info {
    uint64_t total_heap_size;
    uint64_t usable_heap_size;
    uint64_t heap_usage;
    uint64_t max_allocation;
};

struct ts_amdgpu_memory_info {
    struct ts_amdgpu_heap_info vram;
    struct ts_amdgpu_heap_info cpu_accessible_vram;
    struct ts_amdgpu_heap_info gtt;
};

struct ts_amdgpu_info_device {
    uint32_t device_id;
    uint32_t chip_rev;
    uint32_t external_rev;
    uint32_t pci_rev;
    uint32_t family;
    uint32_t num_shader_engines;
    uint32_t num_shader_arrays_per_engine;
    uint32_t gpu_counter_freq;
    uint64_t max_engine_clock;
    uint64_t max_memory_clock;
    uint32_t cu_active_number;
    uint32_t cu_ao_mask;
    uint32_t cu_bitmap[4][4];
    uint32_t enabled_rb_pipes_mask;
    uint32_t num_rb_pipes;
    uint32_t num_hw_gfx_contexts;
    uint32_t pcie_gen;
    uint64_t ids_flags;
    uint64_t virtual_address_offset;
    uint64_t virtual_address_max;
    uint32_t virtual_address_alignment;
    uint32_t pte_fragment_size;
    uint32_t gart_page_size;
    uint32_t ce_ram_size;
    uint32_t vram_type;
    uint32_t vram_bit_width;
    uint32_t vce_harvest_config;
    uint32_t gc_double_offchip_lds_buf;
    uint64_t prim_buf_gpu_addr;
    uint64_t pos_buf_gpu_addr;
    uint64_t cntl_sb_buf_gpu_addr;
    uint64_t param_buf_gpu_addr;
    uint32_t prim_buf_size;
    uint32_t pos_buf_size;
    uint32_t cntl_sb_buf_size;
    uint32_t param_buf_size;
    uint32_t wave_front_size;
    uint32_t num_shader_visible_vgprs;
    uint32_t num_cu_per_sh;
    uint32_t num_tcc_blocks;
    uint32_t gs_vgt_table_depth;
    uint32_t gs_prim_buffer_depth;
    uint32_t max_gs_waves_per_vgt;
    uint32_t pcie_num_lanes;
    uint32_t cu_ao_bitmap[4][4];
    uint64_t high_va_offset;
    uint64_t high_va_max;
    uint32_t pa_sc_tile_steering_override;
    uint64_t tcc_disabled_mask;
    uint64_t min_engine_clock;
    uint64_t min_memory_clock;
    uint32_t tcp_cache_size;
    uint32_t num_sqc_per_wgp;
    uint32_t sqc_data_cache_size;
    uint32_t sqc_inst_cache_size;
    uint32_t gl1c_cache_size;
    uint32_t gl2c_cache_size;
    uint64_t mall_size;
    uint32_t enabled_rb_pipes_mask_hi;
    uint32_t shadow_size;
    uint32_t shadow_alignment;
    uint32_t csa_size;
    uint32_t csa_alignment;
};

/* ---- IOCTL numbers (Linux asm-generic/ioctl.h, DRM_IOCTL_BASE='d') ---- */

#define TS_DRM_IOC(dir, nr, sz) \
    (((unsigned long)(dir) << 30) | ((unsigned long)(sz) << 16) | ((unsigned long)'d' << 8) | (unsigned long)(nr))

#define TS_DRM_IOCTL_VERSION           TS_DRM_IOC(3, 0x00, sizeof(struct ts_drm_version))
#define TS_DRM_IOCTL_GEM_CLOSE         TS_DRM_IOC(1, 0x09, sizeof(struct ts_drm_gem_close))
#define TS_DRM_IOCTL_AMDGPU_GEM_CREATE TS_DRM_IOC(3, 0x40, sizeof(union ts_amdgpu_gem_create))
#define TS_DRM_IOCTL_AMDGPU_GEM_MMAP   TS_DRM_IOC(3, 0x41, sizeof(union ts_amdgpu_gem_mmap))
#define TS_DRM_IOCTL_AMDGPU_CTX        TS_DRM_IOC(3, 0x42, sizeof(union ts_amdgpu_ctx))
#define TS_DRM_IOCTL_AMDGPU_CS         TS_DRM_IOC(3, 0x44, sizeof(union ts_amdgpu_cs))
#define TS_DRM_IOCTL_AMDGPU_INFO       TS_DRM_IOC(1, 0x45, sizeof(struct ts_amdgpu_info))
#define TS_DRM_IOCTL_AMDGPU_GEM_VA     TS_DRM_IOC(1, 0x48, sizeof(struct ts_amdgpu_gem_va))
#define TS_DRM_IOCTL_AMDGPU_WAIT_CS    TS_DRM_IOC(3, 0x49, sizeof(union ts_amdgpu_wait_cs))

/* ---- AMDGPU constants ---- */

#define TS_AMDGPU_GEM_DOMAIN_CPU  0x1ULL
#define TS_AMDGPU_GEM_DOMAIN_GTT  0x2ULL
#define TS_AMDGPU_GEM_DOMAIN_VRAM 0x4ULL

#define TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED 0x1ULL
#define TS_AMDGPU_GEM_CREATE_NO_CPU_ACCESS       0x2ULL
#define TS_AMDGPU_GEM_CREATE_CPU_GTT_USWC        0x4ULL
#define TS_AMDGPU_GEM_CREATE_VRAM_CLEARED        0x8ULL
#define TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID     0x40ULL
#define TS_AMDGPU_GEM_CREATE_COHERENT            0x2000ULL
#define TS_AMDGPU_GEM_CREATE_UNCACHED            0x4000ULL

#define TS_AMDGPU_CTX_OP_ALLOC_CTX    1u
#define TS_AMDGPU_CTX_OP_FREE_CTX     2u
#define TS_AMDGPU_CTX_OP_QUERY_STATE  3u
#define TS_AMDGPU_CTX_OP_QUERY_STATE2 4u

#define TS_AMDGPU_CTX_QUERY2_FLAGS_RESET             (1ULL << 0)
#define TS_AMDGPU_CTX_QUERY2_FLAGS_VRAMLOST          (1ULL << 1)
#define TS_AMDGPU_CTX_QUERY2_FLAGS_GUILTY            (1ULL << 2)
#define TS_AMDGPU_CTX_QUERY2_FLAGS_RAS_CE            (1ULL << 3)
#define TS_AMDGPU_CTX_QUERY2_FLAGS_RAS_UE            (1ULL << 4)
#define TS_AMDGPU_CTX_QUERY2_FLAGS_RESET_IN_PROGRESS (1ULL << 5)

#define TS_AMDGPU_CTX_PRIORITY_VERY_LOW  (-1023)
#define TS_AMDGPU_CTX_PRIORITY_LOW       (-512)
#define TS_AMDGPU_CTX_PRIORITY_NORMAL    0
#define TS_AMDGPU_CTX_PRIORITY_HIGH      512
#define TS_AMDGPU_CTX_PRIORITY_VERY_HIGH 1023

#define TS_AMDGPU_VA_OP_MAP     1u
#define TS_AMDGPU_VA_OP_UNMAP   2u
#define TS_AMDGPU_VA_OP_CLEAR   3u
#define TS_AMDGPU_VA_OP_REPLACE 4u

#define TS_AMDGPU_VM_PAGE_READABLE   0x2u
#define TS_AMDGPU_VM_PAGE_WRITEABLE  0x4u
#define TS_AMDGPU_VM_PAGE_EXECUTABLE 0x8u
#define TS_AMDGPU_VM_MTYPE_DEFAULT   0x00u
#define TS_AMDGPU_VM_MTYPE_NC        0x20u
#define TS_AMDGPU_VM_MTYPE_WC        0x40u
#define TS_AMDGPU_VM_MTYPE_CC        0x60u
#define TS_AMDGPU_VM_MTYPE_UC        0x80u
#define TS_AMDGPU_VM_MTYPE_RW        0xA0u
#define TS_AMDGPU_VM_PAGE_NOALLOC    0x200u

#define TS_AMDGPU_HW_IP_GFX     0u
#define TS_AMDGPU_HW_IP_COMPUTE 1u
#define TS_AMDGPU_HW_IP_DMA     2u

#define TS_AMDGPU_CHUNK_ID_IB         0x01u
#define TS_AMDGPU_CHUNK_ID_BO_HANDLES 0x06u

#define TS_AMDGPU_IB_FLAG_PREAMBLE             0x02u
#define TS_AMDGPU_IB_FLAG_PREEMPT              0x04u
#define TS_AMDGPU_IB_FLAG_TC_WB_NOT_INVALIDATE 0x08u
#define TS_AMDGPU_IB_FLAG_EMIT_MEM_SYNC        0x40u

#define TS_AMDGPU_INFO_HW_IP_INFO 0x02u
#define TS_AMDGPU_INFO_TIMESTAMP  0x05u
#define TS_AMDGPU_INFO_DEV_INFO   0x16u
#define TS_AMDGPU_INFO_MEMORY     0x19u

#define TS_AMDGPU_IDS_FLAGS_FUSION 0x1ULL

/* ---- GFX9/GFX10/GFX11 Compute Ring PM4 constants ---- */

#define TS_PM4_NOP               0x10u
#define TS_PM4_DISPATCH_DIRECT   0x15u
#define TS_PM4_DISPATCH_INDIRECT 0x16u
#define TS_PM4_ATOMIC_MEM        0x1Eu
#define TS_PM4_COND_EXEC         0x22u
#define TS_PM4_WRITE_DATA        0x37u
#define TS_PM4_WAIT_REG_MEM      0x3Cu
#define TS_PM4_INDIRECT_BUFFER   0x3Fu
#define TS_PM4_COPY_DATA         0x40u
#define TS_PM4_PFP_SYNC_ME       0x42u
#define TS_PM4_EVENT_WRITE       0x46u
#define TS_PM4_RELEASE_MEM       0x49u
#define TS_PM4_DMA_DATA          0x50u
#define TS_PM4_ACQUIRE_MEM       0x58u
#define TS_PM4_PRIME_UTCL2       0x5Du
#define TS_PM4_LOAD_SH_REG_INDEX 0x63u
#define TS_PM4_SET_SH_REG        0x76u
#define TS_PM4_NOP_1DW           0xFFFF1000u

/* PKT3_DMA_DATA control & command flags */
#define TS_DMA_SRC_MEM      0u
#define TS_DMA_SRC_GDS      1u
#define TS_DMA_SRC_DATA     2u
#define TS_DMA_SRC_L2       3u
#define TS_DMA_DST_MEM      0u
#define TS_DMA_DST_GDS      1u
#define TS_DMA_DST_L2       3u
#define TS_DMA_CP_LRU       0u
#define TS_DMA_CP_STREAM    1u
#define TS_DMA_CP_NOA       2u
#define TS_DMA_CP_BYPASS    3u
#define TS_DMA_CMD_SAIC     (1u << 28)
#define TS_DMA_CMD_DAIC     (1u << 29)
#define TS_DMA_CMD_RAW_WAIT (1u << 30)

/* PKT3_COPY_DATA src/dst sel */
#define TS_COPY_SRC_MEM     1u
#define TS_COPY_SRC_TC_L2   2u
#define TS_COPY_SRC_IMM     5u
#define TS_COPY_DST_TC_L2   2u
#define TS_COPY_DST_MEM     5u

#define TS_GCR_GL0_GL1_INV 0x00000380u
#define TS_GCR_ICACHE_INV  0x00000381u
#define TS_GCR_GL2_RANGE   0x00001000u
#define TS_GCR_GL2_WB      0x00008000u
#define TS_GCR_GL2_WB_INV  0x0000C380u
#define TS_GCR_ALL_INV     0x0000C381u

/* GFX9 CP_COHER_CNTL cache values (xspe src/isa/rdna/pm4.lisp; Mesa gfx9.json
 * / ac_cmdbuf_cp.c / ac_barrier.c). Bit 31 is the ME-only no-PFP-sync bit. */
#define TS_GFX9_GCR_GL0_GL1_INV     0x88400000u
#define TS_GFX9_GCR_ICACHE_INV      0xA8400000u
#define TS_GFX9_GCR_GL2_WB          0x80040008u
#define TS_GFX9_GCR_GL2_DISCARD_INV 0x80840000u
#define TS_GFX9_GCR_GL2_RANGE       0x00000000u
#define TS_GFX9_GCR_GL2_WB_INV      0x88C40000u
#define TS_GFX9_GCR_ALL_INV         0xA8C40000u

#define TS_SH_COMPUTE_START_X         0x204u
#define TS_SH_COMPUTE_NUM_THREAD_X    0x207u
#define TS_SH_COMPUTE_PGM_LO          0x20Cu
#define TS_SH_COMPUTE_PGM_RSRC1       0x212u
#define TS_SH_COMPUTE_RESOURCE_LIMITS 0x215u
#define TS_SH_COMPUTE_TMPRING_SIZE    0x218u
#define TS_SH_COMPUTE_PGM_RSRC3       0x228u
#define TS_SH_COMPUTE_USER_DATA_0     0x240u

#define TS_GFX9_RSRC1_BASE            0x00A00000u
#define TS_GFX9_DISPATCH_W64          0x00000005u
#define TS_GFX10_RSRC1_BASE           0xE0A00000u
#define TS_GFX10_DISPATCH_W32         0x00008005u
#define TS_GFX10_EVENT_CS_PARTIAL     0x00000407u

/* ---- Device and BO structures ---- */

#define TS_IGPU_MAX_BOS 32

typedef struct ts_igpu_bo {
    int      alive;
    uint32_t handle;
    uint64_t gpu_va;
    size_t   size;
    void    *cpu_ptr;
    int      always_valid;
} ts_igpu_bo_t;

typedef struct ts_igpu {
    int       fd;
    char      dev_path[64];
    uint32_t  ctx_id;
    uint64_t  last_seq;

    struct ts_amdgpu_info_device dev_info;
    struct ts_amdgpu_info_hw_ip  compute_ip;
    struct ts_amdgpu_memory_info mem_info;

    uint64_t  va_align;
    uint64_t  va_next;

    ts_igpu_bo_t bos[TS_IGPU_MAX_BOS];
} ts_igpu_t;

typedef struct ts_pm4_ib {
    volatile uint32_t *words;
    uint32_t           max_dwords;
    uint32_t           pos;
} ts_pm4_ib_t;

/* ---- Internal helpers ---- */

static inline int ts_igpu_ioctl(int fd, unsigned long req, void *arg)
{
    int rc;
    do {
        rc = ioctl(fd, req, arg);
    } while (rc == -1 && (errno == EINTR || errno == EAGAIN));
    return rc;
}

static inline uint64_t ts_igpu_align_up(uint64_t v, uint64_t align)
{
    uint64_t rem = v % align;
    return rem == 0 ? v : (v + (align - rem));
}

static inline uint64_t ts_igpu_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int ts_igpu_is_amdgpu_fd(int fd)
{
    struct ts_drm_version ver;
    char name[64];

    memset(&ver, 0, sizeof(ver));
    memset(name, 0, sizeof(name));
    ver.name_len = sizeof(name) - 1u;
    ver.name     = name;
    if (ts_igpu_ioctl(fd, TS_DRM_IOCTL_VERSION, &ver) != 0)
        return 0;
    return strcmp(name, "amdgpu") == 0;
}

static inline int ts_igpu_query_info_raw(int fd, uint32_t query,
                                         uint32_t arg0, uint32_t arg1,
                                         void *out_buf, uint32_t out_size)
{
    struct ts_amdgpu_info info;
    memset(&info, 0, sizeof(info));
    memset(out_buf, 0, out_size);
    info.return_pointer = (uint64_t)(uintptr_t)out_buf;
    info.return_size    = out_size;
    info.query          = query;
    info.arg0           = arg0;
    info.arg1           = arg1;
    return ts_igpu_ioctl(fd, TS_DRM_IOCTL_AMDGPU_INFO, &info);
}

static inline int ts_igpu_query_timestamp(const ts_igpu_t *g, uint64_t *out_ts)
{
    uint64_t ts = 0;
    if (ts_igpu_query_info_raw(g->fd, TS_AMDGPU_INFO_TIMESTAMP, 0, 0, &ts, sizeof(ts)) != 0)
        return -1;
    if (out_ts)
        *out_ts = ts;
    return 0;
}

static inline int ts_igpu_open(ts_igpu_t *g, const char *dev_path)
{
    int fd = -1;
    union ts_amdgpu_ctx ctx;
    uint64_t va_off;
    uint32_t va_al;

    memset(g, 0, sizeof(*g));
    g->fd = -1;

    if (dev_path != NULL && dev_path[0] != '\0') {
        fd = open(dev_path, O_RDWR);
        if (fd < 0) {
            perror(dev_path);
            return -1;
        }
        if (!ts_igpu_is_amdgpu_fd(fd)) {
            fprintf(stderr, "ts_igpu: %s is not an amdgpu DRM node\n", dev_path);
            close(fd);
            return -1;
        }
        snprintf(g->dev_path, sizeof(g->dev_path), "%s", dev_path);
    } else {
        int i;
        for (i = 0; i < 64; i++) {
            char path[64];
            snprintf(path, sizeof(path), "/dev/dri/renderD%d", 128 + i);
            fd = open(path, O_RDWR);
            if (fd < 0)
                continue;
            if (ts_igpu_is_amdgpu_fd(fd)) {
                snprintf(g->dev_path, sizeof(g->dev_path), "%s", path);
                break;
            }
            close(fd);
            fd = -1;
        }
        if (fd < 0) {
            fprintf(stderr, "ts_igpu: no amdgpu render node found under /dev/dri/renderD128..191\n");
            return -1;
        }
    }

    g->fd = fd;

    if (ts_igpu_query_info_raw(fd, TS_AMDGPU_INFO_DEV_INFO, 0, 0,
                               &g->dev_info, (uint32_t)sizeof(g->dev_info)) != 0) {
        perror("AMDGPU_INFO_DEV_INFO");
        close(fd);
        g->fd = -1;
        return -1;
    }

    if (ts_igpu_query_info_raw(fd, TS_AMDGPU_INFO_HW_IP_INFO, TS_AMDGPU_HW_IP_COMPUTE, 0,
                               &g->compute_ip, (uint32_t)sizeof(g->compute_ip)) != 0) {
        perror("AMDGPU_INFO_HW_IP_INFO(COMPUTE)");
        close(fd);
        g->fd = -1;
        return -1;
    }

    (void)ts_igpu_query_info_raw(fd, TS_AMDGPU_INFO_MEMORY, 0, 0,
                                 &g->mem_info, (uint32_t)sizeof(g->mem_info));

    va_al  = g->dev_info.virtual_address_alignment;
    va_off = g->dev_info.virtual_address_offset;
    g->va_align = (va_al > 65536u) ? (uint64_t)va_al : 65536ULL;
    g->va_next  = (va_off > 0x10000000ULL) ? va_off : 0x10000000ULL;

    memset(&ctx, 0, sizeof(ctx));
    ctx.in.op       = TS_AMDGPU_CTX_OP_ALLOC_CTX;
    ctx.in.priority = 0;
    if (ts_igpu_ioctl(fd, TS_DRM_IOCTL_AMDGPU_CTX, &ctx) != 0) {
        perror("AMDGPU_CTX_ALLOC");
        close(fd);
        g->fd = -1;
        return -1;
    }
    g->ctx_id = ctx.out_alloc.ctx_id;
    return 0;
}

static inline int ts_igpu_bo_alloc(ts_igpu_t *g,
                                   size_t size,
                                   uint64_t domains,
                                   uint64_t create_flags,
                                   uint32_t vm_flags)
{
    int slot = -1;
    int i;
    size_t asize = (size_t)ts_igpu_align_up((uint64_t)size, 4096ULL);
    union ts_amdgpu_gem_create gc;
    union ts_amdgpu_gem_mmap gm;
    struct ts_amdgpu_gem_va va;
    void *ptr = NULL;
    uint64_t gpu_va;

    for (i = 0; i < TS_IGPU_MAX_BOS; i++) {
        if (!g->bos[i].alive) {
            slot = i;
            break;
        }
    }
    if (slot < 0)
        return -1;

    memset(&gc, 0, sizeof(gc));
    gc.in.bo_size      = (uint64_t)asize;
    gc.in.alignment    = 4096ULL;
    gc.in.domains      = domains;
    gc.in.domain_flags = create_flags;
    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_GEM_CREATE, &gc) != 0) {
        perror("AMDGPU_GEM_CREATE");
        return -1;
    }

    if ((create_flags & TS_AMDGPU_GEM_CREATE_NO_CPU_ACCESS) == 0) {
        memset(&gm, 0, sizeof(gm));
        gm.in.handle = gc.out.handle;
        if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_GEM_MMAP, &gm) != 0) {
            struct ts_drm_gem_close cl;
            perror("AMDGPU_GEM_MMAP");
            cl.handle = gc.out.handle;
            cl.pad = 0;
            (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_GEM_CLOSE, &cl);
            return -1;
        }
        ptr = mmap(NULL, asize, PROT_READ | PROT_WRITE, MAP_SHARED, g->fd, (off_t)gm.out.addr_ptr);
        if (ptr == MAP_FAILED) {
            struct ts_drm_gem_close cl;
            perror("mmap amdgpu BO");
            cl.handle = gc.out.handle;
            cl.pad = 0;
            (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_GEM_CLOSE, &cl);
            return -1;
        }
    }

    gpu_va     = ts_igpu_align_up(g->va_next, g->va_align);
    g->va_next = ts_igpu_align_up(gpu_va + (uint64_t)asize, g->va_align);

    memset(&va, 0, sizeof(va));
    va.handle       = gc.out.handle;
    va.operation    = TS_AMDGPU_VA_OP_MAP;
    va.flags        = vm_flags;
    va.va_address   = gpu_va;
    va.offset_in_bo = 0;
    va.map_size     = (uint64_t)asize;
    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_GEM_VA, &va) != 0) {
        struct ts_drm_gem_close cl;
        perror("AMDGPU_GEM_VA(MAP)");
        if (ptr != NULL)
            munmap(ptr, asize);
        cl.handle = gc.out.handle;
        cl.pad = 0;
        (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_GEM_CLOSE, &cl);
        return -1;
    }

    g->bos[slot].alive        = 1;
    g->bos[slot].handle       = gc.out.handle;
    g->bos[slot].gpu_va       = gpu_va;
    g->bos[slot].size         = asize;
    g->bos[slot].cpu_ptr      = ptr;
    g->bos[slot].always_valid = (create_flags & TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID) != 0;
    return slot;
}

static inline void ts_igpu_bo_free(ts_igpu_t *g, int slot)
{
    struct ts_amdgpu_gem_va va;
    struct ts_drm_gem_close cl;

    if (slot < 0 || slot >= TS_IGPU_MAX_BOS || !g->bos[slot].alive)
        return;

    if (g->bos[slot].cpu_ptr != NULL)
        munmap(g->bos[slot].cpu_ptr, g->bos[slot].size);

    memset(&va, 0, sizeof(va));
    va.handle       = g->bos[slot].handle;
    va.operation    = TS_AMDGPU_VA_OP_UNMAP;
    va.va_address   = g->bos[slot].gpu_va;
    va.offset_in_bo = 0;
    va.map_size     = (uint64_t)g->bos[slot].size;
    (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_GEM_VA, &va);

    cl.handle = g->bos[slot].handle;
    cl.pad    = 0;
    (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_GEM_CLOSE, &cl);

    memset(&g->bos[slot], 0, sizeof(g->bos[slot]));
}

static inline void ts_igpu_close(ts_igpu_t *g)
{
    int i;
    if (g == NULL || g->fd < 0)
        return;
    for (i = 0; i < TS_IGPU_MAX_BOS; i++)
        ts_igpu_bo_free(g, i);
    if (g->ctx_id != 0) {
        union ts_amdgpu_ctx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.in.op     = TS_AMDGPU_CTX_OP_FREE_CTX;
        ctx.in.ctx_id = g->ctx_id;
        (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_CTX, &ctx);
        g->ctx_id = 0;
    }
    close(g->fd);
    g->fd = -1;
}

/* ---- PM4 Compute Ring Command Builder ---- */

static inline uint32_t ts_pm4_hdr(uint32_t opcode, uint32_t body_dwords)
{
    return 0xC0000002u | ((body_dwords - 1u) << 16) | (opcode << 8);
}

static inline uint32_t ts_pm4_hdr_gfx(uint32_t opcode, uint32_t body_dwords)
{
    return 0xC0000000u | ((body_dwords - 1u) << 16) | (opcode << 8);
}

static inline int ts_igpu_ctx_alloc_prio(const ts_igpu_t *g, int32_t priority, uint32_t *out_ctx)
{
    union ts_amdgpu_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.in.op       = TS_AMDGPU_CTX_OP_ALLOC_CTX;
    ctx.in.priority = priority;
    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_CTX, &ctx) != 0)
        return -1;
    if (out_ctx)
        *out_ctx = ctx.out_alloc.ctx_id;
    return 0;
}

static inline void ts_igpu_ctx_free(const ts_igpu_t *g, uint32_t ctx_id)
{
    union ts_amdgpu_ctx ctx;
    if (ctx_id == 0)
        return;
    memset(&ctx, 0, sizeof(ctx));
    ctx.in.op     = TS_AMDGPU_CTX_OP_FREE_CTX;
    ctx.in.ctx_id = ctx_id;
    (void)ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_CTX, &ctx);
}

static inline int ts_igpu_ctx_query_state2(const ts_igpu_t *g, uint32_t ctx_id, uint64_t *out_flags)
{
    union ts_amdgpu_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.in.op     = TS_AMDGPU_CTX_OP_QUERY_STATE2;
    ctx.in.ctx_id = ctx_id;
    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_CTX, &ctx) != 0)
        return -1;
    if (out_flags)
        *out_flags = ctx.out_state.flags;
    return 0;
}

static inline int ts_igpu_bo_map_alias(ts_igpu_t *g, int slot, uint32_t vm_flags, uint64_t *out_va)
{
    struct ts_amdgpu_gem_va va;
    uint64_t gpu_va;
    if (slot < 0 || slot >= TS_IGPU_MAX_BOS || !g->bos[slot].alive)
        return -1;
    gpu_va     = ts_igpu_align_up(g->va_next, g->va_align);
    g->va_next = ts_igpu_align_up(gpu_va + (uint64_t)g->bos[slot].size, g->va_align);
    memset(&va, 0, sizeof(va));
    va.handle       = g->bos[slot].handle;
    va.operation    = TS_AMDGPU_VA_OP_MAP;
    va.flags        = vm_flags;
    va.va_address   = gpu_va;
    va.offset_in_bo = 0;
    va.map_size     = (uint64_t)g->bos[slot].size;
    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_GEM_VA, &va) != 0)
        return -1;
    if (out_va)
        *out_va = gpu_va;
    return 0;
}

static inline int ts_igpu_bo_unmap_alias(ts_igpu_t *g, int slot, uint64_t alias_va)
{
    struct ts_amdgpu_gem_va va;
    if (slot < 0 || slot >= TS_IGPU_MAX_BOS || !g->bos[slot].alive)
        return -1;
    memset(&va, 0, sizeof(va));
    va.handle       = g->bos[slot].handle;
    va.operation    = TS_AMDGPU_VA_OP_UNMAP;
    va.va_address   = alias_va;
    va.offset_in_bo = 0;
    va.map_size     = (uint64_t)g->bos[slot].size;
    return ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_GEM_VA, &va);
}

static inline int ts_igpu_bo_va_replace(ts_igpu_t *g, int slot, uint32_t new_vm_flags)
{
    struct ts_amdgpu_gem_va va;
    if (slot < 0 || slot >= TS_IGPU_MAX_BOS || !g->bos[slot].alive)
        return -1;
    memset(&va, 0, sizeof(va));
    va.handle       = g->bos[slot].handle;
    va.operation    = TS_AMDGPU_VA_OP_REPLACE;
    va.flags        = new_vm_flags;
    va.va_address   = g->bos[slot].gpu_va;
    va.offset_in_bo = 0;
    va.map_size     = (uint64_t)g->bos[slot].size;
    return ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_GEM_VA, &va);
}

static inline void ts_pm4_reset(ts_pm4_ib_t *ib, void *cpu_ptr, size_t bytes)
{
    ib->words      = (volatile uint32_t *)cpu_ptr;
    ib->max_dwords = (uint32_t)(bytes / 4u);
    ib->pos        = 0;
}

static inline void ts_pm4_emit(ts_pm4_ib_t *ib, uint32_t word)
{
    if (ib->pos < ib->max_dwords)
        ib->words[ib->pos++] = word;
}

static inline void ts_pm4_pad(ts_pm4_ib_t *ib, uint32_t align_bytes)
{
    uint32_t align_dw = (align_bytes >= 4u) ? (align_bytes / 4u) : 1u;
    while ((ib->pos % align_dw) != 0u)
        ts_pm4_emit(ib, TS_PM4_NOP_1DW);
}

static inline void ts_pm4_write_data32(ts_pm4_ib_t *ib, uint64_t dst_va, uint32_t v)
{
    /* PKT3_WRITE_DATA: DST_SEL=5 (memory), WR_CONFIRM=1 -> control 0x00100500 */
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_WRITE_DATA, 4u));
    ts_pm4_emit(ib, 0x00100500u);
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, v);
}

static inline void ts_pm4_write_data_n(ts_pm4_ib_t *ib, uint64_t dst_va,
                                       const uint32_t *vals, uint32_t count)
{
    uint32_t i;
    if (count == 0)
        return;
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_WRITE_DATA, 3u + count));
    ts_pm4_emit(ib, 0x00100500u);
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    for (i = 0; i < count; i++)
        ts_pm4_emit(ib, vals[i]);
}

static inline void ts_pm4_acquire_mem(ts_pm4_ib_t *ib, uint32_t gcr_cntl)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_ACQUIRE_MEM, 7u));
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, 0xFFFFFFFFu);
    ts_pm4_emit(ib, 0x000000FFu);
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, 0x0000000Au);
    ts_pm4_emit(ib, gcr_cntl);
}

/* Map the GFX10/11 GCR_CNTL constants used by the probes to GFX9 CP_COHER_CNTL. */
static inline uint32_t ts_pm4_gfx9_gcr_from_gfx10(uint32_t gcr)
{
    switch (gcr) {
    case TS_GCR_GL0_GL1_INV: return TS_GFX9_GCR_GL0_GL1_INV;
    case TS_GCR_ICACHE_INV:  return TS_GFX9_GCR_ICACHE_INV;
    case TS_GCR_GL2_WB:      return TS_GFX9_GCR_GL2_WB;
    case TS_GCR_GL2_WB_INV:  return TS_GFX9_GCR_GL2_WB_INV;
    case TS_GCR_ALL_INV:     return TS_GFX9_GCR_ALL_INV;
    default:
        /* Already a GFX9 CP_COHER_CNTL value (bit 31 set), or fall back to a
         * conservative full invalidate rather than passing GFX10 bits through. */
        return (gcr & (1u << 31)) ? gcr : TS_GFX9_GCR_ALL_INV;
    }
}

/*
 * Generation-aware full or range-scoped PKT3_ACQUIRE_MEM:
 *   size_bytes == 0: full-cache scope (COHER_SIZE = 0xFFFFFFFF / 0xFF).
 *   size_bytes >  0: 256-byte aligned range [base_va, base_va + size_bytes).
 *   GFX10/11/12: 7 body dwords, GCR_CNTL in dword 7 (GL2_RANGE=2 when ranged).
 *   GFX9 (MEC):  6 body dwords, CP_COHER_CNTL in dword 1 (direct BASE/SIZE).
 */
static inline void ts_pm4_acquire_mem_range_gfx(ts_pm4_ib_t *ib, uint32_t gfx_major,
                                                uint64_t base_va, uint64_t size_bytes,
                                                uint32_t gcr_cntl)
{
    uint32_t sz_lo = 0xFFFFFFFFu;
    uint32_t sz_hi = 0x000000FFu;
    uint32_t ba_lo = 0u;
    uint32_t ba_hi = 0u;
    if (size_bytes > 0ULL) {
        uint64_t start256 = base_va >> 8;
        uint64_t end256   = (base_va + size_bytes + 255ULL) >> 8;
        uint64_t sz256    = end256 - start256;
        sz_lo = (uint32_t)(sz256 & 0xFFFFFFFFULL);
        sz_hi = (uint32_t)((sz256 >> 32) & 0xFFULL);
        ba_lo = (uint32_t)(start256 & 0xFFFFFFFFULL);
        ba_hi = (uint32_t)((start256 >> 32) & 0xFFFFFFULL);
    }
    if (gfx_major >= 10u) {
        uint32_t gcr = (size_bytes > 0ULL)
            ? ((gcr_cntl & 0xFFFFE7FFu) | TS_GCR_GL2_RANGE)
            : (gcr_cntl & 0xFFFFE7FFu);
        ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_ACQUIRE_MEM, 7u));
        ts_pm4_emit(ib, 0u);
        ts_pm4_emit(ib, sz_lo);
        ts_pm4_emit(ib, sz_hi);
        ts_pm4_emit(ib, ba_lo);
        ts_pm4_emit(ib, ba_hi);
        ts_pm4_emit(ib, 0x0000000Au);
        ts_pm4_emit(ib, gcr);
        return;
    }
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_ACQUIRE_MEM, 6u));
    ts_pm4_emit(ib, ts_pm4_gfx9_gcr_from_gfx10(gcr_cntl));
    ts_pm4_emit(ib, sz_lo);
    ts_pm4_emit(ib, sz_hi);
    ts_pm4_emit(ib, ba_lo);
    ts_pm4_emit(ib, ba_hi);
    ts_pm4_emit(ib, 0x0000000Au);
}

static inline void ts_pm4_acquire_mem_gfx(ts_pm4_ib_t *ib, uint32_t gfx_major, uint32_t gcr_cntl)
{
    ts_pm4_acquire_mem_range_gfx(ib, gfx_major, 0ULL, 0ULL, gcr_cntl);
}

static inline void ts_pm4_release_ts(ts_pm4_ib_t *ib, uint64_t dst_va)
{
    /* PKT3_RELEASE_MEM: BOTTOM_OF_PIPE_TS (40), EVENT_INDEX=5 (EOP), DATA_SEL=3 (GPU clock) */
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_RELEASE_MEM, 7u));
    ts_pm4_emit(ib, 0x00000528u);
    ts_pm4_emit(ib, 0x60000000u);
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, 0u);
}

static inline void ts_pm4_release_data64(ts_pm4_ib_t *ib, uint64_t dst_va, uint64_t val)
{
    /* PKT3_RELEASE_MEM: BOTTOM_OF_PIPE_TS (40), EVENT_INDEX=5 (EOP), DATA_SEL=2 (64-bit imm) */
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_RELEASE_MEM, 7u));
    ts_pm4_emit(ib, 0x00000528u);
    ts_pm4_emit(ib, 0x40000000u);
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, (uint32_t)(val & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(val >> 32));
    ts_pm4_emit(ib, 0u);
}

static inline void ts_pm4_set_sh1(ts_pm4_ib_t *ib, uint32_t reg, uint32_t v0)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_SET_SH_REG, 2u));
    ts_pm4_emit(ib, reg);
    ts_pm4_emit(ib, v0);
}

static inline void ts_pm4_set_sh2(ts_pm4_ib_t *ib, uint32_t reg, uint32_t v0, uint32_t v1)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_SET_SH_REG, 3u));
    ts_pm4_emit(ib, reg);
    ts_pm4_emit(ib, v0);
    ts_pm4_emit(ib, v1);
}

static inline void ts_pm4_set_sh3(ts_pm4_ib_t *ib, uint32_t reg, uint32_t v0, uint32_t v1, uint32_t v2)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_SET_SH_REG, 4u));
    ts_pm4_emit(ib, reg);
    ts_pm4_emit(ib, v0);
    ts_pm4_emit(ib, v1);
    ts_pm4_emit(ib, v2);
}

static inline void ts_pm4_cs_flush(ts_pm4_ib_t *ib)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_EVENT_WRITE, 1u));
    ts_pm4_emit(ib, TS_GFX10_EVENT_CS_PARTIAL);
}

static inline void ts_pm4_wait_reg_mem(ts_pm4_ib_t *ib,
                                       uint64_t poll_va,
                                       uint32_t ref,
                                       uint32_t mask,
                                       uint32_t poll_interval)
{
    /* mem_space=1 (bit 4), function=3 EQ (bits 2:0) -> 0x13 */
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_WAIT_REG_MEM, 6u));
    ts_pm4_emit(ib, 0x00000013u);
    ts_pm4_emit(ib, (uint32_t)(poll_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(poll_va >> 32));
    ts_pm4_emit(ib, ref);
    ts_pm4_emit(ib, mask);
    ts_pm4_emit(ib, poll_interval);
}

static inline void ts_pm4_dma_fill(ts_pm4_ib_t *ib, uint64_t dst_va, uint32_t fill_val, uint32_t bytes)
{
    /* PKT3_DMA_DATA: CP_SYNC(31) | SRC_SEL=DATA(2<<29) | DST_SEL=MEM(0<<20) */
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_DMA_DATA, 6u));
    ts_pm4_emit(ib, (1u << 31) | (2u << 29));
    ts_pm4_emit(ib, fill_val);
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, bytes & 0x03FFFFFFu);
}

static inline void ts_pm4_dma_copy(ts_pm4_ib_t *ib, uint64_t dst_va, uint64_t src_va, uint32_t bytes)
{
    /* PKT3_DMA_DATA: CP_SYNC(31) | SRC_SEL=MEM(0<<29) | DST_SEL=MEM(0<<20) */
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_DMA_DATA, 6u));
    ts_pm4_emit(ib, (1u << 31));
    ts_pm4_emit(ib, (uint32_t)(src_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(src_va >> 32));
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, bytes & 0x03FFFFFFu);
}

static inline void ts_pm4_dma_copy_ex(ts_pm4_ib_t *ib,
                                      int gfx_ring,
                                      uint64_t dst_va, uint64_t src_va, uint32_t bytes,
                                      int cp_sync,
                                      uint32_t src_sel, uint32_t dst_sel,
                                      uint32_t src_cp, uint32_t dst_cp,
                                      uint32_t cmd_flags)
{
    uint32_t ctrl = ((cp_sync ? 1u : 0u) << 31) |
                    ((src_sel & 3u) << 29) |
                    ((dst_cp & 3u) << 25) |
                    ((dst_sel & 3u) << 20) |
                    ((src_cp & 3u) << 13);
    ts_pm4_emit(ib, gfx_ring ? ts_pm4_hdr_gfx(TS_PM4_DMA_DATA, 6u)
                             : ts_pm4_hdr(TS_PM4_DMA_DATA, 6u));
    ts_pm4_emit(ib, ctrl);
    ts_pm4_emit(ib, (uint32_t)(src_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(src_va >> 32));
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, (bytes & 0x03FFFFFFu) | cmd_flags);
}

static inline void ts_pm4_copy_data(ts_pm4_ib_t *ib,
                                    int gfx_ring,
                                    uint32_t src_sel, uint32_t dst_sel,
                                    uint64_t src_va, uint64_t dst_va,
                                    int count64, int wr_confirm,
                                    uint32_t src_cp, uint32_t dst_cp,
                                    int pfp)
{
    uint32_t ctrl = (src_sel & 0xFu) |
                    ((dst_sel & 0xFu) << 8) |
                    ((src_cp & 3u) << 13) |
                    ((count64 ? 1u : 0u) << 16) |
                    ((wr_confirm ? 1u : 0u) << 20) |
                    ((dst_cp & 3u) << 25) |
                    ((pfp ? 1u : 0u) << 30);
    ts_pm4_emit(ib, gfx_ring ? ts_pm4_hdr_gfx(TS_PM4_COPY_DATA, 5u)
                             : ts_pm4_hdr(TS_PM4_COPY_DATA, 5u));
    ts_pm4_emit(ib, ctrl);
    ts_pm4_emit(ib, (uint32_t)(src_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(src_va >> 32));
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
}

static inline void ts_pm4_indirect_buffer(ts_pm4_ib_t *ib,
                                          int gfx_ring,
                                          uint64_t ib_va,
                                          uint32_t ib_dwords,
                                          int chain,
                                          uint32_t cache_policy)
{
    uint32_t dw3 = (ib_dwords & 0xFFFFFu) |
                   ((chain ? 1u : 0u) << 20) |
                   (1u << 23) | /* VALID */
                   ((cache_policy & 3u) << 28);
    ts_pm4_emit(ib, gfx_ring ? ts_pm4_hdr_gfx(TS_PM4_INDIRECT_BUFFER, 3u)
                             : ts_pm4_hdr(TS_PM4_INDIRECT_BUFFER, 3u));
    ts_pm4_emit(ib, (uint32_t)(ib_va & 0xFFFFFFFCULL));
    ts_pm4_emit(ib, (uint32_t)(ib_va >> 32));
    ts_pm4_emit(ib, dw3);
}

static inline void ts_pm4_cond_exec(ts_pm4_ib_t *ib, int gfx_ring,
                                    uint64_t cond_va, uint32_t skip_dwords)
{
    ts_pm4_emit(ib, gfx_ring ? ts_pm4_hdr_gfx(TS_PM4_COND_EXEC, 4u)
                             : ts_pm4_hdr(TS_PM4_COND_EXEC, 4u));
    ts_pm4_emit(ib, (uint32_t)(cond_va & 0xFFFFFFFCULL));
    ts_pm4_emit(ib, (uint32_t)(cond_va >> 32));
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, skip_dwords);
}

static inline void ts_pm4_write_data_ex(ts_pm4_ib_t *ib, int gfx_ring,
                                        uint64_t dst_va, uint32_t v,
                                        uint32_t dst_sel, int wr_confirm,
                                        uint32_t cache_policy)
{
    uint32_t ctrl = ((dst_sel & 0xFu) << 8) |
                    ((wr_confirm ? 1u : 0u) << 20) |
                    ((cache_policy & 3u) << 25);
    ts_pm4_emit(ib, gfx_ring ? ts_pm4_hdr_gfx(TS_PM4_WRITE_DATA, 4u)
                             : ts_pm4_hdr(TS_PM4_WRITE_DATA, 4u));
    ts_pm4_emit(ib, ctrl);
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, v);
}

static inline void ts_pm4_pfp_sync_me(ts_pm4_ib_t *ib)
{
    ts_pm4_emit(ib, ts_pm4_hdr_gfx(TS_PM4_PFP_SYNC_ME, 1u));
    ts_pm4_emit(ib, 0u);
}

static inline void ts_pm4_release_ts_ex(ts_pm4_ib_t *ib, int gfx_ring, uint64_t dst_va)
{
    ts_pm4_emit(ib, gfx_ring ? ts_pm4_hdr_gfx(TS_PM4_RELEASE_MEM, 7u)
                             : ts_pm4_hdr(TS_PM4_RELEASE_MEM, 7u));
    ts_pm4_emit(ib, 0x00000528u);
    ts_pm4_emit(ib, 0x60000000u);
    ts_pm4_emit(ib, (uint32_t)(dst_va & 0xFFFFFFFFULL));
    ts_pm4_emit(ib, (uint32_t)(dst_va >> 32));
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, 0u);
    ts_pm4_emit(ib, 0u);
}

static inline void ts_pm4_dispatch_w32_setup_lds(ts_pm4_ib_t *ib,
                                                 uint64_t shader_va,
                                                 uint64_t kernarg_va,
                                                 uint32_t vgprs,
                                                 uint32_t local_x,
                                                 uint32_t lds_bytes)
{
    uint32_t gran     = (vgprs > 0u) ? ((vgprs - 1u) / 8u) : 0u;
    uint32_t rsrc1    = TS_GFX10_RSRC1_BASE | (0xC0u << 12) | (gran & 0x3Fu);
    uint32_t lds_gran = (lds_bytes + 511u) / 512u; /* 128-dword = 512-byte blocks in bits [23:15] */
    uint32_t rsrc2    = 0x00000084u | ((lds_gran & 0x1FFu) << 15);

    ts_pm4_set_sh2(ib, TS_SH_COMPUTE_PGM_LO,
                   (uint32_t)((shader_va >> 8) & 0xFFFFFFFFULL),
                   (uint32_t)((shader_va >> 40) & 0xFFFFFFULL));
    ts_pm4_set_sh2(ib, TS_SH_COMPUTE_PGM_RSRC1, rsrc1, rsrc2);
    ts_pm4_set_sh1(ib, TS_SH_COMPUTE_PGM_RSRC3, 0u);
    ts_pm4_set_sh1(ib, TS_SH_COMPUTE_RESOURCE_LIMITS, 0u);
    ts_pm4_set_sh1(ib, TS_SH_COMPUTE_TMPRING_SIZE, 0u);
    ts_pm4_set_sh3(ib, TS_SH_COMPUTE_START_X, 0u, 0u, 0u);
    ts_pm4_set_sh3(ib, TS_SH_COMPUTE_NUM_THREAD_X, local_x, 1u, 1u);
    ts_pm4_set_sh2(ib, TS_SH_COMPUTE_USER_DATA_0,
                   (uint32_t)(kernarg_va & 0xFFFFFFFFULL),
                   (uint32_t)(kernarg_va >> 32));
}

static inline void ts_pm4_dispatch_w32_setup(ts_pm4_ib_t *ib,
                                             uint64_t shader_va,
                                             uint64_t kernarg_va,
                                             uint32_t vgprs,
                                             uint32_t local_x)
{
    ts_pm4_dispatch_w32_setup_lds(ib, shader_va, kernarg_va, vgprs, local_x, 0u);
}

static inline void ts_pm4_dispatch_w32_go(ts_pm4_ib_t *ib, uint32_t workgroups)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_DISPATCH_DIRECT, 4u));
    ts_pm4_emit(ib, workgroups);
    ts_pm4_emit(ib, 1u);
    ts_pm4_emit(ib, 1u);
    ts_pm4_emit(ib, TS_GFX10_DISPATCH_W32);
}

static inline void ts_pm4_dispatch_w32(ts_pm4_ib_t *ib,
                                       uint64_t shader_va,
                                       uint64_t kernarg_va,
                                       uint32_t vgprs,
                                       uint32_t workgroups,
                                       uint32_t local_x)
{
    ts_pm4_dispatch_w32_setup(ib, shader_va, kernarg_va, vgprs, local_x);
    ts_pm4_dispatch_w32_go(ib, workgroups);
    ts_pm4_cs_flush(ib);
}

static inline void ts_pm4_dispatch_w64_gfx9_setup(ts_pm4_ib_t *ib,
                                                  uint64_t shader_va,
                                                  uint64_t kernarg_va,
                                                  uint32_t vgprs,
                                                  uint32_t sgprs,
                                                  uint32_t local_x)
{
    uint32_t vgran = (vgprs > 0u) ? ((vgprs - 1u) / 4u) : 0u;
    uint32_t sgran = (sgprs > 0u) ? ((sgprs - 1u) / 8u) : 0u;
    uint32_t rsrc1 = TS_GFX9_RSRC1_BASE | (0xC0u << 12) | ((sgran & 0xFu) << 6) | (vgran & 0x3Fu);
    uint32_t rsrc2 = 0x00000084u;

    ts_pm4_set_sh2(ib, TS_SH_COMPUTE_PGM_LO,
                   (uint32_t)((shader_va >> 8) & 0xFFFFFFFFULL),
                   (uint32_t)((shader_va >> 40) & 0xFFFFFFULL));
    ts_pm4_set_sh2(ib, TS_SH_COMPUTE_PGM_RSRC1, rsrc1, rsrc2);
    ts_pm4_set_sh1(ib, TS_SH_COMPUTE_RESOURCE_LIMITS, 0u);
    ts_pm4_set_sh1(ib, TS_SH_COMPUTE_TMPRING_SIZE, 0u);
    ts_pm4_set_sh3(ib, TS_SH_COMPUTE_START_X, 0u, 0u, 0u);
    ts_pm4_set_sh3(ib, TS_SH_COMPUTE_NUM_THREAD_X, local_x, 1u, 1u);
    ts_pm4_set_sh2(ib, TS_SH_COMPUTE_USER_DATA_0,
                   (uint32_t)(kernarg_va & 0xFFFFFFFFULL),
                   (uint32_t)(kernarg_va >> 32));
}

static inline void ts_pm4_dispatch_w64_gfx9_go(ts_pm4_ib_t *ib, uint32_t workgroups)
{
    ts_pm4_emit(ib, ts_pm4_hdr(TS_PM4_DISPATCH_DIRECT, 4u));
    ts_pm4_emit(ib, workgroups);
    ts_pm4_emit(ib, 1u);
    ts_pm4_emit(ib, 1u);
    ts_pm4_emit(ib, TS_GFX9_DISPATCH_W64);
}

static inline void ts_pm4_dispatch_gfx(ts_pm4_ib_t *ib,
                                       uint32_t gfx_major,
                                       uint64_t shader_va,
                                       uint64_t kernarg_va,
                                       uint32_t vgprs,
                                       uint32_t workgroups,
                                       uint32_t local_x)
{
    if (gfx_major < 10u) {
        ts_pm4_dispatch_w64_gfx9_setup(ib, shader_va, kernarg_va, vgprs, 16u, local_x);
        ts_pm4_dispatch_w64_gfx9_go(ib, workgroups);
        ts_pm4_cs_flush(ib);
    } else {
        ts_pm4_dispatch_w32(ib, shader_va, kernarg_va, vgprs, workgroups, local_x);
    }
}

/* Emit a 1-instruction s_endpgm noop shader for GFX9/GFX10 (0xBF810000) or GFX11 (0xBFB00000). */
static inline int ts_igpu_emit_noop_kernel(uint32_t gfx_major, uint32_t *code, int max_dw)
{
    if (max_dw < 1)
        return 0;
    code[0] = (gfx_major >= 11u) ? 0xBFB00000u : 0xBF810000u;
    return 1;
}

static inline int ts_igpu_require_gc_range(const ts_igpu_t *g, uint32_t min_major,
                                           uint32_t max_major, const char *probe)
{
    uint32_t got_major = g->compute_ip.hw_ip_version_major;
    uint32_t got_minor = g->compute_ip.hw_ip_version_minor;
    if (got_major < min_major || got_major > max_major) {
        fprintf(stderr,
                "%s: refusing to run: requires GC %u.x-%u.x, detected GC %u.%u\n",
                probe, min_major, max_major, got_major, got_minor);
        return -1;
    }
    return 0;
}

/* Shader probes in this tree emit GFX11 (GC 11.x, RDNA 3) machine code. Refuse to
 * submit them on any other generation rather than risk a GPU hang. */
static inline int ts_igpu_require_gc_major(const ts_igpu_t *g, uint32_t major, const char *probe)
{
    uint32_t got_major = g->compute_ip.hw_ip_version_major;
    uint32_t got_minor = g->compute_ip.hw_ip_version_minor;
    if (got_major != major) {
        fprintf(stderr,
                "%s: refusing to run: requires GC %u.x (GFX11/RDNA 3 shaders), detected GC %u.%u\n",
                probe, major, got_major, got_minor);
        return -1;
    }
    return 0;
}

/* ---- Command submission & completion wait ---- */

static inline int ts_igpu_submit_ctx_at(ts_igpu_t *g,
                                        uint32_t ctx_id,
                                        uint32_t ip_type,
                                        uint32_t ring,
                                        int ib_slot,
                                        uint64_t ib_byte_off,
                                        uint32_t ib_dwords,
                                        uint32_t ib_flags,
                                        uint64_t *out_seq)
{
    struct ts_amdgpu_cs_chunk chunks[2];
    uint64_t chunk_ptrs[2];
    struct ts_amdgpu_cs_chunk_ib ib_chunk;
    struct ts_amdgpu_bo_list_in bo_list;
    struct ts_amdgpu_bo_list_entry entries[TS_IGPU_MAX_BOS];
    union ts_amdgpu_cs cs;
    uint32_t nbo = 0;
    uint32_t nchunks = 1;
    int i;

    if (ib_slot < 0 || ib_slot >= TS_IGPU_MAX_BOS || !g->bos[ib_slot].alive)
        return -1;

    for (i = 0; i < TS_IGPU_MAX_BOS; i++) {
        if (g->bos[i].alive && !g->bos[i].always_valid) {
            entries[nbo].bo_handle   = g->bos[i].handle;
            entries[nbo].bo_priority = 0;
            nbo++;
        }
    }

    memset(&ib_chunk, 0, sizeof(ib_chunk));
    ib_chunk.flags       = ib_flags;
    ib_chunk.va_start    = g->bos[ib_slot].gpu_va + ib_byte_off;
    ib_chunk.ib_bytes    = ib_dwords * 4u;
    ib_chunk.ip_type     = ip_type;
    ib_chunk.ip_instance = 0;
    ib_chunk.ring        = ring;

    chunks[0].chunk_id   = TS_AMDGPU_CHUNK_ID_IB;
    chunks[0].length_dw  = (uint32_t)(sizeof(ib_chunk) / 4u);
    chunks[0].chunk_data = (uint64_t)(uintptr_t)&ib_chunk;
    chunk_ptrs[0]        = (uint64_t)(uintptr_t)&chunks[0];

    if (nbo > 0) {
        memset(&bo_list, 0, sizeof(bo_list));
        bo_list.bo_number    = nbo;
        bo_list.bo_info_size = (uint32_t)sizeof(struct ts_amdgpu_bo_list_entry);
        bo_list.bo_info_ptr  = (uint64_t)(uintptr_t)entries;

        chunks[1].chunk_id   = TS_AMDGPU_CHUNK_ID_BO_HANDLES;
        chunks[1].length_dw  = (uint32_t)(sizeof(bo_list) / 4u);
        chunks[1].chunk_data = (uint64_t)(uintptr_t)&bo_list;
        chunk_ptrs[1]        = (uint64_t)(uintptr_t)&chunks[1];
        nchunks = 2;
    }

    memset(&cs, 0, sizeof(cs));
    cs.in.ctx_id         = ctx_id;
    cs.in.bo_list_handle = 0;
    cs.in.num_chunks     = nchunks;
    cs.in.flags          = 0;
    cs.in.chunks         = (uint64_t)(uintptr_t)chunk_ptrs;

    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_CS, &cs) != 0)
        return -1;
    g->last_seq = cs.out.handle;
    if (out_seq != NULL)
        *out_seq = cs.out.handle;
    return 0;
}

static inline int ts_igpu_submit_at(ts_igpu_t *g,
                                    uint32_t ip_type,
                                    uint32_t ring,
                                    int ib_slot,
                                    uint64_t ib_byte_off,
                                    uint32_t ib_dwords,
                                    uint32_t ib_flags,
                                    uint64_t *out_seq)
{
    int rc = ts_igpu_submit_ctx_at(g, g->ctx_id, ip_type, ring, ib_slot, ib_byte_off, ib_dwords, ib_flags, out_seq);
    if (rc != 0)
        perror("AMDGPU_CS");
    return rc;
}

static inline int ts_igpu_submit_multi_ib(ts_igpu_t *g,
                                          uint32_t ctx_id,
                                          uint32_t ip_type,
                                          uint32_t ring,
                                          int ib_slot,
                                          const uint64_t *ib_offs,
                                          const uint32_t *ib_dwords,
                                          uint32_t num_ibs,
                                          uint32_t ib_flags,
                                          uint64_t *out_seq)
{
    struct ts_amdgpu_cs_chunk chunks[17];
    uint64_t chunk_ptrs[17];
    struct ts_amdgpu_cs_chunk_ib ib_chunks[16];
    struct ts_amdgpu_bo_list_in bo_list;
    struct ts_amdgpu_bo_list_entry entries[TS_IGPU_MAX_BOS];
    union ts_amdgpu_cs cs;
    uint32_t nbo = 0, nchunks = 0, i;

    if (ib_slot < 0 || ib_slot >= TS_IGPU_MAX_BOS || !g->bos[ib_slot].alive)
        return -1;
    if (num_ibs == 0 || num_ibs > 16u)
        return -1;

    for (i = 0; i < TS_IGPU_MAX_BOS; i++) {
        if (g->bos[i].alive && !g->bos[i].always_valid) {
            entries[nbo].bo_handle   = g->bos[i].handle;
            entries[nbo].bo_priority = 0;
            nbo++;
        }
    }

    for (i = 0; i < num_ibs; i++) {
        memset(&ib_chunks[i], 0, sizeof(ib_chunks[i]));
        ib_chunks[i].flags       = ib_flags;
        ib_chunks[i].va_start    = g->bos[ib_slot].gpu_va + ib_offs[i];
        ib_chunks[i].ib_bytes    = ib_dwords[i] * 4u;
        ib_chunks[i].ip_type     = ip_type;
        ib_chunks[i].ip_instance = 0;
        ib_chunks[i].ring        = ring;

        chunks[nchunks].chunk_id   = TS_AMDGPU_CHUNK_ID_IB;
        chunks[nchunks].length_dw  = (uint32_t)(sizeof(ib_chunks[i]) / 4u);
        chunks[nchunks].chunk_data = (uint64_t)(uintptr_t)&ib_chunks[i];
        chunk_ptrs[nchunks]        = (uint64_t)(uintptr_t)&chunks[nchunks];
        nchunks++;
    }

    if (nbo > 0) {
        memset(&bo_list, 0, sizeof(bo_list));
        bo_list.bo_number    = nbo;
        bo_list.bo_info_size = (uint32_t)sizeof(struct ts_amdgpu_bo_list_entry);
        bo_list.bo_info_ptr  = (uint64_t)(uintptr_t)entries;

        chunks[nchunks].chunk_id   = TS_AMDGPU_CHUNK_ID_BO_HANDLES;
        chunks[nchunks].length_dw  = (uint32_t)(sizeof(bo_list) / 4u);
        chunks[nchunks].chunk_data = (uint64_t)(uintptr_t)&bo_list;
        chunk_ptrs[nchunks]        = (uint64_t)(uintptr_t)&chunks[nchunks];
        nchunks++;
    }

    memset(&cs, 0, sizeof(cs));
    cs.in.ctx_id         = ctx_id;
    cs.in.bo_list_handle = 0;
    cs.in.num_chunks     = nchunks;
    cs.in.flags          = 0;
    cs.in.chunks         = (uint64_t)(uintptr_t)chunk_ptrs;

    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_CS, &cs) != 0)
        return -1;
    g->last_seq = cs.out.handle;
    if (out_seq != NULL)
        *out_seq = cs.out.handle;
    return 0;
}

static inline int ts_igpu_wait_cs_ctx(ts_igpu_t *g, uint32_t ctx_id, uint32_t ip_type, uint32_t ring,
                                      uint64_t seq, uint64_t timeout_ms, uint64_t *out_status)
{
    union ts_amdgpu_wait_cs w;
    if (seq == 0)
        return 0;

    memset(&w, 0, sizeof(w));
    w.in.handle      = seq;
    w.in.timeout     = ts_igpu_now_ns() + timeout_ms * 1000000ULL;
    w.in.ip_type     = ip_type;
    w.in.ip_instance = 0;
    w.in.ring        = ring;
    w.in.ctx_id      = ctx_id;

    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_WAIT_CS, &w) != 0)
        return -1;
    if (out_status)
        *out_status = w.out.status;
    return (w.out.status == 0) ? 0 : 1;
}

static inline int ts_igpu_submit(ts_igpu_t *g,
                                 uint32_t ip_type,
                                 uint32_t ring,
                                 int ib_slot,
                                 uint32_t ib_dwords,
                                 uint32_t ib_flags)
{
    return ts_igpu_submit_at(g, ip_type, ring, ib_slot, 0ULL, ib_dwords, ib_flags, NULL);
}

static inline int ts_igpu_wait_cs_seq(ts_igpu_t *g, uint32_t ip_type, uint32_t ring,
                                      uint64_t seq, uint64_t timeout_ms)
{
    union ts_amdgpu_wait_cs w;
    if (seq == 0)
        return 0;

    memset(&w, 0, sizeof(w));
    w.in.handle      = seq;
    w.in.timeout     = ts_igpu_now_ns() + timeout_ms * 1000000ULL;
    w.in.ip_type     = ip_type;
    w.in.ip_instance = 0;
    w.in.ring        = ring;
    w.in.ctx_id      = g->ctx_id;

    if (ts_igpu_ioctl(g->fd, TS_DRM_IOCTL_AMDGPU_WAIT_CS, &w) != 0) {
        perror("AMDGPU_WAIT_CS");
        return -1;
    }
    if (w.out.status != 0) {
        fprintf(stderr, "ts_igpu: WAIT_CS timed out (busy)\n");
        return -1;
    }
    return 0;
}

static inline int ts_igpu_wait_cs(ts_igpu_t *g, uint32_t ip_type, uint32_t ring, uint64_t timeout_ms)
{
    return ts_igpu_wait_cs_seq(g, ip_type, ring, g->last_seq, timeout_ms);
}

#endif /* TAILSLAYER_TS_IGPU_H */
