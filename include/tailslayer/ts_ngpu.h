/*
 * ts_ngpu.h — Direct NVIDIA GPU (RM ioctls on /dev/nvidia* + GPFIFO channel + QMD compute) in raw C99
 *
 * Zero external library dependencies (no libcuda, no CUDA runtime, no kernel module headers).
 * Talks to the hardware the way xspe's src/hostisa/nvrm/{linux,rm,qmd,qmd1,qmd3}.lisp
 * (GPL-3.0-or-later) does: RM client/device/subdevice allocation, FERMI_VASPACE_A, sysmem
 * allocations mapped into the VA space, a GPFIFO channel under a TSG, USERD/USERMODE doorbells,
 * and QMD launch descriptors (v1.07 Pascal, v3.00 Ampere/Ada). Struct layouts, escape numbers
 * and class/method IDs follow the NVIDIA/open-gpu-kernel-modules and open-gpu-doc MIT headers
 * that xspe cites ([NVRM-ABI], [OPENGPUDOC]); the encoders here are a C99 transcription for
 * this probe, cross-checked against those xspe files and their hardware runs.
 *
 * Compiles with both standard C99 compilers (gcc/clang) and xspe's tools/xcc.
 */

#ifndef TAILSLAYER_TS_NGPU_H
#define TAILSLAYER_TS_NGPU_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

/* ---- Linux NVRM ioctl wire structs (LP64; natural C layout matches the driver ABI) ---- */

struct ts_nv_pci_info {
    uint32_t domain;
    uint8_t  bus;
    uint8_t  slot;
    uint8_t  function;
    uint16_t vendor_id;
    uint16_t device_id;
};

struct ts_nv_ioctl_card_info {
    uint8_t  valid;
    struct ts_nv_pci_info pci_info;
    uint32_t gpu_id;
    uint16_t interrupt_line;
    uint64_t reg_address;
    uint64_t reg_size;
    uint64_t fb_address;
    uint64_t fb_size;
    uint32_t minor_number;
    uint8_t  dev_name[10];
};

struct ts_nv_ioctl_card_info_table {
    struct ts_nv_ioctl_card_info cards[32];
};

struct ts_nv_ioctl_rm_api_version {
    uint32_t cmd;
    uint32_t reply;
    char     version_string[64];
};

struct ts_nv_ioctl_register_fd {
    int32_t ctl_fd;
};

struct ts_nv_os00_parameters {
    uint32_t h_root;
    uint32_t h_object_parent;
    uint32_t h_object_old;
    uint32_t status;
};

struct ts_nv_os33_parameters {
    uint32_t h_client;
    uint32_t h_device;
    uint32_t h_memory;
    uint64_t offset;
    uint64_t length;
    uint64_t p_linear_address;
    uint32_t status;
    uint32_t flags;
};

struct ts_nv_ioctl_nvos33_with_fd {
    struct ts_nv_os33_parameters params;
    int32_t fd;
};

struct ts_nv_os34_parameters {
    uint32_t h_client;
    uint32_t h_device;
    uint32_t h_memory;
    uint64_t p_linear_address;
    uint32_t status;
    uint32_t flags;
};

struct ts_nv_os46_parameters {
    uint32_t h_client;
    uint32_t h_device;
    uint32_t h_dma;
    uint32_t h_memory;
    uint64_t offset;
    uint64_t length;
    uint32_t flags;
    uint32_t flags2;
    uint32_t kind_override;
    uint64_t dma_offset;
    uint32_t status;
};

struct ts_nv_os47_parameters {
    uint32_t h_client;
    uint32_t h_device;
    uint32_t h_dma;
    uint32_t h_memory;
    uint32_t flags;
    uint64_t dma_offset;
    uint64_t size;
    uint32_t status;
};

struct ts_nv_os54_parameters {
    uint32_t h_client;
    uint32_t h_object;
    uint32_t cmd;
    uint32_t flags;
    uint64_t params;
    uint32_t params_size;
    uint32_t status;
};

struct ts_nv_os64_parameters {
    uint32_t h_root;
    uint32_t h_object_parent;
    uint32_t h_object_new;
    uint32_t h_class;
    uint64_t p_alloc_parms;
    uint64_t p_rights_requested;
    uint32_t params_size;
    uint32_t flags;
    uint32_t status;
};

/* ---- RM allocation parameter structs ---- */

struct ts_nv0080_alloc_parameters {
    uint32_t device_id;
    uint32_t h_client_share;
    uint32_t h_target_client;
    uint32_t h_target_device;
    uint32_t flags;
    uint32_t _pad0;
    uint64_t va_space_size;
    uint64_t va_start_internal;
    uint64_t va_limit_internal;
    uint32_t va_mode;
    uint32_t _pad1;
};

struct ts_nv2080_alloc_parameters {
    uint32_t sub_device_id;
};

struct ts_nv_vaspace_alloc_params {
    uint32_t index;
    uint32_t flags;
    uint64_t va_size;
    uint64_t va_start_internal;
    uint64_t va_limit_internal;
    uint32_t big_page_size;
    uint32_t _pad0;
    uint64_t va_base;
    uint32_t pasid;
    uint32_t _pad1;
};

struct ts_nv_memory_allocation_params {
    uint32_t owner;
    uint32_t type;
    uint32_t flags;
    uint32_t width;
    uint32_t height;
    int32_t  pitch;
    uint32_t attr;
    uint32_t attr2;
    uint32_t format;
    uint32_t compr_covg;
    uint32_t zcull_covg;
    uint64_t range_lo;
    uint64_t range_hi;
    uint64_t size;
    uint64_t alignment;
    uint64_t offset;
    uint64_t limit;
    uint64_t address;
    uint32_t ctag_offset;
    uint32_t h_vaspace;
    uint32_t internal_flags;
    uint32_t tag;
    int32_t  numa_node;
};

struct ts_nv_memory_virtual_allocation_params {
    uint64_t offset;
    uint64_t limit;
    uint32_t h_vaspace;
};

struct ts_nv_channel_group_alloc_params {
    uint32_t h_object_error;
    uint32_t h_object_ecc_error;
    uint32_t h_vaspace;
    uint32_t engine_type;
    uint8_t  b_is_calling_context_vgpu_plugin;
    uint32_t reserved;
    uint32_t reserved2;
    uint32_t internal_flags;
};

struct ts_nv_ctxshare_alloc_params {
    uint32_t h_vaspace;
    uint32_t flags;
    uint32_t subctx_id;
    uint32_t reserved;
};

struct ts_nv_memory_desc_params {
    uint64_t base;
    uint64_t size;
    uint32_t address_space;
    uint32_t cache_attrib;
};

struct ts_nv_channel_alloc_params {
    uint32_t h_object_error;
    uint32_t h_object_buffer;
    uint64_t gp_fifo_offset;
    uint32_t gp_fifo_entries;
    uint32_t flags;
    uint32_t h_context_share;
    uint32_t h_vaspace;
    uint32_t h_handle_vaspace;
    uint32_t h_userd_memory[8];
    uint64_t userd_offset[8];
    uint32_t engine_type;
    uint32_t cid;
    uint32_t sub_device_id;
    uint32_t h_object_ecc_error;
    struct ts_nv_memory_desc_params instance_mem;
    struct ts_nv_memory_desc_params userd_mem;
    struct ts_nv_memory_desc_params ramfc_mem;
    struct ts_nv_memory_desc_params mthdbuf_mem;
    uint32_t h_phys_channel_group;
    uint32_t internal_flags;
    struct ts_nv_memory_desc_params error_notifier_mem;
    struct ts_nv_memory_desc_params ecc_error_notifier_mem;
    uint32_t process_id;
    uint32_t sub_process_id;
    uint32_t encrypt_iv[3];
    uint32_t decrypt_iv[3];
    uint32_t hmac_nonce[8];
    uint32_t tpc_config_id;
    uint32_t _pad;
};

struct ts_nv_rm_mc_arch_info {
    uint32_t architecture;
    uint32_t implementation;
    uint32_t revision;
    uint8_t  sub_revision;
    uint8_t  _pad0;
    uint16_t _pad1;
};

struct ts_nv2080_ctrl_fb_get_info_v2_params {
    uint32_t fb_info_list_size;
    uint32_t fb_info_list[256]; /* 128 {index, data} pairs */
};

/* ---- ioctl request numbers: _IOWR('F', nr, struct) ---- */

#define TS_NGPU_IOCTL_CARD_INFO     _IOWR('F', 200, struct ts_nv_ioctl_card_info_table)
#define TS_NGPU_IOCTL_REGISTER_FD     _IOWR('F', 201, struct ts_nv_ioctl_register_fd)
#define TS_NGPU_IOCTL_CHECK_VERSION_STR     _IOWR('F', 210, struct ts_nv_ioctl_rm_api_version)
#define TS_NGPU_IOCTL_RM_FREE     _IOWR('F', 0x29, struct ts_nv_os00_parameters)
#define TS_NGPU_IOCTL_RM_CONTROL     _IOWR('F', 0x2A, struct ts_nv_os54_parameters)
#define TS_NGPU_IOCTL_RM_ALLOC     _IOWR('F', 0x2B, struct ts_nv_os64_parameters)
#define TS_NGPU_IOCTL_RM_MAP_MEMORY     _IOWR('F', 0x4E, struct ts_nv_ioctl_nvos33_with_fd)
#define TS_NGPU_IOCTL_RM_UNMAP_MEMORY     _IOWR('F', 0x4F, struct ts_nv_os34_parameters)
#define TS_NGPU_IOCTL_RM_MAP_MEMORY_DMA     _IOWR('F', 0x57, struct ts_nv_os46_parameters)
#define TS_NGPU_IOCTL_RM_UNMAP_MEMORY_DMA     _IOWR('F', 0x58, struct ts_nv_os47_parameters)

/* ---- RM classes, control commands, USERD offsets, methods ---- */

#define TS_NGPU_PCI_VENDOR_NVIDIA   0x10DEu

#define TS_NGPU_NV01_ROOT_CLIENT    0x00000041u
#define TS_NGPU_NV01_MEMORY_SYSTEM  0x0000003Eu
#define TS_NGPU_NV01_MEMORY_LOCAL_USER 0x00000040u /* VRAM */
#define TS_NGPU_NV01_MEMORY_VIRTUAL 0x00000070u
#define TS_NGPU_NV01_DEVICE_0       0x00000080u
#define TS_NGPU_NV20_SUBDEVICE_0    0x00002080u
#define TS_NGPU_FERMI_CONTEXT_SHARE_A 0x00009067u
#define TS_NGPU_FERMI_VASPACE_A     0x000090F1u
#define TS_NGPU_KEPLER_CHANNEL_GROUP_A 0x0000A06Cu
#define TS_NGPU_PASCAL_CHANNEL_GPFIFO_A 0x0000C06Fu
#define TS_NGPU_PASCAL_COMPUTE_A    0x0000C0C0u
#define TS_NGPU_PASCAL_COMPUTE_B    0x0000C1C0u
#define TS_NGPU_TURING_USERMODE_A   0x0000C461u
#define TS_NGPU_TURING_CHANNEL_GPFIFO_A 0x0000C46Fu
#define TS_NGPU_TURING_COMPUTE_A    0x0000C5C0u
#define TS_NGPU_AMPERE_USERMODE_A   0x0000C561u
#define TS_NGPU_AMPERE_CHANNEL_GPFIFO_A 0x0000C56Fu
#define TS_NGPU_AMPERE_COMPUTE_B    0x0000C7C0u
#define TS_NGPU_ADA_COMPUTE_A       0x0000C9C0u

#define TS_NGPU_NV2080_ENGINE_TYPE_GR0 1u

#define TS_NGPU_NV2080_CTRL_CMD_MC_GET_ARCH_INFO 0x20801701u
#define TS_NGPU_NV2080_CTRL_CMD_FB_GET_INFO_V2   0x20801303u
#define TS_NGPU_NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE 7u
#define TS_NGPU_NVA06C_CTRL_CMD_GPFIFO_SCHEDULE  0xA06C0101u
#define TS_NGPU_NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN 0xC36F0108u

#define TS_NGPU_NVC361_NV_USERMODE_SIZE     0x00010000u
#define TS_NGPU_NVC361_NOTIFY_CHANNEL_PENDING 0x00000090u
#define TS_NGPU_USERD_GPGET                0x00000088u
#define TS_NGPU_USERD_GPPUT                0x0000008Cu

#define TS_NGPU_NVOS32_TYPE_IMAGE                  0u
#define TS_NGPU_NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE 0x00000100u
#define TS_NGPU_NVOS32_ATTR_PAGE_SIZE_4KB          0x00800000u
#define TS_NGPU_NVOS32_ATTR_LOCATION_PCI           0x02000000u
#define TS_NGPU_NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS 0x08000000u
#define TS_NGPU_NVOS32_ATTR_PHYSICALITY_CONTIGUOUS   0x10000000u
#define TS_NGPU_NVOS32_ATTR_COHERENCY_CACHED       0x20000000u
#define TS_NGPU_NVOS32_ATTR2_GPU_CACHEABLE_NO      0x00000008u
#define TS_NGPU_NVOS46_FLAGS_CACHE_SNOOP_ENABLE    0x00000010u

/* GPFIFO entry formats and pushbuffer method headers ([NVRM-ABI] clc56f.h) */
#define TS_NGPU_GPFIFO_FMT_MAXWELL 0u
#define TS_NGPU_GPFIFO_FMT_TURING  1u
#define TS_NGPU_PB_MODE_INCREMENT       1u
#define TS_NGPU_PB_MODE_NON_INCREMENT   3u
#define TS_NGPU_PB_MODE_INCREMENT_ONCE  5u

#define TS_NGPU_NVC56F_SEMAPHOREA 0x0010u
#define TS_NGPU_NVC56F_SEMAPHORED_RELEASE_WFI 0x10000002u

/* Compute methods shared by 0xC7C0/0xC9C0 ([OPENGPUDOC] clc7c0.h, clc9c0.h);
 * SEND_SIGNALING_PCAS_B (0x2BC) is the pre-Ampere (v1/v2 QMD) signalling method. */
#define TS_NGPU_COMPUTE_SUBCH                  1u
#define TS_NGPU_COMP_SET_OBJECT               0x0000u
#define TS_NGPU_INVALIDATE_SHADER_CACHES_NO_WFI 0x1698u
#define TS_NGPU_INVALIDATE_SHADER_CACHES_ALL  0x00001011u
#define TS_NGPU_SET_SHADER_SHARED_MEMORY_WINDOW_A 0x02A0u
#define TS_NGPU_SET_SHADER_LOCAL_MEMORY_WINDOW_A   0x07B0u
#define TS_NGPU_SET_CWD_SLOT_COUNT            0x02B0u
#define TS_NGPU_SEND_PCAS_A                   0x02B4u
#define TS_NGPU_SEND_SIGNALING_PCAS_B         0x02BCu
#define TS_NGPU_SEND_SIGNALING_PCAS2_B        0x02C0u
#define TS_NGPU_PCAS_B_INVALIDATE_SCHEDULE    0x00000003u
#define TS_NGPU_PCAS2_INVALIDATE_COPY_SCHEDULE 0x00000003u
#define TS_NGPU_SET_SHADER_LOCAL_MEMORY_A     0x0790u
#define TS_NGPU_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x02E4u
#define TS_NGPU_SET_SHADER_EXCEPTIONS         0x1528u
#define TS_NGPU_SET_SPA_VERSION               0x0310u

/* ---- The SMs this probe drives: one row per SM, as xspe's rm.lisp table ---- */

typedef struct {
    uint32_t sm;             /* numeric SM code (60, 61, 75, 86, 89) */
    uint32_t compute_class;  /* compute engine class */
    uint32_t channel_class;  /* GPFIFO channel class */
    uint32_t gpfifo_fmt;     /* GPFIFO entry format (Maxwell 0 / Turing 1) */
    uint32_t qmd_major;      /* QMD major version (1 = v1.07 Pascal, 3 = v3.00) */
    uint32_t smem_max_kib;   /* largest shared-memory carveout of an SM */
    uint32_t spa;            /* SET_SPA_VERSION payload */
    uint32_t usermode_class; /* USERMODE doorbell class, 0 = pre-Volta (BAR1 USERD) */
} ts_ngpu_sm_row;

static const ts_ngpu_sm_row ts_ngpu_sms[] = {
    { 60, TS_NGPU_PASCAL_COMPUTE_A,    TS_NGPU_PASCAL_CHANNEL_GPFIFO_A, TS_NGPU_GPFIFO_FMT_MAXWELL, 2,  64, 0x00000600u, 0u },
    { 61, TS_NGPU_PASCAL_COMPUTE_B,    TS_NGPU_PASCAL_CHANNEL_GPFIFO_A, TS_NGPU_GPFIFO_FMT_MAXWELL, 2,  96, 0x00000601u, 0u },
    { 75, TS_NGPU_TURING_COMPUTE_A,    TS_NGPU_TURING_CHANNEL_GPFIFO_A, TS_NGPU_GPFIFO_FMT_TURING,  2,  64, 0x00000705u, TS_NGPU_TURING_USERMODE_A },
    { 86, TS_NGPU_AMPERE_COMPUTE_B,    TS_NGPU_AMPERE_CHANNEL_GPFIFO_A, TS_NGPU_GPFIFO_FMT_TURING,  3, 100, 0x00000806u, TS_NGPU_AMPERE_USERMODE_A },
    { 89, TS_NGPU_ADA_COMPUTE_A,       TS_NGPU_AMPERE_CHANNEL_GPFIFO_A, TS_NGPU_GPFIFO_FMT_TURING,  3, 100, 0x00000809u, TS_NGPU_AMPERE_USERMODE_A },
};

#define TS_NGPU_NSMS ((int)(sizeof ts_ngpu_sms / sizeof ts_ngpu_sms[0]))

/* Map an ARCH-ID + implementation ID ([NVRM-ABI] ctrl2080mc.h) to a numeric SM code, or 0. */
static inline uint32_t ts_ngpu_arch_sm(uint32_t arch, uint32_t impl)
{
    uint32_t major = arch & 0xFFFFFFF0u;
    uint32_t minor = impl ? impl : (arch & 0xFu);
    switch (major) {
    case 0x0120u: return 53;                          /* GM20x Maxwell */
    case 0x0130u: return minor == 0 ? 60 : 61;       /* GP100 / GP102..GP108 */
    case 0x0140u: return 70;                         /* GV10x Volta */
    case 0x0160u: return 75;                         /* TU10x Turing */
    case 0x0170u: return minor == 0 ? 80 : (minor == 0xBu ? 87 : 86); /* GA10x */
    case 0x0180u: return 90;                         /* GH100 Hopper */
    case 0x0190u: return 89;                         /* AD10x Ada */
    case 0x01A0u: return 100;                        /* GB10x Blackwell */
    case 0x01B0u: return 120;                        /* GB20x Blackwell */
    default: return 0;
    }
}

static const ts_ngpu_sm_row *ts_ngpu_sm_row_for(uint32_t sm)
{
    int i;
    for (i = 0; i < TS_NGPU_NSMS; i++)
        if (ts_ngpu_sms[i].sm == sm)
            return &ts_ngpu_sms[i];
    return NULL;
}

/* QMD SASS_VERSION of a compute class (0xC7C0 -> 0x86, 0xC9C0 -> 0x89), or for v1 the
 * SM-encoded value ((sm/10)<<4)|(sm%10). */
static inline uint32_t ts_ngpu_qmd_sass_version(uint32_t class_id, uint32_t sm)
{
    if (class_id == TS_NGPU_AMPERE_COMPUTE_B) return 0x86u;
    if (class_id == TS_NGPU_ADA_COMPUTE_A) return 0x89u;
    return ((sm / 10u) << 4) | (sm % 10u);
}

/* ---- Bitfield and encoder helpers ---- */

/* Write VAL's low bits into buf's bit range [lo..hi] (LSB of VAL at bit lo). */
static inline void ts_ngpu_set_bits(uint8_t *buf, uint32_t off, uint32_t lo, uint32_t hi, uint64_t val)
{
    uint32_t b, tmp;
    if (lo > hi) { tmp = lo; lo = hi; hi = tmp; } /* tolerate either argument order */
    b = lo;
    while (b <= hi) {
        uint32_t woff = off + ((b >> 5) << 2);
        uint32_t bit = b & 31u;
        uint32_t cur;
        memcpy(&cur, buf + woff, 4);
        if (val & 1u)
            cur |= 1u << bit;
        else
            cur &= ~(1u << bit);
        memcpy(buf + woff, &cur, 4);
        val >>= 1;
        b++;
    }
}

#define TS_NGPU_QMD_PUT(buf, off, hi, lo, val) ts_ngpu_set_bits((buf), (off), (lo), (hi), (val))

/* Encode a 64-bit GPFIFO entry: FMT (Maxwell 0 / Turing 1), 4B-aligned ADDR/BYTES. 0 on invalid. */
static inline uint64_t ts_ngpu_gpfifo_encode(uint32_t fmt, uint64_t addr, uint32_t bytes, int wait)
{
    uint64_t end;
    uint32_t lo, hi;
    if ((addr & 3u) || (bytes & 3u) || bytes == 0 || (bytes >> 2) > 0x1FFFFFu)
        return 0;
    end = addr + bytes - 1;
    if (fmt < 2 && end > 0xFFFFFFFFFFull)
        return 0;
    lo = (uint32_t)addr & 0xFFFFFFFCu;
    hi = ((uint32_t)(addr >> 32) & 0xFFu)
       | ((bytes >> 2) << 10)
       | (fmt == TS_NGPU_GPFIFO_FMT_MAXWELL ? (1u << 8) : 0u)
       | (wait ? (1u << 31) : 0u);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}

/* Encode a 32-bit pushbuffer method header: MODE (1 Inc / 3 NonInc / 5 IncOnce), byte offset
 * METHOD, subchannel, data count. 0 on invalid. */
static inline uint32_t ts_ngpu_pb_header(uint32_t mode, uint32_t method, uint32_t subch, uint32_t count)
{
    if ((method & 3u) || (method >> 2) > 0xFFFu || subch > 7 || count == 0 || count > 0x1FFF)
        return 0;
    if (mode != TS_NGPU_PB_MODE_INCREMENT && mode != TS_NGPU_PB_MODE_NON_INCREMENT
        && mode != TS_NGPU_PB_MODE_INCREMENT_ONCE)
        return 0;
    return (mode << 29) | (count << 16) | (subch << 13) | (method >> 2);
}

/* ---- QMD builders (256-byte launch descriptors; zeroed by the caller) ---- */

static inline uint32_t ts_ngpu_smcfg(uint32_t kib) { return (kib >> 2) + 1u; }

/* Round a GPR count: 2 slots beyond the highest user GPR, up to a multiple of 8, [16..255]. */
static inline uint32_t ts_ngpu_round_gprs(uint32_t gpr)
{
    uint32_t need = gpr + 2u;
    if (need < 16u) need = 16u;
    need = (need + 7u) & ~7u;
    return need > 255u ? 255u : need;
}

/* QMD v3.00 (Ampere 0xC7C0 / Ada 0xC9C0) init. Bit ranges from [OPENGPUDOC] clc7c0qmd.h. */
static inline void ts_ngpu_qmd3_init(uint8_t *q, uint32_t class_id, uint64_t pva,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz,
                                     uint32_t gprs, uint32_t smem_max_kib)
{
    TS_NGPU_QMD_PUT(q, 0, 133, 128, 0x3F);                    /* QMD_GROUP_ID */
    TS_NGPU_QMD_PUT(q, 0, 134, 134, 1);                       /* SM_GLOBAL_CACHING_ENABLE */
    TS_NGPU_QMD_PUT(q, 0, 186, 186, 1);                       /* INVALIDATE_TEXTURE_HEADER_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 187, 187, 1);                       /* INVALIDATE_TEXTURE_SAMPLER_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 188, 188, 1);                       /* INVALIDATE_TEXTURE_DATA_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 189, 189, 1);                       /* INVALIDATE_SHADER_DATA_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 190, 190, 1);                       /* INVALIDATE_INSTRUCTION_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 191, 191, 1);                       /* INVALIDATE_SHADER_CONSTANT_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 369, 368, 1);                       /* CWD_MEMBAR_TYPE_L1_SYSMEMBAR */
    TS_NGPU_QMD_PUT(q, 0, 378, 378, 1);                       /* API_VISIBLE_CALL_LIMIT NO_CHECK */
    TS_NGPU_QMD_PUT(q, 0, 382, 382, 1);                       /* SAMPLER_INDEX VIA_HEADER_INDEX */
    TS_NGPU_QMD_PUT(q, 0, 415, 384, gx);                      /* CTA_RASTER_WIDTH */
    TS_NGPU_QMD_PUT(q, 0, 431, 416, gy);                      /* CTA_RASTER_HEIGHT */
    TS_NGPU_QMD_PUT(q, 0, 463, 448, gz);                      /* CTA_RASTER_DEPTH */
    TS_NGPU_QMD_PUT(q, 0, 567, 562, ts_ngpu_smcfg(32));       /* MIN_SM_CONFIG_SHARED_MEM_SIZE */
    TS_NGPU_QMD_PUT(q, 0, 574, 569, ts_ngpu_smcfg(smem_max_kib)); /* MAX_SM_CONFIG_SHARED_MEM_SIZE */
    TS_NGPU_QMD_PUT(q, 0, 579, 576, 0);                       /* QMD_VERSION */
    TS_NGPU_QMD_PUT(q, 0, 583, 580, 3);                       /* QMD_MAJOR_VERSION */
    TS_NGPU_QMD_PUT(q, 0, 607, 592, bx);                      /* CTA_THREAD_DIMENSION0 */
    TS_NGPU_QMD_PUT(q, 0, 623, 608, by);                      /* CTA_THREAD_DIMENSION1 */
    TS_NGPU_QMD_PUT(q, 0, 639, 624, bz);                      /* CTA_THREAD_DIMENSION2 */
    TS_NGPU_QMD_PUT(q, 0, 656, 648, ts_ngpu_round_gprs(gprs)); /* REGISTER_COUNT_V */
    TS_NGPU_QMD_PUT(q, 0, 662, 657, ts_ngpu_smcfg(32));       /* TARGET_SM_CONFIG_SHARED_MEM_SIZE */
    TS_NGPU_QMD_PUT(q, 0, 1567, 1536, (uint32_t)pva);         /* PROGRAM_ADDRESS_LOWER */
    TS_NGPU_QMD_PUT(q, 0, 1584, 1568, (pva >> 32) & 0x1FFFFu); /* PROGRAM_ADDRESS_UPPER */
    TS_NGPU_QMD_PUT(q, 0, 287, 256, (uint32_t)(pva >> 8));    /* PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED */
    TS_NGPU_QMD_PUT(q, 0, 1640, 1632, (pva >> 40) & 0x1FFu);  /* PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED */
    TS_NGPU_QMD_PUT(q, 0, 1649, 1641, 4);                     /* PROGRAM_PREFETCH_SIZE 1024 B */
    TS_NGPU_QMD_PUT(q, 0, 1663, 1656, ts_ngpu_qmd_sass_version(class_id, 0)); /* SASS_VERSION */
}

/* QMD v3.00 constant buffer SLOT (0..7): CB-BYTES at CB-GPU-VA. */
static inline void ts_ngpu_qmd3_set_cbuf(uint8_t *q, uint32_t slot, uint64_t va, uint32_t bytes)
{
    uint32_t s = slot & 7u;
    TS_NGPU_QMD_PUT(q, 0, 640 + s, 640 + s, 1);               /* CONSTANT_BUFFER_VALID */
    TS_NGPU_QMD_PUT(q, 0, 1055 + 64 * s, 1024 + 64 * s, (uint32_t)va);
    TS_NGPU_QMD_PUT(q, 0, 1072 + 64 * s, 1056 + 64 * s, (va >> 32) & 0x1FFFFu);
    TS_NGPU_QMD_PUT(q, 0, 1074 + 64 * s, 1074 + 64 * s, 1);   /* CONSTANT_BUFFER_INVALIDATE */
    TS_NGPU_QMD_PUT(q, 0, 1087 + 64 * s, 1075 + 64 * s, ((bytes + 15u) >> 4) & 0x1FFFu);
}

/* QMD v3.00 RELEASE slot (0 or 1): FE_SYSMEMBAR four-word semaphore release. */
static inline void ts_ngpu_qmd3_set_release(uint8_t *q, uint32_t slot, uint64_t va, uint32_t payload)
{
    uint32_t base = 768u + 128u * (slot & 1u);
    TS_NGPU_QMD_PUT(q, 0, base + 31, base, (uint32_t)va);
    TS_NGPU_QMD_PUT(q, 0, base + 39, base + 32, (va >> 32) & 0xFFu);
    TS_NGPU_QMD_PUT(q, 0, base + 51, base + 51, 1);           /* RELEASE_MEMBAR_TYPE SYSMEMBAR */
    TS_NGPU_QMD_PUT(q, 0, base + 55, base + 55, 1);           /* SEMAPHORE_RELEASE_ENABLE */
    TS_NGPU_QMD_PUT(q, 0, base + 63, base + 62, 0);           /* RELEASE_STRUCT_FOUR_WORDS */
    TS_NGPU_QMD_PUT(q, 0, base + 95, base + 64, payload);
}

/* QMD v3.00 CTA shared-memory bytes and BARRIER_COUNT. */
static inline void ts_ngpu_qmd3_set_shared(uint8_t *q, uint32_t sh, uint32_t bc)
{
    TS_NGPU_QMD_PUT(q, 0, 561, 544, sh & 0x3FFFFu);
    TS_NGPU_QMD_PUT(q, 0, 663, 663, sh > 0 ? 1 : 0);          /* SHARED_ALLOCATION_ENABLE */
    TS_NGPU_QMD_PUT(q, 0, 767, 763, bc & 0x1Fu);
}

/* QMD v1.07 (Pascal 0xC0C0/0xC1C0) init. Bit ranges from [OPENGPUDOC] clc0c0qmd.h/clc1c0qmd.h.
 * PROGRAM_OFFSET is 32 bits: PVA must fit below 4 GiB. */
static inline void ts_ngpu_qmd1_init(uint8_t *q, uint32_t sm, uint64_t pva,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz, uint32_t gprs)
{
    TS_NGPU_QMD_PUT(q, 0, 197, 192, 0x3F);                    /* QMD_GROUP_ID */
    TS_NGPU_QMD_PUT(q, 0, 198, 198, 1);                       /* SM_GLOBAL_CACHING_ENABLE */
    TS_NGPU_QMD_PUT(q, 0, 250, 250, 1);                       /* INVALIDATE_TEXTURE_HEADER_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 251, 251, 1);                       /* INVALIDATE_TEXTURE_SAMPLER_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 252, 252, 1);                       /* INVALIDATE_TEXTURE_DATA_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 253, 253, 1);                       /* INVALIDATE_SHADER_DATA_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 254, 254, 1);                       /* INVALIDATE_INSTRUCTION_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 255, 255, 1);                       /* INVALIDATE_SHADER_CONSTANT_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 369, 368, 1);                       /* CWD_MEMBAR_TYPE_L1_SYSMEMBAR */
    TS_NGPU_QMD_PUT(q, 0, 378, 378, 1);                       /* API_VISIBLE_CALL_LIMIT NO_CHECK */
    TS_NGPU_QMD_PUT(q, 0, 382, 382, 1);                       /* SAMPLER_INDEX VIA_HEADER_INDEX */
    TS_NGPU_QMD_PUT(q, 0, 415, 384, gx);                      /* CTA_RASTER_WIDTH */
    TS_NGPU_QMD_PUT(q, 0, 431, 416, gy);                      /* CTA_RASTER_HEIGHT */
    TS_NGPU_QMD_PUT(q, 0, 447, 432, gz);                      /* CTA_RASTER_DEPTH */
    TS_NGPU_QMD_PUT(q, 0, 671, 669, 1);                       /* L1_CONFIGURATION 16 KiB until SET-SHARED */
    TS_NGPU_QMD_PUT(q, 0, 579, 576, 7);                       /* QMD_VERSION */
    TS_NGPU_QMD_PUT(q, 0, 583, 580, 1);                       /* QMD_MAJOR_VERSION */
    TS_NGPU_QMD_PUT(q, 0, 607, 592, bx);                      /* CTA_THREAD_DIMENSION0 */
    TS_NGPU_QMD_PUT(q, 0, 623, 608, by);                      /* CTA_THREAD_DIMENSION1 */
    TS_NGPU_QMD_PUT(q, 0, 639, 624, bz);                      /* CTA_THREAD_DIMENSION2 */
    TS_NGPU_QMD_PUT(q, 0, 1503, 1496, ts_ngpu_round_gprs(gprs)); /* REGISTER_COUNT */
    TS_NGPU_QMD_PUT(q, 0, 1535, 1528, ts_ngpu_qmd_sass_version(0, sm)); /* SASS_VERSION */
    TS_NGPU_QMD_PUT(q, 0, 287, 256, (uint32_t)pva);           /* PROGRAM_OFFSET */
}

/* QMD v1.07 constant buffer SLOT: CB-BYTES at CB-GPU-VA (size is whole bytes, 256-aligned). */
static inline void ts_ngpu_qmd1_set_cbuf(uint8_t *q, uint32_t slot, uint64_t va, uint32_t bytes)
{
    uint32_t s = slot & 7u;
    TS_NGPU_QMD_PUT(q, 0, 640 + s, 640 + s, 1);               /* CONSTANT_BUFFER_VALID */
    TS_NGPU_QMD_PUT(q, 0, 959 + 64 * s, 928 + 64 * s, (uint32_t)va);
    TS_NGPU_QMD_PUT(q, 0, 967 + 64 * s, 960 + 64 * s, (va >> 32) & 0xFFu);
    TS_NGPU_QMD_PUT(q, 0, 974 + 64 * s, 974 + 64 * s, 1);     /* CONSTANT_BUFFER_INVALIDATE */
    TS_NGPU_QMD_PUT(q, 0, 991 + 64 * s, 975 + 64 * s, ((bytes + 255u) & ~255u) & 0x1FFFFu);
}

/* QMD v1.07 RELEASE slot (0 or 1): FE_SYSMEMBAR four-word semaphore release. */
static inline void ts_ngpu_qmd1_set_release(uint8_t *q, uint32_t slot, uint64_t va, uint32_t payload)
{
    uint32_t s = slot & 1u;
    uint32_t b = 96u * s;
    TS_NGPU_QMD_PUT(q, 0, 767 + b, 736 + b, (uint32_t)va);    /* RELEASE_ADDRESS_LOWER */
    TS_NGPU_QMD_PUT(q, 0, 775 + b, 768 + b, (va >> 32) & 0xFFu); /* RELEASE_ADDRESS_UPPER */
    TS_NGPU_QMD_PUT(q, 0, 799 + b, 799 + b, 0);               /* RELEASE_STRUCT_FOUR_WORDS */
    TS_NGPU_QMD_PUT(q, 0, 831 + b, 800 + b, payload);         /* RELEASE_PAYLOAD */
    TS_NGPU_QMD_PUT(q, 0, 366, 366, 1);                       /* RELEASE_MEMBAR_TYPE FE_SYSMEMBAR */
    TS_NGPU_QMD_PUT(q, 0, 202 + s, 202 + s, 1);               /* SEMAPHORE_RELEASE_ENABLE */
}

/* QMD v1.07 CTA shared-memory bytes, L1 carveout and BARRIER_COUNT. */
static inline void ts_ngpu_qmd1_set_shared(uint8_t *q, uint32_t sh, uint32_t bc)
{
    TS_NGPU_QMD_PUT(q, 0, 561, 544, sh & 0x3FFFFu);           /* SHARED_MEMORY_SIZE */
    TS_NGPU_QMD_PUT(q, 0, 671, 669, sh <= 16384u ? 1u : (sh <= 32768u ? 2u : 3u));
    TS_NGPU_QMD_PUT(q, 0, 1471, 1467, bc & 0x1Fu);
}

/* QMD v2.01 (Pascal 0xC0C0/0xC1C0) init. Bit ranges from [OPENGPUDOC] clc1c0qmd.h.
 * PROGRAM_OFFSET is 32 bits: PVA must fit below 4 GiB. */
static inline void ts_ngpu_qmd2_init(uint8_t *q, uint32_t sm, uint64_t pva,
                                     uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz, uint32_t gprs)
{
    TS_NGPU_QMD_PUT(q, 0, 133, 128, 0x3F);                    /* QMD_GROUP_ID */
    TS_NGPU_QMD_PUT(q, 0, 134, 134, 1);                       /* SM_GLOBAL_CACHING_ENABLE */
    TS_NGPU_QMD_PUT(q, 0, 186, 186, 1);                       /* INVALIDATE_TEXTURE_HEADER_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 187, 187, 1);                       /* INVALIDATE_TEXTURE_SAMPLER_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 188, 188, 1);                       /* INVALIDATE_TEXTURE_DATA_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 189, 189, 1);                       /* INVALIDATE_SHADER_DATA_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 190, 190, 1);                       /* INVALIDATE_INSTRUCTION_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 191, 191, 1);                       /* INVALIDATE_SHADER_CONSTANT_CACHE */
    TS_NGPU_QMD_PUT(q, 0, 287, 256, (uint32_t)pva);           /* PROGRAM_OFFSET */
    TS_NGPU_QMD_PUT(q, 0, 369, 368, 1);                       /* CWD_MEMBAR_TYPE_L1_SYSMEMBAR */
    TS_NGPU_QMD_PUT(q, 0, 378, 378, 1);                       /* API_VISIBLE_CALL_LIMIT NO_CHECK */
    TS_NGPU_QMD_PUT(q, 0, 382, 382, 1);                       /* SAMPLER_INDEX VIA_HEADER_INDEX */
    TS_NGPU_QMD_PUT(q, 0, 415, 384, gx);                      /* CTA_RASTER_WIDTH */
    TS_NGPU_QMD_PUT(q, 0, 431, 416, gy);                      /* CTA_RASTER_HEIGHT */
    TS_NGPU_QMD_PUT(q, 0, 463, 448, gz);                      /* CTA_RASTER_DEPTH */
    TS_NGPU_QMD_PUT(q, 0, 579, 576, 1);                       /* QMD_VERSION = 1 */
    TS_NGPU_QMD_PUT(q, 0, 583, 580, 2);                       /* QMD_MAJOR_VERSION = 2 */
    TS_NGPU_QMD_PUT(q, 0, 607, 592, bx);                      /* CTA_THREAD_DIMENSION0 */
    TS_NGPU_QMD_PUT(q, 0, 623, 608, by);                      /* CTA_THREAD_DIMENSION1 */
    TS_NGPU_QMD_PUT(q, 0, 639, 624, bz);                      /* CTA_THREAD_DIMENSION2 */
    TS_NGPU_QMD_PUT(q, 0, 991, 984, ts_ngpu_round_gprs(gprs)); /* REGISTER_COUNT */
    TS_NGPU_QMD_PUT(q, 0, 1023, 1016, ts_ngpu_qmd_sass_version(0, sm)); /* SASS_VERSION */
}

/* QMD v2.01 RELEASE slot (0 or 1): FE_SYSMEMBAR four-word semaphore release. */
static inline void ts_ngpu_qmd2_set_release(uint8_t *q, uint32_t slot, uint64_t va, uint32_t payload)
{
    uint32_t s = slot & 1u;
    uint32_t b = 96u * s;
    TS_NGPU_QMD_PUT(q, 0, 767 + b, 736 + b, (uint32_t)va);    /* RELEASE_ADDRESS_LOWER */
    TS_NGPU_QMD_PUT(q, 0, 775 + b, 768 + b, (va >> 32) & 0xFFu); /* RELEASE_ADDRESS_UPPER */
    TS_NGPU_QMD_PUT(q, 0, 799 + b, 799 + b, 0);               /* RELEASE_STRUCT_FOUR_WORDS */
    TS_NGPU_QMD_PUT(q, 0, 831 + b, 800 + b, payload);         /* RELEASE_PAYLOAD */
    TS_NGPU_QMD_PUT(q, 0, 366, 366, 1);                       /* RELEASE_MEMBAR_TYPE FE_SYSMEMBAR */
    TS_NGPU_QMD_PUT(q, 0, 138 + s, 138 + s, 1);               /* SEMAPHORE_RELEASE_ENABLE */
}

/* QMD v2.01 CTA shared-memory bytes and BARRIER_COUNT. */
static inline void ts_ngpu_qmd2_set_shared(uint8_t *q, uint32_t sh, uint32_t bc)
{
    TS_NGPU_QMD_PUT(q, 0, 561, 544, sh & 0x3FFFFu);           /* SHARED_MEMORY_SIZE */
    TS_NGPU_QMD_PUT(q, 0, 959, 955, bc & 0x1Fu);              /* BARRIER_COUNT */
}

/* Dispatch on QMD major version. */
static inline void ts_ngpu_qmd_init(uint8_t *q, uint32_t qmd_major, uint32_t class_id, uint32_t sm,
                                    uint64_t pva, uint32_t gx, uint32_t gy, uint32_t gz,
                                    uint32_t bx, uint32_t by, uint32_t bz,
                                    uint32_t gprs, uint32_t smem_max_kib)
{
    if (qmd_major == 1)
        ts_ngpu_qmd1_init(q, sm, pva, gx, gy, gz, bx, by, bz, gprs);
    else if (qmd_major == 2)
        ts_ngpu_qmd2_init(q, sm, pva, gx, gy, gz, bx, by, bz, gprs);
    else
        ts_ngpu_qmd3_init(q, class_id, pva, gx, gy, gz, bx, by, bz, gprs, smem_max_kib);
}

static inline void ts_ngpu_qmd_set_cbuf(uint8_t *q, uint32_t qmd_major, uint32_t slot,
                                        uint64_t va, uint32_t bytes)
{
    if (qmd_major == 1)
        ts_ngpu_qmd1_set_cbuf(q, slot, va, bytes);
    else
        ts_ngpu_qmd3_set_cbuf(q, slot, va, bytes); /* v2.01 and v3.00 share cbuf layout */
}

static inline void ts_ngpu_qmd_set_release(uint8_t *q, uint32_t qmd_major, uint32_t slot,
                                           uint64_t va, uint32_t payload)
{
    if (qmd_major == 1)
        ts_ngpu_qmd1_set_release(q, slot, va, payload);
    else if (qmd_major == 2)
        ts_ngpu_qmd2_set_release(q, slot, va, payload);
    else
        ts_ngpu_qmd3_set_release(q, slot, va, payload);
}

static inline void ts_ngpu_qmd_set_shared(uint8_t *q, uint32_t qmd_major, uint32_t sh, uint32_t bc)
{
    if (qmd_major == 1)
        ts_ngpu_qmd1_set_shared(q, sh, bc);
    else if (qmd_major == 2)
        ts_ngpu_qmd2_set_shared(q, sh, bc);
    else
        ts_ngpu_qmd3_set_shared(q, sh, bc);
}

/* ---- Pushbuffer emitters (into a caller buffer; return bytes written) ---- */

/* Subchannel-1 shared/local memory window state -> 24 bytes. */
static inline uint32_t ts_ngpu_pb_compute_init(uint8_t *pb)
{
    uint32_t *w = (uint32_t *)pb;
    w[0] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SET_SHADER_SHARED_MEMORY_WINDOW_A,
                             TS_NGPU_COMPUTE_SUBCH, 2);
    w[1] = 0;
    w[2] = 0xFE000000u;
    w[3] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
                             TS_NGPU_COMPUTE_SUBCH, 2);
    w[4] = 0;
    w[5] = 0xFF000000u;
    return 24;
}

/* Subchannel-1 compute object bind + SPA/CWD/exception/local-mem state + windows -> 84 bytes. */
static inline uint32_t ts_ngpu_pb_compute_bind(uint8_t *pb, uint32_t class_id, uint32_t spa)
{
    uint32_t *w = (uint32_t *)pb;
    w[0] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_COMP_SET_OBJECT, TS_NGPU_COMPUTE_SUBCH, 1);
    w[1] = class_id;
    w[2] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SET_SPA_VERSION, TS_NGPU_COMPUTE_SUBCH, 1);
    w[3] = spa;
    w[4] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SET_CWD_SLOT_COUNT, TS_NGPU_COMPUTE_SUBCH, 1);
    w[5] = 1;
    w[6] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SET_SHADER_EXCEPTIONS, TS_NGPU_COMPUTE_SUBCH, 1);
    w[7] = 0;
    w[8] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SET_SHADER_LOCAL_MEMORY_A, TS_NGPU_COMPUTE_SUBCH, 2);
    w[9] = 0;
    w[10] = 0;
    w[11] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
                              TS_NGPU_COMPUTE_SUBCH, 3);
    w[12] = 0;
    w[13] = 0;
    w[14] = 0x100u;
    ts_ngpu_pb_compute_init(pb + 60);
    return 84;
}

/* Shader cache invalidation + SEND_PCAS_A + the signalling method of QMD_MAJOR's generation
 * -> 24 bytes. QMD v3 (Ampere/Ada): SEND_SIGNALING_PCAS2_B INVALIDATE_COPY_SCHEDULE.
 * QMD v1/v2 (Pascal/Turing, no PCAS2): SEND_SIGNALING_PCAS_B INVALIDATE_SCHEDULE. */
static inline uint32_t ts_ngpu_pb_qmd_launch(uint8_t *pb, uint64_t qmd_va, uint32_t qmd_major)
{
    uint32_t *w = (uint32_t *)pb;
    w[0] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_INVALIDATE_SHADER_CACHES_NO_WFI,
                             TS_NGPU_COMPUTE_SUBCH, 1);
    w[1] = TS_NGPU_INVALIDATE_SHADER_CACHES_ALL;
    w[2] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SEND_PCAS_A, TS_NGPU_COMPUTE_SUBCH, 1);
    w[3] = (uint32_t)(qmd_va >> 8);
    if (qmd_major == 1 || qmd_major == 2) {
        w[4] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SEND_SIGNALING_PCAS_B,
                                 TS_NGPU_COMPUTE_SUBCH, 1);
        w[5] = TS_NGPU_PCAS_B_INVALIDATE_SCHEDULE;
    } else {
        w[4] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_SEND_SIGNALING_PCAS2_B,
                                 TS_NGPU_COMPUTE_SUBCH, 1);
        w[5] = TS_NGPU_PCAS2_INVALIDATE_COPY_SCHEDULE;
    }
    return 24;
}

/* A 5-dword subchannel-0 semaphore release (WFI) at GPU VA with PAYLOAD -> 20 bytes. */
static inline uint32_t ts_ngpu_pb_sem_release(uint8_t *pb, uint64_t va, uint32_t payload)
{
    uint32_t *w = (uint32_t *)pb;
    w[0] = ts_ngpu_pb_header(TS_NGPU_PB_MODE_INCREMENT, TS_NGPU_NVC56F_SEMAPHOREA, 0, 4);
    w[1] = (uint32_t)(va >> 32);
    w[2] = (uint32_t)va;
    w[3] = payload;
    w[4] = TS_NGPU_NVC56F_SEMAPHORED_RELEASE_WFI;
    return 20;
}

#endif /* TAILSLAYER_TS_NGPU_H */
