/*
 * igpu_vcn_compute_coop.c — Shared VCN 4.0 + RDNA 3 Compute Cooperative Throughput Suite
 *
 * Explores maximizing combined heterogeneous throughput across AMD VCN 4.0 (H.264 encode/decode)
 * and RDNA 3 main compute waves under four cache/memory-hierarchy strategies:
 *   Strategy 1 — Cache Warmed:
 *     VCN uses warm DEVICE_LOCAL VRAM 1-frame working set; Compute runs 1 MiB GL2-resident waves
 *   Strategy 2 — Cache Cold:
 *     VCN rotates cold 16-frame (~105 MiB) GTT ring; Compute runs 32 MiB cold MTYPE_UC DRAM waves
 *   Strategy 3 — Split Cache (VCN Good Deal, Compute Bad Deal):
 *     VCN uses warm DEVICE_LOCAL VRAM 1-frame; Compute runs 32 MiB cold MTYPE_UC DRAM waves
 *   Strategy 4 — Split Cache (Compute Good Deal, VCN Bad Deal):
 *     Compute runs 1 MiB GL2-resident waves; VCN rotates cold 16-frame (~105 MiB) GTT ring
 *
 * Also runs a direct silicon probe (Section 5) testing whether VCN 4.0 traffic evicts
 * Compute's 1.5 MiB GL2$-resident working set or bypasses GL2$ directly to UMC/Infinity Fabric.
 *
 * Links -lvulkan -pthread -lm (raw C99).
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

#include <vulkan/vulkan.h>

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <dirent.h>

#define VID_W        1920u
#define VID_H        1080u
#define VID_CODED_H  1088u
#define COLD_RING_N  16u

#define VK_CHECK(call) do { \
    VkResult _r = (call); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "Vulkan error %d at %s:%d (%s)\n", (int)_r, __FILE__, __LINE__, #call); \
        return -1; \
    } \
} while (0)

static int cmp_dbl(const void *a, const void *b)
{
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) - (va < vb);
}

static void read_gpu_sensors(double *out_sclk_mhz, double *out_power_w)
{
    *out_sclk_mhz = 0.0;
    *out_power_w  = 0.0;
    DIR *d = opendir("/sys/class/drm/renderD128/device/hwmon");
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "hwmon", 5) == 0) {
            char p[512];
            long long val = 0;
            FILE *f;
            snprintf(p, sizeof(p), "/sys/class/drm/renderD128/device/hwmon/%s/freq1_input", ent->d_name);
            if ((f = fopen(p, "r")) != NULL) {
                if (fscanf(f, "%lld", &val) == 1) *out_sclk_mhz = (double)val / 1e6;
                fclose(f);
            }
            snprintf(p, sizeof(p), "/sys/class/drm/renderD128/device/hwmon/%s/power1_average", ent->d_name);
            if ((f = fopen(p, "r")) != NULL) {
                if (fscanf(f, "%lld", &val) == 1) *out_power_w = (double)val / 1e6;
                fclose(f);
            }
            break;
        }
    }
    closedir(d);
}

/* ---- Direct RDNA 3 Compute Wave Kernel (Configurable Working-Set Mask) ----
 * Copies/accumulates 32 MiB of logical memory traffic (16 MiB R + 16 MiB W)
 * wrapped via `buf_mask`:
 *   - Warm GL2 mode: buf_mask = (512 KiB - 1) on src & dst -> 1.0 MiB total fits 100% in 2 MiB GL2$!
 *   - Cold DRAM mode: buf_mask = (16 MiB - 1) on src & dst (via MTYPE_UC alias) -> 32 MiB pure DRAM!
 * Same exact instruction count, wave count (2048 waves), and logical bytes (32 MiB)!
 */
static int emit_masked_copy_shader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 src_va, +0x08 dst_va, +0x10 loops (4), +0x14 buf_mask (16B aligned) */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* s[4:5] = src_va */
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u); /* s[6:7] = dst_va */
    ts_r3_smem(&b, 1u, 8u, 0u, 0x10u, 0u, 0u); /* s8 = loops, s9 = buf_mask */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* v1 = ((wgid * loops * 2048) + tid * 16) & buf_mask */
    ts_r3_sop2(&b, 44u, 10u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 10u, 10u, TS_R3_IMM0 + 11u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 10u, 1u);
    ts_r3_vop2(&b, 27u, 1u, 9u, 1u);

    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 512u);
    int lbl = b.pos;
    /* 4x 512B/wave = 2048B/wave/loop, masking each step so warm mode stays inside 512 KiB/buf! */
    for (int u = 0; u < 4; u++) {
        ts_r3_global(&b, 23u, 4u + (uint32_t)(u * 4), 1u, 0u, 4u, 0, 0, 0, 0);
        if (u < 3) {
            ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
            ts_r3_vop2(&b, 27u, 1u, 9u, 1u);
        }
    }
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    /* Store back to matching masked offsets (reverse or step forward) */
    for (int u = 0; u < 4; u++) {
        ts_r3_global(&b, 29u, 0u, 1u, 4u + (uint32_t)(u * 4), 6u, 0, 0, 0, 0);
        ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
        ts_r3_vop2(&b, 27u, 1u, 9u, 1u);
    }
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* Read-only 1.5 MiB GL2 residency test shader (reads 1.5 MiB once -> measures GL2 hit vs eviction) */
static int emit_gl2_probe_reader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 src_va, +0x08 out_va, +0x10 loops (each loop = 2 KiB/wave) */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u);
    ts_r3_smem(&b, 0u, 8u, 0u, 0x10u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    ts_r3_sop2(&b, 44u, 9u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 9u, 9u, TS_R3_IMM0 + 11u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 9u, 1u);
    ts_r3_vop1(&b, 1u, 2u, TS_R3_IMM0);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 2048u);
    int lbl = b.pos;
    /* glc=1 bypasses L0 V$ so latency/BW directly reflects GL2$ hit vs GL2$ eviction! */
    ts_r3_global(&b, 23u,  4u, 1u, 0u, 4u,    0, 0, 1, 0);
    ts_r3_global(&b, 23u,  8u, 1u, 0u, 4u,  512, 0, 1, 0);
    ts_r3_global(&b, 23u, 12u, 1u, 0u, 4u, 1024, 0, 1, 0);
    ts_r3_global(&b, 23u, 16u, 1u, 0u, 4u, 1536, 0, 1, 0);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u,  4u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u,  8u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 12u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 16u);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_vop1(&b, 1u, 3u, TS_R3_IMM0);
    ts_r3_global(&b, 26u, 0u, 3u, 2u, 6u, 0, 0, 1, 0);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

static void emit_ts_top(ts_pm4_ib_t *ib, uint64_t ts_va)
{
    ts_pm4_copy_data(ib, 0, 9u /* GPU_CLOCK_COUNT */, TS_COPY_DST_MEM,
                     0ULL, ts_va, 1, 1, 0u, 0u, 0);
}

/* =========================================================================
 * VULKAN VIDEO (VCN 4.0) DUAL-TIER (WARM VRAM 1-FRAME vs COLD GTT 16-FRAME RING)
 * ========================================================================= */
typedef struct vcn_tier {
    int            is_cold_gtt;
    uint32_t       ring_n; /* 1 for warm VRAM, 16 for cold GTT */
    VkImage        enc_src_img[COLD_RING_N];
    VkDeviceMemory enc_src_mem[COLD_RING_N];
    VkImageView    enc_src_view[COLD_RING_N];
    VkBuffer       enc_bs_buf[COLD_RING_N];
    VkDeviceMemory enc_bs_mem[COLD_RING_N];
    uint8_t       *enc_bs_ptr[COLD_RING_N];

    VkImage        dec_dst_img[COLD_RING_N];
    VkDeviceMemory dec_dst_mem[COLD_RING_N];
    VkImageView    dec_dst_view[COLD_RING_N];
    VkBuffer       dec_bs_buf[COLD_RING_N];
    VkDeviceMemory dec_bs_mem[COLD_RING_N];
    uint8_t       *dec_bs_ptr[COLD_RING_N];
    uint32_t       dec_slice_bytes[COLD_RING_N];
} vcn_tier_t;

typedef struct vk_coop_ctx {
    VkInstance       inst;
    VkPhysicalDevice pd;
    VkDevice         dev;
    VkPhysicalDeviceMemoryProperties mem_props;

    uint32_t qf_xfer, qf_dec, qf_enc;
    VkQueue  q_xfer, q_dec, q_enc;
    VkCommandPool cp_xfer, cp_dec, cp_enc;

    PFN_vkCreateVideoSessionKHR                pCreateSession;
    PFN_vkGetVideoSessionMemoryRequirementsKHR pGetSessionMemReqs;
    PFN_vkBindVideoSessionMemoryKHR            pBindSessionMem;
    PFN_vkCreateVideoSessionParametersKHR      pCreateParams;
    PFN_vkCmdBeginVideoCodingKHR               pCmdBeginVideo;
    PFN_vkCmdEndVideoCodingKHR                 pCmdEndVideo;
    PFN_vkCmdControlVideoCodingKHR             pCmdControlVideo;
    PFN_vkCmdEncodeVideoKHR                    pCmdEncode;
    PFN_vkCmdDecodeVideoKHR                    pCmdDecode;

    StdVideoH264SequenceParameterSet sps;
    StdVideoH264PictureParameterSet  pps;

    VkVideoSessionKHR           enc_sess, dec_sess;
    VkVideoSessionParametersKHR enc_params, dec_params;
    VkDeviceMemory              enc_smem[8], dec_smem[8];

    VkImage        enc_dpb_img, dec_dpb_img;
    VkDeviceMemory enc_dpb_mem, dec_dpb_mem;
    VkImageView    enc_dpb_view[2], dec_dpb_view[2];

    VkQueryPool     enc_qp;
    VkCommandBuffer enc_cb, dec_cb;
    VkFence         enc_fence, dec_fence;

    vcn_tier_t warm_vram; /* Good Deal for VCN: 1-frame hot DEVICE_LOCAL VRAM */
    vcn_tier_t cold_gtt;  /* Bad Deal for VCN: 16-frame (~105 MiB) rotating GTT ring */
} vk_coop_ctx_t;

static int find_mem_exact(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                          VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid)
{
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && ((f & req) == req) && ((f & forbid) == 0))
            return (int)i;
    }
    return -1;
}

static int alloc_buf_tier(vk_coop_ctx_t *v, VkDeviceSize sz, VkBufferUsageFlags usage,
                          const void *pnext, int gtt_only,
                          VkBuffer *out_buf, VkDeviceMemory *out_mem, void **out_map)
{
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = pnext,
        .size = sz, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VK_CHECK(vkCreateBuffer(v->dev, &bci, NULL, out_buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(v->dev, *out_buf, &mr);
    int mt = gtt_only
        ? find_mem_exact(&v->mem_props, mr.memoryTypeBits,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        : find_mem_exact(&v->mem_props, mr.memoryTypeBits,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (mt < 0)
        mt = find_mem_exact(&v->mem_props, mr.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (mt < 0) return -1;
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)mt };
    VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, out_mem));
    VK_CHECK(vkBindBufferMemory(v->dev, *out_buf, *out_mem, 0));
    if (out_map) VK_CHECK(vkMapMemory(v->dev, *out_mem, 0, sz, 0, out_map));
    return 0;
}

static int alloc_nv12_tier(vk_coop_ctx_t *v, uint32_t layers, VkImageUsageFlags usage,
                           const void *pnext, const uint32_t *qfs, uint32_t qf_cnt, int gtt_only,
                           VkImage *out_img, VkDeviceMemory *out_mem)
{
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = pnext,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .extent = { VID_W, VID_CODED_H, 1u }, .mipLevels = 1u, .arrayLayers = layers,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = (qf_cnt > 1u) ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = (qf_cnt > 1u) ? qf_cnt : 0u,
        .pQueueFamilyIndices = (qf_cnt > 1u) ? qfs : NULL,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };
    VK_CHECK(vkCreateImage(v->dev, &ici, NULL, out_img));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(v->dev, *out_img, &mr);
    int mt = gtt_only
        ? find_mem_exact(&v->mem_props, mr.memoryTypeBits,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        : find_mem_exact(&v->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (mt < 0) mt = find_mem_exact(&v->mem_props, mr.memoryTypeBits, 0, 0);
    if (mt < 0) return -1;
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)mt };
    VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, out_mem));
    VK_CHECK(vkBindImageMemory(v->dev, *out_img, *out_mem, 0));
    return 0;
}

static int mk_view(vk_coop_ctx_t *v, VkImage img, uint32_t layer, VkImageView *out)
{
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, layer, 1 }
    };
    VK_CHECK(vkCreateImageView(v->dev, &vci, NULL, out));
    return 0;
}

static void gen_syn_nv12(uint8_t *dst, uint32_t fidx)
{
    uint8_t *y = dst, *uv = dst + (size_t)VID_W * VID_H;
    uint32_t sx = fidx * 41u, sy = fidx * 29u;
    for (uint32_t r = 0; r < VID_H; r++) {
        uint8_t *yr = y + (size_t)r * VID_W;
        uint32_t ry = r + sy;
        for (uint32_t c = 0; c < VID_W; c++) {
            uint32_t rx = c + sx;
            uint32_t blk = ((rx >> 6) ^ (ry >> 6)) & 1u;
            uint32_t grad = (c * 170u / VID_W + r * 40u / VID_H);
            uint32_t st = (((rx >> 3) + (ry >> 3)) & 3u) * 10u;
            uint32_t val = 24u + (blk ? (grad / 2u + 70u) : (grad / 2u)) + st;
            yr[c] = (uint8_t)(val > 235u ? 235u : val);
        }
    }
    for (uint32_t r = 0; r < VID_H / 2u; r++) {
        uint8_t *uvr = uv + (size_t)r * VID_W;
        for (uint32_t c = 0; c < VID_W / 2u; c++) {
            uvr[c * 2u]     = (uint8_t)(80u + (((c + sx) >> 2) & 0x5Fu));
            uvr[c * 2u + 1] = (uint8_t)(80u + (((r + sy) >> 2) & 0x5Fu));
        }
    }
}

static int vk_coop_encode_on(vk_coop_ctx_t *v, vcn_tier_t *t, uint32_t seq, int force_idr, uint32_t *out_bytes)
{
    uint32_t slot = seq % t->ring_n;
    int is_idr = force_idr ? 1 : ((seq % 4u) == 0u);
    uint32_t dst_dpb = seq & 1u, ref_dpb = (seq + 1u) & 1u;
    uint32_t frame_num = is_idr ? 0u : (seq & 0xFu);
    int32_t  poc = is_idr ? 0 : (int32_t)((seq & 7u) * 2u);

    StdVideoEncodeH264PictureInfo std_pic = { 0 };
    std_pic.flags.IdrPicFlag = is_idr ? 1u : 0u;
    std_pic.flags.is_reference = 1u;
    std_pic.idr_pic_id = (uint16_t)(seq & 0xFFFFu);
    std_pic.primary_pic_type = is_idr ? STD_VIDEO_H264_PICTURE_TYPE_IDR : STD_VIDEO_H264_PICTURE_TYPE_P;
    std_pic.frame_num = frame_num;
    std_pic.PicOrderCnt = poc;

    StdVideoEncodeH264ReferenceListsInfo rl = { 0 };
    for (int i = 0; i < STD_VIDEO_H264_MAX_NUM_LIST_REF; i++) {
        rl.RefPicList0[i] = STD_VIDEO_H264_NO_REFERENCE_PICTURE;
        rl.RefPicList1[i] = STD_VIDEO_H264_NO_REFERENCE_PICTURE;
    }
    if (!is_idr) { rl.RefPicList0[0] = (uint8_t)ref_dpb; std_pic.pRefLists = &rl; }

    StdVideoEncodeH264SliceHeader sh = { 0 };
    sh.slice_type = is_idr ? STD_VIDEO_H264_SLICE_TYPE_I : STD_VIDEO_H264_SLICE_TYPE_P;

    VkVideoEncodeH264NaluSliceInfoKHR nalu = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR,
        .constantQp = 26, .pStdSliceHeader = &sh
    };
    VkVideoEncodeH264PictureInfoKHR hpic = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR,
        .naluSliceEntryCount = 1, .pNaluSliceEntries = &nalu, .pStdPictureInfo = &std_pic
    };
    StdVideoEncodeH264ReferenceInfo dref = { .primary_pic_type = std_pic.primary_pic_type, .FrameNum = frame_num, .PicOrderCnt = poc };
    VkVideoEncodeH264DpbSlotInfoKHR dext = { .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR, .pStdReferenceInfo = &dref };
    VkVideoPictureResourceInfoKHR dres = { .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                                           .codedExtent = { VID_W, VID_CODED_H }, .imageViewBinding = v->enc_dpb_view[dst_dpb] };
    VkVideoReferenceSlotInfoKHR setup = { .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                                          .pNext = &dext, .slotIndex = (int32_t)dst_dpb, .pPictureResource = &dres };

    StdVideoEncodeH264ReferenceInfo sref = { .primary_pic_type = STD_VIDEO_H264_PICTURE_TYPE_IDR,
                                             .FrameNum = frame_num > 0 ? frame_num - 1u : 0u,
                                             .PicOrderCnt = poc >= 2 ? poc - 2 : 0 };
    VkVideoEncodeH264DpbSlotInfoKHR sext = { .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR, .pStdReferenceInfo = &sref };
    VkVideoPictureResourceInfoKHR rres = { .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                                           .codedExtent = { VID_W, VID_CODED_H }, .imageViewBinding = v->enc_dpb_view[ref_dpb] };
    VkVideoReferenceSlotInfoKHR rslot = { .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                                          .pNext = &sext, .slotIndex = (int32_t)ref_dpb, .pPictureResource = &rres };

    VkVideoReferenceSlotInfoKHR bslots[2] = { setup, rslot };
    bslots[0].slotIndex = -1;
    VkVideoBeginCodingInfoKHR bci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
        .videoSession = v->enc_sess, .videoSessionParameters = v->enc_params,
        .referenceSlotCount = is_idr ? 1u : 2u, .pReferenceSlots = bslots
    };
    VkVideoEncodeInfoKHR ei = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR, .pNext = &hpic,
        .dstBuffer = t->enc_bs_buf[slot], .dstBufferOffset = 0, .dstBufferRange = 1024u * 1024u,
        .srcPictureResource = { .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                                .codedExtent = { VID_W, VID_H }, .imageViewBinding = t->enc_src_view[slot] },
        .pSetupReferenceSlot = &setup,
        .referenceSlotCount = is_idr ? 0u : 1u, .pReferenceSlots = is_idr ? NULL : &rslot
    };
    VkVideoEndCodingInfoKHR eci = { .sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR };
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(vkResetCommandBuffer(v->enc_cb, 0));
    VK_CHECK(vkBeginCommandBuffer(v->enc_cb, &bi));
    vkCmdResetQueryPool(v->enc_cb, v->enc_qp, 0, 1);
    v->pCmdBeginVideo(v->enc_cb, &bci);
    vkCmdBeginQuery(v->enc_cb, v->enc_qp, 0, 0);
    v->pCmdEncode(v->enc_cb, &ei);
    vkCmdEndQuery(v->enc_cb, v->enc_qp, 0);
    v->pCmdEndVideo(v->enc_cb, &eci);
    VK_CHECK(vkEndCommandBuffer(v->enc_cb));

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->enc_cb };
    VK_CHECK(vkResetFences(v->dev, 1, &v->enc_fence));
    VK_CHECK(vkQueueSubmit(v->q_enc, 1, &si, v->enc_fence));
    VK_CHECK(vkWaitForFences(v->dev, 1, &v->enc_fence, VK_TRUE, 5000000000ULL));

    if (out_bytes) {
        uint32_t qr[3] = { 0, 0, 0 };
        VK_CHECK(vkGetQueryPoolResults(v->dev, v->enc_qp, 0, 1, sizeof(qr), qr, sizeof(qr),
                                       VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_STATUS_BIT_KHR));
        *out_bytes = qr[1];
    }
    return 0;
}

static int vk_coop_decode_on(vk_coop_ctx_t *v, vcn_tier_t *t, uint32_t seq)
{
    uint32_t slot = seq % t->ring_n;
    StdVideoDecodeH264PictureInfo std_pic = { 0 };
    std_pic.flags.IdrPicFlag = 1u;
    std_pic.flags.is_reference = 1u;
    uint32_t soff = 0;
    VkVideoDecodeH264PictureInfoKHR hpic = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
        .pStdPictureInfo = &std_pic, .sliceCount = 1u, .pSliceOffsets = &soff
    };
    StdVideoDecodeH264ReferenceInfo dref = { 0 };
    VkVideoDecodeH264DpbSlotInfoKHR dext = { .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR, .pStdReferenceInfo = &dref };
    VkVideoPictureResourceInfoKHR dres = { .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                                           .codedExtent = { VID_W, VID_CODED_H }, .imageViewBinding = v->dec_dpb_view[0] };
    VkVideoReferenceSlotInfoKHR setup = { .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                                          .pNext = &dext, .slotIndex = 0, .pPictureResource = &dres };
    VkVideoReferenceSlotInfoKHR bslot = setup;
    bslot.slotIndex = -1;

    VkVideoBeginCodingInfoKHR bci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
        .videoSession = v->dec_sess, .videoSessionParameters = v->dec_params,
        .referenceSlotCount = 1, .pReferenceSlots = &bslot
    };
    VkVideoDecodeInfoKHR di = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR, .pNext = &hpic,
        .srcBuffer = t->dec_bs_buf[slot], .srcBufferOffset = 0,
        .srcBufferRange = ((t->dec_slice_bytes[slot] + 255u) & ~255u),
        .dstPictureResource = { .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                                .codedExtent = { VID_W, VID_CODED_H }, .imageViewBinding = t->dec_dst_view[slot] },
        .pSetupReferenceSlot = &setup
    };
    VkVideoEndCodingInfoKHR eci = { .sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR };
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(vkResetCommandBuffer(v->dec_cb, 0));
    VK_CHECK(vkBeginCommandBuffer(v->dec_cb, &bi));
    v->pCmdBeginVideo(v->dec_cb, &bci);
    v->pCmdDecode(v->dec_cb, &di);
    v->pCmdEndVideo(v->dec_cb, &eci);
    VK_CHECK(vkEndCommandBuffer(v->dec_cb));

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->dec_cb };
    VK_CHECK(vkResetFences(v->dev, 1, &v->dec_fence));
    VK_CHECK(vkQueueSubmit(v->q_dec, 1, &si, v->dec_fence));
    VK_CHECK(vkWaitForFences(v->dev, 1, &v->dec_fence, VK_TRUE, 5000000000ULL));
    return 0;
}

static int init_tier_resources(vk_coop_ctx_t *v, vcn_tier_t *t, uint32_t ring_n, int gtt_only,
                               const void *enc_plist, const void *dec_plist)
{
    memset(t, 0, sizeof(*t));
    t->is_cold_gtt = gtt_only;
    t->ring_n = ring_n;

    size_t fbytes = (size_t)VID_W * VID_H * 3u / 2u;
    VkBuffer stg; VkDeviceMemory smem; uint8_t *sptr = NULL;
    if (alloc_buf_tier(v, fbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, NULL, 1, &stg, &smem, (void **)&sptr) != 0)
        return -1;

    VkCommandBuffer xcb;
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                         .commandPool = v->cp_xfer, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VK_CHECK(vkAllocateCommandBuffers(v->dev, &cbai, &xcb));
    VkFence xf; VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(v->dev, &fci, NULL, &xf));

    uint32_t qfs_e[2] = { v->qf_xfer, v->qf_enc };
    uint32_t qfs_d[2] = { v->qf_xfer, v->qf_dec };

    for (uint32_t i = 0; i < ring_n; i++) {
        if (alloc_nv12_tier(v, 1u, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR,
                            enc_plist, qfs_e, 2u, gtt_only, &t->enc_src_img[i], &t->enc_src_mem[i]) != 0) return -1;
        if (mk_view(v, t->enc_src_img[i], 0u, &t->enc_src_view[i]) != 0) return -1;
        if (alloc_buf_tier(v, 1024u * 1024u, VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR, enc_plist,
                           gtt_only, &t->enc_bs_buf[i], &t->enc_bs_mem[i], (void **)&t->enc_bs_ptr[i]) != 0) return -1;

        if (alloc_nv12_tier(v, 1u, VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR,
                            dec_plist, qfs_d, 2u, gtt_only, &t->dec_dst_img[i], &t->dec_dst_mem[i]) != 0) return -1;
        if (mk_view(v, t->dec_dst_img[i], 0u, &t->dec_dst_view[i]) != 0) return -1;
        if (alloc_buf_tier(v, 1024u * 1024u, VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR, dec_plist,
                           gtt_only, &t->dec_bs_buf[i], &t->dec_bs_mem[i], (void **)&t->dec_bs_ptr[i]) != 0) return -1;

        /* Upload distinct synthetic NV12 frame i & transition dec_dst_img[i] */
        gen_syn_nv12(sptr, i);
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        VK_CHECK(vkResetCommandBuffer(xcb, 0));
        VK_CHECK(vkBeginCommandBuffer(xcb, &bi));
        VkImageMemoryBarrier b1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = t->enc_src_img[i], .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT
        };
        vkCmdPipelineBarrier(xcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
        VkBufferImageCopy regs[2] = {
            { .bufferOffset = 0, .imageSubresource = { VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1 }, .imageExtent = { VID_W, VID_H, 1 } },
            { .bufferOffset = (VkDeviceSize)VID_W * VID_H, .imageSubresource = { VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1 }, .imageExtent = { VID_W / 2u, VID_H / 2u, 1 } }
        };
        vkCmdCopyBufferToImage(xcb, stg, t->enc_src_img[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, regs);
        VkImageMemoryBarrier b2 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = t->enc_src_img[i], .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT
        };
        vkCmdPipelineBarrier(xcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &b2);
        VK_CHECK(vkEndCommandBuffer(xcb));
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &xcb };
        VK_CHECK(vkResetFences(v->dev, 1, &xf));
        VK_CHECK(vkQueueSubmit(v->q_xfer, 1, &si, xf));
        VK_CHECK(vkWaitForFences(v->dev, 1, &xf, VK_TRUE, 5000000000ULL));

        /* Transition dec_dst_img[i] on decode queue */
        VK_CHECK(vkResetCommandBuffer(v->dec_cb, 0));
        VK_CHECK(vkBeginCommandBuffer(v->dec_cb, &bi));
        VkImageMemoryBarrier2 db = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
            .dstAccessMask = VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = t->dec_dst_img[i], .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &db };
        vkCmdPipelineBarrier2(v->dec_cb, &dep);
        VK_CHECK(vkEndCommandBuffer(v->dec_cb));
        VkSubmitInfo dsi = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->dec_cb };
        VK_CHECK(vkResetFences(v->dev, 1, &v->dec_fence));
        VK_CHECK(vkQueueSubmit(v->q_dec, 1, &dsi, v->dec_fence));
        VK_CHECK(vkWaitForFences(v->dev, 1, &v->dec_fence, VK_TRUE, 5000000000ULL));
    }

    /* Pre-encode each slot i as an IDR frame so dec_bs_buf[i] holds a valid real H.264 IDR bitstream! */
    for (uint32_t i = 0; i < ring_n; i++) {
        uint32_t nb = 0;
        if (vk_coop_encode_on(v, t, i, 1 /* force_idr */, &nb) != 0) return -1;
        memset(t->dec_bs_ptr[i], 0, nb + 512u);
        memcpy(t->dec_bs_ptr[i], t->enc_bs_ptr[i], nb);
        t->dec_slice_bytes[i] = nb;
    }

    vkDestroyFence(v->dev, xf, NULL);
    vkFreeCommandBuffers(v->dev, v->cp_xfer, 1, &xcb);
    vkDestroyBuffer(v->dev, stg, NULL);
    vkFreeMemory(v->dev, smem, NULL);
    return 0;
}

static int vk_coop_init(vk_coop_ctx_t *v)
{
    memset(v, 0, sizeof(*v));
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VK_CHECK(vkCreateInstance(&ici, NULL, &v->inst));

    uint32_t np = 0; vkEnumeratePhysicalDevices(v->inst, &np, NULL);
    VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(v->inst, &np, pds);
    for (uint32_t i = 0; i < np; i++) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pds[i], &pr);
        if (pr.vendorID == 0x1002) { v->pd = pds[i]; break; }
    }
    if (!v->pd) return -1;
    vkGetPhysicalDeviceMemoryProperties(v->pd, &v->mem_props);

    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties2(v->pd, &qn, NULL);
    VkQueueFamilyProperties2 qps[8]; VkQueueFamilyVideoPropertiesKHR qvps[8];
    for (uint32_t i = 0; i < qn && i < 8; i++) {
        qvps[i] = (VkQueueFamilyVideoPropertiesKHR){ .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR };
        qps[i]  = (VkQueueFamilyProperties2){ .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, .pNext = &qvps[i] };
    }
    vkGetPhysicalDeviceQueueFamilyProperties2(v->pd, &qn, qps);
    v->qf_xfer = v->qf_dec = v->qf_enc = UINT32_MAX;
    for (uint32_t i = 0; i < qn && i < 8; i++) {
        if (v->qf_xfer == UINT32_MAX && (qps[i].queueFamilyProperties.queueFlags & VK_QUEUE_TRANSFER_BIT)) v->qf_xfer = i;
        if (qvps[i].videoCodecOperations & VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR) v->qf_dec = i;
        if (qvps[i].videoCodecOperations & VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR) v->qf_enc = i;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqis[3] = {
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->qf_xfer, .queueCount = 1, .pQueuePriorities = &prio },
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->qf_dec,  .queueCount = 1, .pQueuePriorities = &prio },
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->qf_enc,  .queueCount = 1, .pQueuePriorities = &prio },
    };
    const char *exts[] = {
        VK_KHR_VIDEO_QUEUE_EXTENSION_NAME, VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME,
        VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME, VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME,
        VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME
    };
    VkPhysicalDeviceSynchronization2Features sync2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, .synchronization2 = VK_TRUE
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &sync2,
        .queueCreateInfoCount = 3, .pQueueCreateInfos = dqis,
        .enabledExtensionCount = 5, .ppEnabledExtensionNames = exts
    };
    VK_CHECK(vkCreateDevice(v->pd, &dci, NULL, &v->dev));
    vkGetDeviceQueue(v->dev, v->qf_xfer, 0, &v->q_xfer);
    vkGetDeviceQueue(v->dev, v->qf_dec,  0, &v->q_dec);
    vkGetDeviceQueue(v->dev, v->qf_enc,  0, &v->q_enc);

#define LD(f, n) v->f = (PFN_##n)vkGetDeviceProcAddr(v->dev, #n); if (!v->f) return -1;
    LD(pCreateSession, vkCreateVideoSessionKHR);
    LD(pGetSessionMemReqs, vkGetVideoSessionMemoryRequirementsKHR);
    LD(pBindSessionMem, vkBindVideoSessionMemoryKHR);
    LD(pCreateParams, vkCreateVideoSessionParametersKHR);
    LD(pCmdBeginVideo, vkCmdBeginVideoCodingKHR);
    LD(pCmdEndVideo, vkCmdEndVideoCodingKHR);
    LD(pCmdControlVideo, vkCmdControlVideoCodingKHR);
    LD(pCmdEncode, vkCmdEncodeVideoKHR);
    LD(pCmdDecode, vkCmdDecodeVideoKHR);
#undef LD

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                     .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    cpci.queueFamilyIndex = v->qf_xfer; VK_CHECK(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cp_xfer));
    cpci.queueFamilyIndex = v->qf_dec;  VK_CHECK(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cp_dec));
    cpci.queueFamilyIndex = v->qf_enc;  VK_CHECK(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cp_enc));

    /* SPS & PPS (QP=26 matching RADV PPS 68 ee 3c 80) */
    v->sps.flags.direct_8x8_inference_flag = 1;
    v->sps.flags.frame_mbs_only_flag = 1;
    v->sps.flags.frame_cropping_flag = 1;
    v->sps.profile_idc = STD_VIDEO_H264_PROFILE_IDC_MAIN;
    v->sps.level_idc = STD_VIDEO_H264_LEVEL_IDC_4_2;
    v->sps.chroma_format_idc = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
    v->sps.pic_order_cnt_type = STD_VIDEO_H264_POC_TYPE_0;
    v->sps.max_num_ref_frames = 1;
    v->sps.pic_width_in_mbs_minus1 = (VID_W / 16u) - 1u;
    v->sps.pic_height_in_map_units_minus1 = (VID_CODED_H / 16u) - 1u;
    v->sps.frame_crop_bottom_offset = (VID_CODED_H - VID_H) / 2u;
    v->pps.flags.entropy_coding_mode_flag = 1;
    v->pps.flags.deblocking_filter_control_present_flag = 1;
    v->pps.pic_init_qp_minus26 = 0;

    /* Encode & Decode profiles */
    VkVideoEncodeH264ProfileInfoKHR eh264 = { .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR, .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_MAIN };
    VkVideoProfileInfoKHR eprof = { .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, .pNext = &eh264,
                                    .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
                                    .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                                    .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                                    .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR };
    VkVideoProfileListInfoKHR eplist = { .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR, .profileCount = 1, .pProfiles = &eprof };
    VkExtensionProperties estd = { VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME, VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION };

    VkVideoDecodeH264ProfileInfoKHR dh264 = { .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR, .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_MAIN,
                                              .pictureLayout = VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR };
    VkVideoProfileInfoKHR dprof = { .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, .pNext = &dh264,
                                    .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
                                    .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                                    .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
                                    .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR };
    VkVideoProfileListInfoKHR dplist = { .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR, .profileCount = 1, .pProfiles = &dprof };
    VkExtensionProperties dstd = { VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME, VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION };

    /* Create & bind Encode session */
    VkVideoSessionCreateInfoKHR sci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR, .queueFamilyIndex = v->qf_enc,
        .pVideoProfile = &eprof, .pictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxCodedExtent = { VID_W, VID_CODED_H }, .referencePictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxDpbSlots = 2, .maxActiveReferencePictures = 1, .pStdHeaderVersion = &estd
    };
    VK_CHECK(v->pCreateSession(v->dev, &sci, NULL, &v->enc_sess));
    uint32_t mc = 0; VK_CHECK(v->pGetSessionMemReqs(v->dev, v->enc_sess, &mc, NULL));
    VkVideoSessionMemoryRequirementsKHR mr[8]; VkBindVideoSessionMemoryInfoKHR mb[8];
    for (uint32_t i = 0; i < mc; i++) mr[i] = (VkVideoSessionMemoryRequirementsKHR){ .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR };
    VK_CHECK(v->pGetSessionMemReqs(v->dev, v->enc_sess, &mc, mr));
    for (uint32_t i = 0; i < mc; i++) {
        int mt = find_mem_exact(&v->mem_props, mr[i].memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mt < 0) mt = find_mem_exact(&v->mem_props, mr[i].memoryRequirements.memoryTypeBits, 0, 0);
        VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr[i].memoryRequirements.size, .memoryTypeIndex = (uint32_t)mt };
        VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, &v->enc_smem[i]));
        mb[i] = (VkBindVideoSessionMemoryInfoKHR){ .sType = VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
            .memoryBindIndex = mr[i].memoryBindIndex, .memory = v->enc_smem[i], .memorySize = mr[i].memoryRequirements.size };
    }
    VK_CHECK(v->pBindSessionMem(v->dev, v->enc_sess, mc, mb));
    VkVideoEncodeH264SessionParametersAddInfoKHR eadd = { .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
                                                          .stdSPSCount = 1, .pStdSPSs = &v->sps, .stdPPSCount = 1, .pStdPPSs = &v->pps };
    VkVideoEncodeH264SessionParametersCreateInfoKHR epci = { .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
                                                             .maxStdSPSCount = 1, .maxStdPPSCount = 1, .pParametersAddInfo = &eadd };
    VkVideoSessionParametersCreateInfoKHR spci = { .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
                                                   .pNext = &epci, .videoSession = v->enc_sess };
    VK_CHECK(v->pCreateParams(v->dev, &spci, NULL, &v->enc_params));

    /* Create & bind Decode session */
    sci.queueFamilyIndex = v->qf_dec; sci.pVideoProfile = &dprof; sci.pStdHeaderVersion = &dstd;
    VK_CHECK(v->pCreateSession(v->dev, &sci, NULL, &v->dec_sess));
    mc = 0; VK_CHECK(v->pGetSessionMemReqs(v->dev, v->dec_sess, &mc, NULL));
    for (uint32_t i = 0; i < mc; i++) mr[i] = (VkVideoSessionMemoryRequirementsKHR){ .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR };
    VK_CHECK(v->pGetSessionMemReqs(v->dev, v->dec_sess, &mc, mr));
    for (uint32_t i = 0; i < mc; i++) {
        int mt = find_mem_exact(&v->mem_props, mr[i].memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mt < 0) mt = find_mem_exact(&v->mem_props, mr[i].memoryRequirements.memoryTypeBits, 0, 0);
        VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr[i].memoryRequirements.size, .memoryTypeIndex = (uint32_t)mt };
        VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, &v->dec_smem[i]));
        mb[i] = (VkBindVideoSessionMemoryInfoKHR){ .sType = VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
            .memoryBindIndex = mr[i].memoryBindIndex, .memory = v->dec_smem[i], .memorySize = mr[i].memoryRequirements.size };
    }
    VK_CHECK(v->pBindSessionMem(v->dev, v->dec_sess, mc, mb));
    VkVideoDecodeH264SessionParametersAddInfoKHR dadd = { .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
                                                          .stdSPSCount = 1, .pStdSPSs = &v->sps, .stdPPSCount = 1, .pStdPPSs = &v->pps };
    VkVideoDecodeH264SessionParametersCreateInfoKHR dpci = { .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
                                                             .maxStdSPSCount = 1, .maxStdPPSCount = 1, .pParametersAddInfo = &dadd };
    spci.pNext = &dpci; spci.videoSession = v->dec_sess;
    VK_CHECK(v->pCreateParams(v->dev, &spci, NULL, &v->dec_params));

    /* DPB images, query pool, cmd buffers, fences */
    if (alloc_nv12_tier(v, 2u, VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR, &eplist, NULL, 0, 0, &v->enc_dpb_img, &v->enc_dpb_mem) != 0) return -1;
    if (mk_view(v, v->enc_dpb_img, 0u, &v->enc_dpb_view[0]) != 0 || mk_view(v, v->enc_dpb_img, 1u, &v->enc_dpb_view[1]) != 0) return -1;
    if (alloc_nv12_tier(v, 2u, VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR, &dplist, NULL, 0, 0, &v->dec_dpb_img, &v->dec_dpb_mem) != 0) return -1;
    if (mk_view(v, v->dec_dpb_img, 0u, &v->dec_dpb_view[0]) != 0 || mk_view(v, v->dec_dpb_img, 1u, &v->dec_dpb_view[1]) != 0) return -1;

    VkQueryPoolVideoEncodeFeedbackCreateInfoKHR qpf = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR, .pNext = &eprof,
        .encodeFeedbackFlags = VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR | VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR
    };
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .pNext = &qpf,
                                   .queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR, .queryCount = 2 };
    VK_CHECK(vkCreateQueryPool(v->dev, &qpci, NULL, &v->enc_qp));

    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    cbai.commandPool = v->cp_enc; VK_CHECK(vkAllocateCommandBuffers(v->dev, &cbai, &v->enc_cb));
    cbai.commandPool = v->cp_dec; VK_CHECK(vkAllocateCommandBuffers(v->dev, &cbai, &v->dec_cb));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(v->dev, &fci, NULL, &v->enc_fence));
    VK_CHECK(vkCreateFence(v->dev, &fci, NULL, &v->dec_fence));

    /* Reset both sessions & transition DPBs */
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkBeginCommandBuffer(v->enc_cb, &bi));
    VkImageMemoryBarrier2 eb = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR | VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = v->enc_dpb_img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2 }
    };
    VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &eb };
    vkCmdPipelineBarrier2(v->enc_cb, &dep);
    VkVideoBeginCodingInfoKHR vbci = { .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR, .videoSession = v->enc_sess, .videoSessionParameters = v->enc_params };
    VkVideoEncodeRateControlInfoKHR rci = { .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR, .rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR };
    VkVideoCodingControlInfoKHR cci = { .sType = VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR, .pNext = &rci,
                                        .flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR };
    VkVideoEndCodingInfoKHR veci = { .sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR };
    v->pCmdBeginVideo(v->enc_cb, &vbci); v->pCmdControlVideo(v->enc_cb, &cci); v->pCmdEndVideo(v->enc_cb, &veci);
    VK_CHECK(vkEndCommandBuffer(v->enc_cb));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->enc_cb };
    VK_CHECK(vkQueueSubmit(v->q_enc, 1, &si, v->enc_fence));
    VK_CHECK(vkWaitForFences(v->dev, 1, &v->enc_fence, VK_TRUE, 5000000000ULL));

    VK_CHECK(vkBeginCommandBuffer(v->dec_cb, &bi));
    VkImageMemoryBarrier2 db = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR | VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = v->dec_dpb_img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2 }
    };
    dep.pImageMemoryBarriers = &db;
    vkCmdPipelineBarrier2(v->dec_cb, &dep);
    vbci.videoSession = v->dec_sess; vbci.videoSessionParameters = v->dec_params;
    cci.pNext = NULL; cci.flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR;
    v->pCmdBeginVideo(v->dec_cb, &vbci); v->pCmdControlVideo(v->dec_cb, &cci); v->pCmdEndVideo(v->dec_cb, &veci);
    VK_CHECK(vkEndCommandBuffer(v->dec_cb));
    si.pCommandBuffers = &v->dec_cb;
    VK_CHECK(vkQueueSubmit(v->q_dec, 1, &si, v->dec_fence));
    VK_CHECK(vkWaitForFences(v->dev, 1, &v->dec_fence, VK_TRUE, 5000000000ULL));

    /* Build both VCN tiers:
     *   warm_vram: 1-frame hot DEVICE_LOCAL VRAM (~6 MiB footprint)
     *   cold_gtt : 16-frame rotating HOST_VISIBLE non-DEVICE_LOCAL GTT (~105 MiB footprint!) */
    if (init_tier_resources(v, &v->warm_vram, 1u, 0, &eplist, &dplist) != 0) return -1;
    if (init_tier_resources(v, &v->cold_gtt, COLD_RING_N, 1, &eplist, &dplist) != 0) return -1;
    return 0;
}

typedef struct vcn_bg_arg {
    vk_coop_ctx_t *v;
    vcn_tier_t    *tier;
    int            is_encode;
    volatile int  *stop;
    uint64_t       frames;
} vcn_bg_arg_t;

static void *vcn_bg_thread(void *p)
{
    vcn_bg_arg_t *a = (vcn_bg_arg_t *)p;
    uint32_t seq = 0;
    while (!__atomic_load_n(a->stop, __ATOMIC_ACQUIRE)) {
        int rc = a->is_encode ? vk_coop_encode_on(a->v, a->tier, seq, 0, NULL)
                              : vk_coop_decode_on(a->v, a->tier, seq);
        if (rc != 0) break;
        a->frames++;
        seq++;
    }
    return NULL;
}

static double run_compute_copy(ts_igpu_t *g, int ib_bo, int ts_bo, int code_bo, int karg_bo,
                               uint64_t src_va, uint64_t dst_va, uint32_t buf_mask,
                               int flush_gl2_each, int iters)
{
    double s[32];
    if (iters > 32) iters = 32;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    uint64_t *ka = (uint64_t *)g->bos[karg_bo].cpu_ptr;
    uint32_t *ka32 = (uint32_t *)g->bos[karg_bo].cpu_ptr;
    ka[0] = src_va; ka[1] = dst_va; ka32[4] = 4u; ka32[5] = buf_mask;

    ts_pm4_ib_t ib;
    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    /* Warm mode: only invalidate I$ once (keep GL2 HOT!); Cold mode: flush+inv GL2 every iter */
    if (flush_gl2_each)
        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
    emit_ts_top(&ib, ts_va + 0ULL);
    ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, g->bos[karg_bo].gpu_va, 24u, 2048u, 32u);
    emit_ts_top(&ib, ts_va + 8ULL);
    ts_pm4_pad(&ib, align);

    /* 2 warmup submits (pre-warms GL2 in warm mode!) */
    for (int w = 0; w < 2; w++) {
        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0) return -1.0;
        if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u) != 0) return -1.0;
    }
    for (int i = 0; i < iters; i++) {
        ts[0] = 0; ts[1] = 0;
        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0) return -1.0;
        if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u) != 0) return -1.0;
        s[i] = (double)(ts[1] - ts[0]) / rt_mhz;
    }
    qsort(s, (size_t)iters, sizeof(double), cmp_dbl);
    return s[iters / 2];
}

int main(void)
{
    ts_igpu_t g;
    uint32_t vm_rw    = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE;
    uint32_t vm_def   = vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_uc    = vm_rw | TS_AMDGPU_VM_MTYPE_UC;
    uint32_t vm_ib    = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_ib_uc = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_UC;
    uint64_t gtt_av   = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint64_t vram_av  = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0) return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_vcn_compute_coop") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    vk_coop_ctx_t v;
    if (vk_coop_init(&v) != 0) {
        fprintf(stderr, "Failed to initialize VCN 4.0 cooperative context\n");
        ts_igpu_close(&g);
        return 1;
    }

    int ib_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib_uc);
    int code_bo = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int karg_bo = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int ts_bo   = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int out_bo  = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int src_bo  = ts_igpu_bo_alloc(&g, 16u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int dst_bo  = ts_igpu_bo_alloc(&g, 16u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);

    uint64_t src_va_uc = 0, dst_va_uc = 0;
    (void)ts_igpu_bo_map_alias(&g, src_bo, vm_uc, &src_va_uc);
    (void)ts_igpu_bo_map_alias(&g, dst_bo, vm_uc, &dst_va_uc);

    (void)emit_masked_copy_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);

    printf("=== GFX1103 SHARED VCN 4.0 + RDNA 3 COMPUTE COOPERATIVE THROUGHPUT ===\n");
    printf("  Device: 0x%04x, 12 CUs (2 MiB GL2$), VCN 4.0 (1080p NV12 H.264 QP26)\n", g.dev_info.device_id);
    printf("  Compute Warm (Good): 1.0 MiB GL2-resident (32 MiB logical copy, MTYPE_DEFAULT)\n");
    printf("  Compute Cold (Bad) : 32 MiB DRAM streaming (MTYPE_UC + GL2_WB_INV every iter)\n");
    printf("  VCN Warm (Good)    : 1-frame hot DEVICE_LOCAL VRAM (~6 MiB)\n");
    printf("  VCN Cold (Bad)     : 16-frame rotating non-DEVICE_LOCAL GTT ring (~105 MiB)\n");

    const uint32_t MASK_WARM = (512u * 1024u - 1u) & ~15u;       /* 512 KiB src + 512 KiB dst = 1 MiB in 2 MiB GL2$ */
    const uint32_t MASK_COLD = (16u * 1024u * 1024u - 1u) & ~15u; /* 16 MiB src + 16 MiB dst = 32 MiB DRAM */

    /* ---- Section 1: Solo Baselines (600 ms sustained each so SCLK boost matches co-run!) ---- */
    printf("\n=== SECTION 1: SOLO ENGINE BASELINES (600 ms SUSTAINED BOOST) ===\n");
    {
        ts_pm4_ib_t ib;
        ts_pm4_reset(&ib, g.bos[ib_bo].cpu_ptr, 4096u);
        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
        ts_pm4_pad(&ib, 32u);
        (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
        (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
    }

    /* Warm GPU to 2.7 GHz boost before ALL solo baselines */
    for (int w = 0; w < 10; w++)
        (void)run_compute_copy(&g, ib_bo, ts_bo, code_bo, karg_bo, src_va_uc, dst_va_uc, MASK_COLD, 1, 15);

    double solo_c_warm = 0.0, solo_c_cold = 0.0;
    double sc_w_sclk = 0.0, sc_w_pwr = 0.0, sc_c_sclk = 0.0, sc_c_pwr = 0.0;
    {
        uint64_t t0 = ts_igpu_now_ns();
        double sum = 0.0; int n = 0;
        while ((ts_igpu_now_ns() - t0) < 600000000ULL) {
            sum += run_compute_copy(&g, ib_bo, ts_bo, code_bo, karg_bo,
                                    g.bos[src_bo].gpu_va, g.bos[dst_bo].gpu_va, MASK_WARM, 0, 15);
            n++;
        }
        read_gpu_sensors(&sc_w_sclk, &sc_w_pwr);
        solo_c_warm = sum / (double)n;
    }
    {
        uint64_t t0 = ts_igpu_now_ns();
        double sum = 0.0; int n = 0;
        while ((ts_igpu_now_ns() - t0) < 600000000ULL) {
            sum += run_compute_copy(&g, ib_bo, ts_bo, code_bo, karg_bo,
                                    src_va_uc, dst_va_uc, MASK_COLD, 1, 15);
            n++;
        }
        read_gpu_sensors(&sc_c_sclk, &sc_c_pwr);
        solo_c_cold = sum / (double)n;
    }
    double solo_bw_warm = (32.0 * 1048576.0) / (solo_c_warm * 1000.0);
    double solo_bw_cold = (32.0 * 1048576.0) / (solo_c_cold * 1000.0);
    printf("  Solo Compute WARM (1 MiB GL2$)  : %7.2f us (%6.2f GB/s) [%.0fMHz %.1fW]\n",
           solo_c_warm, solo_bw_warm, sc_w_sclk, sc_w_pwr);
    printf("  Solo Compute COLD (32 MiB DRAM) : %7.2f us (%6.2f GB/s) [%.0fMHz %.1fW]\n",
           solo_c_cold, solo_bw_cold, sc_c_sclk, sc_c_pwr);

    /* Solo VCN baselines (Warm VRAM vs Cold GTT across DEC, ENC, ENC+DEC over 0.8 s each) */
    double solo_vcn_fps[2][3]; /* [tier: 0=warm, 1=cold][vmode: 0=DEC, 1=ENC, 2=ENC+DEC (sum)] */
    const char *vnames[3] = { "DECODE ", "ENCODE ", "ENC+DEC" };
    for (int ti = 0; ti < 2; ti++) {
        vcn_tier_t *tier = (ti == 0) ? &v.warm_vram : &v.cold_gtt;
        for (int vm = 0; vm < 3; vm++) {
            volatile int stop = 0;
            vcn_bg_arg_t ad = { &v, tier, 0, &stop, 0 }, ae = { &v, tier, 1, &stop, 0 };
            pthread_t td, te;
            uint64_t t0 = ts_igpu_now_ns();
            if (vm == 0 || vm == 2) pthread_create(&td, NULL, vcn_bg_thread, &ad);
            if (vm == 1 || vm == 2) pthread_create(&te, NULL, vcn_bg_thread, &ae);
            struct timespec sl = { 0, 800000000L };
            nanosleep(&sl, NULL);
            __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
            if (vm == 0 || vm == 2) pthread_join(td, NULL);
            if (vm == 1 || vm == 2) pthread_join(te, NULL);
            double dt = (double)(ts_igpu_now_ns() - t0) / 1e9;
            double fps = (double)(ad.frames + ae.frames) / dt;
            solo_vcn_fps[ti][vm] = fps;
            printf("  Solo VCN %-9s %s : %6.1f FPS (%7.1f MPix/s) [dec=%.0f enc=%.0f]\n",
                   ti == 0 ? "WARM VRAM" : "COLD GTT ", vnames[vm],
                   fps, fps * (VID_W * VID_H / 1e6),
                   (double)ad.frames / dt, (double)ae.frames / dt);
        }
    }

    /* ---- Sections 2..4: The 4 Cooperative Cache Strategies ---- */
    struct {
        const char *title;
        int         comp_cold; /* 0=warm GL2, 1=cold DRAM UC */
        int         vcn_cold;  /* 0=warm VRAM 1f, 1=cold GTT 16f */
    } strats[4] = {
        { "STRATEGY 1: CACHE WARMED (VCN Warm VRAM + Compute Warm GL2$)",        0, 0 },
        { "STRATEGY 2: CACHE COLD   (VCN Cold GTT 16f + Compute Cold DRAM UC)",  1, 1 },
        { "STRATEGY 3: SPLIT CACHE  (VCN Good Deal [VRAM] / Compute Bad [UC])",  1, 0 },
        { "STRATEGY 4: SPLIT CACHE  (Compute Good Deal [GL2] / VCN Bad [GTT])",  0, 1 },
    };

    for (int st = 0; st < 4; st++) {
        printf("\n=== %s ===\n", strats[st].title);
        vcn_tier_t *tier = strats[st].vcn_cold ? &v.cold_gtt : &v.warm_vram;
        uint64_t c_src = strats[st].comp_cold ? src_va_uc : g.bos[src_bo].gpu_va;
        uint64_t c_dst = strats[st].comp_cold ? dst_va_uc : g.bos[dst_bo].gpu_va;
        uint32_t c_msk = strats[st].comp_cold ? MASK_COLD : MASK_WARM;
        double   c_solo_bw = strats[st].comp_cold ? solo_bw_cold : solo_bw_warm;

        printf("  %-8s | %19s | %22s | %10s | %s\n",
               "VCN Mode", "Compute GB/s (%solo)", "VCN FPS (%solo)", "Agg Eff%", "SCLK / Pwr");
        for (int vm = 0; vm < 3; vm++) {
            volatile int stop = 0;
            vcn_bg_arg_t ad = { &v, tier, 0, &stop, 0 }, ae = { &v, tier, 1, &stop, 0 };
            pthread_t td, te;

            if (vm == 0 || vm == 2) pthread_create(&td, NULL, vcn_bg_thread, &ad);
            if (vm == 1 || vm == 2) pthread_create(&te, NULL, vcn_bg_thread, &ae);
            struct timespec sl = { 0, 80000000L };
            nanosleep(&sl, NULL);

            /* Reset frame counts right at the start of the sustained compute measurement window */
            __atomic_store_n(&ad.frames, 0ULL, __ATOMIC_RELAXED);
            __atomic_store_n(&ae.frames, 0ULL, __ATOMIC_RELAXED);
            uint64_t t0 = ts_igpu_now_ns();

            /* Run 32 back-to-back compute dispatches (~15-60 ms, or loop ~600 ms so VCN FPS is super stable!) */
            double comp_med_sum = 0.0;
            int chunks = 0;
            while ((ts_igpu_now_ns() - t0) < 600000000ULL) {
                comp_med_sum += run_compute_copy(&g, ib_bo, ts_bo, code_bo, karg_bo,
                                                 c_src, c_dst, c_msk, strats[st].comp_cold, 15);
                chunks++;
            }
            uint64_t t1 = ts_igpu_now_ns();
            uint64_t f_dec = __atomic_load_n(&ad.frames, __ATOMIC_RELAXED);
            uint64_t f_enc = __atomic_load_n(&ae.frames, __ATOMIC_RELAXED);
            double sclk = 0.0, pwr = 0.0;
            read_gpu_sensors(&sclk, &pwr);

            __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
            if (vm == 0 || vm == 2) pthread_join(td, NULL);
            if (vm == 1 || vm == 2) pthread_join(te, NULL);

            double c_us  = comp_med_sum / (double)chunks;
            double c_bw  = (32.0 * 1048576.0) / (c_us * 1000.0);
            double c_pct = (c_bw / c_solo_bw) * 100.0;
            double dt    = (double)(t1 - t0) / 1e9;
            double v_fps = (double)(f_dec + f_enc) / dt;
            double v_pct = (v_fps / solo_vcn_fps[strats[st].vcn_cold][vm]) * 100.0;
            double eff   = c_pct + v_pct; /* Ideal heterogeneous sum = 200.0% */

            printf("  %-8s | %6.2f GB/s (%5.1f%%) | %6.1f FPS (%5.1f%%) |   %6.1f%%  | %.0fMHz %.1fW\n",
                   vnames[vm], c_bw, c_pct, v_fps, v_pct, eff, sclk, pwr);
        }
    }

    /* ---- Section 5: Direct Silicon Probe — Does VCN 4.0 Evict Compute's 1.5 MiB GL2$? ---- */
    printf("\n=== SECTION 5: DIRECT SILICON PROBE — DOES VCN 4.0 EVICT COMPUTE'S 1.5 MiB GL2$? ===\n");
    {
        /* Pre-boost SCLK */
        for (int w = 0; w < 6; w++)
            (void)run_compute_copy(&g, ib_bo, ts_bo, code_bo, karg_bo, src_va_uc, dst_va_uc, MASK_COLD, 1, 10);

        (void)emit_gl2_probe_reader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        uint32_t align = g.compute_ip.ib_size_alignment > 0 ? g.compute_ip.ib_size_alignment : 32u;
        double rt_mhz = (double)g.dev_info.gpu_counter_freq / 1000.0;
        volatile uint64_t *ts = (volatile uint64_t *)g.bos[ts_bo].cpu_ptr;
        uint64_t ts_va = g.bos[ts_bo].gpu_va;
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[src_bo].gpu_va;
        ka[1] = g.bos[out_bo].gpu_va;
        ka[2] = 1u; /* 768 waves * 2 KiB = 1.5 MiB exact! */

        ts_pm4_ib_t ib_same, ib_warm, ib_cold, ib_read;
        /* IB A (offset 12288): Same-IB warm -> read (true GL2-hot ceiling without CS boundary!) */
        ts_pm4_reset(&ib_same, (uint8_t *)g.bos[ib_bo].cpu_ptr + 12288u, 4096u);
        ts_pm4_acquire_mem(&ib_same, TS_GCR_ICACHE_INV);
        ts_pm4_dispatch_w32(&ib_same, g.bos[code_bo].gpu_va, g.bos[karg_bo].gpu_va, 24u, 768u, 32u);
        emit_ts_top(&ib_same, ts_va + 0ULL);
        ts_pm4_dispatch_w32(&ib_same, g.bos[code_bo].gpu_va, g.bos[karg_bo].gpu_va, 24u, 768u, 32u);
        emit_ts_top(&ib_same, ts_va + 8ULL);
        ts_pm4_pad(&ib_same, align);

        /* IB 0: warm 1.5 MiB into GL2 */
        ts_pm4_reset(&ib_warm, (uint8_t *)g.bos[ib_bo].cpu_ptr + 0u, 4096u);
        ts_pm4_acquire_mem(&ib_warm, TS_GCR_ICACHE_INV);
        ts_pm4_dispatch_w32(&ib_warm, g.bos[code_bo].gpu_va, g.bos[karg_bo].gpu_va, 24u, 768u, 32u);
        ts_pm4_pad(&ib_warm, align);

        /* IB 1: explicitly evict GL2 via GL2_WB_INV */
        ts_pm4_reset(&ib_cold, (uint8_t *)g.bos[ib_bo].cpu_ptr + 4096u, 4096u);
        ts_pm4_acquire_mem(&ib_cold, TS_GCR_GL2_WB_INV);
        ts_pm4_pad(&ib_cold, align);

        /* IB 2: timed read of 1.5 MiB with glc=1 (bypasses L0 -> measures pure GL2 hit vs DRAM miss!) */
        ts_pm4_reset(&ib_read, (uint8_t *)g.bos[ib_bo].cpu_ptr + 8192u, 4096u);
        emit_ts_top(&ib_read, ts_va + 0ULL);
        ts_pm4_dispatch_w32(&ib_read, g.bos[code_bo].gpu_va, g.bos[karg_bo].gpu_va, 24u, 768u, 32u);
        emit_ts_top(&ib_read, ts_va + 8ULL);
        ts_pm4_pad(&ib_read, align);

        const char *pnames[5] = {
            "Same-IB GL2-Hot   (warm -> read, 0 CS boundary)",
            "Cross-CS GL2-Hot  (warm CS -> read CS, no VCN)",
            "GL2-Evicted ref   (warm -> GL2_WB_INV -> read)",
            "After 8x VCN 1080p ENCODE (warm -> VCN -> read)",
            "After 8x VCN 1080p DECODE (warm -> VCN -> read)"
        };
        for (int p = 0; p < 5; p++) {
            double s[9];
            for (int it = 0; it < 9; it++) {
                if (p == 0) {
                    ts[0] = 0; ts[1] = 0;
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, 12288ULL, ib_same.pos, 0u, NULL);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
                } else {
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, 0ULL, ib_warm.pos, 0u, NULL);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
                    if (p == 2) {
                        (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, 4096ULL, ib_cold.pos, 0u, NULL);
                        (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
                    } else if (p == 3) {
                        for (int f = 0; f < 8; f++) (void)vk_coop_encode_on(&v, &v.warm_vram, (uint32_t)f, 0, NULL);
                    } else if (p == 4) {
                        for (int f = 0; f < 8; f++) (void)vk_coop_decode_on(&v, &v.warm_vram, (uint32_t)f);
                    }
                    ts[0] = 0; ts[1] = 0;
                    (void)ts_igpu_submit_at(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, 8192ULL, ib_read.pos, 0u, NULL);
                    (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 2000u);
                }
                s[it] = (double)(ts[1] - ts[0]) / rt_mhz;
            }
            qsort(s, 9, sizeof(double), cmp_dbl);
            double bw = (1.5 * 1048576.0) / (s[4] * 1000.0);
            printf("  %-48s: %6.2f us (%6.1f GB/s)\n", pnames[p], s[4], bw);
        }
    }

    (void)ts_igpu_bo_unmap_alias(&g, src_bo, src_va_uc);
    (void)ts_igpu_bo_unmap_alias(&g, dst_bo, dst_va_uc);
    ts_igpu_close(&g);
    return 0;
}
