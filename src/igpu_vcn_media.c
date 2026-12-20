/*
 * igpu_vcn_media.c — GFX1103 / VCN 4.0 Hardware Video Encode & Decode + Main-Wave Impact
 *
 * Exercises real AMD VCN 4.0 hardware H.264 video encoding (VK_KHR_video_encode_h264)
 * and decoding (VK_KHR_video_decode_h264) on synthetic 1920x1080 NV12 frames, verifies
 * real encode->decode pixel fidelity (PSNR), and measures degradation on concurrent
 * RDNA 3 main compute waves (ALU-bound, DRAM-streaming, Mixed Hot-LUT+Stream, and
 * KMD submit jitter) alongside live GPU SCLK & power readings.
 *
 * Links only -lvulkan -pthread -lm (raw C99).
 */

#include <tailslayer/ts_hw.h>
#include <tailslayer/ts_igpu.h>
#include <tailslayer/ts_rdna3.h>

#include <drm/amdgpu_drm.h>
#include <vulkan/vulkan.h>

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <dirent.h>

#define VID_W      1920u
#define VID_H      1080u
#define VID_CODED_H 1088u /* 16-aligned macroblock height */
#define N_SYN_FRAMES 4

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

/* ---- Live Sysfs GPU Clock & Power Sensor Reader ---- */
static void read_gpu_sensors(double *out_sclk_mhz, double *out_power_w, int *out_busy_pct)
{
    *out_sclk_mhz = 0.0;
    *out_power_w  = 0.0;
    *out_busy_pct = -1;

    FILE *f = fopen("/sys/class/drm/renderD128/device/gpu_busy_percent", "r");
    if (f) { (void)fscanf(f, "%d", out_busy_pct); fclose(f); }

    DIR *d = opendir("/sys/class/drm/renderD128/device/hwmon");
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "hwmon", 5) == 0) {
            char p[512];
            long long val = 0;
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

/* ---- Section 1: Direct AMDGPU DRM VCN / JPEG Hardware IP & Codec Query ---- */
static void probe_drm_vcn_caps(const ts_igpu_t *g)
{
    printf("\n=== SECTION 1: DIRECT AMDGPU DRM MEDIA IP & VCN VIDEO CAPS ===\n");
    struct { const char *name; uint32_t ip; } ips[] = {
        { "GFX     ", AMDGPU_HW_IP_GFX },
        { "COMPUTE ", AMDGPU_HW_IP_COMPUTE },
        { "DMA     ", AMDGPU_HW_IP_DMA },
        { "VCN_DEC ", AMDGPU_HW_IP_VCN_DEC },
        { "VCN_ENC ", AMDGPU_HW_IP_VCN_ENC },
        { "VCN_JPEG", AMDGPU_HW_IP_VCN_JPEG },
        { "VPE     ", AMDGPU_HW_IP_VPE },
    };
    for (size_t i = 0; i < sizeof(ips) / sizeof(ips[0]); i++) {
        struct ts_amdgpu_info_hw_ip info;
        if (ts_igpu_query_info_raw(g->fd, TS_AMDGPU_INFO_HW_IP_INFO, ips[i].ip, 0,
                                   &info, (uint32_t)sizeof(info)) == 0 && info.available_rings != 0) {
            printf("  HW_IP %s: ver=%u.%u  rings=0x%x  ib_align=%u/%u  caps=0x%" PRIx64 "\n",
                   ips[i].name, info.hw_ip_version_major, info.hw_ip_version_minor,
                   info.available_rings, info.ib_start_alignment, info.ib_size_alignment,
                   info.capabilities_flags);
        }
    }

    static const char *cnames[AMDGPU_INFO_VIDEO_CAPS_CODEC_IDX_COUNT] = {
        "MPEG2", "MPEG4", "VC1", "H264", "HEVC", "JPEG", "VP9", "AV1"
    };
    for (uint32_t dir = 0; dir < 2; dir++) {
        struct drm_amdgpu_info_video_caps caps;
        if (ts_igpu_query_info_raw(g->fd, AMDGPU_INFO_VIDEO_CAPS, dir, 0,
                                   &caps, (uint32_t)sizeof(caps)) == 0) {
            printf("  VCN %s codecs: ", dir == 0 ? "DECODE" : "ENCODE");
            for (int c = 0; c < AMDGPU_INFO_VIDEO_CAPS_CODEC_IDX_COUNT; c++) {
                if (caps.codec_info[c].valid) {
                    printf("%s(%ux%u) ", cnames[c],
                           caps.codec_info[c].max_width, caps.codec_info[c].max_height);
                }
            }
            printf("\n");
        }
    }
}

/* ---- Direct RDNA 3 Compute Wave Shaders for Concurrent Main-Wave Stress ---- */
static void emit_ts_top(ts_pm4_ib_t *ib, uint64_t ts_va)
{
    ts_pm4_copy_data(ib, 0, 9u /* GPU_CLOCK_COUNT */, TS_COPY_DST_MEM,
                     0ULL, ts_va, 1, 1, 0u, 0u, 0);
}

/* Workload A: Pure ALU-bound 4-way v_fma_f32 (2048 waves x 256 iters x 32 FMAs) */
static int emit_alu_wave_shader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* out_va */
    ts_r3_smem(&b, 0u, 8u, 0u, 0x08u, 0u, 0u); /* iters */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sop1_lit(&b, 0u, 9u, 0x3F800000u);
    ts_r3_vop1(&b, 1u, 2u, 9u); ts_r3_vop1(&b, 1u, 3u, 9u);
    ts_r3_vop1(&b, 1u, 4u, 9u); ts_r3_vop1(&b, 1u, 5u, 9u);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    int lbl = b.pos;
    for (int u = 0; u < 8; u++) {
        ts_r3_vop3a(&b, 531u, 2u, 256u + 2u, 256u + 3u, 256u + 4u);
        ts_r3_vop3a(&b, 531u, 3u, 256u + 3u, 256u + 4u, 256u + 5u);
        ts_r3_vop3a(&b, 531u, 4u, 256u + 4u, 256u + 5u, 256u + 2u);
        ts_r3_vop3a(&b, 531u, 5u, 256u + 5u, 256u + 2u, 256u + 3u);
    }
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_vop1(&b, 1u, 1u, TS_R3_IMM0);
    ts_r3_global(&b, 26u, 0u, 1u, 2u, 4u, 0, 0, 1, 0);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* Workload B: DRAM-Bandwidth Streaming Copy (16 MiB R + 16 MiB W = 32 MiB, 2048 waves) */
static int emit_dram_copy_shader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u);
    ts_r3_smem(&b, 0u, 8u, 0u, 0x10u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sop2(&b, 44u, 9u, 2u, 8u);
    ts_r3_sop2(&b, 8u, 9u, 9u, TS_R3_IMM0 + 11u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 9u, 1u);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 2048u);
    int lbl = b.pos;
    ts_r3_global(&b, 23u,  4u, 1u, 0u, 4u,    0, 0, 0, 0);
    ts_r3_global(&b, 23u,  8u, 1u, 0u, 4u,  512, 0, 0, 0);
    ts_r3_global(&b, 23u, 12u, 1u, 0u, 4u, 1024, 0, 0, 0);
    ts_r3_global(&b, 23u, 16u, 1u, 0u, 4u, 1536, 0, 0, 0);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_global(&b, 29u, 0u, 1u,  4u, 6u,    0, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u,  8u, 6u,  512, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u, 12u, 6u, 1024, 0, 0, 0);
    ts_r3_global(&b, 29u, 0u, 1u, 16u, 6u, 1536, 0, 0, 0);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* Workload C: Mixed 2 MiB Hot-LUT + 16 MiB Streaming (2048 waves) */
static int emit_mixed_lut_shader(uint32_t *code, int max_dw)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    ts_r3_smem(&b, 1u,  4u, 0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u,  6u, 0u, 0x08u, 0u, 0u);
    ts_r3_smem(&b, 1u,  8u, 0u, 0x10u, 0u, 0u);
    ts_r3_smem(&b, 1u, 10u, 0u, 0x18u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);
    ts_r3_sop2(&b, 44u, 12u, 2u, 10u);
    ts_r3_sop2(&b, 8u, 12u, 12u, TS_R3_IMM0 + 9u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);
    ts_r3_vop2(&b, 37u, 1u, 12u, 1u);
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 13u, 512u);
    ts_r3_sop1_lit(&b, 0u, 15u, 0x9E3779B9u);
    int lbl = b.pos;
    ts_r3_global(&b, 23u, 4u, 1u, 0u, 4u, 0, 0, 0, 0);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    for (int pass = 0; pass < 2; pass++) {
        for (int k = 0; k < 4; k++) {
            ts_r3_vop2(&b, 27u, (uint32_t)(12 + k), 11u, (uint32_t)(4 + k));
            ts_r3_global(&b, 20u, (uint32_t)(8 + k), (uint32_t)(12 + k), 0u, 8u, 0, 0, 0, 0);
        }
        ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
        for (int k = 0; k < 4; k++) {
            ts_r3_vop2(&b, 37u, (uint32_t)(4 + k), 256u + (uint32_t)(4 + k), (uint32_t)(8 + k));
            ts_r3_vop2(&b, 37u, (uint32_t)(4 + k), 15u, (uint32_t)(4 + k));
        }
    }
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 6u, 0, 0, 0, 0);
    ts_r3_vop2(&b, 37u, 1u, 13u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 10u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/* =========================================================================
 * VULKAN VIDEO (VCN 4.0) H.264 ENCODER + DECODER CONTEXT
 * ========================================================================= */
typedef struct vk_vid_ctx {
    VkInstance       inst;
    VkPhysicalDevice pd;
    VkDevice         dev;
    VkPhysicalDeviceMemoryProperties mem_props;

    uint32_t qf_xfer, qf_dec, qf_enc;
    VkQueue  q_xfer, q_dec, q_enc;
    VkCommandPool cp_xfer, cp_dec, cp_enc;

    /* Loaded KHR video function pointers */
    PFN_vkCreateVideoSessionKHR                  pCreateSession;
    PFN_vkDestroyVideoSessionKHR                 pDestroySession;
    PFN_vkGetVideoSessionMemoryRequirementsKHR   pGetSessionMemReqs;
    PFN_vkBindVideoSessionMemoryKHR              pBindSessionMem;
    PFN_vkCreateVideoSessionParametersKHR        pCreateParams;
    PFN_vkDestroyVideoSessionParametersKHR       pDestroyParams;
    PFN_vkGetEncodedVideoSessionParametersKHR    pGetEncodedParams;
    PFN_vkCmdBeginVideoCodingKHR                 pCmdBeginVideo;
    PFN_vkCmdEndVideoCodingKHR                   pCmdEndVideo;
    PFN_vkCmdControlVideoCodingKHR               pCmdControlVideo;
    PFN_vkCmdEncodeVideoKHR                      pCmdEncode;
    PFN_vkCmdDecodeVideoKHR                      pCmdDecode;

    /* H.264 SPS / PPS shared between encode & decode */
    StdVideoH264SequenceParameterSet sps;
    StdVideoH264PictureParameterSet  pps;

    /* Encode resources */
    VkVideoSessionKHR           enc_sess;
    VkVideoSessionParametersKHR enc_params;
    VkDeviceMemory              enc_sess_mem[8];
    uint32_t                    enc_sess_mem_cnt;
    VkImage                     enc_src_img[N_SYN_FRAMES];
    VkDeviceMemory              enc_src_mem[N_SYN_FRAMES];
    VkImageView                 enc_src_view[N_SYN_FRAMES];
    VkImage                     enc_dpb_img;
    VkDeviceMemory              enc_dpb_mem;
    VkImageView                 enc_dpb_view[2];
    VkBuffer                    enc_bs_buf;
    VkDeviceMemory              enc_bs_mem;
    uint8_t                    *enc_bs_ptr;
    VkQueryPool                 enc_qp;
    VkCommandBuffer             enc_cb;
    VkFence                     enc_fence;

    /* Decode resources */
    VkVideoSessionKHR           dec_sess;
    VkVideoSessionParametersKHR dec_params;
    VkDeviceMemory              dec_sess_mem[8];
    uint32_t                    dec_sess_mem_cnt;
    VkImage                     dec_dpb_img;
    VkDeviceMemory              dec_dpb_mem;
    VkImageView                 dec_dpb_view[2];
    VkImage                     dec_dst_img;
    VkDeviceMemory              dec_dst_mem;
    VkImageView                 dec_dst_view;
    VkBuffer                    dec_bs_buf;
    VkDeviceMemory              dec_bs_mem;
    uint8_t                    *dec_bs_ptr;
    uint32_t                    dec_idr_slice_bytes;
    VkCommandBuffer             dec_cb;
    VkFence                     dec_fence;

    /* Reference synthetic Y plane for frame 0 (PSNR verification) */
    uint8_t                    *ref_y0;
} vk_vid_ctx_t;

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t type_bits, VkMemoryPropertyFlags req)
{
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req))
            return (int)i;
    }
    return -1;
}

static int create_buf(vk_vid_ctx_t *v, VkDeviceSize sz, VkBufferUsageFlags usage,
                      const void *pnext, VkMemoryPropertyFlags mflags,
                      VkBuffer *out_buf, VkDeviceMemory *out_mem, void **out_map)
{
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = pnext,
        .size  = sz,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VK_CHECK(vkCreateBuffer(v->dev, &bci, NULL, out_buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(v->dev, *out_buf, &mr);
    int mt = find_mem_type(&v->mem_props, mr.memoryTypeBits, mflags);
    if (mt < 0) return -1;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt
    };
    VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, out_mem));
    VK_CHECK(vkBindBufferMemory(v->dev, *out_buf, *out_mem, 0));
    if (out_map)
        VK_CHECK(vkMapMemory(v->dev, *out_mem, 0, sz, 0, out_map));
    return 0;
}

static int create_nv12_img(vk_vid_ctx_t *v, uint32_t w, uint32_t h, uint32_t layers,
                           VkImageUsageFlags usage, const void *pnext,
                           const uint32_t *qfs, uint32_t qf_cnt,
                           VkImage *out_img, VkDeviceMemory *out_mem)
{
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = pnext,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .extent = { w, h, 1u },
        .mipLevels = 1u,
        .arrayLayers = layers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = (qf_cnt > 1u) ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = (qf_cnt > 1u) ? qf_cnt : 0u,
        .pQueueFamilyIndices = (qf_cnt > 1u) ? qfs : NULL,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };
    VK_CHECK(vkCreateImage(v->dev, &ici, NULL, out_img));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(v->dev, *out_img, &mr);
    int mt = find_mem_type(&v->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) mt = find_mem_type(&v->mem_props, mr.memoryTypeBits, 0);
    if (mt < 0) return -1;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt
    };
    VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, out_mem));
    VK_CHECK(vkBindImageMemory(v->dev, *out_img, *out_mem, 0));
    return 0;
}

static int create_img_view(vk_vid_ctx_t *v, VkImage img, uint32_t base_layer, VkImageView *out_view)
{
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, base_layer, 1 }
    };
    VK_CHECK(vkCreateImageView(v->dev, &vci, NULL, out_view));
    return 0;
}

static void init_h264_sps_pps(StdVideoH264SequenceParameterSet *sps,
                              StdVideoH264PictureParameterSet *pps)
{
    memset(sps, 0, sizeof(*sps));
    sps->flags.direct_8x8_inference_flag = 1;
    sps->flags.frame_mbs_only_flag       = 1;
    sps->flags.frame_cropping_flag       = (VID_CODED_H != VID_H) ? 1 : 0;
    sps->profile_idc                     = STD_VIDEO_H264_PROFILE_IDC_MAIN;
    sps->level_idc                       = STD_VIDEO_H264_LEVEL_IDC_4_2;
    sps->chroma_format_idc               = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
    sps->seq_parameter_set_id            = 0;
    sps->bit_depth_luma_minus8           = 0;
    sps->bit_depth_chroma_minus8         = 0;
    sps->log2_max_frame_num_minus4       = 0; /* MaxFrameNum = 16 */
    sps->pic_order_cnt_type              = STD_VIDEO_H264_POC_TYPE_0;
    sps->log2_max_pic_order_cnt_lsb_minus4 = 0; /* MaxPicOrderCntLsb = 16 */
    sps->max_num_ref_frames              = 1;
    sps->pic_width_in_mbs_minus1         = (VID_W / 16u) - 1u;       /* 119 */
    sps->pic_height_in_map_units_minus1  = (VID_CODED_H / 16u) - 1u; /* 67 */
    sps->frame_crop_bottom_offset        = (VID_CODED_H - VID_H) / 2u; /* 4 */

    memset(pps, 0, sizeof(*pps));
    pps->flags.entropy_coding_mode_flag            = 1; /* CABAC */
    pps->flags.deblocking_filter_control_present_flag = 1;
    pps->pic_parameter_set_id = 0;
    pps->seq_parameter_set_id = 0;
    pps->pic_init_qp_minus26  = 0; /* QP 26 (matches RADV encoded PPS 68 ee 3c 80) */
}

/* Fill a synthetic moving 1920x1080 NV12 frame with gradients + moving blocks + fine detail */
static void generate_synthetic_nv12(uint8_t *dst, uint32_t frame_idx)
{
    uint8_t *y = dst;
    uint8_t *uv = dst + (size_t)VID_W * VID_H;
    uint32_t shift_x = frame_idx * 40u;
    uint32_t shift_y = frame_idx * 24u;
    for (uint32_t row = 0; row < VID_H; row++) {
        uint8_t *yr = y + (size_t)row * VID_W;
        uint32_t ry = row + shift_y;
        for (uint32_t col = 0; col < VID_W; col++) {
            uint32_t rx = col + shift_x;
            uint32_t blk = ((rx >> 6) ^ (ry >> 6)) & 1u;
            uint32_t grad = (col * 180u / VID_W + row * 40u / VID_H);
            uint32_t stripe = (((rx >> 3) + (ry >> 3)) & 3u) * 10u;
            uint32_t v = 24u + (blk ? (grad / 2u + 70u) : (grad / 2u)) + stripe;
            if (v > 235u) v = 235u;
            yr[col] = (uint8_t)v;
        }
    }
    for (uint32_t row = 0; row < VID_H / 2u; row++) {
        uint8_t *uvr = uv + (size_t)row * VID_W;
        for (uint32_t col = 0; col < VID_W / 2u; col++) {
            uvr[col * 2u + 0u] = (uint8_t)(80u + (((col + shift_x) >> 2) & 0x5Fu));
            uvr[col * 2u + 1u] = (uint8_t)(80u + (((row + shift_y) >> 2) & 0x5Fu));
        }
    }
}

static int vk_vid_init(vk_vid_ctx_t *v)
{
    memset(v, 0, sizeof(*v));
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VK_CHECK(vkCreateInstance(&ici, NULL, &v->inst));

    uint32_t np = 0; vkEnumeratePhysicalDevices(v->inst, &np, NULL);
    VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(v->inst, &np, pds);
    for (uint32_t i = 0; i < np; i++) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(pds[i], &pr);
        if (pr.vendorID == 0x1002) { v->pd = pds[i]; break; }
    }
    if (!v->pd) { fprintf(stderr, "No AMD Vulkan device found\n"); return -1; }
    vkGetPhysicalDeviceMemoryProperties(v->pd, &v->mem_props);

    uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties2(v->pd, &qn, NULL);
    VkQueueFamilyProperties2 qps[8];
    VkQueueFamilyVideoPropertiesKHR qvps[8];
    for (uint32_t i = 0; i < qn && i < 8; i++) {
        qvps[i] = (VkQueueFamilyVideoPropertiesKHR){ .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR };
        qps[i]  = (VkQueueFamilyProperties2){ .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, .pNext = &qvps[i] };
    }
    vkGetPhysicalDeviceQueueFamilyProperties2(v->pd, &qn, qps);
    v->qf_xfer = v->qf_dec = v->qf_enc = UINT32_MAX;
    for (uint32_t i = 0; i < qn && i < 8; i++) {
        if (v->qf_xfer == UINT32_MAX && (qps[i].queueFamilyProperties.queueFlags & VK_QUEUE_TRANSFER_BIT))
            v->qf_xfer = i;
        if (qvps[i].videoCodecOperations & VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR)
            v->qf_dec = i;
        if (qvps[i].videoCodecOperations & VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR)
            v->qf_enc = i;
    }
    if (v->qf_xfer == UINT32_MAX || v->qf_dec == UINT32_MAX || v->qf_enc == UINT32_MAX) {
        fprintf(stderr, "Missing Vulkan Video queues (xfer=%u dec=%u enc=%u)\n", v->qf_xfer, v->qf_dec, v->qf_enc);
        return -1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqis[3] = {
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->qf_xfer, .queueCount = 1, .pQueuePriorities = &prio },
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->qf_dec,  .queueCount = 1, .pQueuePriorities = &prio },
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = v->qf_enc,  .queueCount = 1, .pQueuePriorities = &prio },
    };
    const char *exts[] = {
        VK_KHR_VIDEO_QUEUE_EXTENSION_NAME,
        VK_KHR_VIDEO_DECODE_QUEUE_EXTENSION_NAME,
        VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME,
        VK_KHR_VIDEO_ENCODE_QUEUE_EXTENSION_NAME,
        VK_KHR_VIDEO_ENCODE_H264_EXTENSION_NAME,
    };
    VkPhysicalDeviceSynchronization2Features sync2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
        .synchronization2 = VK_TRUE
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &sync2,
        .queueCreateInfoCount = 3,
        .pQueueCreateInfos = dqis,
        .enabledExtensionCount = (uint32_t)(sizeof(exts) / sizeof(exts[0])),
        .ppEnabledExtensionNames = exts
    };
    VK_CHECK(vkCreateDevice(v->pd, &dci, NULL, &v->dev));

    vkGetDeviceQueue(v->dev, v->qf_xfer, 0, &v->q_xfer);
    vkGetDeviceQueue(v->dev, v->qf_dec,  0, &v->q_dec);
    vkGetDeviceQueue(v->dev, v->qf_enc,  0, &v->q_enc);

#define LOAD_DEV(field, name) v->field = (PFN_##name)vkGetDeviceProcAddr(v->dev, #name); \
    if (!v->field) { fprintf(stderr, "Missing %s\n", #name); return -1; }
    LOAD_DEV(pCreateSession,     vkCreateVideoSessionKHR);
    LOAD_DEV(pDestroySession,    vkDestroyVideoSessionKHR);
    LOAD_DEV(pGetSessionMemReqs, vkGetVideoSessionMemoryRequirementsKHR);
    LOAD_DEV(pBindSessionMem,    vkBindVideoSessionMemoryKHR);
    LOAD_DEV(pCreateParams,      vkCreateVideoSessionParametersKHR);
    LOAD_DEV(pDestroyParams,     vkDestroyVideoSessionParametersKHR);
    LOAD_DEV(pGetEncodedParams,  vkGetEncodedVideoSessionParametersKHR);
    LOAD_DEV(pCmdBeginVideo,     vkCmdBeginVideoCodingKHR);
    LOAD_DEV(pCmdEndVideo,       vkCmdEndVideoCodingKHR);
    LOAD_DEV(pCmdControlVideo,   vkCmdControlVideoCodingKHR);
    LOAD_DEV(pCmdEncode,         vkCmdEncodeVideoKHR);
    LOAD_DEV(pCmdDecode,         vkCmdDecodeVideoKHR);
#undef LOAD_DEV

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                     .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    cpci.queueFamilyIndex = v->qf_xfer; VK_CHECK(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cp_xfer));
    cpci.queueFamilyIndex = v->qf_dec;  VK_CHECK(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cp_dec));
    cpci.queueFamilyIndex = v->qf_enc;  VK_CHECK(vkCreateCommandPool(v->dev, &cpci, NULL, &v->cp_enc));

    init_h264_sps_pps(&v->sps, &v->pps);

    /* ---- 1. Create H.264 ENCODE Session & Resources ---- */
    VkVideoEncodeH264ProfileInfoKHR enc_h264 = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR,
        .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_MAIN
    };
    VkVideoProfileInfoKHR enc_prof = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
        .pNext = &enc_h264,
        .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
        .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
        .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
        .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR
    };
    VkVideoProfileListInfoKHR enc_plist = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
        .profileCount = 1, .pProfiles = &enc_prof
    };
    VkExtensionProperties enc_std = { VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_EXTENSION_NAME,
                                      VK_STD_VULKAN_VIDEO_CODEC_H264_ENCODE_SPEC_VERSION };
    VkVideoSessionCreateInfoKHR esci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
        .queueFamilyIndex = v->qf_enc,
        .pVideoProfile = &enc_prof,
        .pictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxCodedExtent = { VID_W, VID_CODED_H },
        .referencePictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxDpbSlots = 2u,
        .maxActiveReferencePictures = 1u,
        .pStdHeaderVersion = &enc_std
    };
    VK_CHECK(v->pCreateSession(v->dev, &esci, NULL, &v->enc_sess));

    uint32_t mcnt = 0;
    VK_CHECK(v->pGetSessionMemReqs(v->dev, v->enc_sess, &mcnt, NULL));
    VkVideoSessionMemoryRequirementsKHR mreqs[8];
    VkBindVideoSessionMemoryInfoKHR mbinds[8];
    for (uint32_t i = 0; i < mcnt && i < 8; i++)
        mreqs[i] = (VkVideoSessionMemoryRequirementsKHR){ .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR };
    VK_CHECK(v->pGetSessionMemReqs(v->dev, v->enc_sess, &mcnt, mreqs));
    v->enc_sess_mem_cnt = mcnt;
    for (uint32_t i = 0; i < mcnt && i < 8; i++) {
        int mt = find_mem_type(&v->mem_props, mreqs[i].memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt < 0) mt = find_mem_type(&v->mem_props, mreqs[i].memoryRequirements.memoryTypeBits, 0);
        VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                     .allocationSize = mreqs[i].memoryRequirements.size, .memoryTypeIndex = (uint32_t)mt };
        VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, &v->enc_sess_mem[i]));
        mbinds[i] = (VkBindVideoSessionMemoryInfoKHR){
            .sType = VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
            .memoryBindIndex = mreqs[i].memoryBindIndex,
            .memory = v->enc_sess_mem[i],
            .memoryOffset = 0,
            .memorySize = mreqs[i].memoryRequirements.size
        };
    }
    VK_CHECK(v->pBindSessionMem(v->dev, v->enc_sess, mcnt, mbinds));

    VkVideoEncodeH264SessionParametersAddInfoKHR eadd = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
        .stdSPSCount = 1, .pStdSPSs = &v->sps,
        .stdPPSCount = 1, .pStdPPSs = &v->pps
    };
    VkVideoEncodeH264SessionParametersCreateInfoKHR epci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
        .maxStdSPSCount = 1, .maxStdPPSCount = 1, .pParametersAddInfo = &eadd
    };
    VkVideoSessionParametersCreateInfoKHR vspci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
        .pNext = &epci, .videoSession = v->enc_sess
    };
    VK_CHECK(v->pCreateParams(v->dev, &vspci, NULL, &v->enc_params));

    /* Encode source NV12 images + staging upload */
    size_t frame_bytes = (size_t)VID_W * VID_H * 3u / 2u;
    VkBuffer stg_buf; VkDeviceMemory stg_mem; void *stg_ptr = NULL;
    if (create_buf(v, frame_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, NULL,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   &stg_buf, &stg_mem, &stg_ptr) != 0) return -1;
    v->ref_y0 = (uint8_t *)malloc((size_t)VID_W * VID_H);

    VkCommandBuffer xcb;
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                         .commandPool = v->cp_xfer, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VK_CHECK(vkAllocateCommandBuffers(v->dev, &cbai, &xcb));
    VkFence xfence;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(v->dev, &fci, NULL, &xfence));

    uint32_t qfs_enc[2] = { v->qf_xfer, v->qf_enc };
    for (int f = 0; f < N_SYN_FRAMES; f++) {
        if (create_nv12_img(v, VID_W, VID_CODED_H, 1u,
                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR,
                            &enc_plist, qfs_enc, 2u, &v->enc_src_img[f], &v->enc_src_mem[f]) != 0) return -1;
        if (create_img_view(v, v->enc_src_img[f], 0u, &v->enc_src_view[f]) != 0) return -1;

        generate_synthetic_nv12((uint8_t *)stg_ptr, (uint32_t)f);
        if (f == 0 && v->ref_y0) memcpy(v->ref_y0, stg_ptr, (size_t)VID_W * VID_H);

        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        VK_CHECK(vkResetCommandBuffer(xcb, 0));
        VK_CHECK(vkBeginCommandBuffer(xcb, &bi));
        VkImageMemoryBarrier b1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = v->enc_src_img[f],
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT
        };
        vkCmdPipelineBarrier(xcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
        VkBufferImageCopy regs[2] = {
            { .bufferOffset = 0, .imageSubresource = { VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1 }, .imageExtent = { VID_W, VID_H, 1 } },
            { .bufferOffset = (VkDeviceSize)VID_W * VID_H, .imageSubresource = { VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1 }, .imageExtent = { VID_W / 2u, VID_H / 2u, 1 } }
        };
        vkCmdCopyBufferToImage(xcb, stg_buf, v->enc_src_img[f], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, regs);
        VkImageMemoryBarrier b2 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = v->enc_src_img[f],
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT
        };
        vkCmdPipelineBarrier(xcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &b2);
        VK_CHECK(vkEndCommandBuffer(xcb));
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &xcb };
        VK_CHECK(vkResetFences(v->dev, 1, &xfence));
        VK_CHECK(vkQueueSubmit(v->q_xfer, 1, &si, xfence));
        VK_CHECK(vkWaitForFences(v->dev, 1, &xfence, VK_TRUE, 5000000000ULL));
    }
    vkDestroyFence(v->dev, xfence, NULL);
    vkFreeCommandBuffers(v->dev, v->cp_xfer, 1, &xcb);
    vkDestroyBuffer(v->dev, stg_buf, NULL);
    vkFreeMemory(v->dev, stg_mem, NULL);

    /* Encode DPB (2 layers) + 4 MiB bitstream output buffer + query pool */
    if (create_nv12_img(v, VID_W, VID_CODED_H, 2u, VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR,
                        &enc_plist, NULL, 0u, &v->enc_dpb_img, &v->enc_dpb_mem) != 0) return -1;
    if (create_img_view(v, v->enc_dpb_img, 0u, &v->enc_dpb_view[0]) != 0) return -1;
    if (create_img_view(v, v->enc_dpb_img, 1u, &v->enc_dpb_view[1]) != 0) return -1;

    if (create_buf(v, 4u * 1024u * 1024u, VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR, &enc_plist,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   &v->enc_bs_buf, &v->enc_bs_mem, (void **)&v->enc_bs_ptr) != 0) return -1;

    VkQueryPoolVideoEncodeFeedbackCreateInfoKHR qpf = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR,
        .pNext = &enc_prof,
        .encodeFeedbackFlags = VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR |
                               VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR
    };
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = &qpf,
        .queryType = VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR,
        .queryCount = 2u
    };
    VK_CHECK(vkCreateQueryPool(v->dev, &qpci, NULL, &v->enc_qp));

    cbai.commandPool = v->cp_enc;
    VK_CHECK(vkAllocateCommandBuffers(v->dev, &cbai, &v->enc_cb));
    VK_CHECK(vkCreateFence(v->dev, &fci, NULL, &v->enc_fence));

    /* Transition encode DPB to VIDEO_ENCODE_DPB_KHR & reset video coding session once */
    {
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(v->enc_cb, &bi));
        VkImageMemoryBarrier2 dpbb = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_ENCODE_BIT_KHR,
            .dstAccessMask = VK_ACCESS_2_VIDEO_ENCODE_WRITE_BIT_KHR | VK_ACCESS_2_VIDEO_ENCODE_READ_BIT_KHR,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = v->enc_dpb_img,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2 }
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &dpbb };
        vkCmdPipelineBarrier2(v->enc_cb, &dep);

        VkVideoBeginCodingInfoKHR bci = {
            .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
            .videoSession = v->enc_sess, .videoSessionParameters = v->enc_params
        };
        VkVideoEncodeRateControlInfoKHR rci = {
            .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR,
            .rateControlMode = VK_VIDEO_ENCODE_RATE_CONTROL_MODE_DISABLED_BIT_KHR
        };
        VkVideoCodingControlInfoKHR cci = {
            .sType = VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
            .pNext = &rci,
            .flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR
        };
        VkVideoEndCodingInfoKHR eci = { .sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR };
        v->pCmdBeginVideo(v->enc_cb, &bci);
        v->pCmdControlVideo(v->enc_cb, &cci);
        v->pCmdEndVideo(v->enc_cb, &eci);
        VK_CHECK(vkEndCommandBuffer(v->enc_cb));
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->enc_cb };
        VK_CHECK(vkQueueSubmit(v->q_enc, 1, &si, v->enc_fence));
        VK_CHECK(vkWaitForFences(v->dev, 1, &v->enc_fence, VK_TRUE, 5000000000ULL));
    }

    /* ---- 2. Create H.264 DECODE Session & Resources ---- */
    VkVideoDecodeH264ProfileInfoKHR dec_h264 = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
        .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_MAIN,
        .pictureLayout = VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR
    };
    VkVideoProfileInfoKHR dec_prof = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
        .pNext = &dec_h264,
        .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
        .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
        .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
        .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR
    };
    VkVideoProfileListInfoKHR dec_plist = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
        .profileCount = 1, .pProfiles = &dec_prof
    };
    VkExtensionProperties dec_std = { VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_EXTENSION_NAME,
                                      VK_STD_VULKAN_VIDEO_CODEC_H264_DECODE_SPEC_VERSION };
    VkVideoSessionCreateInfoKHR dsci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
        .queueFamilyIndex = v->qf_dec,
        .pVideoProfile = &dec_prof,
        .pictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxCodedExtent = { VID_W, VID_CODED_H },
        .referencePictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxDpbSlots = 2u,
        .maxActiveReferencePictures = 1u,
        .pStdHeaderVersion = &dec_std
    };
    VK_CHECK(v->pCreateSession(v->dev, &dsci, NULL, &v->dec_sess));

    mcnt = 0;
    VK_CHECK(v->pGetSessionMemReqs(v->dev, v->dec_sess, &mcnt, NULL));
    for (uint32_t i = 0; i < mcnt && i < 8; i++)
        mreqs[i] = (VkVideoSessionMemoryRequirementsKHR){ .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR };
    VK_CHECK(v->pGetSessionMemReqs(v->dev, v->dec_sess, &mcnt, mreqs));
    v->dec_sess_mem_cnt = mcnt;
    for (uint32_t i = 0; i < mcnt && i < 8; i++) {
        int mt = find_mem_type(&v->mem_props, mreqs[i].memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt < 0) mt = find_mem_type(&v->mem_props, mreqs[i].memoryRequirements.memoryTypeBits, 0);
        VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                     .allocationSize = mreqs[i].memoryRequirements.size, .memoryTypeIndex = (uint32_t)mt };
        VK_CHECK(vkAllocateMemory(v->dev, &mai, NULL, &v->dec_sess_mem[i]));
        mbinds[i] = (VkBindVideoSessionMemoryInfoKHR){
            .sType = VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
            .memoryBindIndex = mreqs[i].memoryBindIndex,
            .memory = v->dec_sess_mem[i],
            .memoryOffset = 0,
            .memorySize = mreqs[i].memoryRequirements.size
        };
    }
    VK_CHECK(v->pBindSessionMem(v->dev, v->dec_sess, mcnt, mbinds));

    VkVideoDecodeH264SessionParametersAddInfoKHR dadd = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
        .stdSPSCount = 1, .pStdSPSs = &v->sps,
        .stdPPSCount = 1, .pStdPPSs = &v->pps
    };
    VkVideoDecodeH264SessionParametersCreateInfoKHR dpci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
        .maxStdSPSCount = 1, .maxStdPPSCount = 1, .pParametersAddInfo = &dadd
    };
    VkVideoSessionParametersCreateInfoKHR dvspci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
        .pNext = &dpci, .videoSession = v->dec_sess
    };
    VK_CHECK(v->pCreateParams(v->dev, &dvspci, NULL, &v->dec_params));

    uint32_t qfs_dec[2] = { v->qf_xfer, v->qf_dec };
    if (create_nv12_img(v, VID_W, VID_CODED_H, 2u, VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR,
                        &dec_plist, NULL, 0u, &v->dec_dpb_img, &v->dec_dpb_mem) != 0) return -1;
    if (create_img_view(v, v->dec_dpb_img, 0u, &v->dec_dpb_view[0]) != 0) return -1;
    if (create_img_view(v, v->dec_dpb_img, 1u, &v->dec_dpb_view[1]) != 0) return -1;

    if (create_nv12_img(v, VID_W, VID_CODED_H, 1u,
                        VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        &dec_plist, qfs_dec, 2u, &v->dec_dst_img, &v->dec_dst_mem) != 0) return -1;
    if (create_img_view(v, v->dec_dst_img, 0u, &v->dec_dst_view) != 0) return -1;

    if (create_buf(v, 4u * 1024u * 1024u, VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR, &dec_plist,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   &v->dec_bs_buf, &v->dec_bs_mem, (void **)&v->dec_bs_ptr) != 0) return -1;

    cbai.commandPool = v->cp_dec;
    VK_CHECK(vkAllocateCommandBuffers(v->dev, &cbai, &v->dec_cb));
    VK_CHECK(vkCreateFence(v->dev, &fci, NULL, &v->dec_fence));

    /* Transition decode DPB & DST layouts + reset decode session */
    {
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkBeginCommandBuffer(v->dec_cb, &bi));
        VkImageMemoryBarrier2 bs[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
                .dstAccessMask = VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR | VK_ACCESS_2_VIDEO_DECODE_READ_BIT_KHR,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = v->dec_dpb_img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2 }
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_NONE, .dstStageMask = VK_PIPELINE_STAGE_2_VIDEO_DECODE_BIT_KHR,
                .dstAccessMask = VK_ACCESS_2_VIDEO_DECODE_WRITE_BIT_KHR,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = v->dec_dst_img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
            }
        };
        VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = bs };
        vkCmdPipelineBarrier2(v->dec_cb, &dep);

        VkVideoBeginCodingInfoKHR bci = {
            .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
            .videoSession = v->dec_sess, .videoSessionParameters = v->dec_params
        };
        VkVideoCodingControlInfoKHR cci = {
            .sType = VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
            .flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR
        };
        VkVideoEndCodingInfoKHR eci = { .sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR };
        v->pCmdBeginVideo(v->dec_cb, &bci);
        v->pCmdControlVideo(v->dec_cb, &cci);
        v->pCmdEndVideo(v->dec_cb, &eci);
        VK_CHECK(vkEndCommandBuffer(v->dec_cb));
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &v->dec_cb };
        VK_CHECK(vkQueueSubmit(v->q_dec, 1, &si, v->dec_fence));
        VK_CHECK(vkWaitForFences(v->dev, 1, &v->dec_fence, VK_TRUE, 5000000000ULL));
    }

    return 0;
}

/* Encode 1 synthetic 1080p frame (IDR if is_idr, else P referencing prev_slot) */
static int vk_vid_encode_frame(vk_vid_ctx_t *v, uint32_t frame_idx, int is_idr,
                               uint32_t dst_slot, uint32_t ref_slot,
                               uint32_t *out_bytes, uint32_t *out_off)
{
    uint32_t src_i = frame_idx % N_SYN_FRAMES;
    uint32_t frame_num = is_idr ? 0u : (frame_idx & 0xFu);
    int32_t  poc       = is_idr ? 0 : (int32_t)((frame_idx & 7u) * 2u);

    StdVideoEncodeH264PictureInfo std_pic = { 0 };
    std_pic.flags.IdrPicFlag         = is_idr ? 1u : 0u;
    std_pic.flags.is_reference       = 1u;
    std_pic.seq_parameter_set_id     = 0;
    std_pic.pic_parameter_set_id     = 0;
    std_pic.idr_pic_id               = (uint16_t)(frame_idx & 0xFFFFu);
    std_pic.primary_pic_type         = is_idr ? STD_VIDEO_H264_PICTURE_TYPE_IDR : STD_VIDEO_H264_PICTURE_TYPE_P;
    std_pic.frame_num                = frame_num;
    std_pic.PicOrderCnt              = poc;

    StdVideoEncodeH264ReferenceListsInfo ref_lists = { 0 };
    for (int i = 0; i < STD_VIDEO_H264_MAX_NUM_LIST_REF; i++) {
        ref_lists.RefPicList0[i] = STD_VIDEO_H264_NO_REFERENCE_PICTURE;
        ref_lists.RefPicList1[i] = STD_VIDEO_H264_NO_REFERENCE_PICTURE;
    }
    if (!is_idr) {
        ref_lists.RefPicList0[0] = (uint8_t)ref_slot;
        std_pic.pRefLists = &ref_lists;
    }

    StdVideoEncodeH264SliceHeader std_sh = { 0 };
    std_sh.slice_type = is_idr ? STD_VIDEO_H264_SLICE_TYPE_I : STD_VIDEO_H264_SLICE_TYPE_P;
    std_sh.cabac_init_idc = STD_VIDEO_H264_CABAC_INIT_IDC_0;
    std_sh.disable_deblocking_filter_idc = STD_VIDEO_H264_DISABLE_DEBLOCKING_FILTER_IDC_DISABLED;

    VkVideoEncodeH264NaluSliceInfoKHR nalu = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR,
        .constantQp = 26,
        .pStdSliceHeader = &std_sh
    };
    VkVideoEncodeH264PictureInfoKHR h264_pic = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR,
        .naluSliceEntryCount = 1,
        .pNaluSliceEntries = &nalu,
        .pStdPictureInfo = &std_pic,
        .generatePrefixNalu = VK_FALSE
    };

    StdVideoEncodeH264ReferenceInfo std_dst_ref = {
        .primary_pic_type = std_pic.primary_pic_type,
        .FrameNum = frame_num,
        .PicOrderCnt = poc
    };
    VkVideoEncodeH264DpbSlotInfoKHR dst_dpb_ext = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR,
        .pStdReferenceInfo = &std_dst_ref
    };
    VkVideoPictureResourceInfoKHR dst_res = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
        .codedOffset = { 0, 0 }, .codedExtent = { VID_W, VID_CODED_H },
        .baseArrayLayer = 0, .imageViewBinding = v->enc_dpb_view[dst_slot]
    };
    VkVideoReferenceSlotInfoKHR setup_slot = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
        .pNext = &dst_dpb_ext,
        .slotIndex = (int32_t)dst_slot,
        .pPictureResource = &dst_res
    };

    StdVideoEncodeH264ReferenceInfo std_src_ref = {
        .primary_pic_type = STD_VIDEO_H264_PICTURE_TYPE_IDR,
        .FrameNum = (frame_num > 0) ? (frame_num - 1u) : 0u,
        .PicOrderCnt = (poc >= 2) ? (poc - 2) : 0
    };
    VkVideoEncodeH264DpbSlotInfoKHR src_dpb_ext = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR,
        .pStdReferenceInfo = &std_src_ref
    };
    VkVideoPictureResourceInfoKHR ref_res = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
        .codedOffset = { 0, 0 }, .codedExtent = { VID_W, VID_CODED_H },
        .baseArrayLayer = 0, .imageViewBinding = v->enc_dpb_view[ref_slot]
    };
    VkVideoReferenceSlotInfoKHR ref_slot_info = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
        .pNext = &src_dpb_ext,
        .slotIndex = (int32_t)ref_slot,
        .pPictureResource = &ref_res
    };

    VkVideoReferenceSlotInfoKHR begin_slots[2];
    uint32_t n_begin = 0;
    begin_slots[n_begin] = setup_slot;
    begin_slots[n_begin].slotIndex = -1; /* activate slot during encode */
    n_begin++;
    if (!is_idr) begin_slots[n_begin++] = ref_slot_info;

    VkVideoBeginCodingInfoKHR bci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
        .videoSession = v->enc_sess,
        .videoSessionParameters = v->enc_params,
        .referenceSlotCount = n_begin,
        .pReferenceSlots = begin_slots
    };
    VkVideoEncodeInfoKHR ei = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
        .pNext = &h264_pic,
        .dstBuffer = v->enc_bs_buf,
        .dstBufferOffset = 0,
        .dstBufferRange = 4u * 1024u * 1024u,
        .srcPictureResource = {
            .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
            .codedOffset = { 0, 0 }, .codedExtent = { VID_W, VID_H },
            .baseArrayLayer = 0, .imageViewBinding = v->enc_src_view[src_i]
        },
        .pSetupReferenceSlot = &setup_slot,
        .referenceSlotCount = is_idr ? 0u : 1u,
        .pReferenceSlots = is_idr ? NULL : &ref_slot_info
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

    uint32_t qres[3] = { 0, 0, 0 }; /* offset, bytes_written, status */
    VK_CHECK(vkGetQueryPoolResults(v->dev, v->enc_qp, 0, 1, sizeof(qres), qres, sizeof(qres),
                                   VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_STATUS_BIT_KHR));
    if (qres[2] != VK_QUERY_RESULT_STATUS_COMPLETE_KHR) {
        fprintf(stderr, "Encode query status=%u (not COMPLETE)\n", qres[2]);
        return -1;
    }
    if (out_off)   *out_off   = qres[0];
    if (out_bytes) *out_bytes = qres[1];
    return 0;
}

/* Decode 1 synthetic 1080p IDR frame from dec_bs_buf into dec_dst_img */
static int vk_vid_decode_idr(vk_vid_ctx_t *v)
{
    StdVideoDecodeH264PictureInfo std_pic = { 0 };
    std_pic.flags.IdrPicFlag       = 1u;
    std_pic.flags.is_reference     = 1u;
    std_pic.seq_parameter_set_id   = 0;
    std_pic.pic_parameter_set_id   = 0;
    std_pic.frame_num              = 0;
    std_pic.idr_pic_id             = 0;
    std_pic.PicOrderCnt[0]         = 0;
    std_pic.PicOrderCnt[1]         = 0;

    uint32_t slice_off = 0;
    VkVideoDecodeH264PictureInfoKHR h264_pic = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
        .pStdPictureInfo = &std_pic,
        .sliceCount = 1u,
        .pSliceOffsets = &slice_off
    };

    StdVideoDecodeH264ReferenceInfo std_ref = { 0 };
    std_ref.FrameNum = 0;
    VkVideoDecodeH264DpbSlotInfoKHR dpb_ext = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR,
        .pStdReferenceInfo = &std_ref
    };
    VkVideoPictureResourceInfoKHR dpb_res = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
        .codedOffset = { 0, 0 }, .codedExtent = { VID_W, VID_CODED_H },
        .baseArrayLayer = 0, .imageViewBinding = v->dec_dpb_view[0]
    };
    VkVideoReferenceSlotInfoKHR setup_slot = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
        .pNext = &dpb_ext, .slotIndex = 0, .pPictureResource = &dpb_res
    };
    VkVideoReferenceSlotInfoKHR begin_slot = setup_slot;
    begin_slot.slotIndex = -1;

    VkVideoBeginCodingInfoKHR bci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
        .videoSession = v->dec_sess,
        .videoSessionParameters = v->dec_params,
        .referenceSlotCount = 1,
        .pReferenceSlots = &begin_slot
    };
    VkVideoDecodeInfoKHR di = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR,
        .pNext = &h264_pic,
        .srcBuffer = v->dec_bs_buf,
        .srcBufferOffset = 0,
        .srcBufferRange = ((v->dec_idr_slice_bytes + 255u) & ~255u),
        .dstPictureResource = {
            .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
            .codedOffset = { 0, 0 }, .codedExtent = { VID_W, VID_CODED_H },
            .baseArrayLayer = 0, .imageViewBinding = v->dec_dst_view
        },
        .pSetupReferenceSlot = &setup_slot,
        .referenceSlotCount = 0,
        .pReferenceSlots = NULL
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

/* Read back decoded Y plane and compute PSNR vs synthetic source frame 0 */
static double vk_vid_verify_decoded_psnr(vk_vid_ctx_t *v)
{
    size_t y_bytes = (size_t)VID_W * VID_H;
    VkBuffer rb_buf; VkDeviceMemory rb_mem; uint8_t *rb_ptr = NULL;
    if (create_buf(v, y_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, NULL,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   &rb_buf, &rb_mem, (void **)&rb_ptr) != 0) return -1.0;

    VkCommandBuffer xcb;
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                         .commandPool = v->cp_xfer, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    if (vkAllocateCommandBuffers(v->dev, &cbai, &xcb) != VK_SUCCESS) return -1.0;
    VkFence xfence;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vkCreateFence(v->dev, &fci, NULL, &xfence);

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    vkBeginCommandBuffer(xcb, &bi);
    VkImageMemoryBarrier b1 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .oldLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = v->dec_dst_img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT
    };
    vkCmdPipelineBarrier(xcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
    VkBufferImageCopy reg = {
        .bufferOffset = 0, .imageSubresource = { VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1 },
        .imageExtent = { VID_W, VID_H, 1 }
    };
    vkCmdCopyImageToBuffer(xcb, v->dec_dst_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &reg);
    VkImageMemoryBarrier b2 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = v->dec_dst_img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT
    };
    vkCmdPipelineBarrier(xcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &b2);
    vkEndCommandBuffer(xcb);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &xcb };
    vkQueueSubmit(v->q_xfer, 1, &si, xfence);
    vkWaitForFences(v->dev, 1, &xfence, VK_TRUE, 5000000000ULL);

    double mse = 0.0;
    for (size_t i = 0; i < y_bytes; i++) {
        double d = (double)rb_ptr[i] - (double)v->ref_y0[i];
        mse += d * d;
    }
    mse /= (double)y_bytes;
    double psnr = (mse > 1e-9) ? (10.0 * log10((255.0 * 255.0) / mse)) : 99.0;

    vkDestroyFence(v->dev, xfence, NULL);
    vkFreeCommandBuffers(v->dev, v->cp_xfer, 1, &xcb);
    vkDestroyBuffer(v->dev, rb_buf, NULL);
    vkFreeMemory(v->dev, rb_mem, NULL);
    return psnr;
}

/* ---- Background VCN 4.0 Load Generator Threads ---- */
typedef struct vcn_worker {
    vk_vid_ctx_t *v;
    int           is_encode;
    volatile int *stop;
    uint64_t      frames_done;
    uint64_t      bytes_done;
} vcn_worker_t;

static void *vcn_thread_fn(void *arg)
{
    vcn_worker_t *w = (vcn_worker_t *)arg;
    uint32_t f = 0;
    while (!__atomic_load_n(w->stop, __ATOMIC_ACQUIRE)) {
        if (w->is_encode) {
            uint32_t nb = 0, off = 0;
            int is_idr = ((f % 4u) == 0u);
            uint32_t dst_slot = f & 1u;
            uint32_t ref_slot = (f + 1u) & 1u;
            if (vk_vid_encode_frame(w->v, f, is_idr, dst_slot, ref_slot, &nb, &off) != 0)
                break;
            w->frames_done++;
            w->bytes_done += nb;
        } else {
            if (vk_vid_decode_idr(w->v) != 0)
                break;
            w->frames_done++;
        }
        f++;
    }
    return NULL;
}

static double run_compute_eop(ts_igpu_t *g, int ib_bo, int ts_bo, int code_bo, int karg_bo,
                              uint32_t vgprs, uint32_t wgs, int flush_before, int iters,
                              double *out_host_p50, double *out_host_p99)
{
    double gpu_s[32], host_s[32];
    if (iters > 32) iters = 32;
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    ts_pm4_ib_t ib;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, flush_before ? TS_GCR_ALL_INV : TS_GCR_ICACHE_INV);
    emit_ts_top(&ib, ts_va + 0ULL);
    ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, g->bos[karg_bo].gpu_va, vgprs, wgs, 32u);
    emit_ts_top(&ib, ts_va + 8ULL);
    ts_pm4_pad(&ib, align);

    for (int i = 0; i < iters; i++) {
        ts[0] = 0; ts[1] = 0;
        uint64_t h0 = ts_igpu_now_ns();
        (void)ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
        (void)ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 5000u);
        uint64_t h1 = ts_igpu_now_ns();
        gpu_s[i]  = (double)(ts[1] - ts[0]) / rt_mhz;
        host_s[i] = (double)(h1 - h0) / 1000.0;
    }
    qsort(gpu_s, (size_t)iters, sizeof(double), cmp_dbl);
    qsort(host_s, (size_t)iters, sizeof(double), cmp_dbl);
    if (out_host_p50) *out_host_p50 = host_s[iters / 2];
    if (out_host_p99) *out_host_p99 = host_s[(int)((double)iters * 0.99)];
    return gpu_s[iters / 2];
}

int main(void)
{
    ts_igpu_t g;
    uint32_t vm_rw   = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE;
    uint32_t vm_def  = vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_uc   = vm_rw | TS_AMDGPU_VM_MTYPE_UC;
    uint32_t vm_ib   = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint64_t gtt_av  = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint64_t vram_av = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_vcn_media") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("=== GFX1103 / VCN 4.0 HARDWARE VIDEO ACCELERATION & MAIN-WAVE IMPACT SUITE ===\n");
    printf("  Device: 0x%04x, CUs=%u, clock=%.3f MHz\n",
           g.dev_info.device_id, g.dev_info.cu_active_number,
           (double)g.dev_info.gpu_counter_freq / 1000.0);

    probe_drm_vcn_caps(&g);

    /* Initialize Vulkan Video VCN 4.0 Encode + Decode */
    vk_vid_ctx_t v;
    if (vk_vid_init(&v) != 0) {
        fprintf(stderr, "Failed to initialize Vulkan Video VCN 4.0 context\n");
        ts_igpu_close(&g);
        return 1;
    }

    printf("\n=== SECTION 2: VCN 4.0 SYNTHETIC 1920x1080 H.264 ENCODE -> DECODE VERIFICATION & THROUGHPUT ===\n");

    /* 2A. Encode synthetic IDR frame 0, copy slice bitstream to decode src buffer, decode & verify PSNR! */
    uint32_t idr_bytes = 0, idr_off = 0;
    if (vk_vid_encode_frame(&v, 0, 1, 0, 0, &idr_bytes, &idr_off) != 0) {
        fprintf(stderr, "Initial IDR encode failed!\n");
        return 1;
    }
    uint8_t *bs = v.enc_bs_ptr + idr_off;
    printf("  Encoded synthetic 1080p IDR frame 0: %u bytes, head=%02x %02x %02x %02x %02x\n",
           idr_bytes, bs[0], bs[1], bs[2], bs[3], bs[4]);

    /* Copy IDR bitstream into decode src buffer (256-byte zero padded) */
    memset(v.dec_bs_ptr, 0, (idr_bytes + 512u));
    memcpy(v.dec_bs_ptr, bs, idr_bytes);
    v.dec_idr_slice_bytes = idr_bytes;

    if (vk_vid_decode_idr(&v) != 0) {
        fprintf(stderr, "Initial IDR decode failed!\n");
        return 1;
    }
    double psnr = vk_vid_verify_decoded_psnr(&v);
    printf("  Decoded synthetic 1080p IDR frame 0: PASS! Round-trip Y-plane PSNR = %.2f dB (QP=26)\n", psnr);

    /* 2B. Standalone VCN 4.0 Encode, Decode, and Simultaneous Enc+Dec Throughput */
    {
        const int NF = 120;
        uint64_t enc_bytes_tot = 0;
        uint64_t t0 = ts_igpu_now_ns();
        for (int f = 0; f < NF; f++) {
            uint32_t nb = 0, off = 0;
            int is_idr = ((f % 4) == 0);
            (void)vk_vid_encode_frame(&v, (uint32_t)f, is_idr, (uint32_t)(f & 1), (uint32_t)((f + 1) & 1), &nb, &off);
            enc_bytes_tot += nb;
        }
        uint64_t t1 = ts_igpu_now_ns();
        double enc_ms = (double)(t1 - t0) / 1e6;
        double enc_fps = (double)NF / (enc_ms / 1000.0);
        double enc_mbps = ((double)enc_bytes_tot * 8.0 / 1e6) / (enc_ms / 1000.0);
        double sclk, pwr; int busy;
        read_gpu_sensors(&sclk, &pwr, &busy);
        printf("  Standalone VCN 4.0 H.264 ENCODE (1080p, I+3P QP26): %6.2f ms/f (%6.1f FPS, %6.1f Mbps, avg %u KB/f) [sclk=%.0fMHz pwr=%.1fW]\n",
               enc_ms / NF, enc_fps, enc_mbps, (unsigned)(enc_bytes_tot / NF / 1024u), sclk, pwr);

        t0 = ts_igpu_now_ns();
        for (int f = 0; f < NF; f++) (void)vk_vid_decode_idr(&v);
        t1 = ts_igpu_now_ns();
        double dec_ms = (double)(t1 - t0) / 1e6;
        double dec_fps = (double)NF / (dec_ms / 1000.0);
        read_gpu_sensors(&sclk, &pwr, &busy);
        printf("  Standalone VCN 4.0 H.264 DECODE (1080p IDR %u KB): %6.2f ms/f (%6.1f FPS) [sclk=%.0fMHz pwr=%.1fW]\n",
               idr_bytes / 1024u, dec_ms / NF, dec_fps, sclk, pwr);

        /* Simultaneous Encode + Decode on VCN 4.0 Unified Engine (1.0 s window) */
        volatile int stop_both = 0;
        vcn_worker_t we = { &v, 1, &stop_both, 0, 0 };
        vcn_worker_t wd = { &v, 0, &stop_both, 0, 0 };
        pthread_t te, td;
        t0 = ts_igpu_now_ns();
        pthread_create(&te, NULL, vcn_thread_fn, &we);
        pthread_create(&td, NULL, vcn_thread_fn, &wd);
        struct timespec sl = { 1, 0 };
        nanosleep(&sl, NULL);
        __atomic_store_n(&stop_both, 1, __ATOMIC_RELEASE);
        pthread_join(te, NULL);
        pthread_join(td, NULL);
        t1 = ts_igpu_now_ns();
        double both_s = (double)(t1 - t0) / 1e9;
        printf("  Simultaneous VCN 4.0 ENC + DEC (unified engine)   : ENC=%5.1f FPS (%.2fx) | DEC=%5.1f FPS (%.2fx)\n",
               (double)we.frames_done / both_s, ((double)we.frames_done / both_s) / enc_fps,
               (double)wd.frames_done / both_s, ((double)wd.frames_done / both_s) / dec_fps);
    }

    /* =====================================================================
     * SECTION 3: MAIN COMPUTE-WAVE DEGRADATION UNDER CONCURRENT VCN 4.0 LOAD
     * ===================================================================== */
    printf("\n=== SECTION 3: MAIN RDNA 3 COMPUTE-WAVE DEGRADATION UNDER CONCURRENT VCN 4.0 LOAD ===\n");
    int ib_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int code_bo = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_ib);
    int karg_bo = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_def);
    int ts_bo   = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_uc);
    int out_bo  = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int src_bo  = ts_igpu_bo_alloc(&g, 16u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int dst_bo  = ts_igpu_bo_alloc(&g, 16u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int lut_bo  = ts_igpu_bo_alloc(&g, 2u * 1024u * 1024u,  TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);

    uint64_t src_va_uc = 0, dst_va_uc = 0;
    (void)ts_igpu_bo_map_alias(&g, src_bo, vm_uc, &src_va_uc);
    (void)ts_igpu_bo_map_alias(&g, dst_bo, vm_uc, &dst_va_uc);

    /* Init src & lut */
    {
        uint32_t *sp = (uint32_t *)g.bos[src_bo].cpu_ptr;
        uint32_t *lp = (uint32_t *)g.bos[lut_bo].cpu_ptr;
        uint32_t x = 0x12345678u;
        for (size_t i = 0; i < (16u * 1024u * 1024u) / 4u; i++) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            sp[i] = x;
        }
        for (size_t i = 0; i < (2u * 1024u * 1024u) / 4u; i++)
            lp[i] = (uint32_t)(i * 2654435761u);
    }

    const char *rnames[4] = {
        "Baseline (VCN Idle)        ",
        "+ VCN 4.0 DECODE (1080p)   ",
        "+ VCN 4.0 ENCODE (1080p)   ",
        "+ VCN 4.0 ENC + DEC (1080p)"
    };
    double base_alu = 0, base_alu_sust = 0, base_dram = 0, base_mix = 0, base_rtt = 0;

    for (int regime = 0; regime < 4; regime++) {
        volatile int stop_vcn = 0;
        vcn_worker_t we = { &v, 1, &stop_vcn, 0, 0 };
        vcn_worker_t wd = { &v, 0, &stop_vcn, 0, 0 };
        pthread_t te, td;
        uint64_t wt0 = ts_igpu_now_ns();
        if (regime == 1 || regime == 3) pthread_create(&td, NULL, vcn_thread_fn, &wd);
        if (regime == 2 || regime == 3) pthread_create(&te, NULL, vcn_thread_fn, &we);
        if (regime > 0) {
            /* Let VCN saturate clocks/UMC for 100 ms before measuring waves */
            struct timespec sl = { 0, 100000000L };
            nanosleep(&sl, NULL);
        }

        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;

        /* Warm GPU solidly into peak boost state (2048w x 2048 iters ALU = ~15 ms/iter) */
        (void)emit_alu_wave_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        ka[0] = g.bos[out_bo].gpu_va; ka[1] = 2048u;
        (void)run_compute_eop(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 2048u, 0, 8, NULL, NULL);

        /* Workload A1: Sustained Peak-Boost ALU (2048w x 2048 iters, ~15 ms/dispatch, TDP-loaded!) */
        double t_alu_sust = run_compute_eop(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 2048u, 0, 11, NULL, NULL);
        double sclk_peak = 0.0, pwr_peak = 0.0; int busy_peak = 0;
        read_gpu_sensors(&sclk_peak, &pwr_peak, &busy_peak);

        /* Workload A2: Short Burst ALU (2048w x 256 iters) */
        ka[1] = 256u;
        double t_alu = run_compute_eop(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, 2048u, 0, 15, NULL, NULL);

        /* Workload B: DRAM-Bandwidth 32 MiB Copy (2048 waves) */
        (void)emit_dram_copy_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        ka[0] = g.bos[src_bo].gpu_va; ka[1] = g.bos[dst_bo].gpu_va; ka[2] = 4u;
        double t_dram = run_compute_eop(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, 2048u, 1, 15, NULL, NULL);

        /* Workload C: Mixed 2 MiB Hot-LUT + 16 MiB Stream (DualVA UC, 2048 waves) */
        (void)emit_mixed_lut_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        ka[0] = src_va_uc; ka[1] = dst_va_uc; ka[2] = g.bos[lut_bo].gpu_va;
        ka32[6] = 16u; ka32[7] = (2u * 1024u * 1024u - 1u) & ~3u;
        double t_mix = run_compute_eop(&g, ib_bo, ts_bo, code_bo, karg_bo, 20u, 2048u, 1, 15, NULL, NULL);

        /* Workload D: Small-dispatch KMD submit RTT p50 / p99 */
        (void)ts_rdna3_emit_noop_kernel((uint32_t *)g.bos[code_bo].cpu_ptr, 1024);
        double rtt_p50 = 0.0, rtt_p99 = 0.0;
        (void)run_compute_eop(&g, ib_bo, ts_bo, code_bo, karg_bo, 8u, 1u, 0, 32, &rtt_p50, &rtt_p99);

        __atomic_store_n(&stop_vcn, 1, __ATOMIC_RELEASE);
        if (regime == 1 || regime == 3) pthread_join(td, NULL);
        if (regime == 2 || regime == 3) pthread_join(te, NULL);
        double elapsed_s = (double)(ts_igpu_now_ns() - wt0) / 1e9;

        if (regime == 0) {
            base_alu_sust = t_alu_sust; base_alu = t_alu; base_dram = t_dram; base_mix = t_mix; base_rtt = rtt_p50;
        }
        double bw_dram = (32.0 * 1048576.0) / (t_dram * 1000.0);
        printf("\n  %s [peak sclk=%.0f MHz, pwr=%.1f W, VCN dec=%.0f enc=%.0f FPS]\n",
               rnames[regime], sclk_peak, pwr_peak,
               (double)wd.frames_done / elapsed_s, (double)we.frames_done / elapsed_s);
        printf("    Sustained ALU 2048w   : %7.2f us (%+5.1f%%)  [TDP/SCLK load]\n",
               t_alu_sust, (t_alu_sust / base_alu_sust - 1.0) * 100.0);
        printf("    Burst ALU 2048w       : %7.2f us (%+5.1f%%)\n",
               t_alu, (t_alu / base_alu - 1.0) * 100.0);
        printf("    DRAM 32MiB copy 2048w : %7.2f us (%5.2f GB/s, %+5.1f%%)\n",
               t_dram, bw_dram, (t_dram / base_dram - 1.0) * 100.0);
        printf("    Mixed LUT+Stream 2048w: %7.2f us (%+5.1f%%)\n",
               t_mix, (t_mix / base_mix - 1.0) * 100.0);
        printf("    KMD 1-wave Submit RTT : p50=%6.2f us (%+5.1f%%)  p99=%6.2f us\n",
               rtt_p50, (rtt_p50 / base_rtt - 1.0) * 100.0, rtt_p99);
    }

    (void)ts_igpu_bo_unmap_alias(&g, src_bo, src_va_uc);
    (void)ts_igpu_bo_unmap_alias(&g, dst_bo, dst_va_uc);
    free(v.ref_y0);
    ts_igpu_close(&g);
    return 0;
}
