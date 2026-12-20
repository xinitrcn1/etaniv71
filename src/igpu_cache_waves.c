/*
 * igpu_cache_waves.c — GFX1103 Dynamic Cache/Uncached Status & Big-Wave Kernel Acceleration
 *
 * Researches moving and combining cache/uncached status to accelerate big wave kernels
 * (16..4096 waves across all 12 CUs / 6 WGPs, 32 KiB L0$/CU, 256 KiB GL1$, 2 MiB GL2$):
 *   1. Mechanics & cost of dynamically changing cache status:
 *      - AMDGPU_VA_OP_REPLACE in-place PTE MTYPE flip (4 KiB .. 16 MiB)
 *      - Dual-VA BO Aliasing (same GEM BO mapped at va_cached + va_uncached/NOALLOC: 0 ns switch!)
 *      - Verified live hardware load latency via HW_REG_SHADER_CYCLES
 *   2. Big-Wave Pure Streaming Kernels (16 MiB, 2048 waves):
 *      - Write-only fill & Streaming copy across all MTYPEs (DEFAULT/NC/WC/CC/UC/RW/NOALLOC)
 *        and per-instruction (glc, slc, dlc) flags in VRAM and GTT
 *   3. Big-Wave Mixed Hot-LUT + Streaming Kernel (cache pollution vs selective uncached):
 *      - 16 MiB streaming input + 8x/thread lookups in 256 KiB / 1.0 MiB / 1.5 MiB Hot LUT
 *        + 16 MiB streaming output across 16..4096 waves
 *      - Compares all-cached vs all-uncached vs ISA (slc/glc/dlc) vs PTE NOALLOC/UC/WC
 *   4. Two-Phase Producer -> Consumer Big-Wave Transition:
 *      - Static UC vs Static DEFAULT vs VA_OP_REPLACE vs Dual-VA Alias Switch
 *
 * Zero external libraries; raw C99.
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

/* Single-wave load latency probe (returns avg shader cycles per global_load_b32) */
static int emit_lat_probe_shader(uint32_t *code, int max_dw, uint32_t slc, uint32_t glc, uint32_t dlc)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* s[0:1] = kernarg: +0x00 target_va, +0x08 out_va */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u);
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u);
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    ts_r3_vop1(&b, 1u, 0u, TS_R3_IMM0); /* v0 = 0 */
    /* 16 warmup loads */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    int w_lbl = b.pos;
    ts_r3_global(&b, 20u, 2u, 0u, 0u, 4u, 0, slc, glc, dlc);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, TS_R3_IMM0 + 16u);
    ts_r3_sopp(&b, 34u, (int16_t)(w_lbl - (b.pos + 1)));

    /* 256 timed loads */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 15u, 256u);
    ts_r3_sopk(&b, 17u, 18u, TS_R3_HWREG_SHADER_CYCLES);
    int t_lbl = b.pos;
    ts_r3_global(&b, 20u, 2u, 0u, 0u, 4u, 0, slc, glc, dlc);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 15u);
    ts_r3_sopp(&b, 34u, (int16_t)(t_lbl - (b.pos + 1)));
    ts_r3_sopk(&b, 17u, 19u, TS_R3_HWREG_SHADER_CYCLES);

    ts_r3_sop2(&b, 1u, 20u, 19u, 18u);
    ts_r3_sop2_lit(&b, 22u, 20u, 20u, 0x000FFFFFu);
    ts_r3_vop1(&b, 1u, 4u, 20u);
    ts_r3_global(&b, 26u, 0u, 0u, 4u, 6u, 0, 1u, 1u, 0u);
    ts_r3_global(&b, 26u, 0u, 0u, 2u, 6u, 4, 1u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/*
 * Emit Big-Wave Write-Only Streaming Fill shader:
 *   Each thread writes 4 x 16 bytes = 64 bytes (4x global_store_b128) per loop iteration,
 *   striding across total_bytes with grid-stride.
 *   Kernargs: +0x00 dst_va, +0x08 n_iters_per_thread (each iter = 16B * total_threads), +0x0C stride_bytes (total_threads*16)
 *   Simpler & ultra-clean: launch exactly (bytes / 64 / 32) wave32s, each thread writes 4 x 16B = 64B!
 *   v_off = ((wgid_x * 32 + tid_x) * 16) + k * (wg_stride) — wait: contiguous per wave!
 *   Each wave32 writes 32 * 16B = 512B per store, 4 stores per thread = 2 KiB per wave32!
 *   For 16 MiB: 8192 waves (or 2048 waves x 4 unrolled = 16 MiB -> each thread writes 4 x 16B at offsets 0, 512, 1024, 1536,
 *   total 2 KiB/wave -> 8192 waves, or loop 4x -> 2048 waves x 8 KiB/wave = 16 MiB!).
 *   Let's make each wave32 handle 8 KiB (loop 4 iterations of 4x 16B = 256B/thread = 8 KiB/wave -> 2048 waves = 16 MiB)!
 */
static int emit_stream_write_shader(uint32_t *code, int max_dw, uint32_t slc, uint32_t glc, uint32_t dlc)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 dst_va, +0x08 loops_per_wave (each loop = 2 KiB/wave = 4 x 512B) */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* s[4:5] = dst_va */
    ts_r3_smem(&b, 0u, 8u, 0u, 0x08u, 0u, 0u); /* s8 = loops_per_wave */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* wave_base_off = wgid_x * (loops_per_wave * 2048) -> s9 = wgid_x * loops_per_wave; s9 <<= 11 */
    ts_r3_sop2(&b, 44u, 9u, 2u, 8u);                  /* s9 = s2 * s8 */
    ts_r3_sop2(&b, 8u, 9u, 9u, TS_R3_IMM0 + 11u);     /* s9 <<= 11 (2048B per loop) */
    /* v1 = (v0 << 4) + s9 */
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);     /* v1 = tid * 16 */
    ts_r3_vop2(&b, 37u, 1u, 9u, 1u);                  /* v1 += wave_base_off */

    /* Init v[4:7] with pattern */
    ts_r3_sop1_lit(&b, 0u, 10u, 0x12345678u);
    ts_r3_vop2(&b, 37u, 4u, 10u, 0u);
    ts_r3_vop2(&b, 37u, 5u, 10u, 1u);
    ts_r3_vop1(&b, 1u, 6u, 10u);
    ts_r3_vop1(&b, 1u, 7u, 256u + 4u);

    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);              /* s14 = 0 */
    ts_r3_sop1_lit(&b, 0u, 11u, 2048u);               /* s11 = 2048 */
    int lbl = b.pos;
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u,    0, slc, glc, dlc);
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u,  512, slc, glc, dlc);
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u, 1024, slc, glc, dlc);
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 4u, 1536, slc, glc, dlc);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);                 /* v1 += 2048 */
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/*
 * Emit Big-Wave Streaming Copy shader (src -> dst, 2 KiB per wave per loop):
 *   Independent load cache flags (l_slc, l_glc, l_dlc) and store cache flags (s_slc, s_glc, s_dlc)!
 */
static int emit_stream_copy_shader(uint32_t *code, int max_dw,
                                   uint32_t l_slc, uint32_t l_glc, uint32_t l_dlc,
                                   uint32_t s_slc, uint32_t s_glc, uint32_t s_dlc)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 src_va, +0x08 dst_va, +0x10 loops_per_wave */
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
    /* 4x overlapped 128-bit loads -> wait -> 4x 128-bit stores */
    ts_r3_global(&b, 23u,  4u, 1u, 0u, 4u,    0, l_slc, l_glc, l_dlc);
    ts_r3_global(&b, 23u,  8u, 1u, 0u, 4u,  512, l_slc, l_glc, l_dlc);
    ts_r3_global(&b, 23u, 12u, 1u, 0u, 4u, 1024, l_slc, l_glc, l_dlc);
    ts_r3_global(&b, 23u, 16u, 1u, 0u, 4u, 1536, l_slc, l_glc, l_dlc);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_global(&b, 29u, 0u, 1u,  4u, 6u,    0, s_slc, s_glc, s_dlc);
    ts_r3_global(&b, 29u, 0u, 1u,  8u, 6u,  512, s_slc, s_glc, s_dlc);
    ts_r3_global(&b, 29u, 0u, 1u, 12u, 6u, 1024, s_slc, s_glc, s_dlc);
    ts_r3_global(&b, 29u, 0u, 1u, 16u, 6u, 1536, s_slc, s_glc, s_dlc);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 8u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/*
 * Emit Big-Wave Mixed Hot-LUT + Streaming Kernel:
 *   Each thread processes `loops` chunks of 16 bytes from `in_va` (total 16 MiB across grid),
 *   uses the 4 loaded 32-bit words to perform 8 pseudo-random lookups into a shared `lut_va`
 *   (size = lut_mask + 4, e.g. 256 KiB, 1.0 MiB, or 1.5 MiB — fits in 2 MiB GL2$!),
 *   mixes them, and writes 16 bytes to `out_va` (total 16 MiB across grid).
 *
 *   Separate cache flags for:
 *     - streaming load (in_slc, in_glc, in_dlc)
 *     - hot LUT load   (lut_slc, lut_glc, lut_dlc)
 *     - streaming store(out_slc, out_glc, out_dlc)
 */
static int emit_mixed_lut_stream_shader(uint32_t *code, int max_dw,
                                        uint32_t in_slc,  uint32_t in_glc,  uint32_t in_dlc,
                                        uint32_t lut_slc, uint32_t lut_glc, uint32_t lut_dlc,
                                        uint32_t out_slc, uint32_t out_glc, uint32_t out_dlc)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs (64B):
     *   +0x00: in_va
     *   +0x08: out_va
     *   +0x10: lut_va
     *   +0x18: loops_per_wave (each loop = 512B/wave = 16B/thread)
     *   +0x1C: lut_byte_mask  (e.g., 0xFFFFC for 1 MiB, 4B aligned)
     *   +0x20: total_waves
     */
    ts_r3_smem(&b, 1u,  4u, 0u, 0x00u, 0u, 0u); /* s[4:5] = in_va */
    ts_r3_smem(&b, 1u,  6u, 0u, 0x08u, 0u, 0u); /* s[6:7] = out_va */
    ts_r3_smem(&b, 1u,  8u, 0u, 0x10u, 0u, 0u); /* s[8:9] = lut_va */
    ts_r3_smem(&b, 1u, 10u, 0u, 0x18u, 0u, 0u); /* s10=loops, s11=lut_mask */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* v1 = wgid_x * (loops * 512) + tid * 16 */
    ts_r3_sop2(&b, 44u, 12u, 2u, 10u);                /* s12 = wgid * loops */
    ts_r3_sop2(&b, 8u, 12u, 12u, TS_R3_IMM0 + 9u);    /* s12 <<= 9 (512B) */
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 0u);     /* v1 = tid * 16 */
    ts_r3_vop2(&b, 37u, 1u, 12u, 1u);

    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);              /* s14 = 0 */
    ts_r3_sop1_lit(&b, 0u, 13u, 512u);                /* s13 = 512 */
    ts_r3_sop1_lit(&b, 0u, 15u, 0x9E3779B9u);         /* s15 = golden ratio mix */

    int lbl = b.pos;
    /* 1. Streaming 128-bit load from in_va -> v[4:7] */
    ts_r3_global(&b, 23u, 4u, 1u, 0u, 4u, 0, in_slc, in_glc, in_dlc);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);

    /* 2. 8x Hot-LUT lookups (2 batches of 4 parallel loads!) */
    for (int pass = 0; pass < 2; pass++) {
        /* Compute 4 masked LUT byte offsets v[12:15] from v[4:7] */
        for (int k = 0; k < 4; k++) {
            ts_r3_vop2(&b, 27u, (uint32_t)(12 + k), 11u, (uint32_t)(4 + k)); /* v(12+k) = v(4+k) & s11 */
            ts_r3_global(&b, 20u, (uint32_t)(8 + k), (uint32_t)(12 + k), 0u, 8u, 0,
                         lut_slc, lut_glc, lut_dlc);
        }
        ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
        /* Mix LUT results into v[4:7] for next pass / store */
        for (int k = 0; k < 4; k++) {
            ts_r3_vop2(&b, 37u, (uint32_t)(4 + k), 256u + (uint32_t)(4 + k), (uint32_t)(8 + k));
            ts_r3_vop2(&b, 37u, (uint32_t)(4 + k), 15u, (uint32_t)(4 + k));
        }
    }

    /* 3. Streaming 128-bit store to out_va */
    ts_r3_global(&b, 29u, 0u, 1u, 4u, 6u, 0, out_slc, out_glc, out_dlc);

    ts_r3_vop2(&b, 37u, 1u, 13u, 1u); /* v1 += 512 */
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 10u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

/*
 * Emit Consumer Heavy-Reuse kernel (reads a buffer 16x per thread with pseudo-random
 * 64B-line stride, accumulates checksum to out_va[wgid]).
 */
static int emit_reuse_consumer_shader(uint32_t *code, int max_dw, uint32_t slc, uint32_t glc, uint32_t dlc)
{
    ts_r3_buf_t b = { code, max_dw, 0 };
    /* Kernargs: +0x00 buf_va, +0x08 out_va, +0x10 buf_mask (16B aligned), +0x14 iters */
    ts_r3_smem(&b, 1u, 4u, 0u, 0x00u, 0u, 0u); /* s[4:5] = buf_va */
    ts_r3_smem(&b, 1u, 6u, 0u, 0x08u, 0u, 0u); /* s[6:7] = out_va */
    ts_r3_smem(&b, 1u, 8u, 0u, 0x10u, 0u, 0u); /* s8 = buf_mask, s9 = iters */
    ts_r3_sopk(&b, 27u, TS_R3_NULL, 0u);

    /* v1 = ((wgid * 32 + tid) * 16) & s8 */
    ts_r3_sop2(&b, 8u, 10u, 2u, TS_R3_IMM0 + 5u);
    ts_r3_vop2(&b, 37u, 1u, 10u, 0u);
    ts_r3_vop2(&b, 24u, 1u, TS_R3_IMM0 + 4u, 1u);
    ts_r3_vop2(&b, 27u, 1u, 8u, 1u);

    ts_r3_vop1(&b, 1u, 2u, TS_R3_IMM0); /* v2 = accum */
    ts_r3_sop1(&b, 0u, 14u, TS_R3_IMM0);
    ts_r3_sop1_lit(&b, 0u, 11u, 4096u + 64u); /* step across pages & lines */

    int lbl = b.pos;
    ts_r3_global(&b, 23u, 4u, 1u, 0u, 4u, 0, slc, glc, dlc);
    ts_r3_sopk(&b, 25u, TS_R3_NULL, 0u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 4u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 5u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 6u);
    ts_r3_vop2(&b, 37u, 2u, 256u + 2u, 7u);
    ts_r3_vop2(&b, 37u, 1u, 11u, 1u);
    ts_r3_vop2(&b, 27u, 1u, 8u, 1u);
    ts_r3_sop2(&b, 0u, 14u, 14u, TS_R3_IMM0 + 1u);
    ts_r3_sopc(&b, 10u, 14u, 9u);
    ts_r3_sopp(&b, 34u, (int16_t)(lbl - (b.pos + 1)));

    /* Store 1 word per wave (tid 0 writes at wgid*4) */
    ts_r3_vop2(&b, 24u, 3u, TS_R3_IMM0 + 2u, 0u);
    ts_r3_sop2(&b, 8u, 12u, 2u, TS_R3_IMM0 + 7u); /* wgid*128 */
    ts_r3_vop2(&b, 37u, 3u, 12u, 3u);
    ts_r3_global(&b, 26u, 0u, 3u, 2u, 6u, 0, 0u, 1u, 0u);
    ts_r3_sopk(&b, 24u, TS_R3_NULL, 0u);
    (void)ts_r3_sopp(&b, 48u, 0);
    return b.pos;
}

static double probe_va_load_cycles(ts_igpu_t *g, int ib_bo, int code_bo, int karg_bo, int res_bo,
                                   uint64_t target_va, uint32_t slc, uint32_t glc, uint32_t dlc,
                                   uint32_t *out_val)
{
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    uint32_t *code = (uint32_t *)g->bos[code_bo].cpu_ptr;
    uint64_t *ka   = (uint64_t *)g->bos[karg_bo].cpu_ptr;
    volatile uint32_t *res = (volatile uint32_t *)g->bos[res_bo].cpu_ptr;
    ts_pm4_ib_t ib;

    (void)emit_lat_probe_shader(code, 1024, slc, glc, dlc);
    ka[0] = target_va;
    ka[1] = g->bos[res_bo].gpu_va;
    res[0] = 0; res[1] = 0;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
    ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, g->bos[karg_bo].gpu_va, 16u, 1u, 32u);
    ts_pm4_acquire_mem(&ib, TS_GCR_GL2_WB_INV);
    ts_pm4_pad(&ib, align);

    if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0)
        return -1.0;
    if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u) != 0)
        return -1.0;
    if (out_val) *out_val = res[1];
    return (double)res[0] / 256.0;
}

static double run_shader_eop_us(ts_igpu_t *g, int ib_bo, int ts_bo, int code_bo, int karg_bo,
                                uint32_t vgprs, uint32_t wgs, int flush_before, int iters)
{
    double samples[16];
    uint32_t align = g->compute_ip.ib_size_alignment > 0 ? g->compute_ip.ib_size_alignment : 32u;
    double rt_mhz = (double)g->dev_info.gpu_counter_freq / 1000.0;
    volatile uint64_t *ts = (volatile uint64_t *)g->bos[ts_bo].cpu_ptr;
    uint64_t ts_va = g->bos[ts_bo].gpu_va;
    ts_pm4_ib_t ib;
    if (iters > 16) iters = 16;

    ts_pm4_reset(&ib, g->bos[ib_bo].cpu_ptr, g->bos[ib_bo].size);
    ts_pm4_acquire_mem(&ib, flush_before ? TS_GCR_ALL_INV : TS_GCR_ICACHE_INV);
    ts_pm4_release_ts(&ib, ts_va + 0ULL);
    /* Fence CP until ts0 actually retires so small-wave dispatches (<=192 waves)
     * cannot slip ahead of EOP ts0! (WAIT_REG_MEM mem_space=1, func=4 NEQ -> 0x14) */
    ts_pm4_emit(&ib, ts_pm4_hdr(TS_PM4_WAIT_REG_MEM, 6u));
    ts_pm4_emit(&ib, 0x00000014u);
    ts_pm4_emit(&ib, (uint32_t)((ts_va + 0ULL) & 0xFFFFFFFFULL));
    ts_pm4_emit(&ib, (uint32_t)((ts_va + 0ULL) >> 32));
    ts_pm4_emit(&ib, 0u);
    ts_pm4_emit(&ib, 0xFFFFFFFFu);
    ts_pm4_emit(&ib, 1u);
    ts_pm4_dispatch_w32(&ib, g->bos[code_bo].gpu_va, g->bos[karg_bo].gpu_va, vgprs, wgs, 32u);
    ts_pm4_release_ts(&ib, ts_va + 8ULL);
    ts_pm4_pad(&ib, align);

    for (int i = 0; i < iters; i++) {
        ts[0] = 0; ts[1] = 0;
        if (ts_igpu_submit(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u) != 0)
            return -1.0;
        if (ts_igpu_wait_cs(g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 5000u) != 0)
            return -1.0;
        samples[i] = (double)(ts[1] - ts[0]) / rt_mhz;
    }
    qsort(samples, (size_t)iters, sizeof(double), cmp_dbl);
    return samples[iters / 2];
}

int main(void)
{
    ts_igpu_t g;
    uint32_t vm_rw     = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_WRITEABLE;
    uint32_t vm_def    = vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint32_t vm_uc     = vm_rw | TS_AMDGPU_VM_MTYPE_UC;
    uint32_t vm_wc     = vm_rw | TS_AMDGPU_VM_MTYPE_WC;
    uint32_t vm_noall  = vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT | TS_AMDGPU_VM_PAGE_NOALLOC;
    uint32_t vm_ib     = TS_AMDGPU_VM_PAGE_READABLE | TS_AMDGPU_VM_PAGE_EXECUTABLE | TS_AMDGPU_VM_MTYPE_DEFAULT;
    uint64_t gtt_av    = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;
    uint64_t vram_av   = TS_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | TS_AMDGPU_GEM_CREATE_VM_ALWAYS_VALID;

    if (ts_igpu_open(&g, NULL) != 0)
        return 1;
    if (ts_igpu_require_gc_major(&g, 11u, "igpu_cache_waves") != 0) {
        ts_igpu_close(&g);
        return 1;
    }

    printf("=== GFX1103 CACHE/UNCACHED STATUS & BIG-WAVE KERNEL SUITE ===\n");
    printf("  Device: 0x%04x, CUs=%u (6 WGPs / 24 SIMDs), GL2_raw=%u, clock=%.3f MHz\n",
           g.dev_info.device_id, g.dev_info.cu_active_number,
           g.dev_info.gl2c_cache_size,
           (double)g.dev_info.gpu_counter_freq / 1000.0);

    int ib_bo   = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_ib);
    int code_bo = ts_igpu_bo_alloc(&g, 64u * 1024u,  TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_ib);
    int karg_bo = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_def);
    int ts_bo   = ts_igpu_bo_alloc(&g, 4096u,        TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_uc);
    int res_bo  = ts_igpu_bo_alloc(&g, 256u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_uc);

    /* =====================================================================
     * SECTION 1: COST & VERIFICATION OF MOVING CACHE STATUS (VA_OP_REPLACE vs DUAL-VA)
     * ===================================================================== */
    printf("\n=== SECTION 1: MOVING CACHE/UNCACHED STATUS (AMDGPU_VA_OP_REPLACE vs DUAL-VA ALIAS) ===\n");
    {
        static const size_t sizes[] = { 4096u, 256u * 1024u, 4u * 1024u * 1024u, 16u * 1024u * 1024u };
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            int bo = ts_igpu_bo_alloc(&g, sizes[si], TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
            if (bo < 0) continue;
            ((volatile uint32_t *)g.bos[bo].cpu_ptr)[0] = 0xCAFEBABEu;

            enum { R = 100 };
            double t_us[R];
            int ok = 1;
            for (int r = 0; r < R; r++) {
                uint32_t flags = (r & 1) ? vm_def : vm_uc;
                uint64_t t0 = ts_igpu_now_ns();
                if (ts_igpu_bo_va_replace(&g, bo, flags) != 0) { ok = 0; break; }
                uint64_t t1 = ts_igpu_now_ns();
                t_us[r] = (double)(t1 - t0) / 1000.0;
            }
            if (ok) {
                qsort(t_us, R, sizeof(double), cmp_dbl);
                printf("  VA_OP_REPLACE (%5zu KiB VRAM, DEFAULT<->UC): min=%6.2f  p50=%6.2f  p99=%6.2f us\n",
                       sizes[si] / 1024u, t_us[0], t_us[R / 2], t_us[R - 1]);
            } else {
                printf("  VA_OP_REPLACE (%5zu KiB VRAM): FAILED (errno=%d)\n", sizes[si] / 1024u, errno);
            }
            ts_igpu_bo_free(&g, bo);
        }

        /* Verify hardware load latency change after VA_OP_REPLACE & Dual-VA Aliasing */
        int test_bo = ts_igpu_bo_alloc(&g, 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
        ((volatile uint32_t *)g.bos[test_bo].cpu_ptr)[0] = 0xDEADBEEFu;

        uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0;
        double cyc_def     = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 0, 0, &v0);
        double cyc_def_glc = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 1, 0, &v0);
        (void)ts_igpu_bo_va_replace(&g, test_bo, vm_uc);
        double cyc_uc_rep     = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 0, 0, &v1);
        double cyc_uc_rep_glc = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 1, 0, &v1);
        (void)ts_igpu_bo_va_replace(&g, test_bo, vm_noall);
        double cyc_noa_rep     = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 0, 0, &v2);
        double cyc_noa_rep_glc = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 1, 0, &v2);
        (void)ts_igpu_bo_va_replace(&g, test_bo, vm_def);

        /* Now test DUAL-VA ALIASING of the EXACT SAME BO handle! */
        uint64_t alias_uc = 0, alias_noa = 0, alias_wc = 0;
        int ok_uc  = (ts_igpu_bo_map_alias(&g, test_bo, vm_uc,    &alias_uc)  == 0);
        int ok_noa = (ts_igpu_bo_map_alias(&g, test_bo, vm_noall, &alias_noa) == 0);
        int ok_wc  = (ts_igpu_bo_map_alias(&g, test_bo, vm_wc,    &alias_wc)  == 0);

        printf("\n  --- Hardware Load Latency Verification (same 1 MiB VRAM BO, val=0xdeadbeef) ---\n");
        printf("  VA_OP_REPLACE -> MTYPE_DEFAULT         : glc=0 %6.1f cyc | glc=1 %6.1f cyc (val=0x%08x)\n", cyc_def, cyc_def_glc, v0);
        printf("  VA_OP_REPLACE -> MTYPE_UC              : glc=0 %6.1f cyc | glc=1 %6.1f cyc (val=0x%08x)\n", cyc_uc_rep, cyc_uc_rep_glc, v1);
        printf("  VA_OP_REPLACE -> MTYPE_DEFAULT|NOALLOC : glc=0 %6.1f cyc | glc=1 %6.1f cyc (val=0x%08x)\n", cyc_noa_rep, cyc_noa_rep_glc, v2);

        if (ok_uc && ok_noa && ok_wc) {
            double c_orig   = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 0, 0, &v0);
            double c_orig_g = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, g.bos[test_bo].gpu_va, 0, 1, 0, &v0);
            double c_auc    = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, alias_uc,  0, 0, 0, &v3);
            double c_auc_g  = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, alias_uc,  0, 1, 0, &v3);
            double c_anoa   = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, alias_noa, 0, 0, 0, &v4);
            double c_anoa_g = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, alias_noa, 0, 1, 0, &v4);
            double c_awc    = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, alias_wc,  0, 0, 0, &v1);
            double c_awc_g  = probe_va_load_cycles(&g, ib_bo, code_bo, karg_bo, res_bo, alias_wc,  0, 1, 0, &v1);
            printf("  DUAL-VA ALIAS SUPPORTED! (0 ns cache-status switch via VA selection)\n");
            printf("    primary VA (MTYPE_DEFAULT)           : glc=0 %6.1f cyc | glc=1 %6.1f cyc (val=0x%08x)\n", c_orig, c_orig_g, v0);
            printf("    alias   VA (MTYPE_UC)                : glc=0 %6.1f cyc | glc=1 %6.1f cyc (val=0x%08x)\n", c_auc, c_auc_g, v3);
            printf("    alias   VA (MTYPE_DEFAULT|NOALLOC)   : glc=0 %6.1f cyc | glc=1 %6.1f cyc (val=0x%08x)\n", c_anoa, c_anoa_g, v4);
            printf("    alias   VA (MTYPE_WC)                : glc=0 %6.1f cyc | glc=1 %6.1f cyc (val=0x%08x)\n", c_awc, c_awc_g, v1);
            (void)ts_igpu_bo_unmap_alias(&g, test_bo, alias_uc);
            (void)ts_igpu_bo_unmap_alias(&g, test_bo, alias_noa);
            (void)ts_igpu_bo_unmap_alias(&g, test_bo, alias_wc);
        } else {
            printf("  DUAL-VA ALIAS: FAILED (uc=%d noa=%d wc=%d)\n", ok_uc, ok_noa, ok_wc);
        }
        ts_igpu_bo_free(&g, test_bo);
    }

    /* =====================================================================
     * SECTION 2: BIG-WAVE STREAMING KERNELS (16 MiB, 2048 WAVES)
     * ===================================================================== */
    const size_t STREAM_BYTES = 16u * 1024u * 1024u;
    const uint32_t STREAM_WAVES = 2048u; /* 2048 waves * 4 loops * 2 KiB = 16 MiB */
    const uint32_t STREAM_LOOPS = 4u;

    int src_vram = ts_igpu_bo_alloc(&g, STREAM_BYTES, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int dst_vram = ts_igpu_bo_alloc(&g, STREAM_BYTES, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    int src_gtt  = ts_igpu_bo_alloc(&g, STREAM_BYTES, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_def);
    int dst_gtt  = ts_igpu_bo_alloc(&g, STREAM_BYTES, TS_AMDGPU_GEM_DOMAIN_GTT,  gtt_av,  vm_def);

    /* Fill source buffers with pseudo-random indices */
    {
        uint32_t *sv = (uint32_t *)g.bos[src_vram].cpu_ptr;
        uint32_t *sg = (uint32_t *)g.bos[src_gtt].cpu_ptr;
        uint32_t x = 0x2468ACE1u;
        for (size_t i = 0; i < STREAM_BYTES / 4u; i++) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            sv[i] = x;
            sg[i] = x;
        }
    }

    struct { const char *name; uint32_t vm_flags; uint32_t slc, glc, dlc; } stream_cfgs[] = {
        { "PTE=DEFAULT         ISA=(0,0,0)", vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT,                         0, 0, 0 },
        { "PTE=DEFAULT         ISA=(slc=1)", vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT,                         1, 0, 0 },
        { "PTE=DEFAULT         ISA=(glc=1)", vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT,                         0, 1, 0 },
        { "PTE=DEFAULT         ISA=(glc+slc)", vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT,                       1, 1, 0 },
        { "PTE=DEFAULT         ISA=(all 1)", vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT,                         1, 1, 1 },
        { "PTE=DEFAULT|NOALLOC ISA=(0,0,0)", vm_rw | TS_AMDGPU_VM_MTYPE_DEFAULT | TS_AMDGPU_VM_PAGE_NOALLOC, 0, 0, 0 },
        { "PTE=MTYPE_NC        ISA=(0,0,0)", vm_rw | TS_AMDGPU_VM_MTYPE_NC,                              0, 0, 0 },
        { "PTE=MTYPE_WC        ISA=(0,0,0)", vm_rw | TS_AMDGPU_VM_MTYPE_WC,                              0, 0, 0 },
        { "PTE=MTYPE_CC        ISA=(0,0,0)", vm_rw | TS_AMDGPU_VM_MTYPE_CC,                              0, 0, 0 },
        { "PTE=MTYPE_UC        ISA=(0,0,0)", vm_rw | TS_AMDGPU_VM_MTYPE_UC,                              0, 0, 0 },
        { "PTE=MTYPE_RW        ISA=(0,0,0)", vm_rw | TS_AMDGPU_VM_MTYPE_RW,                              0, 0, 0 },
    };

    /* Warm up GPU SCLK boost clock before Section 2 */
    {
        (void)emit_stream_write_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 0, 0, 0);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
        ka[0] = g.bos[dst_vram].gpu_va;
        ka[1] = STREAM_LOOPS;
        (void)run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, STREAM_WAVES, 1, 8);
    }

    printf("\n=== SECTION 2A: BIG-WAVE WRITE-ONLY STREAMING FILL (16 MiB, 2048 WAVES, global_store_b128) ===\n");
    printf("  %-34s | %10s %8s | %10s %8s\n", "Config", "VRAM us", "GB/s", "GTT us", "GB/s");
    for (size_t c = 0; c < sizeof(stream_cfgs) / sizeof(stream_cfgs[0]); c++) {
        (void)emit_stream_write_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024,
                                       stream_cfgs[c].slc, stream_cfgs[c].glc, stream_cfgs[c].dlc);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;

        (void)ts_igpu_bo_va_replace(&g, dst_vram, stream_cfgs[c].vm_flags);
        ka[0] = g.bos[dst_vram].gpu_va;
        ka[1] = STREAM_LOOPS;
        double tv = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, STREAM_WAVES, 1, 9);

        (void)ts_igpu_bo_va_replace(&g, dst_gtt, stream_cfgs[c].vm_flags);
        ka[0] = g.bos[dst_gtt].gpu_va;
        ka[1] = STREAM_LOOPS;
        double tg = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 16u, STREAM_WAVES, 1, 9);

        double bwv = (double)STREAM_BYTES / (tv * 1000.0);
        double bwg = (double)STREAM_BYTES / (tg * 1000.0);
        printf("  %-34s | %8.2f us %6.2f   | %8.2f us %6.2f\n",
               stream_cfgs[c].name, tv, bwv, tg, bwg);
    }

    printf("\n=== SECTION 2B: BIG-WAVE STREAMING COPY (16 MiB R + 16 MiB W = 32 MiB, 2048 WAVES) ===\n");
    printf("  %-34s | %10s %8s | %10s %8s\n", "Config", "VRAM us", "GB/s", "GTT us", "GB/s");
    for (size_t c = 0; c < sizeof(stream_cfgs) / sizeof(stream_cfgs[0]); c++) {
        (void)emit_stream_copy_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024,
                                      stream_cfgs[c].slc, stream_cfgs[c].glc, stream_cfgs[c].dlc,
                                      stream_cfgs[c].slc, stream_cfgs[c].glc, stream_cfgs[c].dlc);
        uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;

        (void)ts_igpu_bo_va_replace(&g, src_vram, stream_cfgs[c].vm_flags);
        (void)ts_igpu_bo_va_replace(&g, dst_vram, stream_cfgs[c].vm_flags);
        ka[0] = g.bos[src_vram].gpu_va;
        ka[1] = g.bos[dst_vram].gpu_va;
        ka[2] = STREAM_LOOPS;
        double tv = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, STREAM_WAVES, 1, 9);

        (void)ts_igpu_bo_va_replace(&g, src_gtt, stream_cfgs[c].vm_flags);
        (void)ts_igpu_bo_va_replace(&g, dst_gtt, stream_cfgs[c].vm_flags);
        ka[0] = g.bos[src_gtt].gpu_va;
        ka[1] = g.bos[dst_gtt].gpu_va;
        ka[2] = STREAM_LOOPS;
        double tg = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 24u, STREAM_WAVES, 1, 9);

        double bwv = (2.0 * (double)STREAM_BYTES) / (tv * 1000.0);
        double bwg = (2.0 * (double)STREAM_BYTES) / (tg * 1000.0);
        printf("  %-34s | %8.2f us %6.2f   | %8.2f us %6.2f\n",
               stream_cfgs[c].name, tv, bwv, tg, bwg);
    }

    /* Restore DEFAULT on src/dst */
    (void)ts_igpu_bo_va_replace(&g, src_vram, vm_def);
    (void)ts_igpu_bo_va_replace(&g, dst_vram, vm_def);

    /* =====================================================================
     * SECTION 3: BIG-WAVE MIXED HOT-LUT + STREAMING KERNEL (CACHE POLLUTION!)
     * ===================================================================== */
    int lut_bo = ts_igpu_bo_alloc(&g, 2u * 1024u * 1024u, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
    {
        uint32_t *lp = (uint32_t *)g.bos[lut_bo].cpu_ptr;
        for (uint32_t i = 0; i < (2u * 1024u * 1024u) / 4u; i++)
            lp[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
    }

    /* Create Dual-VA aliases for src_vram and dst_vram (UC, NOALLOC, WC) */
    uint64_t src_va_uc = 0, dst_va_uc = 0, src_va_noa = 0, dst_va_noa = 0, dst_va_wc = 0;
    (void)ts_igpu_bo_map_alias(&g, src_vram, vm_uc,    &src_va_uc);
    (void)ts_igpu_bo_map_alias(&g, dst_vram, vm_uc,    &dst_va_uc);
    (void)ts_igpu_bo_map_alias(&g, src_vram, vm_noall, &src_va_noa);
    (void)ts_igpu_bo_map_alias(&g, dst_vram, vm_noall, &dst_va_noa);
    (void)ts_igpu_bo_map_alias(&g, dst_vram, vm_wc,    &dst_va_wc);

    struct {
        const char *name;
        int use_src_alias; /* 0=DEF, 1=UC, 2=NOA */
        int use_dst_alias; /* 0=DEF, 1=UC, 2=NOA, 3=WC */
        uint32_t in_s, in_g, in_d;
        uint32_t lut_s, lut_g, lut_d;
        uint32_t out_s, out_g, out_d;
    } mix_cfgs[] = {
        { "All Cached   (PTE=DEF, ISA=000)",        0, 0,  0,0,0,  0,0,0,  0,0,0 },
        { "All Uncached (PTE=DEF, ISA=111)",        0, 0,  1,1,1,  1,1,1,  1,1,1 },
        { "LUT=C, Stream=ISA(slc=1)",               0, 0,  1,0,0,  0,0,0,  1,0,0 },
        { "LUT=C, Stream=ISA(glc=1)",               0, 0,  0,1,0,  0,0,0,  0,1,0 },
        { "LUT=C, Stream=ISA(glc+slc)",             0, 0,  1,1,0,  0,0,0,  1,1,0 },
        { "LUT=C, Stream=ISA(glc+slc+dlc)",         0, 0,  1,1,1,  0,0,0,  1,1,1 },
        { "LUT=C, Stream=DualVA(NOALLOC)",          2, 2,  0,0,0,  0,0,0,  0,0,0 },
        { "LUT=C, Stream=DualVA(UC)",               1, 1,  0,0,0,  0,0,0,  0,0,0 },
        { "LUT=C, In=DualVA(UC) Out=DualVA(WC)",    1, 3,  0,0,0,  0,0,0,  0,0,0 },
        { "LUT=C, In=DualVA(NOA) Out=DualVA(UC)",   2, 1,  0,0,0,  0,0,0,  0,0,0 },
        { "LUT=C, Stream=DualVA(NOA)+ISA(glc+slc)", 2, 2,  1,1,0,  0,0,0,  1,1,0 },
    };

    static const uint32_t lut_sizes[] = { 256u * 1024u, 1024u * 1024u, 1536u * 1024u };
    for (size_t li = 0; li < sizeof(lut_sizes) / sizeof(lut_sizes[0]); li++) {
        uint32_t lut_sz = lut_sizes[li];
        /* Note: 1536 KiB -> use 1 MiB mask or exact power-of-2; let's use 256 KiB, 1024 KiB, 2048 KiB (exact pow2) */
        if (lut_sz == 1536u * 1024u) lut_sz = 2048u * 1024u;
        uint32_t lut_mask = (lut_sz - 1u) & ~3u;
        uint32_t waves = 2048u;
        uint32_t loops = (uint32_t)(STREAM_BYTES / (waves * 512u)); /* 16 loops/wave -> 16 MiB total */

        printf("\n=== SECTION 3%c: BIG-WAVE MIXED HOT-LUT (%u KiB) + 16 MiB STREAM (2048 WAVES) ===\n",
               (char)('A' + li), lut_sz / 1024u);
        double base_us = 0.0;
        for (size_t c = 0; c < sizeof(mix_cfgs) / sizeof(mix_cfgs[0]); c++) {
            (void)emit_mixed_lut_stream_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024,
                                               mix_cfgs[c].in_s,  mix_cfgs[c].in_g,  mix_cfgs[c].in_d,
                                               mix_cfgs[c].lut_s, mix_cfgs[c].lut_g, mix_cfgs[c].lut_d,
                                               mix_cfgs[c].out_s, mix_cfgs[c].out_g, mix_cfgs[c].out_d);
            uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
            uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
            ka[0] = (mix_cfgs[c].use_src_alias == 1) ? src_va_uc :
                    (mix_cfgs[c].use_src_alias == 2) ? src_va_noa : g.bos[src_vram].gpu_va;
            ka[1] = (mix_cfgs[c].use_dst_alias == 1) ? dst_va_uc :
                    (mix_cfgs[c].use_dst_alias == 2) ? dst_va_noa :
                    (mix_cfgs[c].use_dst_alias == 3) ? dst_va_wc  : g.bos[dst_vram].gpu_va;
            ka[2] = g.bos[lut_bo].gpu_va;
            ka32[6] = loops;
            ka32[7] = lut_mask;

            double us = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 20u, waves, 1, 9);
            if (c == 0) base_us = us;
            printf("  %-42s: %8.2f us  (%5.2fx vs All-Cached)\n",
                   mix_cfgs[c].name, us, base_us / us);
        }
    }

    /* =====================================================================
     * SECTION 3D: WAVE COUNT SCALING (16 .. 4096 WAVES, 2 MiB LUT + 16 MiB STREAM)
     * ===================================================================== */
    printf("\n=== SECTION 3D: WAVE-COUNT SCALING (2 MiB LUT + 16 MiB STREAM: ALL-CACHED vs ISA(slc) vs DualVA(UC)) ===\n");
    printf("  %6s %5s | %10s | %14s | %14s | %14s\n", "Waves", "Loops", "All-Cached", "ISA(slc=1)", "DualVA(NOA)", "DualVA(UC)");
    {
        static const uint32_t wlist[] = { 16u, 64u, 256u, 1024u, 2048u, 4096u };
        uint32_t lut_mask = (2048u * 1024u - 1u) & ~3u;
        for (size_t wi = 0; wi < sizeof(wlist) / sizeof(wlist[0]); wi++) {
            uint32_t w = wlist[wi];
            uint32_t loops = (uint32_t)(STREAM_BYTES / (w * 512u));
            uint64_t *ka = (uint64_t *)g.bos[karg_bo].cpu_ptr;
            uint32_t *ka32 = (uint32_t *)g.bos[karg_bo].cpu_ptr;
            ka[2] = g.bos[lut_bo].gpu_va;
            ka32[6] = loops;
            ka32[7] = lut_mask;

            (void)emit_mixed_lut_stream_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 0,0,0, 0,0,0, 0,0,0);
            ka[0] = g.bos[src_vram].gpu_va; ka[1] = g.bos[dst_vram].gpu_va;
            ((volatile uint32_t *)g.bos[dst_vram].cpu_ptr)[0] = 0x11111111u;
            double t_all = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 20u, w, 1, 7);
            uint32_t chk = ((volatile uint32_t *)g.bos[dst_vram].cpu_ptr)[0];

            ka[0] = src_va_noa; ka[1] = dst_va_noa;
            double t_noa = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 20u, w, 1, 7);

            ka[0] = src_va_uc; ka[1] = dst_va_uc;
            double t_uc = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 20u, w, 1, 7);

            (void)emit_mixed_lut_stream_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 1,0,0, 0,0,0, 1,0,0);
            ka[0] = g.bos[src_vram].gpu_va; ka[1] = g.bos[dst_vram].gpu_va;
            double t_isa = run_shader_eop_us(&g, ib_bo, ts_bo, code_bo, karg_bo, 20u, w, 1, 7);

            printf("  %6u %5u | %8.1f us | %7.1f (%4.2fx) | %7.1f (%4.2fx) | %7.1f (%4.2fx) chk=0x%08x\n",
                   w, loops, t_all, t_isa, t_all / t_isa, t_noa, t_all / t_noa, t_uc, t_all / t_uc, chk);
        }
    }

    /* =====================================================================
     * SECTION 4: TWO-PHASE PRODUCER -> CONSUMER DYNAMIC CACHE-STATUS SWITCH
     * ===================================================================== */
    printf("\n=== SECTION 4: TWO-PHASE PRODUCER -> CONSUMER (DYNAMIC CACHE-STATUS TRANSITION) ===\n");
    {
        static const uint32_t buf_sizes[] = { 1024u * 1024u, 8u * 1024u * 1024u };
        int code2_bo = ts_igpu_bo_alloc(&g, 64u * 1024u, TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_ib);
        int karg2_bo = ts_igpu_bo_alloc(&g, 4096u,       TS_AMDGPU_GEM_DOMAIN_GTT, gtt_av, vm_def);
        (void)emit_stream_write_shader((uint32_t *)g.bos[code_bo].cpu_ptr, 1024, 0, 0, 0);
        (void)emit_reuse_consumer_shader((uint32_t *)g.bos[code2_bo].cpu_ptr, 1024, 0, 0, 0);

        for (size_t bi = 0; bi < sizeof(buf_sizes) / sizeof(buf_sizes[0]); bi++) {
            uint32_t bsz = buf_sizes[bi];
            uint32_t pwaves = bsz / 2048u; /* 1 loop = 2 KiB/wave */
            uint32_t cwaves = 1024u;
            uint32_t citers = 64u;
            uint32_t align = g.compute_ip.ib_size_alignment > 0 ? g.compute_ip.ib_size_alignment : 32u;
            double rt_mhz = (double)g.dev_info.gpu_counter_freq / 1000.0;
            volatile uint64_t *ts = (volatile uint64_t *)g.bos[ts_bo].cpu_ptr;
            uint64_t ts_va = g.bos[ts_bo].gpu_va;

            int work_bo = ts_igpu_bo_alloc(&g, bsz, TS_AMDGPU_GEM_DOMAIN_VRAM, vram_av, vm_def);
            uint64_t work_va_uc = 0;
            (void)ts_igpu_bo_map_alias(&g, work_bo, vm_uc, &work_va_uc);

            printf("  --- Working Set = %u MiB (%u producer waves -> %u consumer waves x %u iters) ---\n",
                   bsz / (1024u * 1024u), pwaves, cwaves, citers);

            /* Run Dual-VA Alias (mode 2) BEFORE VA_OP_REPLACE (mode 3) so VA_OP_REPLACE
             * doesn't invalidate the BO while the alias is still in active use. */
            const char *mnames[4] = {
                "Static UC -> UC (1 IB)",
                "Static DEFAULT -> DEFAULT (1 IB)",
                "Dual-VA Alias va_uc->va_def (1 IB, 0 ioctl)",
                "VA_OP_REPLACE UC->DEF (2 IBs + ioctl)"
            };

            for (int mode = 0; mode < 4; mode++) {
                double host_s[9], gpu_s[9];
                uint64_t *ka1 = (uint64_t *)g.bos[karg_bo].cpu_ptr;
                uint64_t *ka2 = (uint64_t *)g.bos[karg2_bo].cpu_ptr;
                uint32_t *ka2_32 = (uint32_t *)g.bos[karg2_bo].cpu_ptr;
                ts_pm4_ib_t ib;

                for (int it = 0; it < 9; it++) {
                    uint64_t h0 = ts_igpu_now_ns();
                    if (mode == 3) {
                        /* Phase 1: UC */
                        (void)ts_igpu_bo_va_replace(&g, work_bo, vm_uc);
                        ka1[0] = g.bos[work_bo].gpu_va; ka1[1] = 1u;
                        ts[0] = 0; ts[1] = 0;
                        ts_pm4_reset(&ib, g.bos[ib_bo].cpu_ptr, g.bos[ib_bo].size);
                        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
                        ts_pm4_release_ts(&ib, ts_va + 0ULL);
                        ts_pm4_emit(&ib, ts_pm4_hdr(TS_PM4_WAIT_REG_MEM, 6u));
                        ts_pm4_emit(&ib, 0x00000014u);
                        ts_pm4_emit(&ib, (uint32_t)(ts_va & 0xFFFFFFFFULL));
                        ts_pm4_emit(&ib, (uint32_t)(ts_va >> 32));
                        ts_pm4_emit(&ib, 0u); ts_pm4_emit(&ib, 0xFFFFFFFFu); ts_pm4_emit(&ib, 1u);
                        ts_pm4_dispatch_w32(&ib, g.bos[code_bo].gpu_va, g.bos[karg_bo].gpu_va, 16u, pwaves, 32u);
                        ts_pm4_release_ts(&ib, ts_va + 8ULL);
                        ts_pm4_pad(&ib, align);
                        (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
                        (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                        uint64_t p1_ticks = ts[1] - ts[0];

                        /* Dynamic PTE flip UC -> DEFAULT */
                        (void)ts_igpu_bo_va_replace(&g, work_bo, vm_def);

                        /* Phase 2: DEFAULT */
                        ka2[0] = g.bos[work_bo].gpu_va; ka2[1] = g.bos[res_bo].gpu_va;
                        ka2_32[4] = (bsz - 1u) & ~15u; ka2_32[5] = citers;
                        ts[0] = 0; ts[1] = 0;
                        ts_pm4_reset(&ib, g.bos[ib_bo].cpu_ptr, g.bos[ib_bo].size);
                        ts_pm4_acquire_mem(&ib, TS_GCR_GL0_GL1_INV);
                        ts_pm4_release_ts(&ib, ts_va + 0ULL);
                        ts_pm4_emit(&ib, ts_pm4_hdr(TS_PM4_WAIT_REG_MEM, 6u));
                        ts_pm4_emit(&ib, 0x00000014u);
                        ts_pm4_emit(&ib, (uint32_t)(ts_va & 0xFFFFFFFFULL));
                        ts_pm4_emit(&ib, (uint32_t)(ts_va >> 32));
                        ts_pm4_emit(&ib, 0u); ts_pm4_emit(&ib, 0xFFFFFFFFu); ts_pm4_emit(&ib, 1u);
                        ts_pm4_dispatch_w32(&ib, g.bos[code2_bo].gpu_va, g.bos[karg2_bo].gpu_va, 16u, cwaves, 32u);
                        ts_pm4_release_ts(&ib, ts_va + 8ULL);
                        ts_pm4_pad(&ib, align);
                        (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
                        (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                        uint64_t p2_ticks = ts[1] - ts[0];
                        gpu_s[it] = (double)(p1_ticks + p2_ticks) / rt_mhz;
                    } else {
                        ka1[0] = (mode == 0 || mode == 2) ? work_va_uc : g.bos[work_bo].gpu_va;
                        ka1[1] = 1u;
                        ka2[0] = (mode == 0) ? work_va_uc : g.bos[work_bo].gpu_va;
                        ka2[1] = g.bos[res_bo].gpu_va;
                        ka2_32[4] = (bsz - 1u) & ~15u; ka2_32[5] = citers;
                        ts[0] = 0; ts[1] = 0;

                        ts_pm4_reset(&ib, g.bos[ib_bo].cpu_ptr, g.bos[ib_bo].size);
                        ts_pm4_acquire_mem(&ib, TS_GCR_ALL_INV);
                        ts_pm4_release_ts(&ib, ts_va + 0ULL);
                        ts_pm4_emit(&ib, ts_pm4_hdr(TS_PM4_WAIT_REG_MEM, 6u));
                        ts_pm4_emit(&ib, 0x00000014u);
                        ts_pm4_emit(&ib, (uint32_t)(ts_va & 0xFFFFFFFFULL));
                        ts_pm4_emit(&ib, (uint32_t)(ts_va >> 32));
                        ts_pm4_emit(&ib, 0u); ts_pm4_emit(&ib, 0xFFFFFFFFu); ts_pm4_emit(&ib, 1u);
                        ts_pm4_dispatch_w32(&ib, g.bos[code_bo].gpu_va, g.bos[karg_bo].gpu_va, 16u, pwaves, 32u);
                        ts_pm4_acquire_mem(&ib, (mode == 2) ? TS_GCR_ALL_INV : TS_GCR_GL0_GL1_INV);
                        ts_pm4_dispatch_w32(&ib, g.bos[code2_bo].gpu_va, g.bos[karg2_bo].gpu_va, 16u, cwaves, 32u);
                        ts_pm4_release_ts(&ib, ts_va + 8ULL);
                        ts_pm4_pad(&ib, align);
                        (void)ts_igpu_submit(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, ib_bo, ib.pos, 0u);
                        (void)ts_igpu_wait_cs(&g, TS_AMDGPU_HW_IP_COMPUTE, 0u, 3000u);
                        gpu_s[it] = (double)(ts[1] - ts[0]) / rt_mhz;
                    }
                    uint64_t h1 = ts_igpu_now_ns();
                    host_s[it] = (double)(h1 - h0) / 1000.0;
                }
                qsort(gpu_s, 9, sizeof(double), cmp_dbl);
                qsort(host_s, 9, sizeof(double), cmp_dbl);
                printf("    %-44s: GPU=%8.2f us  Host=%8.2f us\n",
                       mnames[mode], gpu_s[4], host_s[4]);
            }

            (void)ts_igpu_bo_unmap_alias(&g, work_bo, work_va_uc);
            ts_igpu_bo_free(&g, work_bo);
        }
        ts_igpu_bo_free(&g, code2_bo);
        ts_igpu_bo_free(&g, karg2_bo);
    }

    (void)ts_igpu_bo_unmap_alias(&g, src_vram, src_va_uc);
    (void)ts_igpu_bo_unmap_alias(&g, dst_vram, dst_va_uc);
    (void)ts_igpu_bo_unmap_alias(&g, src_vram, src_va_noa);
    (void)ts_igpu_bo_unmap_alias(&g, dst_vram, dst_va_noa);
    (void)ts_igpu_bo_unmap_alias(&g, dst_vram, dst_va_wc);

    ts_igpu_close(&g);
    return 0;
}
