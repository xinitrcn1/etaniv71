# Ryzen 5 3550H (Zen+, Picasso Vega + NVIDIA GTX 1050) Measurements

First pass of the CPU and GPU probes on this Ryzen 5 3550H system. One run each, so treat
small differences as noise. Raw output is in [`results/`](results/).

## Platform

- **CPU:** `AMD Ryzen 5 3550H with Radeon Vega Mobile Gfx`, Zen+ (Picasso/Raven 2), family 23 model 24 stepping 1, microcode `0x8108109`, 4C/8T, L1d 32 KiB/core, L1i 64 KiB/core, L2 512 KiB/core, L3 4 MiB, TSC `2.096 GHz`
- **GPU:** AMD Picasso Vega iGPU, PCI `1002:15d8`, `amdgpu`, family 142, GC `9.0`, 8 CUs, wave64, compute rings `0xf`, IB align `32/32`, GPU clock counter `25.00 MHz` (`40 ns/tick`), `2048 MiB` VRAM (all CPU-visible), `6919 MiB` GTT; NVIDIA GTX 1050, PCI `10de:1c91`, `nvidia`
- **Memory:** 13 GiB RAM
- **Kernel:** Linux `7.3.9-1-cachyos`, CachyOS, governor `performance`, normal user (no root)
- **Build:** static C99 binaries built on the Ryzen 5 3600 system with `gcc 16.2.1`

## What was run

| Probe | Result |
| --- | --- |
| `trefi_probe`, `hedged_read` | Pass (no periodic `tREFI` signal, see below) |
| `cpu_ud_pf_probe` | Pass |
| `cpu_rdpru_probe` | **Partial:** RDPRU is unsupported; probe hangs at the unguarded raw MPERF read in Section 2, captured with a 4 s timeout |
| `cpu_rdpru_probe32` | Pass (complete unsupported-CPU characterization) |
| `igpu_probe` (GTT, VRAM, GTT uncached) | Pass, 0 mismatches (GFX9 PM4 path) |
| `igpu_pm4_bench` (PM4, `CP_COHER_CNTL`, `DMA_DATA`, `WAIT_REG_MEM`, wave64 dispatch) | Pass (GFX9 path) |
| `igpu_kmd_overhead` (Linux submit decomposition, BO reserve, COMPUTE vs GFX) | Pass (GFX9 wave64 noop path) |
| `igpu_iouring_stride` (`io_uring`, DRM syncobj/eventfd, 1-ring vs 4-ring strides) | Pass (GFX9 wave64 noop path) |
| `ngpu_probe` (direct RM + GPFIFO + QMD v2.01 + SASS `sm_61`) | Pass (0 CUDA deps, all canaries verified) |
| Remaining `igpu_*` probes (`igpu_trefi`, `igpu_uarch`, `igpu_pipe`, etc.) | **Refused:** require GC 11.x (GFX11/RDNA 3 shader code); no shader or PM4 submitted |

`igpu_probe`, `igpu_pm4_bench`, `igpu_kmd_overhead`, and `igpu_iouring_stride`
support GFX9-GFX11 directly (6-body-dword `PKT3_ACQUIRE_MEM` with GFX9
`CP_COHER_CNTL` and wave64 compute dispatches). All probes that submit GFX11
shader code (`ts_rdna3.h`) refuse to run unless the compute IP reports GC 11.x,
exiting before any BO allocation or command submission. Direct-to-hardware
measurements on the NVIDIA GTX 1050 use `ngpu_probe` (raw RM ioctls + QMD v2.01
+ `sm_61` SASS).

## 1. DRAM refresh (`trefi_probe`, 20M probes)

Command: `trefi_probe --no-csv --probes 20000000 --trefi-us 7.8 --thresh-mult 3.5 --core 2`

- Median `clflush` latency: `120.2 ns` (252 cycles); threshold `882` cycles (3.5x median).
- Spikes: only `0.026%` (5,247 / 20M), average spike latency `6.72 us` (min `0.43 us`, max `161.3 us`).
- Only `1.4%` of intervals land on 1T and `4.2%` on 1T–3T harmonics; `95.8%` are other intervals.
- Histogram peak near 1T: `7.90 us` (expected `7.80 us`, deviation `1.3%`, count 8); wide-scan peak at `15.62 us` (count 11).
- **Verdict:** `NO PERIODIC SIGNAL -- 4% at harmonics`. The very small spike count makes the histogram noisy, and no clear 7.8 us line appears with this threshold. No `--trefi-us 3.9` rerun was done because the wide scan does not peak near 3.9 us.

## 2. Hedged reads (`hedged_read --all -n 1000000`)

| Arm | Paired | p50 | p99 | p99.9 | p99.99 | p99.99 vs single | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `single_quiet` | 100% | `120.2 ns` | `320.6 ns` | `390.7 ns` | `13014.2 ns` | 1.0x | `25.4 us` |
| `hedged_quiet` | 96.9% | `120.2 ns` | `320.6 ns` | `320.6 ns` | `410.8 ns` | **31.7x** | `14.5 us` |
| `single_stress` | 100% | `90.2 ns` | `380.7 ns` | `430.8 ns` | `490.9 ns` | 1.0x | `2.032 ms` |
| `hedged_stress` | 97.8% | `90.2 ns` | `320.6 ns` | `390.7 ns` | `430.8 ns` | 1.14x | `2.019 ms` |

Without root the physical addresses are not readable, so it is **not verified**
that the two copies sit on different memory channels (offset 256 B, bit 8, the
defaults). Unpaired samples are dropped from the hedged rows. In quiet the
hedged p99.99 drops from 13.0 us to 0.41 us (31.7x) and max from 25.4 us to
14.5 us. Under stress p99.99 improves 1.14x, while a rare ~2 ms outlier remains
in both single and hedged rows.

## 3. `#UD` before `#PF` (`cpu_ud_pf_probe`)

2,646 forms, 4,449 encodings, compared with Zen 2 and Zen 4:

| Pass 1 category | Ryzen 5 3550H (Zen+) | Zen 2 (Ryzen 5 3600 / Deck) | Zen 4 |
| --- | --- | --- | --- |
| Premature `#UD` (`SIGILL` before `#PF`) | **1,036** | 1,036 | 4 |
| Premature `#GP` (`SI_KERNEL` before `#PF`) | 0 | 0 | 0 |
| Over-fetch `#PF` (`SIGSEGV` at full length) | 0 (+ 1 standalone `lock`) | 0 (+ 1 standalone `lock`) | 0 |
| Compliant `#UD` at full length | **145** | 143 | 143 |
| Compliant `#GP` at full length | 48 | 48 | 48 |
| Compliant valid execution | **3,134** | 3,136 | 3,136 |
| Compliant other traps | 19 | 19 | 19 |
| Skipped full-length execution | 70 | 70 | 70 |
| `PROT_RW(NX)` vs `PROT_NONE` diffs | 0 | 0 | 0 |

- Early `#UD`: 1,032 EVEX (no AVX-512; stops after 2 bytes) + 4 `UD0`/`UD1`.
- The one Pass 2 difference from Zen 2/Zen 3/Zen 4 is `8F /1..7` (removed XOP predecode): on this Zen+ part it reports **0/7 over-fetch** in register form and **0/7 premature `#UD`** for `[rax+disp32]`. The hardware decodes these at their architectural length; the predecode side effects seen on later AMD cores are absent.
- Everything else matches Zen 2/Steam Deck: `REX` + VEX/EVEX gives 1,354 early `SIGILL` with low regs and 135 early `SIGILL` + 612 over-fetch `SIGSEGV` with high regs; `0F 78` over-fetches 2 B; `66` + near branch truncates RIP to 16 bits; valid page-end execution is 3/3 clean.
- The closing `JIT Fault Categorization Summary` is fixed Zen 4 text. Its EVEX map lines and the 8F XOP claim do not apply here: pass 2F found 0 cases for every EVEX map, and the 8F audit found 0/7.

## 4. `RDPRU` (`cpu_rdpru_probe` partial, `cpu_rdpru_probe32` complete)

- **Unsupported:** CPUID `0x80000008` `EBX[4](RDPRU)=0`, `EDX[31:16](RdpruMaxInput)=0`.
- 64-bit probe: Section 1 swept 65,536 low IDs and 20,480 high IDs, all with `SIGILL` and **0 nonzero** results. In Section 2 all eight guarded `RCX` tests report `sig=4` with poison `RAX`/`RDX` untouched, `RCX` unchanged and `efl_diff=0`. The probe then hangs in the unguarded raw `RDPRU(MPERF)` read of the spin block because the signal handler longjmps to a stale `jmp_buf`; the captured file is the partial output up to that point (timeout 4 s).
- 32-bit probe (runs to completion): low sweep 65,536 faults, high `4 x 1024` sweep 4,096 faults; `RCX` tests for `0`, `1`, `2`, `0x80000000` and `0xffffffff` all `sig=4` with poison untouched and `efl_diff=0`.
- Prefixes in 32-bit mode: all forms (`NP`, `66`, `F3`, `F2`, `F0`, `67`, segments, VEX/EVEX) give `#UD` with poison untouched. The `40`/`41`/`48` bytes are 32-bit `INC`/`DEC` instructions and visibly modify `EAX`/`ECX` before the trailing `#UD` (for example `40 0F 01 FD` leaves `EAX=deadbef0`). 15 bytes gives `#UD`; 16 bytes gives `#GP` (`trap=13`).
- Cross-page in 32-bit mode: splits 1/3 and 2/3 give `#PF` at `EIP+0` with poison untouched; split 3/3 gives `#UD` at `EIP+0` (the whole instruction is on the RX page and faults before the next page is fetched). The 16-byte prefix case gives `#PF` at splits 1..14 and `#GP` at 15/16.
- Cross-cacheline in 32-bit mode: offsets 62 and 63 give `#UD`; `RDPRU;UD2` and `UD2;RDPRU` both report `#UD` at +0 with poison untouched because RDPRU itself faults immediately.

## 5. iGPU PM4 writes (`igpu_probe`, 256 writes + flushes)

Commands: `igpu_probe -d /dev/dri/renderD128`, `... --domain vram`, and
`... --uncached` (500,000 CPU `clflush` probes).

| Target | GPU time per write + flush | Host submit + wait | CPU `clflush` read: median | p99 | p99.9 |
| --- | --- | --- | --- | --- | --- |
| GTT | `6360.0 ns` | `2297.1 us` | `120.2 ns` | `320.6 ns` | `400.8 ns` |
| VRAM | `6245.6 ns` | `2569.6 us` | `150.3 ns` | `330.6 ns` | `440.8 ns` |
| GTT, `MTYPE_UC` | `6203.1 ns` | `2423.0 us` | `120.2 ns` | `320.6 ns` | `370.7 ns` |

- All three runs passed with 0 mismatches, both for the magic/sentinel values and
  all 256 direct PM4 writes.
- The 25 MHz GPU clock counter has 40 ns ticks, so the EOP deltas are coarse
  (about 40k ticks over 256 writes). The write+flush times are roughly 12x the
  Steam Deck's ~530 ns; this single run does not isolate the cause.
- CPU reads from VRAM have a median 25% higher than from GTT (150.3 vs
  120.2 ns). Unlike the Deck, `MTYPE_UC` did not increase the measured GPU
  write+flush time here.

## 6. Direct-hardware NVIDIA GPU (`ngpu_probe`, GTX 1050 `sm_61`)

Command: `ngpu_probe` (raw output in [`results/ngpu_probe.txt`](results/ngpu_probe.txt)).
Zero CUDA / zero `libcuda`: raw RM ioctls (`580.196.11`), `PASCAL_CHANNEL_GPFIFO_A` (`0xc06f`),
`PASCAL_COMPUTE_B` (`0xc1c0`), QMD v2.01 (`NVC1C0_QMDV02_01`), channel BAR1 `USERD` doorbell
(mapped via `/dev/nvidia0`), `< 4 GiB` `FIXED_TRUE` VA placement for 32-bit `PROGRAM_OFFSET`,
embedded `sm_61` SASS blobs (`cbuf0+0x140`).

| Metric | Median | Min | Max | Notes |
| --- | --- | --- | --- | --- |
| `gpu_spin_kernel_ns` | `415,744 ns` | `413,696 ns` | `3,934,208 ns` | 65,536 dependent adds (`558,834 cyc`, `1.344 GHz`) |
| `gpu_load_dep_ns` | `284 ns` | `268 ns` | `286 ns` | 4 MiB VRAM dependent load chain (16,384 loads, canary verified) |
| `gpu_load_dep_sysmem_ns` | `1,075 ns` | `1,053 ns` | `1,089 ns` | 4 MiB PCIe snooped sysmem dependent load chain (`+791 ns` / `3.79x` vs VRAM) |
| `gpu_store_membar_ns` | `175 ns` | `175 ns` | `175 ns` | VRAM `st.global` + `membar.gl` (`~166 ns` barrier cost) |
| `gpu_store_plain_ns` | `9 ns` | `9 ns` | `9 ns` | VRAM plain `st.global` throughput (no barrier) |
| `gpu_store_membar_sys_ns` | `175 ns` | `156 ns` | `175 ns` | Sysmem `st.global` + `membar.gl` (stops at GPU global/L2 scope) |
| `gpu_store_plain_sys_ns` | `12 ns` | `11 ns` | `12 ns` | Sysmem plain `st.global` throughput |
| `host_sem_only_sync_ns` | `4,675 ns` | `4,658 ns` | `4,698 ns` | Pure GPFIFO + FE semaphore-release RTT (no QMD, zero ioctl) |
| `host_launch_sync_ns` | `14,536 ns` | `14,517 ns` | `14,703 ns` | Full QMD launch + cache invalidate + completion wait RTT |
| `host_launch_noinv_ns` | `11,899 ns` | `11,737 ns` | `11,904 ns` | QMD launch without shader cache invalidation (`-2,637 ns` saved) |
| `host_launch_only_ns` | `488 ns` | `488 ns` | `512 ns` | 512-deep back-to-back QMD burst kick rate (BAR1 USERD write) |
| `host_clflush_mapped_ns` | `6 ns` | `6 ns` | `6 ns` | Host `clflush+lfence` per 64 B line on RM sysmem mapping |

- **Pascal vs Ampere highlights:** Pure GPFIFO semaphore RTT is nearly identical (`4.68 us` vs `4.38 us`), and BAR1 `USERD` burst kicks (`488 ns`) are slightly faster than Ampere's `USERD` + `USERMODE` doorbell (`596 ns`), while Pascal's shader-cache invalidation on launch costs `2.64 us` vs `0.99 us` on Ampere. On both GPUs, `membar.gl` costs `~160–166 ns` and stops at GPU global/L2 scope regardless of VRAM vs PCIe sysmem target.

## 7. Deeper GFX9 PM4, `CP_COHER_CNTL`, `DMA_DATA`, Doorbell & Wave64 Dispatch (`igpu_pm4_bench`)

Command: `igpu_pm4_bench` (raw output in [`results/igpu_pm4_bench.txt`](results/igpu_pm4_bench.txt)).

| Operation (GC 9.0, 25 MHz RT clock) | Median | Notes |
| --- | --- | --- |
| `PKT3_NOP` (1 DW) | `208.8 ns/pkt` | 256/IB (`3.48x` slower than Barcelo Vega) |
| `PKT3_WRITE_DATA` (32-bit, `WR_CONFIRM`) | `1,750.6 ns/pkt` | 256/IB |
| `PKT3_COPY_DATA` (64-bit mem->mem) | `3,741.2 ns/pkt` | 256/IB |
| `PKT3_EVENT_WRITE` (`CS_PARTIAL_FLUSH`) | `817.5 ns/pkt` | 256/IB |
| `ACQUIRE_MEM GL0/GL1_INV` (`0x88400000`) | `1,832.5 ns/pkt` | Same for `ICACHE_INV` (`1,832.5 ns`) |
| `ACQUIRE_MEM GL2_WB` (`0x80040008`, WB only) | `3,405.6 ns/pkt` | L2 writeback without invalidate |
| `ACQUIRE_MEM GL2_WB_INV` (`0x88C40000`) / `ALL_INV` | `4,079.4 ns/pkt` | Full and range-scoped (4 KiB / 64 KiB) identical (`4,080 ns`) on clean L2 |
| `PKT3_DMA_DATA` 256 KiB / 1 MiB fill | `9.7 GB/s` / `6.8 GB/s` | VRAM and GTT identical (`5.3 GB/s` 1 MiB copy) |
| `WAIT_REG_MEM -> WRITE_DATA` doorbell RTT | `6.08 us` (min `4.26 us`) | 256-iter zero-ioctl ring-trap doorbell (`319x` faster than `COMPUTE` `cs+wait`!) |
| Wave64 noop dispatch (N=1 -> N=256 pipelined) | `23,360 ns` -> `666.9 ns/disp` | 1 setup, no per-dispatch flush (`35.0x` amortization) |
| Wave64 noop dispatch (per-dispatch flush + L0/L1 inv) | `25,280 ns` -> `4,281.9 ns/disp` | `6.4x` slower than pipelined back-to-back dispatches |

## 8. Linux KMD Submit Overhead & `io_uring`/Syncobj Strides (`igpu_kmd_overhead`, `igpu_iouring_stride`)

Commands: `igpu_kmd_overhead` ([`results/igpu_kmd_overhead.txt`](results/igpu_kmd_overhead.txt))
and `igpu_iouring_stride` ([`results/igpu_iouring_stride.txt`](results/igpu_iouring_stride.txt)).

- **Key Picasso Vega finding (`COMPUTE` vs `GFX` ring):**
  - `AMDGPU_HW_IP_COMPUTE` (NOP IB): `cs_ioctl p50 = 17.67 us`, but `cs+wait p50 = 1,938.66 us` (~1.94 ms per submit!).
  - `AMDGPU_HW_IP_GFX` (NOP IB): `cs_ioctl p50 = 19.21 us`, `cs+wait p50 = 82.90 us` (**`23.4x` faster** than the compute ring!).
  - Warm `COMPUTE` noop-shader `CS + WAIT_CS` RTT is `1,979.94 us` (`GPU IB exec = 23.36 us`); `CS + CPU spin` RTT is `1,956.47 us` (min `97.22 us`).
  - BO reservation cost scales from `14.39 us` (0 BOs) to `25.21 us` (12 BOs).
- **`io_uring` & syncobj strides (`igpu_iouring_stride`):**
  - `io_uring_setup` is available (`default`, `SINGLE_ISSUER|COOP`, `DEFER_TASKRUN`, `SQPOLL`); `IORING_OP_URING_CMD` returns `-95` (`EOPNOTSUPP`).
  - Per-primitive p50: `SYNCOBJ_CREATE+DESTROY` `7.54 us`, `SYNCOBJ_RESET` `4.68 us`, `SYNCOBJ_EVENTFD` `5.66 us`, `SYNC_FILE` export+close `10.34 us`.
  - Because single-ring compute submissions hit the ~1.9 ms MEC stall, 1-ring throughput saturates at `0.5–1.0 k/s`, while 4-ring pipelining peaks at `40.1 k/s` (`GTT_SPIN` N=8, `24.97 us/IB`) and `9.5–9.8 k/s` with kernel waits (`AMDGPU_WAIT_CS` N=8 / `io_uring POLL_ADD` N=64).
