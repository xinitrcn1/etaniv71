# Ryzen 7 5825U (Zen 3, Barcelo Vega iGPU, PCI `1002:15e7`) Measurements

First pass of the CPU and GPU probes on this TrueNAS system. One clean capture per
probe; treat small differences as noise on this live system. Raw output is in
[`results/`](results/).

## Platform

- **CPU:** `AMD Ryzen 7 5825U with Radeon Graphics`, Zen 3 (Barcelo), family 25 model 80 stepping 0, microcode `0xa500011`, 8C/16T, L1d 32 KiB/core, L1i 32 KiB/core, L2 512 KiB/core, L3 16 MiB, TSC `1.996 GHz`
- **GPU:** AMD Barcelo iGPU, PCI `1002:15e7`, `amdgpu` (`renderD128`), family 142, GC `9.0` (gfx90c class), 8 CUs, wave64, compute rings `0xf`, IB align `32/32`, GPU clock counter `100.00 MHz` (`10 ns/tick`), `4096 MiB` VRAM (all CPU-visible), `60195 MiB` GTT
- **Memory:** 58 GiB RAM (live system with background services)
- **Kernel:** Linux `6.18.52-production+truenas`, TrueNAS `27.0.0-RC.1`, governor `performance`, normal user (no root)
- **Build:** static C99 binaries cross-built on the Ryzen 5 3600 system with `gcc 16.2.1`, staged in `/var/tmp` because `/home` and `/tmp` are mounted `noexec`. This system has no C compiler installed.

## What was run

| Probe | Result |
| --- | --- |
| `trefi_probe`, `hedged_read` | Pass (weak `tREFI` signal, see below) |
| `cpu_ud_pf_probe`, `cpu_rdpru_probe`, `cpu_rdpru_probe32` | Pass |
| `igpu_probe` (GTT, VRAM, GTT uncached) | Pass, 0 mismatches (GFX9 PM4 path, run with `sudo`) |
| `igpu_pm4_bench` (PM4, `CP_COHER_CNTL`, `DMA_DATA`, `WAIT_REG_MEM`, wave64 dispatch) | Pass (GFX9 path, run with `sudo`) |
| `igpu_kmd_overhead` (Linux submit decomposition, BO reserve, COMPUTE vs GFX) | Pass (GFX9 wave64 noop path, run with `sudo`) |
| `igpu_iouring_stride` (`io_uring`, DRM syncobj/eventfd, 1-ring vs 4-ring strides) | Pass (GFX9 wave64 noop path, run with `sudo`) |
| Remaining `igpu_*` probes (`igpu_trefi`, `igpu_uarch`, `igpu_pipe`, etc.) | **Refused:** require GC 11.x (GFX11/RDNA 3 shader code); `igpu_trefi` verified to refuse on this GFX9 part |

`igpu_probe`, `igpu_pm4_bench`, `igpu_kmd_overhead`, and `igpu_iouring_stride`
support GFX9-GFX11 directly: on GFX9 they emit the 6-body-dword `PKT3_ACQUIRE_MEM`
packet with GFX9 `CP_COHER_CNTL` values (`GL2_WB_INV` -> `0x88C40000`) and wave64
compute dispatches (`s_endpgm = 0xBF810000`). The render node is `root:render`
0660 and the user is not in `render`, so the GPU runs above used `sudo` (password
provided by the operator); no group or ACL changes were made. All probes that
submit GFX11 shader code (`ts_rdna3.h`) refuse to run unless the compute IP
reports GC 11.x; on this part (GC 9.0) they exit before any BO allocation or
command submission.

## 1. DRAM refresh (`trefi_probe`, 20M probes)

Command: `trefi_probe --no-csv --probes 20000000 --trefi-us 7.8 --thresh-mult 3.5 --core 2`

- Median `clflush` latency: `150.3 ns` (300 cycles); threshold `1050` cycles (3.5x median).
- Spikes: `4.70%` (940,669 / 20M), average spike latency `714.5 ns` (min `531.0 ns`, max `123.9 us`).
- Only `12.1%` of intervals land on 1T (`21.1%` on 1T–3T harmonics); `78.9%` are other intervals.
- Histogram peak near 1T: `7.78 us` (expected `7.80 us`, deviation `0.2%`, count 3,550); wide-scan peak at `1.77 us` (count 7,626).
- **Verdict:** `WEAK SIGNAL -- 21% at harmonics (borderline)`. The expected 7.8 us line is weak and the broad 1.77 us peak dominates the wide scan. No `--trefi-us 3.9` rerun was done because no 3.9 us peak appeared. Treat this as inconclusive on a live TrueNAS system rather than evidence that refresh is absent.

## 2. Hedged reads (`hedged_read --all -n 1000000`)

| Arm | Paired | p50 | p99 | p99.9 | p99.99 | p99.99 vs single | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `single_quiet` | 100% | `160.3 ns` | `631.2 ns` | `831.6 ns` | `1262.5 ns` | 1.0x | `62.8 us` |
| `hedged_quiet` | 81.5% | `160.3 ns` | `440.9 ns` | `651.3 ns` | `821.6 ns` | 1.54x | `17.7 us` |
| `single_stress` | 100% | `170.3 ns` | `661.3 ns` | `861.7 ns` | `1523.0 ns` | 1.0x | `82.1 us` |
| `hedged_stress` | 79.3% | `160.3 ns` | `501.0 ns` | `671.3 ns` | `791.5 ns` | 1.92x | `22.8 us` |

Without root the physical addresses are not readable, so it is **not verified**
that the two copies sit on different memory channels (offset 256 B, bit 8, the
defaults). Unpaired samples are dropped from the hedged rows. On this live TrueNAS system
the hedged p99.99 is 1.54x better in quiet and 1.92x better in stress, and the
maximum drops from 62.8 us to 17.7 us (quiet) and from 82.1 us to 22.8 us
(stress). Absolute latencies are load-sensitive.

## 3. `#UD` before `#PF` (`cpu_ud_pf_probe`)

2,646 forms, 4,449 encodings, compared with Zen 2 and Zen 4:

| Pass 1 category | Ryzen 7 5825U (Zen 3) | Zen 2 (Ryzen 5 3600 / Deck) | Zen 4 |
| --- | --- | --- | --- |
| Premature `#UD` (`SIGILL` before `#PF`) | **1,036** | 1,036 | 4 |
| Premature `#GP` (`SI_KERNEL` before `#PF`) | 0 | 0 | 0 |
| Over-fetch `#PF` (`SIGSEGV` at full length) | 0 (+ 1 standalone `lock`) | 0 (+ 1 standalone `lock`) | 0 |
| Compliant `#UD` at full length | **129** | 143 | 143 |
| Compliant `#GP` at full length | **52** | 48 | 48 |
| Compliant valid execution | **3,146** | 3,136 | 3,136 |
| Compliant other traps | 19 | 19 | 19 |
| Skipped full-length execution | 70 | 70 | 70 |
| `PROT_RW(NX)` vs `PROT_NONE` diffs | 0 | 0 | 0 |

- Early `#UD`: 1,032 EVEX (no AVX-512; stops after 2 bytes) + 4 `UD0`/`UD1`.
- Relative to Zen 2, Zen 3 moves 14 forms out of full-length `#UD`: 10 become valid execution and 4 become full-length `#GP`.
- The Pass 2/Pass 3 length audit is otherwise identical to Zen 2/Steam Deck: `REX` + VEX/EVEX gives 1,354 early `SIGILL` with low regs and 135 early `SIGILL` + 612 over-fetch `SIGSEGV` with high regs; `8F /1..7` over-fetches 7/7 in register form and gives premature `#UD` 7/7 for `[rax+disp32]`; `0F 78` over-fetches 2 B; `66` + near branch truncates RIP to 16 bits; valid page-end execution is 3/3 clean.
- The closing `JIT Fault Categorization Summary` is fixed Zen 4 text. Its EVEX map lines do not apply here: pass 2F found 0 cases for every EVEX map.

## 4. `RDPRU` (`cpu_rdpru_probe` and `cpu_rdpru_probe32`)

- Supported: CPUID `0x80000008` `EBX[4](RDPRU)=1`, `EDX[31:16](RdpruMaxInput)=1`.
- Allowed `ECX` IDs: only `0` (`MPERF`) and `1` (`APERF`) return nonzero; IDs `>= 2` return 0. The 64-bit sweep covered 65,536 low IDs plus 20,480 high IDs with **0 faults**; the 32-bit sweep covered 65,536 plus 4,096 high IDs with **0 faults**.
- `RCX[63:32]` is ignored and preserved; `RFLAGS` are unchanged (`efl_diff=0`). Results zero the upper 32 bits of `RAX`/`RDX` (and `EAX`/`EDX` in 32-bit mode).
- Spin deltas: `dTSC=2244060`, `dMPERF=2244080`, `dAPERF=2000212`; `MPERF/TSC=1.0000`, `APERF/MPERF=0.891x`.
- Minimum latency (TSC cycles): `RDPRU(0)=100`, `RDPRU(1)=80`, `RDPRU(2)=80`, `RDTSC+LFENCE=120`.
- Prefixes: `66`, `F2`, `F3`, `67`, segment prefixes and `REX` (and combinations) execute; `LOCK`, VEX and EVEX forms give `#UD` with destinations left as poison. 15 bytes executes; 16 bytes gives `#GP` (`trap=13`) with poison untouched.
- Cross-page: splitting `0F 01 FD` at 1/3 or 2/3 gives `#PF` at `RIP+0` with poison untouched; 3/3 executes RDPRU and faults at `RIP+3` with live MPERF. `RW(NX)` and `PROT_NONE` behave identically. The `F0`/VEX prefixed splits end in `#UD`; the 16-byte prefix case faults at splits 1..14 and gives `#GP` at 15/16.
- Cross-cacheline (offsets 60..64): warm latency is `140` cycles at every offset (no line-split penalty); cold `clflush` is `260–280` cycles. Fault ordering at offsets 62 and 63: `RDPRU;UD2` reports `#UD` at +3 with live MPERF, `UD2;RDPRU` reports `#UD` at +0 with poison untouched, `LD[0];RDPRU` reports `#PF` at +0 with poison untouched, and `RDPRU;LD[0]` reports `#PF` at +3 with live MPERF.
- The 32-bit probe confirms the same selector/prefix/fault behavior. In 32-bit mode the `REX` byte values are `INC`/`DEC` instructions (for example `41` increments `ECX` to 1 before RDPRU, selecting `APERF`).

## 5. iGPU PM4 writes (`igpu_probe`, 256 writes + flushes)

Commands: `sudo igpu_probe -d /dev/dri/renderD128`, `... --domain vram`, and
`... --uncached` (500,000 CPU `clflush` probes).

| Target | GPU time per write + flush | Host submit + wait | CPU `clflush` read: median | p99 | p99.9 |
| --- | --- | --- | --- | --- | --- |
| GTT | `3330.5 ns` | `1873.3 us` | `110.2 ns` | `521.0 ns` | `561.1 ns` |
| VRAM | `2840.9 ns` | `1734.9 us` | `140.3 ns` | `531.0 ns` | `611.2 ns` |
| GTT, `MTYPE_UC` | `2389.7 ns` | `1635.6 us` | `120.2 ns` | `511.0 ns` | `551.1 ns` |

- All three runs passed with 0 mismatches, both for the magic/sentinel values and
  all 256 direct PM4 writes. No new `amdgpu` errors appeared in `dmesg`.
- The 100 MHz GPU clock counter has 10 ns ticks. Write+flush times here are
  roughly half the Ryzen 5 3550H's (~6.2-6.4 us), consistent with the higher
  counter rate and a live system.
- Unlike the Ryzen 5 3550H, `MTYPE_UC` was the *fastest* target here
  (`2389.7 ns` vs `3330.5 ns` for NC GTT). CPU reads from VRAM have a median
  ~27% higher than from GTT (140.3 vs 110.2 ns).
- The `clflush` spikes concentrate on 2T harmonics (~7.8 us), matching the weak
  `tREFI` signal seen in section 1.

## 6. Deeper GFX9 PM4, `CP_COHER_CNTL`, `DMA_DATA`, Doorbell & Wave64 Dispatch (`igpu_pm4_bench`)

Command: `sudo igpu_pm4_bench` (raw output in [`results/igpu_pm4_bench.txt`](results/igpu_pm4_bench.txt)).

| Operation (GC 9.0, 100 MHz RT clock) | Median | Notes |
| --- | --- | --- |
| `PKT3_NOP` (1 DW) | `60.0 ns/pkt` | 256/IB |
| `PKT3_WRITE_DATA` (32-bit, `WR_CONFIRM`) | `149.5 ns/pkt` | 256/IB |
| `PKT3_COPY_DATA` (64-bit mem->mem) | `425.2 ns/pkt` | 256/IB |
| `PKT3_EVENT_WRITE` (`CS_PARTIAL_FLUSH`) | `58.8 ns/pkt` | 256/IB |
| `ACQUIRE_MEM GL0/GL1_INV` (`0x88400000`) | `167.3 ns/pkt` | Same for `ICACHE_INV` (`166.7 ns`) |
| `ACQUIRE_MEM GL2_WB` (`0x80040008`, WB only) | `340.8 ns/pkt` | L2 writeback without invalidate |
| `ACQUIRE_MEM GL2_WB_INV` (`0x88C40000`) / `ALL_INV` | `400.8 ns/pkt` | Full and range-scoped (4 KiB / 64 KiB) identical (`400.9 ns`) on clean L2 |
| `PKT3_DMA_DATA` 1 MiB VRAM fill / copy | `45.4 GB/s` / `19.8 GB/s` | 64 KiB: `25.6` / `16.2 GB/s`; 256 KiB: `39.7` / `19.7 GB/s` |
| `PKT3_DMA_DATA` 1 MiB GTT fill / copy | `38.3 GB/s` / `13.0 GB/s` | VRAM copy is `1.52x` faster than GTT |
| `WAIT_REG_MEM -> WRITE_DATA` doorbell RTT | `33.94 us` (min `32.41 us`) | 256-iter zero-ioctl ring-trap doorbell |
| Wave64 noop dispatch (N=1 -> N=256 pipelined) | `440.0 ns` -> `65.9 ns/disp` | 1 setup, no per-dispatch flush (`6.7x` amortization) |
| Wave64 noop dispatch (per-dispatch flush + L0/L1 inv) | `720.0 ns` -> `440.8 ns/disp` | `6.7x` slower than pipelined back-to-back dispatches |

## 7. Linux KMD Submit Overhead & `io_uring`/Syncobj Strides (`igpu_kmd_overhead`, `igpu_iouring_stride`)

Commands: `sudo igpu_kmd_overhead` ([`results/igpu_kmd_overhead.txt`](results/igpu_kmd_overhead.txt))
and `sudo igpu_iouring_stride` ([`results/igpu_iouring_stride.txt`](results/igpu_iouring_stride.txt)).

- **Submit round-trip (`igpu_kmd_overhead`):**
  - Warm `AMDGPU_CS` ioctl: `p50 = 9.22 us`; warm `CS + WAIT_CS` total RTT: `p50 = 35.27 us` (GPU noop exec `0.80 us`); warm `CS + CPU spin` RTT: `p50 = 18.65 us` (min `15.78 us`).
  - Cold (2 ms idle) `CS + WAIT_CS`: `p50 = 311.28 us` (GFXOFF wake).
  - `AMDGPU_HW_IP_COMPUTE` vs `AMDGPU_HW_IP_GFX` (NOP IB): identical (`36.11 us` vs `36.74 us`).
  - BO reservation cost: `9.08–16.62 us` (0–4 BOs) rising to `21.23 us` at 12 BOs.
- **`io_uring` & syncobj strides (`igpu_iouring_stride`):**
  - `io_uring_setup` is available (`default`, `SINGLE_ISSUER|COOP`, `DEFER_TASKRUN`, `SQPOLL`); `IORING_OP_URING_CMD` on `/dev/dri/renderD128` returns `-95` (`EOPNOTSUPP`).
  - Per-primitive p50: `SYNCOBJ_CREATE+DESTROY` `6.15 us`, `SYNCOBJ_RESET` `4.19 us`, `SYNCOBJ_EVENTFD` `4.33 us`, `SYNC_FILE` export+close `5.66 us`.
  - Peak throughput: **1-ring** `93.2 k/s` (`GTT_SPIN` N=16) / `92.2 k/s` (`io_uring POLL_ADD` N=32); **4-ring** `134.7 k/s` (`AMDGPU_WAIT_CS` N=64, `7.43 us/IB`) and `134.1 k/s` (`GTT_SPIN` N=32, `7.46 us/IB`).
