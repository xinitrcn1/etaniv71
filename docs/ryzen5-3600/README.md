# Ryzen 5 3600 (Zen 2, NVIDIA RTX 3060 Ti) Measurements

First pass of the CPU and GPU probes on this Ryzen 5 3600 system. One run each, so treat small
differences as noise. Raw output is in [`results/`](results/).

## Platform

- **CPU:** `AMD Ryzen 5 3600 6-Core Processor`, Zen 2 (Matisse), family 23 model 113 stepping 0, microcode `0x8701034`, 6C/12T, L1d 32 KiB/core, L1i 32 KiB/core, L2 512 KiB/core, L3 32 MiB, TSC `3.600 GHz`
- **GPU:** NVIDIA RTX 3060 Ti, PCI `10de:2489` (`nvidia` driver); no AMDGPU device
- **Memory:** 32 GiB RAM
- **Kernel:** Linux `7.3.9-1-cachyos`, CachyOS, governor `performance`, normal user (no root)
- **Build:** `gcc 16.2.1`, `make gcc` C99 builds; `cpu_rdpru_probe32` built freestanding with `gcc -m32 -fno-stack-protector -ffreestanding -static -nostdlib -fno-pie -no-pie`

## What was run

| Probe | Result |
| --- | --- |
| `trefi_probe`, `hedged_read` | Pass |
| `cpu_ud_pf_probe`, `cpu_rdpru_probe`, `cpu_rdpru_probe32` | Pass |
| `ngpu_probe` (direct RM + GPFIFO + QMD v3 + SASS `sm_86`) | Pass (0 CUDA deps, all canaries verified) |
| `igpu_probe` and all other `igpu_*` probes | **Not run, see below** |

There is no AMD GPU or AMDGPU render node here (NVIDIA only), so the
`igpu_*` probes have nothing to open. Direct-to-hardware GPU measurements on the
RTX 3060 Ti use `ngpu_probe` (raw `/dev/nvidiactl` + `/dev/nvidia0` RM ioctls,
VRAM USERD, `AMPERE_USERMODE_A` doorbell, QMD v3.00, embedded `sm_86` SASS).

## 1. DRAM refresh (`trefi_probe`, 20M probes)

Command: `trefi_probe --no-csv --probes 20000000 --trefi-us 7.8 --thresh-mult 3.5 --core 2`

- Median `clflush` latency: `80.0 ns` (288 cycles); threshold `1008` cycles (3.5x median).
- Spikes: `2.55%` (510,435 / 20M), average spike latency `366.5 ns` (min `290.0 ns`, max `2.15 ms`).
- `91.6%` of intervals land on 1T and `97.0%` on 1T–3T harmonics.
- Histogram peak at `7.82 us` (expected `7.80 us`, deviation `0.2%`); wide-scan peak at `7.83 us`.
- **Verdict:** `PERIODIC`, `tREFI` is visible. No rerun with `--trefi-us 3.9` was needed because the wide scan peaks at 7.83 us.

## 2. Hedged reads (`hedged_read --all -n 1000000`)

| Arm | Paired | p50 | p99 | p99.9 | p99.99 | p99.99 vs single | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `single_quiet` | 100% | `80.0 ns` | `370.0 ns` | `420.0 ns` | `480.0 ns` | 1.0x | `70.0 us` |
| `hedged_quiet` | 98.2% | `80.0 ns` | `310.0 ns` | `390.0 ns` | `430.0 ns` | 1.12x | `3.84 us` |
| `single_stress` | 100% | `80.0 ns` | `340.0 ns` | `420.0 ns` | `450.0 ns` | 1.0x | `2.025 ms` |
| `hedged_stress` | 50.7% | `80.0 ns` | `300.0 ns` | `400.0 ns` | `430.0 ns` | 1.05x | `4.75 us` |

Without root the physical addresses are not readable, so it is **not verified**
that the two copies sit on different memory channels (offset 256 B, bit 8, the
defaults). Unpaired samples are dropped from the hedged rows; stress pairing was
only 50.7%. The p99.99 improvement is modest (1.12x quiet, 1.05x stress), while
the worst-case max drops from 70 us to 3.84 us (quiet) and from 2.025 ms to
4.75 us (stress).

## 3. `#UD` before `#PF` (`cpu_ud_pf_probe`)

2,646 forms, 4,449 encodings. This Zen 2 system gives the same pass-1 totals and
the same Pass 2/Pass 3 length-audit results as the Zen 2 Steam Deck
([steamdeck/](../steamdeck/README.md)):

| Pass 1 category | Count |
| --- | --- |
| Premature `#UD` (`SIGILL` before `#PF`) | **1,036** |
| Premature `#GP` (`SI_KERNEL` before `#PF`) | 0 |
| Over-fetch `#PF` (`SIGSEGV` at full length) | 0 (+ 1 standalone prefix `lock`) |
| Compliant `#UD` at full length | 143 |
| Compliant `#GP` at full length | 48 |
| Compliant valid execution | 3,136 |
| Compliant other traps | 19 |
| Skipped full-length execution | 70 |
| `PROT_RW(NX)` vs `PROT_NONE` diffs | 0 |

- Of the 1,036 early `#UD` cases, **1,032 are EVEX** (no AVX-512; every early EVEX stops after 2 bytes) and **4 are `UD0`/`UD1`**.
- `REX` + VEX/EVEX: low registers give 1,354 early `SIGILL`; high registers give 135 early `SIGILL` and 612 over-fetch `SIGSEGV`.
- `8F /1..7` (removed XOP predecode): 7/7 register forms over-fetch by 3 B; 7/7 `[rax+disp32]` forms give a premature `#UD` at 5 B.
- `0F 78` over-fetches by 2 B, `66` + near branch truncates RIP to 16 bits, and valid page-end execution is 3/3 clean.
- The closing `JIT Fault Categorization Summary` in the raw output is fixed text written for Zen 4. Its EVEX map lines do not describe this CPU: pass 2F found 0 cases for every EVEX map. Use the pass-1 totals and per-section results above.

## 4. `RDPRU` (`cpu_rdpru_probe` and `cpu_rdpru_probe32`)

- Supported: CPUID `0x80000008` `EBX[4](RDPRU)=1`, `EDX[31:16](RdpruMaxInput)=1`.
- Allowed `ECX` IDs: only `0` (`MPERF`) and `1` (`APERF`) return nonzero; IDs `>= 2` return 0. The 64-bit sweep covered 65,536 low IDs plus 20,480 high IDs with **0 faults**; the 32-bit sweep covered 65,536 plus 4,096 high IDs with **0 faults**.
- `RCX[63:32]` is ignored and preserved; `RFLAGS` are unchanged (`efl_diff=0`). Results zero the upper 32 bits of `RAX`/`RDX` (and `EAX`/`EDX` in 32-bit mode).
- Spin deltas: `dTSC=1821852`, `dMPERF=1821888`, `dAPERF=2011646`; `MPERF/TSC=1.0000`, `APERF/MPERF=1.104x`.
- Minimum latency (TSC cycles): `RDPRU(0)=72`, `RDPRU(1)=72`, `RDPRU(2)=72`, `RDTSC+LFENCE=108`.
- Prefixes: `66`, `F2`, `F3`, `67`, segment prefixes and `REX` (and combinations) execute; `LOCK`, VEX and EVEX forms give `#UD` with destinations left as poison. 15 bytes executes; 16 bytes gives `#GP` (`trap=13`) with poison untouched.
- Cross-page: splitting `0F 01 FD` at 1/3 or 2/3 gives `#PF` at `RIP+0` with poison untouched; 3/3 executes RDPRU and faults at `RIP+3` with live MPERF. `RW(NX)` and `PROT_NONE` behave identically. The `F0`/VEX prefixed splits end in `#UD`; the 16-byte prefix case faults at splits 1..14 and gives `#GP` at 15/16.
- Cross-cacheline (offsets 60..64): warm latency is `108` cycles at every offset (no line-split penalty); cold `clflush` is `288–324` cycles. Fault ordering at offsets 62 and 63: `RDPRU;UD2` reports `#UD` at +3 with live MPERF, `UD2;RDPRU` reports `#UD` at +0 with poison untouched, `LD[0];RDPRU` reports `#PF` at +0 with poison untouched, and `RDPRU;LD[0]` reports `#PF` at +3 with live MPERF.
- The 32-bit probe confirms the same selector/prefix/fault behavior. In 32-bit mode the `REX` byte values are `INC`/`DEC` instructions (for example `41` increments `ECX` to 1 before RDPRU, selecting `APERF`).

## 5. Direct-hardware NVIDIA GPU (`ngpu_probe`, RTX 3060 Ti `sm_86`)

Command: `build/gcc/ngpu_probe` (raw output in [`results/ngpu_probe.txt`](results/ngpu_probe.txt)).
Zero CUDA / zero `libcuda`: raw RM ioctls (`620.85.02`), `AMPERE_CHANNEL_GPFIFO_A` (`0xc56f`),
`AMPERE_COMPUTE_B` (`0xc7c0`), QMD v3.00, VRAM `USERD` + `AMPERE_USERMODE_A` (`0xc561`) doorbell,
embedded `sm_86` SASS blobs with constant-bank-0 parameter passing (`cbuf0+0x160`).

| Metric | Median | Min | Max | Notes |
| --- | --- | --- | --- | --- |
| `gpu_spin_kernel_ns` | `719,872 ns` | `719,872 ns` | `1,135,616 ns` | 65,536 dependent adds (`442,784 cyc`, `0.615 GHz` idle P-state; boosts to `261 us` @ `1.70 GHz` when warm) |
| `gpu_load_dep_ns` | `315 ns` | `156 ns` | `518 ns` | 4 MiB VRAM dependent load chain (16,384 loads, canary verified) |
| `gpu_load_dep_sysmem_ns` | `922 ns` | `867 ns` | `951 ns` | 4 MiB PCIe snooped sysmem dependent load chain (`+607 ns` / `2.93x` vs VRAM) |
| `gpu_store_membar_ns` | `166 ns` | `166 ns` | `168 ns` | VRAM `st.global` + `membar.gl` (`~160 ns` barrier cost) |
| `gpu_store_plain_ns` | `6 ns` | `6 ns` | `6 ns` | VRAM plain `st.global` throughput (no barrier) |
| `gpu_store_membar_sys_ns` | `167 ns` | `167 ns` | `167 ns` | Sysmem `st.global` + `membar.gl` (stops at GPU global/L2 scope, not PCIe) |
| `gpu_store_plain_sys_ns` | `6 ns` | `6 ns` | `6 ns` | Sysmem plain `st.global` throughput |
| `host_sem_only_sync_ns` | `4,378 ns` | `4,310 ns` | `4,723 ns` | Pure GPFIFO + FE semaphore-release RTT (no QMD, zero ioctl) |
| `host_launch_sync_ns` | `11,406 ns` | `11,218 ns` | `12,337 ns` | Full QMD launch + cache invalidate + completion wait RTT |
| `host_launch_noinv_ns` | `10,413 ns` | `10,305 ns` | `11,040 ns` | QMD launch without shader cache invalidation (`-993 ns` saved) |
| `host_launch_only_ns` | `596 ns` | `588 ns` | `600 ns` | 512-deep back-to-back QMD burst kick rate (per-slot QMD ring) |
| `host_clflush_mapped_ns` | `4 ns` | `4 ns` | `4 ns` | Host `clflush+lfence` per 64 B line on RM sysmem mapping |

- **Hardware notes:** Turing+ `USERD` is allocated in VRAM (`NV01_MEMORY_LOCAL_USER`) and BAR1-mapped via `/dev/nvidia0` (matching `libcuda`); sysmem `USERD` intermittently fails `RM_ALLOC(AMPERE_CHANNEL_GPFIFO_A)` with `NV_ERR_INVALID_ADDRESS` (`30`) when the Linux allocator hands out a physical page outside RM's USERD address window. Each of the 512 rotating pushbuffer slots owns its own 256-byte QMD slot so deep-queue bursts never race with GPU QMD fetch.
