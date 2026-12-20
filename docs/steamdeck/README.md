# Steam Deck (Zen 2 + RDNA 2, PCI `1002:1435`) Measurements

First pass of the probes on a Steam Deck. One run each, so treat small
differences as noise. Raw output is in [`results/`](results/).

## Platform

- **CPU:** `AMD Custom APU 0932`, Zen 2, family 23 model 145 stepping 0, microcode `0x8901007`, TSC `2.80 GHz`
- **GPU:** PCI `1002:1435`, `AMDGPU_FAMILY` 144, `8` CUs, compute rings `0xf`, IB align `32/32`, GPU clock counter `100.00 MHz` (`10 ns/tick`)
- **Memory:** `1024 MiB` VRAM carveout (all CPU-visible), `8192 MiB` GTT
- **Kernel:** Linux `7.3.9-valve1-1-neptune-73`, governor `performance`, on AC, screen off, no game running
- **Build:** `gcc -std=c99 -O2 -static`, normal user (no root, no container)

The kernel reports the GPU as `GC 10.0` through the compute IP query; the chip is RDNA 2 (GFX10.3).

## What was run

| Probe | Result |
| --- | --- |
| `igpu_probe` (GTT, VRAM, GTT uncached) | Pass, 0 mismatches, no `amdgpu` errors in the kernel log |
| `trefi_probe`, `hedged_read` | Pass |
| `cpu_ud_pf_probe`, `cpu_rdpru_probe` | Pass |
| `cpu_rdpru_probe32` | Not run |
| All other `igpu_*` probes | **Not run, see below** |

**The other `igpu_*` probes were not run on the Deck.** They include
`ts_rdna3.h`, which emits RDNA 3 (GFX11) machine code, and RDNA 2 encodes
instructions differently. They now check the compute IP generation first and
refuse to run unless it reports GC 11.x, so on the Deck (GC 10.0) they exit
before allocating BOs or submitting commands. They still need an RDNA 2 shader
emitter before they can be run here. `igpu_probe` supports GFX9-GFX11 PM4 and
was re-verified on the Deck (0 mismatches) after the generation-aware
`PKT3_ACQUIRE_MEM` change.

## 1. GPU PM4 writes (`igpu_probe`, 256 writes + flushes)

| Target | GPU time per write + flush | Host submit + wait | CPU `clflush` read: median | p99 | p99.9 |
| --- | --- | --- | --- | --- | --- |
| GTT | `530.0 ns` | `2558.9 us` | `120.0 ns` | `340.1 ns` | `400.1 ns` |
| VRAM | `498.1 ns` | `2745.9 us` | `190.0 ns` | `380.1 ns` | `470.1 ns` |
| GTT, `MTYPE_UC` | `706.1 ns` | `2647.8 us` | `120.0 ns` | `340.1 ns` | `390.1 ns` |

- Uncached GTT costs about 33% more per write + flush than normal GTT.
- CPU reads from VRAM have a median about 58% higher than from GTT.
- A 4-write submit took `2727.2 us`, as long as 256 writes. The host time is
  therefore almost all submission and wake-up, not GPU work. Possibly the
  GFXOFF wake described in [05](../05-linux-submit-overhead-and-strides.md); not isolated here.

## 2. DRAM refresh (`trefi_probe -c 2 -t 3.9`, 20M probes)

- Refresh interval: histogram peak at **`3.91 us`** (expected `3.90 us`), wide scan `3.93 us`.
- `96.4%` of spike intervals fall on 1T and `98.4%` on 1T to 3T.
- Spikes are `7.16%` of probes and average `304.8 ns`, against a `120.3 ns` median.
- Use `-t 3.9` on the Deck. With the default `7.8 us` the tool prints
  `NO PERIODIC SIGNAL`, although its wide scan still peaks at `3.93 us`.

## 3. Hedged reads (`hedged_read --all -n 1000000`)

| Arm | Paired | p50 | p99 | p99.9 | p99.99 | p99.99 vs single |
| --- | --- | --- | --- | --- | --- | --- |
| `single_quiet` | 100% | `120.0 ns` | `400.1 ns` | `410.1 ns` | `5071.1 ns` | 1.0x |
| `hedged_quiet` | 94.3% | `110.0 ns` | `360.1 ns` | `380.1 ns` | **`390.1 ns`** | **13.0x** |
| `single_stress` | 100% | `110.0 ns` | `370.1 ns` | `390.1 ns` | `4340.9 ns` | 1.0x |
| `hedged_stress` | 70.0% | `110.0 ns` | `290.1 ns` | `370.1 ns` | **`390.1 ns`** | **11.1x** |

Without root the physical addresses are not readable, so it is **not verified**
that the two copies sit on different memory channels (offset 256 B, bit 8, the defaults).
Unpaired samples are dropped from the hedged rows.

## 4. `#UD` before `#PF` (`cpu_ud_pf_probe`)

2,646 forms, 4,449 encodings, compared with Zen 4 ([15](../15-amd-ud-before-pf-and-jit-faults.md)):

| | Deck (Zen 2) | Zen 4 |
| --- | --- | --- |
| Early `#UD` (`SIGILL` before `#PF`) | **1,036** | 4 |
| of these, EVEX (`62`) | 1,032 | 0 |
| of these, `UD0` / `UD1` | 4 | 4 |
| Over-fetch `#PF` in pass 1 | 0 | see 15 |
| NX vs `PROT_NONE` differences | 0 | 0 |

- **Zen 2 has no AVX-512, and every early EVEX case stops after 2 bytes.** An EVEX
  instruction crossing into an unmapped page gives `SIGILL`, not `SIGSEGV`. A JIT that expects the page fault must handle this.
- `REX` + VEX/EVEX: with low registers, all 1,354 forms give an early `SIGILL`. With high
  registers, 135 give an early `SIGILL` and 612 over-fetch into the next page (`SIGSEGV`).
- `0F 78` (SSE4a) and `8F /1..7` (XOP) over-fetch here too: `+2B` and `+3B` in register form.
- `66` + near `JMP`/`CALL`/`Jcc` cuts `RIP` to 16 bits.
- Valid instructions ending on the last byte of a page run cleanly (3/3).

The closing `JIT Fault Categorization Summary` in the raw output is fixed text
written for Zen 4. Its EVEX map lines do not apply to the Deck: pass 2F found 0 cases for every EVEX map.

## 5. `RDPRU` (`cpu_rdpru_probe`)

- Supported, `RdpruMaxInput = 1`: `MPERF` (0) and `APERF` (1) only.
- `ECX` `0x2..0xFFFF` and the five high ranges return 0 in `RAX`/`RDX`, with **0 faults**.
- `RCX[63:32]` is ignored and kept. Flags are unchanged.
- `MPERF/TSC = 1.0000`. Minimum latency is `112` TSC cycles for `RDPRU`, `168` for `RDTSC` + `LFENCE`.
- `LOCK`, VEX and EVEX forms give `#UD`. `66`/`F2`/`F3`/`67`, segment and `REX` prefixes are accepted.
- 15 bytes executes, 16 bytes gives `#GP`.
- Crossing a cache line costs nothing when warm (`168` cycles at every offset).
