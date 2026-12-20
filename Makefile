# Minimal-dependency Makefile for Tailslayer (Raw C99)
#
# Targets:
#   make          Build with system C compiler (CC, default cc) into build/gcc/
#   make xcc      Build with xspe's tools/xcc into build/xcc/
#   make all      Build both gcc and xcc targets
#   make clean    Remove build artifacts

CC       ?= cc
XCC      ?= ../xspe/build/tools/xcc/xcc
CFLAGS   ?= -std=c99 -O2 -Wall -Wextra -D_GNU_SOURCE -Iinclude
XCCFLAGS ?= -std=c99 -O2 -Wall -Wextra -D_GNU_SOURCE -Iinclude

BENCH_SRCS = src/benchmark/app_config.c \
             src/benchmark/stats.c \
             src/benchmark/benchmark.c \
             src/benchmark/main.c

GCC_DIR = build/gcc
XCC_DIR = build/xcc

.PHONY: default gcc xcc all clean

default: gcc

gcc: $(GCC_DIR)/trefi_probe $(GCC_DIR)/hedged_read $(GCC_DIR)/tailslayer_example $(GCC_DIR)/igpu_probe $(GCC_DIR)/igpu_pm4_bench $(GCC_DIR)/igpu_trefi $(GCC_DIR)/igpu_uarch $(GCC_DIR)/igpu_pipe $(GCC_DIR)/igpu_kmd_overhead $(GCC_DIR)/igpu_ring_trap $(GCC_DIR)/igpu_ib_sg $(GCC_DIR)/igpu_cache_waves $(GCC_DIR)/igpu_hazards $(GCC_DIR)/igpu_iouring_stride $(GCC_DIR)/igpu_vcn_media $(GCC_DIR)/igpu_vcn_compute_coop $(GCC_DIR)/igpu_inval_plan $(GCC_DIR)/cpu_ud_pf_probe $(GCC_DIR)/cpu_rdpru_probe $(GCC_DIR)/cpu_rdpru_probe32 $(GCC_DIR)/ngpu_probe

xcc: $(XCC_DIR)/trefi_probe $(XCC_DIR)/trefi_probe_standalone $(XCC_DIR)/hedged_read $(XCC_DIR)/tailslayer_example $(XCC_DIR)/igpu_probe $(XCC_DIR)/igpu_probe_standalone $(XCC_DIR)/igpu_trefi $(XCC_DIR)/igpu_trefi_standalone $(XCC_DIR)/igpu_uarch $(XCC_DIR)/igpu_uarch_standalone $(XCC_DIR)/igpu_pipe $(XCC_DIR)/igpu_pipe_standalone $(XCC_DIR)/igpu_kmd_overhead $(XCC_DIR)/igpu_kmd_overhead_standalone

all: gcc xcc

$(GCC_DIR) $(XCC_DIR):
	@mkdir -p $@

$(GCC_DIR)/trefi_probe: src/trefi_probe.c include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/trefi_probe.c -o $@ -lm

$(GCC_DIR)/hedged_read: $(BENCH_SRCS) include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) $(BENCH_SRCS) -o $@ -pthread -lm

$(GCC_DIR)/tailslayer_example: src/tailslayer_example.c include/tailslayer/hedged_reader.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/tailslayer_example.c -o $@ -pthread

$(GCC_DIR)/igpu_probe: src/igpu_probe.c include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_probe.c -o $@ -lm

$(GCC_DIR)/igpu_pm4_bench: src/igpu_pm4_bench.c include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_pm4_bench.c -o $@ -lm

$(GCC_DIR)/igpu_trefi: src/igpu_trefi.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_trefi.c -o $@ -lm

$(GCC_DIR)/igpu_uarch: src/igpu_uarch.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_uarch.c -o $@ -lm

$(GCC_DIR)/igpu_pipe: src/igpu_pipe.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_pipe.c -o $@ -lm

$(GCC_DIR)/igpu_kmd_overhead: src/igpu_kmd_overhead.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_kmd_overhead.c -o $@ -lm

$(GCC_DIR)/igpu_ring_trap: src/igpu_ring_trap.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_ring_trap.c -o $@ -pthread -lm

$(GCC_DIR)/igpu_ib_sg: src/igpu_ib_sg.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_ib_sg.c -o $@ -lm

$(GCC_DIR)/igpu_cache_waves: src/igpu_cache_waves.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_cache_waves.c -o $@ -lm

$(GCC_DIR)/igpu_hazards: src/igpu_hazards.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_hazards.c -o $@ -lm

$(GCC_DIR)/igpu_iouring_stride: src/igpu_iouring_stride.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_iouring_stride.c -o $@ -lm

$(GCC_DIR)/igpu_vcn_media: src/igpu_vcn_media.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_vcn_media.c -o $@ -lvulkan -pthread -lm

$(GCC_DIR)/igpu_vcn_compute_coop: src/igpu_vcn_compute_coop.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_vcn_compute_coop.c -o $@ -lvulkan -pthread -lm

$(GCC_DIR)/igpu_inval_plan: src/igpu_inval_plan.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/igpu_inval_plan.c -o $@ -lm

$(GCC_DIR)/ngpu_probe: src/ngpu_probe.c include/tailslayer/ts_ngpu.h include/tailslayer/ts_ngpu_sass.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/ngpu_probe.c -o $@

$(GCC_DIR)/cpu_ud_pf_probe: src/cpu_ud_pf_probe.c include/tailslayer/ts_x86_isa.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/cpu_ud_pf_probe.c -o $@

$(GCC_DIR)/cpu_rdpru_probe: src/cpu_rdpru_probe.c include/tailslayer/ts_hw.h | $(GCC_DIR)
	$(CC) $(CFLAGS) src/cpu_rdpru_probe.c -o $@

$(GCC_DIR)/cpu_rdpru_probe32: src/cpu_rdpru_probe32.c | $(GCC_DIR)
	$(CC) -m32 -ffreestanding -static -nostdlib -fno-pie -no-pie -std=c99 -O2 -Wall -Wextra src/cpu_rdpru_probe32.c -o $@

$(XCC_DIR)/trefi_probe: src/trefi_probe.c include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) src/trefi_probe.c -o $@ -lm

$(XCC_DIR)/trefi_probe_standalone: src/trefi_probe.c include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) --standalone src/trefi_probe.c -o $@ -lm

$(XCC_DIR)/hedged_read: $(BENCH_SRCS) include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) $(BENCH_SRCS) -o $@ -pthread -lm

$(XCC_DIR)/tailslayer_example: src/tailslayer_example.c include/tailslayer/hedged_reader.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) src/tailslayer_example.c -o $@ -pthread

$(XCC_DIR)/igpu_probe: src/igpu_probe.c include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) src/igpu_probe.c -o $@ -lm

$(XCC_DIR)/igpu_probe_standalone: src/igpu_probe.c include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) --standalone src/igpu_probe.c -o $@ -lm

$(XCC_DIR)/igpu_trefi: src/igpu_trefi.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) src/igpu_trefi.c -o $@ -lm

$(XCC_DIR)/igpu_trefi_standalone: src/igpu_trefi.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) --standalone src/igpu_trefi.c -o $@ -lm

$(XCC_DIR)/igpu_uarch: src/igpu_uarch.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) src/igpu_uarch.c -o $@ -lm

$(XCC_DIR)/igpu_uarch_standalone: src/igpu_uarch.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) --standalone src/igpu_uarch.c -o $@ -lm

$(XCC_DIR)/igpu_pipe: src/igpu_pipe.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) src/igpu_pipe.c -o $@ -lm

$(XCC_DIR)/igpu_pipe_standalone: src/igpu_pipe.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) --standalone src/igpu_pipe.c -o $@ -lm

$(XCC_DIR)/igpu_kmd_overhead: src/igpu_kmd_overhead.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) src/igpu_kmd_overhead.c -o $@ -lm

$(XCC_DIR)/igpu_kmd_overhead_standalone: src/igpu_kmd_overhead.c include/tailslayer/ts_rdna3.h include/tailslayer/ts_igpu.h include/tailslayer/ts_hw.h | $(XCC_DIR)
	$(XCC) $(XCCFLAGS) --standalone src/igpu_kmd_overhead.c -o $@ -lm

clean:
	rm -rf build
