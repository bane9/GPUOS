# GPUOS LLM engine — host build harness.
#
# The engine is backend-agnostic C (nv/ runtime, gguf, forward, tokenizer) that
# includes only nv/nvhal.h. Exactly one HAL backend is linked:
#   host  -> nv/nvhal_host.c  (ioctl syscalls; the "with-OS" baseline)
#   gpuos -> nv/nvhal_gpuos.c (direct rm_ioctl; linked into the GPUOS image)
#
# This Makefile builds the host-side tools/tests. The GPUOS link is driven by
# the top-level GPUOS build.

CC      := gcc
NVSRC   := ../../open-gpu-kernel-modules
# Real NVIDIA SDK + UVM headers (used for exact struct layouts / class ids).
SDKINC  := -I $(NVSRC)/src/common/sdk/nvidia/inc \
           -I $(NVSRC)/src/common/sdk/nvidia/inc/hw \
           -I $(NVSRC)/src/nvidia/arch/nvalloc/unix/include \
           -I $(NVSRC)/kernel-open/nvidia-uvm \
           -I $(NVSRC)/kernel-open/common/inc
CFLAGS  := -O2 -g -Wall -Wextra -I nv -I . $(SDKINC)
HAL_HOST:= nv/nvhal_host.c

BUILD   := build
TESTS   := $(BUILD)/gguf_test $(BUILD)/nvhal_test $(BUILD)/nvrm_test $(BUILD)/nvmem_test \
           $(BUILD)/nvchan_test $(BUILD)/nvelf_test $(BUILD)/nvcompute_test \
           $(BUILD)/nvgfx_test \
           $(BUILD)/tok_test $(BUILD)/forward_test $(BUILD)/chat

# AOT-compiled test kernels (nvcc is a build-time tool; no runtime userspace deps).
NVCC    := nvcc
SMARCH  := sm_89
KERNELS := kernels/test_fill.cubin kernels/llama.cubin kernels/raster.cubin

all: $(TESTS)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/gguf_test: host/gguf_test.c gguf.c | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/nvhal_test: host/nvhal_test.c $(HAL_HOST) | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/nvrm_test: host/nvrm_test.c nv/nvrm.c $(HAL_HOST) | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/nvmem_test: host/nvmem_test.c nv/nvmem.c nv/nvrm.c $(HAL_HOST) | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/nvchan_test: host/nvchan_test.c nv/nvchan.c nv/nvmem.c nv/nvrm.c $(HAL_HOST) | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/nvelf_test: host/nvelf_test.c nv/nvelf.c | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/nvgfx_test: host/nvgfx_test.c nv/nvgfx.c nv/nvchan.c nv/nvmem.c nv/nvrm.c $(HAL_HOST) | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/raster_test: host/raster_test.c nv/nvcompute.c nv/nvelf.c nv/nvchan.c nv/nvmem.c nv/nvrm.c $(HAL_HOST) | $(BUILD) kernels/raster.cubin
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/nvcompute_test: host/nvcompute_test.c nv/nvcompute.c nv/nvelf.c nv/nvchan.c nv/nvmem.c nv/nvrm.c $(HAL_HOST) | $(BUILD) $(KERNELS)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/forward_test: host/forward_test.c forward.c gguf.c nv/nvcompute.c nv/nvelf.c nv/nvchan.c nv/nvmem.c nv/nvrm.c $(HAL_HOST) | $(BUILD) $(KERNELS)
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(BUILD)/tok_test: host/tok_test.c tokenizer.c gguf.c | $(BUILD)
	$(CC) $(CFLAGS) $^ -o $@

$(BUILD)/chat: host/chat.c benchmark.c forward.c tokenizer.c gguf.c nv/nvcompute.c nv/nvelf.c nv/nvchan.c nv/nvmem.c nv/nvrm.c $(HAL_HOST) | $(BUILD) $(KERNELS)
	$(CC) $(CFLAGS) $^ -o $@ -lm

kernels/%.cubin: kernels/%.cu
	$(NVCC) -cubin -arch=$(SMARCH) -O3 --use_fast_math -o $@ $<

.PHONY: all clean
clean:
	rm -rf $(BUILD)
