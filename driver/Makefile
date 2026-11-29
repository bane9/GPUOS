# GPUOS NVIDIA driver port — build + link-coverage harness.
#
#   make core        build NVIDIA's OS-agnostic nv-kernel.o (their Makefile)
#   make             compile our layer, link everything, report undefined syms
#   make unresolved  just print remaining undefined symbols
#   make regen       regenerate the stub files from the NVIDIA headers
#   make clean

NVSRC   := ../../open-gpu-kernel-modules
NVNV    := $(NVSRC)/src/nvidia
NVCOMMON:= $(NVSRC)/src/common
NVKERNEL:= $(NVNV)/_out/Linux_x86_64/nv-kernel.o

BUILD   := build
CC      := gcc
# PIC wrapper for rebuilding the core so it links into the (-shared) EFI image.
COREWRAP:= $(abspath tools/cc-pic-wrapper.sh)

# --- include paths (mirror src/nvidia/Makefile) ---------------------------
INCS := \
  -I $(NVNV)/kernel/inc -I $(NVNV)/interface \
  -I $(NVCOMMON)/sdk/nvidia/inc -I $(NVCOMMON)/sdk/nvidia/inc/hw \
  -I $(NVNV)/arch/nvalloc/common/inc -I $(NVNV)/arch/nvalloc/common/inc/gsp \
  -I $(NVNV)/arch/nvalloc/common/inc/deprecated \
  -I $(NVNV)/arch/nvalloc/unix/include \
  -I $(NVNV)/inc -I $(NVNV)/inc/os \
  -I $(NVCOMMON)/shared/inc -I $(NVCOMMON)/inc \
  -I $(NVCOMMON)/uproc/os/libos-v2.0.0/include -I $(NVCOMMON)/uproc/os/common/include \
  -I $(NVCOMMON)/inc/swref -I $(NVCOMMON)/inc/swref/published \
  -I $(NVNV)/generated \
  -I $(NVCOMMON)/nvswitch/kernel/inc -I $(NVCOMMON)/nvswitch/interface \
  -I $(NVCOMMON)/nvswitch/common/inc/ -I $(NVCOMMON)/inc/displayport \
  -I $(NVCOMMON)/nvlink/interface/ -I $(NVCOMMON)/nvlink/inband/interface \
  -I $(NVNV)/src/mm/uvm/interface -I $(NVNV)/inc/libraries \
  -I $(NVNV)/src/libraries -I $(NVNV)/inc/kernel \
  -I stubs -I include

# NvPort module config — must match the core build so macros (PORT_ATOMIC, ...)
# and struct layouts are ABI-identical to nv-kernel.o.
PORTDEFS := \
  -DLOCK_VAL_ENABLED=0 -DPORT_ATOMIC_64_BIT_SUPPORTED=1 \
  -DPORT_IS_KERNEL_BUILD=1 -DPORT_IS_CHECKED_BUILD=0 \
  -DPORT_MODULE_atomic=1 -DPORT_MODULE_core=1 -DPORT_MODULE_cpu=1 \
  -DPORT_MODULE_crypto=1 -DPORT_MODULE_debug=1 -DPORT_MODULE_memory=1 \
  -DPORT_MODULE_safe=1 -DPORT_MODULE_string=1 -DPORT_MODULE_sync=1 \
  -DPORT_MODULE_thread=1 -DPORT_MODULE_time=1 -DPORT_MODULE_util=1 \
  -DPORT_MODULE_example=0 -DPORT_MODULE_mmio=0 \
  -DRS_STANDALONE=0 -DRS_STANDALONE_TEST=0 -DRS_COMPATABILITY_MODE=1 \
  -DRS_PROVIDES_API_STATE=0 -DNV_CONTAINERS_NO_TEMPLATES \
  -DINCLUDE_NVLINK_LIB -DINCLUDE_NVSWITCH_LIB \
  -DNV_PRINTF_STRINGS_ALLOWED=1 -DNV_ASSERT_FAILED_USES_STRINGS=1 \
  -DPORT_ASSERT_FAILED_USES_STRINGS=1

# --- compile flags (mirror the core's ABI so our calls are compatible) ----
CFLAGS := -include $(NVCOMMON)/sdk/nvidia/inc/cpuopsys.h $(INCS) \
  -DNV_LINUX -DNV_X86_64 -DNV_ARCH_BITS=64 \
  -ffreestanding -fno-stack-protector -fno-common \
  -msoft-float -mno-red-zone -mcmodel=small -mno-mmx -mno-sse -mno-sse2 -mno-3dnow \
  -fPIC -ffunction-sections -fdata-sections \
  -mindirect-branch=thunk-extern -mindirect-branch-register \
  -D_LANGUAGE_C -D__NO_CTYPE -DNVRM \
  $(PORTDEFS) \
  -std=gnu11 -Wall -Wno-unused-parameter -O2 -g

SRCS_C := $(wildcard os/*.c glue/*.c stubs/*.c)
SRCS_S := $(wildcard stubs/*.S)
OBJS   := $(patsubst %.c,$(BUILD)/%.o,$(SRCS_C)) $(patsubst %.S,$(BUILD)/%.o,$(SRCS_S))

COMBINED := $(BUILD)/gpuos-nvidia.o

.PHONY: all
all: $(COMBINED)
	@echo "=== remaining undefined symbols ==="
	@nm -u $(COMBINED) | awk '{print $$2}' | tee $(BUILD)/unresolved.txt
	@echo "=== count: $$(nm -u $(COMBINED) | wc -l) ==="

$(BUILD)/%.o: %.c | $(BUILD)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: %.S | $(BUILD)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# Relocatable link of the whole driver: core + our layer.
$(COMBINED): $(NVKERNEL) $(OBJS)
	ld -r -o $@ $(NVKERNEL) $(OBJS)

$(NVKERNEL):
	$(MAKE) -C $(NVNV) TARGET_ARCH=x86_64 CC=$(COREWRAP) -j$$(nproc)

$(BUILD):
	mkdir -p $(BUILD)

.PHONY: core
core:
	$(MAKE) -C $(NVNV) TARGET_ARCH=x86_64 CC=$(COREWRAP) -j$$(nproc)

.PHONY: unresolved
unresolved: $(COMBINED)
	@nm -u $(COMBINED) | awk '{print $$2}'

.PHONY: regen
regen:
	python3 tools/gen_stubs.py --header $(NVNV)/arch/nvalloc/unix/include/os-interface.h \
	  --symbols deps/cat_os_interface.txt --exclude os/implemented.syms \
	  --include "os-interface.h" --trace --out stubs/stubs_os.c
	python3 tools/gen_stubs.py --header $(NVNV)/arch/nvalloc/unix/include/nv.h \
	  --symbols deps/cat_nv_glue.txt --exclude os/implemented.syms \
	  --include "nv.h" --trace --out stubs/stubs_nv.c

.PHONY: clean
clean:
	rm -rf $(BUILD)
