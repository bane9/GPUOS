# GPUOS - UEFI hello world build + QEMU boot
#
# Targets:
#   make            build the EFI binary + bootable disk image
#   make run        boot the image in QEMU (interactive, graphical)
#   make run-serial boot headless with serial on stdio
#   make clean      remove build artifacts

ARCH        := x86_64
PEITARGET   := pei-x86-64
NAME        := gpuos

SRCDIR      := src
BUILDDIR    := build

# gnu-efi install locations (Debian/Ubuntu layout)
EFIINC      := /usr/include/efi
EFILIB      := /usr/lib
CRT0        := $(EFILIB)/crt0-efi-$(ARCH).o
LDSCRIPT    := $(EFILIB)/elf_x86_64_efi.lds

# OVMF firmware
OVMF_CODE   := /usr/share/OVMF/OVMF_CODE_4M.fd
OVMF_VARS   := /usr/share/OVMF/OVMF_VARS_4M.fd

CFLAGS  := -I$(EFIINC) -I$(EFIINC)/$(ARCH) -Ofast -fpic -ffreestanding \
           -fno-stack-protector -fno-stack-check -fshort-wchar \
           -mno-red-zone -maccumulate-outgoing-args -Wall -Wextra \
           -DEFI_FUNCTION_WRAPPER

LDFLAGS := -shared -Bsymbolic -L$(EFILIB) -T$(LDSCRIPT) $(CRT0) -nostdlib

LIBS     = -lgnuefi -lefi -L$(NLLIB) -lc -lm -lc

# The NVIDIA driver, statically linked in. Built by driver/Makefile into one
# relocatable PIC object (RM core + UVM + our os_* layer + stubs).
DRIVER  := driver/build/gpuos-nvidia.o

# gpuos_quake.c (the Quake launcher) is linked only in the Quake image, next to
# quake2.o — keep it out of the default source set.
SRCS  := $(filter-out $(SRCDIR)/gpuos_quake.c,$(wildcard $(SRCDIR)/*.c))
ASRCS := $(wildcard $(SRCDIR)/*.S)
OBJS  := $(patsubst $(SRCDIR)/%.c,$(BUILDDIR)/%.o,$(SRCS)) \
         $(patsubst $(SRCDIR)/%.S,$(BUILDDIR)/%.o,$(ASRCS))

# ---- LLM engine: backend-agnostic C (nv runtime + gguf + tokenizer + forward),
# compiled freestanding for ring-0 against the GPUOS HAL backend + libc shims. ----
LLM     := llm
NVSRC   := ../open-gpu-kernel-modules

# LLM boot image inputs (fetch with ./setup.sh). GGUF is overridable.
GGUF    ?= models/Llama-3.2-1B-Instruct-F16.gguf
CUBIN   := $(LLM)/kernels/llama.cubin
GCCINC  := $(shell gcc -print-file-name=include)
LIBGCC  := $(shell gcc -print-libgcc-file-name)

# newlib is the platform C library (headers + libc.a/libm.a built -fPIC for the
# shared EFI link). VENDORED into this repo (third_party/newlib) so GPUOS is self-
# contained; override to a ../newlib source tree only if rebuilding newlib itself.
NEWLIB_INC ?= third_party/newlib/include
NLLIB      ?= third_party/newlib/lib

# ---- App selection: which engine runs after RM init (default: the LLM). ------
# `make APP=quake ...` links Quake 2 (quake2.o from ../quake2generic) + its
# launcher; gpuos_device.c prefers gpuos_run_quake() (weak) when present.
APP        ?= llm
QUAKE_DIR  ?= ../quake2generic
QUAKE_OBJ  := $(QUAKE_DIR)/build/uefi/quake2.o
QUAKE_GL_OBJ := $(QUAKE_DIR)/build/uefi/quake2-gl.o
QUAKE_PAKS := $(wildcard $(QUAKE_DIR)/build/baseq2/*.pak)
RASTER_CUBIN := $(LLM)/kernels/raster.cubin

ifeq ($(APP),quake)
APP_OBJS := $(QUAKE_OBJ) $(BUILDDIR)/gpuos_quake.o
else ifeq ($(APP),quake-gl)
# GL Quake: ref_gl through the GPUOS compute rasterizer (glrast). Reuses the same
# launcher (gpuos_quake.o -> quake2_main); quake2-gl.o supplies quake2_main + the
# ref_gl renderer + glrast. The nv runtime comes from ENGINE_OBJS.
APP_OBJS := $(QUAKE_GL_OBJ) $(BUILDDIR)/gpuos_quake.o
else
APP_OBJS :=
endif

ENGINE_SRCS := $(LLM)/nv/nvhal_gpuos.c $(LLM)/nv/nvrm.c $(LLM)/nv/nvmem.c \
               $(LLM)/nv/nvchan.c $(LLM)/nv/nvcompute.c $(LLM)/nv/nvelf.c \
               $(LLM)/gguf.c $(LLM)/tokenizer.c $(LLM)/forward.c $(LLM)/benchmark.c \
               $(LLM)/gpuos/newlib_glue.c $(LLM)/gpuos/gpuos_engine_test.c $(LLM)/gpuos/gpuos_llm.c
ENGINE_OBJS := $(patsubst $(LLM)/%.c,$(BUILDDIR)/llm/%.o,$(ENGINE_SRCS))
ENGINE_CFLAGS := -ffreestanding -fno-stack-protector -mno-red-zone -fpic -DGPUOS_RING0 -Ofast \
  -D_POSIX_C_SOURCE=200809L -D_POSIX_TIMERS -D_POSIX_MONOTONIC_CLOCK \
  -nostdinc -isystem $(GCCINC) -isystem $(NEWLIB_INC) -I $(LLM)/nv -I $(LLM) \
  -I $(NVSRC)/src/common/sdk/nvidia/inc -I $(NVSRC)/src/common/sdk/nvidia/inc/hw \
  -I $(NVSRC)/src/nvidia/arch/nvalloc/unix/include -I $(NVSRC)/kernel-open/nvidia-uvm \
  -I $(NVSRC)/kernel-open/common/inc

all: $(BUILDDIR)/$(NAME).img

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# Compile each src/*.c -> object
$(BUILDDIR)/%.o: $(SRCDIR)/%.c | $(BUILDDIR)
	gcc $(CFLAGS) -c $< -o $@

# Assemble each src/*.S -> object
$(BUILDDIR)/%.o: $(SRCDIR)/%.S | $(BUILDDIR)
	gcc $(CFLAGS) -c $< -o $@

# Compile each engine source (freestanding, ring-0) -> object
$(BUILDDIR)/llm/%.o: $(LLM)/%.c | $(BUILDDIR)
	@mkdir -p $(dir $@)
	gcc $(ENGINE_CFLAGS) -c $< -o $@

# Build the statically-linked NVIDIA driver object. Always delegate so driver/
# source changes are picked up (driver/Makefile decides what actually rebuilds).
.PHONY: $(DRIVER) driver
$(DRIVER):
	$(MAKE) -C driver

driver: $(DRIVER)

# Link into a shared object (app + engine + driver + optional Quake).
$(BUILDDIR)/$(NAME).so: $(OBJS) $(ENGINE_OBJS) $(APP_OBJS) $(DRIVER)
	ld $(LDFLAGS) $(OBJS) $(ENGINE_OBJS) $(APP_OBJS) $(DRIVER) -o $@ $(LIBS)

# Quake relocatable object: delegate to the quake2generic UEFI build. Always
# rebuilt (its Makefile decides what actually recompiles). GPUOS injects its vendored
# newlib (abs paths) so the quake repo needs no newlib of its own.
QUAKE_NL := NEWLIB=$(abspath $(NEWLIB_INC)) NLLIB=$(abspath $(NLLIB))
.PHONY: $(QUAKE_OBJ)
$(QUAKE_OBJ):
	$(MAKE) -C $(QUAKE_DIR) -f Makefile-uefi $(QUAKE_NL) build/uefi/quake2.o

# GL Quake relocatable object (ref_gl + glrast + UEFI GL port).
.PHONY: $(QUAKE_GL_OBJ)
$(QUAKE_GL_OBJ):
	$(MAKE) -C $(QUAKE_DIR) -f Makefile-uefi $(QUAKE_NL) gl

$(RASTER_CUBIN):
	$(MAKE) -C $(LLM) kernels/raster.cubin

# Convert ELF shared object -> PE32+ EFI application.
# .got/.got.plt are required because the driver is position-independent.
$(BUILDDIR)/BOOTX64.EFI: $(BUILDDIR)/$(NAME).so
	objcopy -j .text -j .sdata -j .data -j .rodata -j .rodata.* \
	        -j .got -j .got.plt -j .data.rel.ro -j .data.rel.ro.* \
	        -j .dynamic -j .dynsym \
	        -j .rel -j .rela -j .rel.* -j .rela.* -j .reloc \
	        -O $(PEITARGET) --subsystem=10 $< $@

# Build a FAT32 EFI System Partition image with the app at the default boot path
$(BUILDDIR)/$(NAME).img: $(BUILDDIR)/BOOTX64.EFI
	dd if=/dev/zero of=$@ bs=1M count=160 status=none
	mkfs.vfat -F 32 $@ >/dev/null
	mmd   -i $@ ::/EFI
	mmd   -i $@ ::/EFI/BOOT
	mcopy -i $@ $< ::/EFI/BOOT/BOOTX64.EFI
	@echo "Built $@"

# ---- Bootable LLM image: EFI app + GGUF weights + cubin at the FAT root, read
# at runtime by gpuos_read_file(). `make llm-img`, then dd build/gpuos_llm.img to
# a USB (or boot in QEMU). Needs the model + driver fetched first (./setup.sh).
.PHONY: llm-img
llm-img: $(BUILDDIR)/$(NAME)_llm.img

$(CUBIN):
	$(MAKE) -C $(LLM) kernels/llama.cubin

$(GGUF):
	@echo "Missing model '$(GGUF)'. Run ./setup.sh to fetch it, or pass GGUF=<path>." >&2; exit 1

$(BUILDDIR)/$(NAME)_llm.img: $(BUILDDIR)/BOOTX64.EFI $(GGUF) $(CUBIN)
	@sz=$$(( $$(stat -c%s "$(GGUF)")/1048576 + $$(stat -c%s $(BUILDDIR)/BOOTX64.EFI)/1048576 + 256 )); \
	echo "Creating $@ ($$sz MiB)"; \
	dd if=/dev/zero of=$@ bs=1M count=$$sz status=none; \
	mkfs.vfat -F 32 $@ >/dev/null; \
	mmd -i $@ ::/EFI ::/EFI/BOOT; \
	mcopy -i $@ $(BUILDDIR)/BOOTX64.EFI ::/EFI/BOOT/BOOTX64.EFI; \
	mcopy -i $@ "$(GGUF)" "::/Llama-3.2-1B-Instruct-F16.gguf"; \
	mcopy -i $@ $(CUBIN) ::/llama.cubin; \
	echo "Built $@ (EFI + GGUF + cubin)"

# ---- Bootable Quake image: EFI app (built APP=quake) + baseq2 *.pak at the FAT
# root, read at runtime by gpuos_read_file (the engine opens "baseq2/pakN.pak";
# newlib_glue strips to the basename). Build with:
#   make APP=quake quake-img
# then dd build/gpuos_quake.img to a USB (or boot in QEMU with plenty of -m).
.PHONY: quake-img
quake-img: $(BUILDDIR)/$(NAME)_quake.img

$(BUILDDIR)/$(NAME)_quake.img: $(BUILDDIR)/BOOTX64.EFI
	@test "$(APP)" = "quake" || { echo "Run as: make APP=quake quake-img" >&2; exit 1; }
	@test -n "$(QUAKE_PAKS)" || { echo "No paks in $(QUAKE_DIR)/build/baseq2/*.pak" >&2; exit 1; }
	@sz=$$(( ( $$(cat $(QUAKE_PAKS) | wc -c) + $$(stat -c%s $(BUILDDIR)/BOOTX64.EFI) )/1048576 + 64 )); \
	echo "Creating $@ ($$sz MiB)"; \
	dd if=/dev/zero of=$@ bs=1M count=$$sz status=none; \
	mkfs.vfat -F 32 $@ >/dev/null; \
	mmd -i $@ ::/EFI ::/EFI/BOOT; \
	mcopy -i $@ $(BUILDDIR)/BOOTX64.EFI ::/EFI/BOOT/BOOTX64.EFI; \
	for p in $(QUAKE_PAKS); do mcopy -i $@ "$$p" "::/$$(basename $$p)"; done; \
	echo "Built $@ (EFI + $(words $(QUAKE_PAKS)) paks)"

# ---- Bootable GL-Quake image: EFI app (built APP=quake-gl) + baseq2 *.pak +
# raster.cubin at the FAT root. The UEFI GL port reads raster.cubin via
# gpuos_read_file at startup (glrast_set_cubin). Build with:
#   make APP=quake-gl quake-gl-img
# then dd build/gpuos_quake_gl.img to a USB (or boot in QEMU with plenty of -m).
.PHONY: quake-gl-img
quake-gl-img: $(BUILDDIR)/$(NAME)_quake_gl.img

$(BUILDDIR)/$(NAME)_quake_gl.img: $(BUILDDIR)/BOOTX64.EFI $(RASTER_CUBIN)
	@test "$(APP)" = "quake-gl" || { echo "Run as: make APP=quake-gl quake-gl-img" >&2; exit 1; }
	@test -n "$(QUAKE_PAKS)" || { echo "No paks in $(QUAKE_DIR)/build/baseq2/*.pak" >&2; exit 1; }
	@sz=$$(( ( $$(cat $(QUAKE_PAKS) | wc -c) + $$(stat -c%s $(RASTER_CUBIN)) + $$(stat -c%s $(BUILDDIR)/BOOTX64.EFI) )/1048576 + 64 )); \
	echo "Creating $@ ($$sz MiB)"; \
	dd if=/dev/zero of=$@ bs=1M count=$$sz status=none; \
	mkfs.vfat -F 32 $@ >/dev/null; \
	mmd -i $@ ::/EFI ::/EFI/BOOT; \
	mcopy -i $@ $(BUILDDIR)/BOOTX64.EFI ::/EFI/BOOT/BOOTX64.EFI; \
	mcopy -i $@ $(RASTER_CUBIN) ::/raster.cubin; \
	for p in $(QUAKE_PAKS); do mcopy -i $@ "$$p" "::/$$(basename $$p)"; done; \
	echo "Built $@ (EFI + $(words $(QUAKE_PAKS)) paks + raster.cubin)"

# QEMU serial wiring:
#   COM1 (-serial null)  -> OVMF's own noisy firmware console, discarded
#   COM2 (-serial stdio) -> the app's clean UART output, on your terminal
QEMUSERIAL := -serial null -serial stdio

# Interactive graphical boot (app output still prints on the terminal via COM2)
run: $(BUILDDIR)/$(NAME).img $(BUILDDIR)/OVMF_VARS.fd
	qemu-system-x86_64 \
	  -machine q35 -m 256M \
	  -drive if=pflash,format=raw,unit=0,readonly=on,file=$(OVMF_CODE) \
	  -drive if=pflash,format=raw,unit=1,file=$(BUILDDIR)/OVMF_VARS.fd \
	  -drive format=raw,file=$< \
	  -net none $(QEMUSERIAL)

# Headless boot: app's COM2 UART on stdio, no display (good for CI/logs)
run-serial: $(BUILDDIR)/$(NAME).img $(BUILDDIR)/OVMF_VARS.fd
	qemu-system-x86_64 \
	  -machine q35 -m 256M \
	  -drive if=pflash,format=raw,unit=0,readonly=on,file=$(OVMF_CODE) \
	  -drive if=pflash,format=raw,unit=1,file=$(BUILDDIR)/OVMF_VARS.fd \
	  -drive format=raw,file=$< \
	  -net none -display none $(QEMUSERIAL)

# Writable per-build copy of the NVRAM vars
$(BUILDDIR)/OVMF_VARS.fd: | $(BUILDDIR)
	cp $(OVMF_VARS) $@

clean:
	rm -rf $(BUILDDIR)

# All project C/H sources (recursive), excluding build dirs and the vendored
# NVIDIA tree (which is referenced in place, not ours to format).
FMT_FILES := $(shell find src driver -type f \( -name '*.c' -o -name '*.h' \) \
                     -not -path '*/build/*' 2>/dev/null)

# Format all sources in place (recursive).
fmt:
	clang-format -i $(FMT_FILES)

# Check formatting without modifying (same gate the pre-commit hook uses).
fmt-check:
	clang-format --style=file --dry-run --Werror $(FMT_FILES)

# Activate the version-controlled git hooks.
hooks:
	git config core.hooksPath .githooks
	@echo "git hooks enabled (core.hooksPath=.githooks)"

.PHONY: all run run-serial clean fmt fmt-check hooks
