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

CFLAGS  := -I$(EFIINC) -I$(EFIINC)/$(ARCH) -fpic -ffreestanding \
           -fno-stack-protector -fno-stack-check -fshort-wchar \
           -mno-red-zone -maccumulate-outgoing-args -Wall -Wextra \
           -DEFI_FUNCTION_WRAPPER

LDFLAGS := -shared -Bsymbolic -L$(EFILIB) -T$(LDSCRIPT) $(CRT0) -nostdlib

LIBS    := -lgnuefi -lefi

all: $(BUILDDIR)/$(NAME).img

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# Compile C -> object
$(BUILDDIR)/$(NAME).o: $(SRCDIR)/main.c | $(BUILDDIR)
	gcc $(CFLAGS) -c $< -o $@

# Link into a shared object
$(BUILDDIR)/$(NAME).so: $(BUILDDIR)/$(NAME).o
	ld $(LDFLAGS) $< -o $@ $(LIBS)

# Convert ELF shared object -> PE32+ EFI application
$(BUILDDIR)/BOOTX64.EFI: $(BUILDDIR)/$(NAME).so
	objcopy -j .text -j .sdata -j .data -j .rodata -j .rodata.* \
	        -j .dynamic -j .dynsym \
	        -j .rel -j .rela -j .rel.* -j .rela.* -j .reloc \
	        -O $(PEITARGET) --subsystem=10 $< $@

# Build a FAT32 EFI System Partition image with the app at the default boot path
$(BUILDDIR)/$(NAME).img: $(BUILDDIR)/BOOTX64.EFI
	dd if=/dev/zero of=$@ bs=1M count=48 status=none
	mkfs.vfat -F 32 $@ >/dev/null
	mmd   -i $@ ::/EFI
	mmd   -i $@ ::/EFI/BOOT
	mcopy -i $@ $< ::/EFI/BOOT/BOOTX64.EFI
	@echo "Built $@"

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

# Format all sources in place.
fmt:
	clang-format -i $(wildcard $(SRCDIR)/*.c $(SRCDIR)/*.h)

# Check formatting without modifying (same gate the pre-commit hook uses).
fmt-check:
	clang-format --style=file --dry-run --Werror $(wildcard $(SRCDIR)/*.c $(SRCDIR)/*.h)

# Activate the version-controlled git hooks.
hooks:
	git config core.hooksPath .githooks
	@echo "git hooks enabled (core.hooksPath=.githooks)"

.PHONY: all run run-serial clean fmt fmt-check hooks
