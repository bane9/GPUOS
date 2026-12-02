/* NV HAL — the single boundary between host and GPUOS.
 *
 * Everything above this (RM object model, memory, channel, QMD build, the
 * transformer forward pass, tokenizer) is shared, backend-agnostic code that
 * includes only this header. The *only* things that differ between host Linux
 * and GPUOS ring-0 are:
 *   - delivering an RM/UVM escape  (host: ioctl syscall on /dev/nvidia*;
 *                                   GPUOS: direct call into the linked RM)
 *   - mapping device/host memory   (host: mmap; GPUOS: identity / RM map)
 *   - allocating host-side memory  (host: mmap/malloc; GPUOS: gpuos_alloc*)
 *
 * Backends: nvhal_host.c (Linux), nvhal_gpuos.c (GPUOS). Exactly one is linked.
 */
#ifndef GPUOS_NVHAL_H
#define GPUOS_NVHAL_H

#include <stdint.h>

/* NVIDIA escape ioctl constants (from open-kernel nv_escape.h / nv-ioctl.h). */
#define NV_IOCTL_MAGIC 'F'
#define NV_IOCTL_BASE 200
#define NV_ESC_RM_FREE 0x29
#define NV_ESC_RM_CONTROL 0x2A
#define NV_ESC_RM_ALLOC 0x2B
#define NV_ESC_RM_ALLOC_MEMORY 0x27
#define NV_ESC_RM_MAP_MEMORY 0x4E
#define NV_ESC_RM_MAP_MEMORY_DMA 0x57
#define NV_ESC_CARD_INFO (NV_IOCTL_BASE + 0)          /* 0xC8 */
#define NV_ESC_REGISTER_FD (NV_IOCTL_BASE + 1)        /* 0xC9 */
#define NV_ESC_CHECK_VERSION_STR (NV_IOCTL_BASE + 10) /* 0xD2 */

typedef enum
{
    NVHAL_CTL = 0, /* /dev/nvidiactl   — RM control/alloc at driver scope */
    NVHAL_GPU = 1, /* /dev/nvidia<N>   — per-GPU RM ops, mmap of GPU memory */
    NVHAL_UVM = 2, /* /dev/nvidia-uvm  — unified memory */
} nvhal_kind;

typedef struct nvhal_dev nvhal_dev; /* opaque, backend-defined */

/* Open/close a device. gpu_index applies to NVHAL_GPU. Returns NULL on error. */
nvhal_dev *nvhal_open(nvhal_kind kind, int gpu_index);
void nvhal_close(nvhal_dev *dev);

/* Deliver an escape. `nr` is the NV_ESC or UVM command number; arg/argsize is
 * the parameter struct (modified in place). Returns 0 if the escape was delivered
 * (per-call RM status lives in the arg struct); negative on transport failure.
 * The backend selects the right ioctl encoding from the device kind (RM uses
 * _IOWR('F',nr,size); UVM uses _IO(0,nr)). */
int nvhal_ioctl(nvhal_dev *dev, unsigned nr, void *arg, unsigned argsize);

/* Map size bytes at `offset` of the device (e.g. an RM mapping cookie or BAR
 * window) into CPU-addressable memory. prot: 1=R,2=W,3=RW. NULL on error. */
void *nvhal_mmap(nvhal_dev *dev, uint64_t offset, uint64_t size, int prot);
void nvhal_munmap(void *addr, uint64_t size);

/* Page-aligned host memory (params, pushbuffers, staging). */
void *nvhal_alloc(uint64_t size);
void nvhal_free(void *addr, uint64_t size);

/* Translate a system-memory physical address to a CPU-usable pointer. GPUOS maps
 * RAM identity (or via its page tables); used to reach RM-allocated sysmem (whose
 * pages are plain RAM) without an RM CPU mapping. Host: not used (identity stub). */
void *nvhal_phys_to_virt(uint64_t phys);

/* Allocate the reserved console/scanout surface into (hClient,hDevice), returning
 * its memory handle in *phMem. That class needs kernel privilege, unavailable on
 * the user escape path, so the GPUOS backend routes it through the internal RMAPI.
 * Returns 0 on success. Host: unsupported (no privileged internal API). */
int nvhal_alloc_console(uint32_t hClient, uint32_t hDevice, uint32_t *phMem);

/* Backend fd/token for this device, as embedded in escapes that cross-reference
 * another open (e.g. NV_ESC_REGISTER_FD's ctl_fd, UVM's rmCtrlFd). On host this
 * is the real OS fd; on GPUOS it's a token the backend maps back to the handle. */
int nvhal_fd(nvhal_dev *dev);

/* For transport comparison / logging: 1 if this backend goes through syscalls
 * (host), 0 if it calls the RM directly (GPUOS). */
int nvhal_is_syscall_transport(void);

/* Read one line of interactive input into buf (max bytes incl. the NUL), with
 * the trailing newline stripped. Returns the length, or -1 on EOF/error.
 * host: stdin (fgets); GPUOS: UEFI ConIn, echoed to the graphics console. */
int hal_readline(char *buf, int max);

#endif /* GPUOS_NVHAL_H */
