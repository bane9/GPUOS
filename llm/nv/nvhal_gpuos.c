/* NV HAL — GPUOS (ring-0) backend. Delivers escapes by calling the linked RM
 * directly (no syscall). This is the "no-OS" side of the benchmark.
 *
 * The NVIDIA-header-coupled part lives behind hooks implemented in driver/glue/
 * (where the RM headers are available), mirroring the gpuos_host.c pattern, so
 * this file stays header-light and the HAL boundary stays clean.
 *
 * Phase 2 wiring (TODO): the hooks call rm_ioctl(sp, nv, nvfp, nr, arg, size)
 * for NVHAL_CTL/GPU and the UVM ioctl entry for NVHAL_UVM, using the sp/nv from
 * the driver bring-up and a per-handle nv_file_private_t.
 */
#include "nvhal.h"

/* Hooks provided by driver/glue (Phase 2). Each nvhal_dev maps to an opaque
 * RM file-handle created by the driver side. */
extern void *gpuos_rm_open(int kind, int gpu_index); /* -> nvfp token, or 0 */
extern void gpuos_rm_close(void *h);
extern int gpuos_rm_escape(void *h, int kind, unsigned nr, void *arg, unsigned argsize);
extern void *gpuos_rm_map(void *h, uint64_t offset, uint64_t size, int prot);

/* Host-side memory hooks (already implemented in src/gpuos_host.c). */
extern void *gpuos_alloc(unsigned long size);
extern void gpuos_free(void *ptr);

struct nvhal_dev
{
    void *rmh; /* RM file handle token from gpuos_rm_open */
    nvhal_kind kind;
};

/* tiny bump for the small nvhal_dev structs (avoid depending on a malloc). */
nvhal_dev *nvhal_open(nvhal_kind kind, int gpu_index)
{
    nvhal_dev *d = (nvhal_dev *)gpuos_alloc(sizeof *d);
    if (!d)
        return 0;
    d->kind = kind;
    d->rmh = gpuos_rm_open((int)kind, gpu_index);
    if (!d->rmh)
    {
        gpuos_free(d);
        return 0;
    }
    return d;
}

void nvhal_close(nvhal_dev *d)
{
    if (!d)
        return;
    gpuos_rm_close(d->rmh);
    gpuos_free(d);
}

int nvhal_ioctl(nvhal_dev *d, unsigned nr, void *arg, unsigned argsize)
{
    if (!d)
        return -1;
    return gpuos_rm_escape(d->rmh, (int)d->kind, nr, arg, argsize);
}

void *nvhal_mmap(nvhal_dev *d, uint64_t offset, uint64_t size, int prot)
{
    if (!d)
        return 0;
    return gpuos_rm_map(d->rmh, offset, size, prot);
}

void nvhal_munmap(void *addr, uint64_t size)
{
    (void)addr;
    (void)size;
}

void *nvhal_alloc(uint64_t size)
{
    return gpuos_alloc((unsigned long)size);
}

extern void *gpuos_phys_to_virt(unsigned long long pa);
void *nvhal_phys_to_virt(uint64_t phys)
{
    return gpuos_phys_to_virt(phys);
}

extern int gpuos_rm_alloc_console(uint32_t hClient, uint32_t hDevice, uint32_t *phMem);
int nvhal_alloc_console(uint32_t hClient, uint32_t hDevice, uint32_t *phMem)
{
    return gpuos_rm_alloc_console(hClient, hDevice, phMem);
}
void nvhal_free(void *addr, uint64_t size)
{
    (void)size;
    gpuos_free(addr);
}

int nvhal_is_syscall_transport(void)
{
    return 0;
}

extern int gpuos_rm_fd(void *h);
int nvhal_fd(nvhal_dev *d)
{
    return d ? gpuos_rm_fd(d->rmh) : -1;
}

/* UEFI ConIn keyboard input, implemented in src/ (where gnu-efi is available). */
extern int gpuos_conin_readline(char *buf, int max);
int hal_readline(char *buf, int max)
{
    return gpuos_conin_readline(buf, max);
}
