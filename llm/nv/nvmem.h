/* GPU memory allocation + mapping (VRAM, CPU map, GPU VA map). */
#ifndef GPUOS_NVMEM_H
#define GPUOS_NVMEM_H
#include "nvrm.h"
#include <stdint.h>

typedef struct
{
    uint32_t mem_handle;
    uint64_t size;
    void *cpu;          /* CPU VA if cpu_access, else NULL */
    uint64_t gpu_va;    /* GPU VA if mapped, else 0 */
    uint64_t vram_phys; /* FB-relative physical offset RM assigned (for PRAMIN) */
    nvhal_dev *map_dev; /* dedicated device fd backing the CPU mapping */
} nvbuf_t;

/* Allocate `size` bytes of contiguous VRAM. If cpu_access, also map to CPU.
 * Each CPU mapping needs its own device fd (the driver keys the mapping on the
 * fd passed to RM_MAP_MEMORY), so a mapped buffer owns a private map_dev. */
int nvmem_alloc(nvrm_t *rm, uint64_t size, int cpu_access, nvbuf_t *out);

/* Allocate `size` bytes of cache-coherent SYSTEM memory, GPU-mapped (snooped DMA)
 * and CPU-mapped write-back-cached. The GPU can write it and the CPU reads it at
 * cached-DRAM speed (unlike VRAM, whose CPU reads go over the bus uncached) — used
 * for the per-frame GPU->CPU present readback. Returns 0 on success. */
int nvmem_alloc_sysmem(nvrm_t *rm, uint64_t size, nvbuf_t *out);

/* Map the existing console/scanout surface (NV01_MEMORY_FRAMEBUFFER_CONSOLE) into
 * a GPU VA so a kernel can present straight to the display. Returns 0 on success. */
int nvmem_alloc_console(nvrm_t *rm, uint64_t size, nvbuf_t *out);
void nvmem_free(nvrm_t *rm, nvbuf_t *b);

/* Release just the CPU mapping (and its fd), keeping the VRAM + GPU VA mapping.
 * Used after uploading weights that the GPU reads but the CPU never touches again. */
void nvmem_drop_cpu(nvbuf_t *b);

/* (Re)map an already-allocated buffer's VRAM to the CPU (its own device fd), for a
 * buffer allocated without cpu_access or after nvmem_drop_cpu. Returns 0 on
 * success (b->cpu valid). Lets callers hold a CPU mapping only transiently (e.g.
 * per texture upload) instead of one per buffer for the program's life. */
int nvmem_map_cpu(nvrm_t *rm, nvbuf_t *b);

/* Map an EXISTING FB-relative VRAM region (e.g. the display scanout surface) into
 * a GPU VA, without allocating fresh memory, so a GPU kernel can write it. Uses a
 * fixed-address VRAM allocation at `fb_offset`. No CPU mapping. Returns 0 on
 * success (out->gpu_va valid); nonzero if RM refuses the fixed offset. */
int nvmem_map_fb_offset(nvrm_t *rm, uint64_t fb_offset, uint64_t size, nvbuf_t *out);

#endif /* GPUOS_NVMEM_H */
