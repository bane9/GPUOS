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
void nvmem_free(nvrm_t *rm, nvbuf_t *b);

/* Release just the CPU mapping (and its fd), keeping the VRAM + GPU VA mapping.
 * Used after uploading weights that the GPU reads but the CPU never touches again. */
void nvmem_drop_cpu(nvbuf_t *b);

#endif /* GPUOS_NVMEM_H */
