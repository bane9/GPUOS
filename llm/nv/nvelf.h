/* Minimal CUDA cubin (ELF64) loader: lays out the SHF_ALLOC sections into a
 * flat image (as the CUDA driver would), and extracts the per-kernel metadata
 * needed to build a QMD and launch — program offset/size, constant banks,
 * register/shared/local-memory sizes, param-bank base, and CUDA relocations.
 * Freestanding (own ELF structs, caller-provided allocation). */
#ifndef GPUOS_NVELF_H
#define GPUOS_NVELF_H

#include <stddef.h>
#include <stdint.h>

#define NVELF_MAX_CBUFS 8
#define NVELF_MAX_RELOCS 256

typedef struct
{
    uint32_t off;  /* offset of this bank within the image */
    uint32_t size; /* byte size */
    int valid;
} nvelf_cbuf;

typedef struct
{
    uint32_t apply_off; /* image offset to patch */
    uint64_t sym_off;   /* image offset the symbol resolves to (relative to image base) */
    uint8_t width;      /* 8 or 4 bytes */
    uint8_t shift;      /* value = (image_gpu_base + sym_off) >> shift */
} nvelf_reloc;

typedef struct
{
    uint8_t *image; /* flat loaded image (malloc'd); free with nvelf_free */
    uint32_t image_size;

    uint32_t prog_off, prog_size;      /* .text.<kernel> */
    nvelf_cbuf cbufs[NVELF_MAX_CBUFS]; /* .nv.constant<N>.<kernel> -> cbufs[N] */
    uint32_t cbuf0_param_base;         /* EIATTR_PARAM_CBANK: offset of kernel params in cbank0 */
    uint32_t shmem;                    /* shared memory bytes */
    uint32_t lcmem;                    /* local memory (stack) bytes */
    uint32_t regs;                     /* registers per thread */

    nvelf_reloc relocs[NVELF_MAX_RELOCS];
    int nrelocs;
} nvelf_t;

/* Parse `blob` for kernel `kernel`. Returns 0 on success. image is malloc'd. */
int nvelf_parse(const uint8_t *blob, size_t len, const char *kernel, nvelf_t *out);
void nvelf_free(nvelf_t *e);

#endif /* GPUOS_NVELF_H */
