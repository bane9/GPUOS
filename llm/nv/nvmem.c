/* GPU memory: VRAM alloc + CPU mapping. See nvmem.h.
 * Uses the real NVIDIA SDK structs via nv_sdk.h. */
#include "nvmem.h"
#include "nv_sdk.h"
#include <string.h>

#define ALIGN_UP(x, a) (((x) + (a) - 1) & ~((uint64_t)(a) - 1))

int nvmem_alloc(nvrm_t *rm, uint64_t size, int cpu_access, nvbuf_t *out)
{
    int st;
    memset(out, 0, sizeof *out);
    size = ALIGN_UP(size, 0x10000); /* 64 KiB */

    NV_MEMORY_ALLOCATION_PARAMS p;
    memset(&p, 0, sizeof p);
    p.owner = rm->client;
    p.type = NVOS32_TYPE_IMAGE;
    p.size = size;
    p.alignment = 0x10000;
    p.offset = 0;
    p.limit = size - 1;
    p.format = 6; /* pitch */
    /* contiguous VRAM, GPU-cacheable */
    p.attr = (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27);
    p.attr2 = (NVOS32_ATTR2_GPU_CACHEABLE_YES << 2) | NVOS32_ATTR2_ZBC_PREFER_NO_ZBC;
    p.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED |
              NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT |
              NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM;

    uint32_t h = nvrm_alloc(rm, rm->device, NV1_MEMORY_USER, &p, sizeof p, &st);
    if (!h)
        return -1;
    out->mem_handle = h;
    out->size = size;
    out->vram_phys = p.offset; /* RM writes back the allocated FB offset */

    /* Map into the GPU virtual address space (UVM range + RM DMA map + UVM map). */
    uint64_t va = nvrm_alloc_va(rm, size, 0x10000);

    /* RM-managed mapping: RM_MAP_MEMORY_DMA maps the physical memory into the
     * vaspace at a fixed VA and RM populates the page tables (no UVM). */
    NVOS46_PARAMETERS dma;
    memset(&dma, 0, sizeof dma);
    dma.hClient = rm->client;
    dma.hDevice = rm->device;
    dma.hDma = rm->virtmem;
    dma.hMemory = h;
    dma.length = size;
    dma.flags = (NVOS46_FLAGS_PAGE_SIZE_4KB << 8) | (NVOS46_FLAGS_CACHE_SNOOP_ENABLE << 4) |
                (NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE << 15);
    dma.dmaOffset = va;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_MAP_MEMORY_DMA, &dma, sizeof dma) != 0 || dma.status != 0)
    {
        rm->last_status = dma.status;
        return -6;
    }

    out->gpu_va = va;

    if (cpu_access)
    {
        /* Dedicated device fd for this mapping (the driver keys on nvos33.fd). */
        nvhal_dev *md = nvhal_open(NVHAL_GPU, rm->gpu_index);
        if (!md)
            return -2;
        nv_ioctl_nvos33_parameters_with_fd m;
        memset(&m, 0, sizeof m);
        m.fd = nvhal_fd(md);
        m.params.hClient = rm->client;
        m.params.hDevice = rm->device;
        m.params.hMemory = h;
        m.params.length = size;
        if (nvhal_ioctl(rm->ctl, NV_ESC_RM_MAP_MEMORY, &m, sizeof m) != 0)
        {
            nvhal_close(md);
            return -2;
        }
        if (m.params.status != 0)
        {
            rm->last_status = m.params.status;
            nvhal_close(md);
            return -3;
        }
        out->cpu = nvhal_mmap(md, 0, size, 3);
        if (!out->cpu)
        {
            nvhal_close(md);
            return -4;
        }
        out->map_dev = md;
    }
    return 0;
}

int nvmem_map_fb_offset(nvrm_t *rm, uint64_t fb_offset, uint64_t size, nvbuf_t *out)
{
    int st;
    memset(out, 0, sizeof *out);
    size = ALIGN_UP(size, 0x10000);

    /* Allocate a VRAM object pinned at the scanout's existing FB offset. The
     * memory is already there (display surface); FIXED_ADDRESS_ALLOCATE just gives
     * us a handle to it to map into the vaspace. */
    NV_MEMORY_ALLOCATION_PARAMS p;
    memset(&p, 0, sizeof p);
    p.owner = rm->client;
    p.type = NVOS32_TYPE_IMAGE;
    p.size = size;
    p.alignment = 0x10000;
    p.offset = fb_offset; /* [IN] desired FB offset (FIXED_ADDRESS_ALLOCATE) */
    p.limit = size - 1;
    p.format = 6; /* pitch */
    p.attr = (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27);
    p.attr2 = (NVOS32_ATTR2_GPU_CACHEABLE_YES << 2) | NVOS32_ATTR2_ZBC_PREFER_NO_ZBC;
    p.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED |
              NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT |
              NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE | NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM;

    uint32_t h = nvrm_alloc(rm, rm->device, NV1_MEMORY_USER, &p, sizeof p, &st);
    if (!h)
    {
        rm->last_status = st;
        return -1;
    }
    out->mem_handle = h;
    out->size = size;
    out->vram_phys = p.offset;

    uint64_t va = nvrm_alloc_va(rm, size, 0x10000);
    NVOS46_PARAMETERS dma;
    memset(&dma, 0, sizeof dma);
    dma.hClient = rm->client;
    dma.hDevice = rm->device;
    dma.hDma = rm->virtmem;
    dma.hMemory = h;
    dma.length = size;
    dma.flags = (NVOS46_FLAGS_PAGE_SIZE_4KB << 8) | (NVOS46_FLAGS_CACHE_SNOOP_ENABLE << 4) |
                (NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE << 15);
    dma.dmaOffset = va;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_MAP_MEMORY_DMA, &dma, sizeof dma) != 0 || dma.status != 0)
    {
        rm->last_status = dma.status;
        nvrm_free(rm, rm->device, h);
        memset(out, 0, sizeof *out);
        return -6;
    }
    out->gpu_va = va;
    return 0;
}

#ifndef NV01_MEMORY_FRAMEBUFFER_CONSOLE
#define NV01_MEMORY_FRAMEBUFFER_CONSOLE 0x00000076
#endif
#ifndef NV01_MEMORY_SYSTEM
#define NV01_MEMORY_SYSTEM 0x0000003E
#endif
#ifndef NVOS32_ATTR_FORMAT_PITCH
#define NVOS32_ATTR_FORMAT_PITCH 0x00000000
#endif
#ifndef NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS
#define NVOS32_ATTR_PHYSICALITY_NONCONTIGUOUS 0x00000001
#endif
#ifndef NVOS32_ATTR_COHERENCY_WRITE_BACK
#define NVOS32_ATTR_COHERENCY_WRITE_BACK 0x00000005
#endif
#ifndef NVOS32_ATTR_LOCATION_PCI
#define NVOS32_ATTR_LOCATION_PCI 0x00000001
#endif
#ifndef NVOS32_ATTR2_GPU_CACHEABLE_YES
#define NVOS32_ATTR2_GPU_CACHEABLE_YES 0x00000001
#endif
/* Map the GPU's EXISTING console/scanout surface into a GPU VA via the dedicated
 * RM class (no fresh allocation, no FIXED_ADDRESS over the display surface). A GPU
 * kernel can then write the frame straight to what the display scans out. */
int nvmem_alloc_console(nvrm_t *rm, uint64_t size, nvbuf_t *out)
{
    memset(out, 0, sizeof *out);
    size = ALIGN_UP(size, 0x10000);
    /* The console class is kernel-privileged; the user escape is refused, so the
     * backend allocs it through the internal RMAPI. The handle lands in our client,
     * so the normal user-path DMA map below can map it to a GPU VA. */
    uint32_t h = 0;
    if (nvhal_alloc_console(rm->client, rm->device, &h) != 0 || !h)
        return -1;
    out->mem_handle = h;
    out->size = size;

    uint64_t va = nvrm_alloc_va(rm, size, 0x10000);
    NVOS46_PARAMETERS dma;
    memset(&dma, 0, sizeof dma);
    dma.hClient = rm->client;
    dma.hDevice = rm->device;
    dma.hDma = rm->virtmem;
    dma.hMemory = h;
    dma.length = size;
    dma.flags = (NVOS46_FLAGS_PAGE_SIZE_4KB << 8) | (NVOS46_FLAGS_CACHE_SNOOP_ENABLE << 4) |
                (NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE << 15);
    dma.dmaOffset = va;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_MAP_MEMORY_DMA, &dma, sizeof dma) != 0 || dma.status != 0)
    {
        rm->last_status = dma.status;
        nvrm_free(rm, rm->device, h);
        memset(out, 0, sizeof *out);
        return -6;
    }
    out->gpu_va = va;
    return 0;
}

int nvmem_alloc_sysmem(nvrm_t *rm, uint64_t size, nvbuf_t *out)
{
    int st;
    memset(out, 0, sizeof *out);
    size = ALIGN_UP(size, 0x10000);

    NV_MEMORY_ALLOCATION_PARAMS p;
    memset(&p, 0, sizeof p);
    p.owner = rm->client;
    p.type = NVOS32_TYPE_IMAGE;
    p.size = size;
    p.alignment = 0x10000;
    p.offset = 0;
    p.limit = size - 1;
    /* SYSTEM memory (NV01_MEMORY_SYSTEM): CONTIGUOUS pitch pages so there is a
     * single physical base we can reach as a plain identity-mapped CPU pointer
     * (RM_MAP_MEMORY is a BAR path and is NOT_SUPPORTED for sysmem). CPU write-back
     * cached; the GPU DMA map is snooped so GPU writes stay cache-coherent. */
    p.attr = (NVOS32_ATTR_PHYSICALITY_CONTIGUOUS << 27) | (NVOS32_ATTR_LOCATION_PCI << 25) |
             (NVOS32_ATTR_FORMAT_PITCH << 16) | (NVOS32_ATTR_COHERENCY_WRITE_BACK << 29);
    p.attr2 = (NVOS32_ATTR2_GPU_CACHEABLE_YES << 2);
    p.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED;

    uint32_t h = nvrm_alloc(rm, rm->device, NV01_MEMORY_SYSTEM, &p, sizeof p, &st);
    if (!h)
    {
        rm->last_status = st;
        return -1;
    }
    out->mem_handle = h;
    out->size = size;
    out->vram_phys = p.offset;

    uint64_t va = nvrm_alloc_va(rm, size, 0x10000);
    NVOS46_PARAMETERS dma;
    memset(&dma, 0, sizeof dma);
    dma.hClient = rm->client;
    dma.hDevice = rm->device;
    dma.hDma = rm->virtmem;
    dma.hMemory = h;
    dma.length = size;
    dma.flags = (NVOS46_FLAGS_PAGE_SIZE_4KB << 8) | (NVOS46_FLAGS_CACHE_SNOOP_ENABLE << 4) |
                (NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE << 15);
    dma.dmaOffset = va;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_MAP_MEMORY_DMA, &dma, sizeof dma) != 0 || dma.status != 0)
    {
        rm->last_status = dma.status;
        nvrm_free(rm, rm->device, h);
        memset(out, 0, sizeof *out);
        return -6;
    }
    out->gpu_va = va;

    /* CPU pointer: sysmem is plain RAM, reachable directly via the identity map — no
     * RM BAR mapping (NOT_SUPPORTED for sysmem). Query the physical base from the
     * memory object (GET_SURFACE_PHYS_ATTR: memOffset is in/out) and translate it. */
#define NV0041_CTRL_CMD_GET_SURFACE_PHYS_ATTR 0x410103u
    struct
    {
        uint64_t memOffset;
        uint32_t memFormat, comprOffset, comprFormat, memAperture, gpuCacheAttr, gpuP2PCacheAttr,
            mmuContext;
        uint64_t contigSegmentSize;
    } pa;
    memset(&pa, 0, sizeof pa);
    pa.memOffset = 0; /* in: offset within surface; out: physical address */
    if (nvrm_control(rm, h, NV0041_CTRL_CMD_GET_SURFACE_PHYS_ATTR, &pa, sizeof pa) != 0 ||
        pa.memOffset == 0)
    {
        nvrm_free(rm, rm->device, h);
        memset(out, 0, sizeof *out);
        return -2;
    }
    out->vram_phys = pa.memOffset;
    out->cpu = nvhal_phys_to_virt(pa.memOffset);
    if (!out->cpu)
    {
        nvrm_free(rm, rm->device, h);
        memset(out, 0, sizeof *out);
        return -2;
    }
    return 0;
}

int nvmem_map_cpu(nvrm_t *rm, nvbuf_t *b)
{
    if (!b->mem_handle || !b->size)
        return -1;
    if (b->cpu)
        return 0; /* already mapped */
    nvhal_dev *md = nvhal_open(NVHAL_GPU, rm->gpu_index);
    if (!md)
        return -2;
    nv_ioctl_nvos33_parameters_with_fd m;
    memset(&m, 0, sizeof m);
    m.fd = nvhal_fd(md);
    m.params.hClient = rm->client;
    m.params.hDevice = rm->device;
    m.params.hMemory = b->mem_handle;
    m.params.length = b->size;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_MAP_MEMORY, &m, sizeof m) != 0 || m.params.status != 0)
    {
        rm->last_status = m.params.status;
        nvhal_close(md);
        return -3;
    }
    b->cpu = nvhal_mmap(md, 0, b->size, 3);
    if (!b->cpu)
    {
        nvhal_close(md);
        return -4;
    }
    b->map_dev = md;
    return 0;
}

void nvmem_free(nvrm_t *rm, nvbuf_t *b)
{
    if (b->cpu)
        nvhal_munmap(b->cpu, b->size);
    if (b->map_dev)
        nvhal_close(b->map_dev);
    if (b->mem_handle)
        nvrm_free(rm, rm->device, b->mem_handle);
    memset(b, 0, sizeof *b);
}

void nvmem_drop_cpu(nvbuf_t *b)
{
    if (b->cpu)
    {
        /* The CPU mapping may be Write-Combining (GPUOS maps the FB BAR WC); drain
         * the WC write buffers so the just-uploaded data is in VRAM before the GPU
         * reads it. A no-op for cached/UC mappings. */
        __sync_synchronize();
        nvhal_munmap(b->cpu, b->size);
        b->cpu = 0;
    }
    if (b->map_dev)
    {
        nvhal_close(b->map_dev);
        b->map_dev = 0;
    }
}
