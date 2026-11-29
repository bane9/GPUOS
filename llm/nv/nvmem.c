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

    /* Map into the GPU virtual address space (UVM range + RM DMA map + UVM map). */
    uint64_t va = nvrm_alloc_va(rm, size, 0x10000);

    UVM_CREATE_EXTERNAL_RANGE_PARAMS cr;
    memset(&cr, 0, sizeof cr);
    cr.base = va;
    cr.length = size;
    if (nvhal_ioctl(rm->uvm, UVM_CREATE_EXTERNAL_RANGE, &cr, sizeof cr) != 0 || cr.rmStatus != 0)
    {
        rm->last_status = cr.rmStatus;
        return -5;
    }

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

    UVM_MAP_EXTERNAL_ALLOCATION_PARAMS um;
    memset(&um, 0, sizeof um);
    um.base = va;
    um.length = size;
    um.offset = 0;
    um.gpuAttributesCount = 1;
    um.rmCtrlFd = nvhal_fd(rm->ctl);
    um.hClient = rm->client;
    um.hMemory = h;
    for (int i = 0; i < 16; i++)
        um.perGpuAttributes[0].gpuUuid.uuid[i] = rm->gpu_uuid[i];
    um.perGpuAttributes[0].gpuMappingType = 1; /* read-write */
    if (nvhal_ioctl(rm->uvm, UVM_MAP_EXTERNAL_ALLOCATION, &um, sizeof um) != 0 || um.rmStatus != 0)
    {
        rm->last_status = um.rmStatus;
        return -7;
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
        nvhal_munmap(b->cpu, b->size);
        b->cpu = 0;
    }
    if (b->map_dev)
    {
        nvhal_close(b->map_dev);
        b->map_dev = 0;
    }
}
