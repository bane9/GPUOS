/* GPUOS: nv_* system-memory glue — DMA-capable page allocation for the RM
 * (GSP RPC queues, flush buffers, etc.).
 *
 * NV_RM_PAGE_SIZE == os_page_size == 4K here, so the RM's page arrays are one
 * physical address per 4K page. We back allocations with gpuos_alloc_pages,
 * which returns contiguous, page-aligned, identity-mapped (virt==phys) memory
 * that the passed-through GPU can DMA to via the VFIO IOMMU mapping.
 *
 * Mirrors kernel-open/nvidia/nv.c {nv_alloc_pages,nv_free_pages,
 * nv_alloc_kernel_mapping,nv_free_kernel_mapping}, minus Linux page structs.
 */
#include "gpuos_host.h"
#include "nv.h"
#include "os/os.h"

extern void *memset(void *, int, unsigned long);

#define GPUOS_PAGE 4096ULL

typedef struct
{
    NvU64 base_phys;
    NvU32 npages; /* 4K pages */
} gpuos_pages_t;

NV_STATUS nv_alloc_pages(nv_state_t *nv, NvU32 page_count, NvU64 page_size, NvBool contiguous,
                         NvU32 cache_type, NvBool zeroed, NvBool unencrypted, NvS32 node_id,
                         NvU64 *pte_array, void **priv_data)
{
    gpuos_pages_t *a;
    void *va;
    NvU64 base;
    NvU32 i;

    (void)nv;
    (void)page_size;
    (void)cache_type;
    (void)unencrypted;
    (void)node_id;

    a = gpuos_alloc(sizeof(*a));
    if (!a)
        return NV_ERR_NO_MEMORY;

    /* page_count is the OS (4K) page count. Allocate one contiguous block. */
    va = gpuos_alloc_pages(page_count);
    if (!va)
    {
        gpuos_free(a);
        return NV_ERR_NO_MEMORY;
    }
    base = gpuos_virt_to_phys(va);

    if (zeroed)
        memset(va, 0, (unsigned long)((NvU64)page_count * GPUOS_PAGE));

    a->base_phys = base;
    a->npages = page_count;

    /* Contiguous: one base address. Else one physical address per 4K page
     * (still contiguous underneath, so base + i*4K). */
    if (contiguous)
    {
        pte_array[0] = base;
    }
    else
    {
        for (i = 0; i < page_count; i++)
            pte_array[i] = base + (NvU64)i * GPUOS_PAGE;
    }

    *priv_data = a;
    return NV_OK;
}

NV_STATUS nv_free_pages(nv_state_t *nv, NvU32 page_count, NvBool contiguous, NvU32 cache_type,
                        void *priv_data)
{
    gpuos_pages_t *a = priv_data;
    (void)nv;
    (void)page_count;
    (void)contiguous;
    (void)cache_type;
    if (a)
    {
        gpuos_free_pages(gpuos_phys_to_virt(a->base_phys), a->npages);
        gpuos_free(a);
    }
    return NV_OK;
}

/* Return a kernel VA for pageIndex/pageOffset into the allocation. Identity
 * mapped, so VA == phys. No separate mapping object to track. */
void *nv_alloc_kernel_mapping(nv_state_t *nv, void *priv_data, NvU64 pageIndex, NvU32 pageOffset,
                              NvU64 size, void **pPrivate)
{
    gpuos_pages_t *a = priv_data;
    (void)nv;
    (void)size;
    if (pPrivate)
        *pPrivate = (void *)0;
    if (!a)
        return (void *)0;
    return gpuos_phys_to_virt(a->base_phys + pageIndex * GPUOS_PAGE + pageOffset);
}

void nv_free_kernel_mapping(nv_state_t *nv, void *priv_data, void *address, void *pPrivate)
{
    (void)nv;
    (void)priv_data;
    (void)address;
    (void)pPrivate;
    /* identity mapping: nothing to unmap */
}
