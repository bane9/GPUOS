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
    NvU32 uncached;
} gpuos_pages_t;

/* Set the CPU cache attribute of an identity-mapped RAM range (src/gpuos_paging.c). */
extern int gpuos_set_mem_uc(NvU64 phys, NvU64 size);
extern int gpuos_set_mem_wb(NvU64 phys, NvU64 size);
extern int nv_printf(unsigned int, const char *, ...);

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

    /* Honor the cache attribute. The RM maps an NV_MEMORY_UNCACHED sysmem memdesc
     * non-coherently on the GPU (no-snoop DMA) and does NO CPU cache maintenance
     * for a snoop-capable dGPU, trusting the OS to have made the CPU mapping UC.
     * Make the identity pages genuinely UC, else the CPU reads stale cached data
     * after a GPU write (the mem_mgr.c:517 CE self-test). Do it before zeroing so
     * the zero write also bypasses the cache. */
    a->uncached = (cache_type != NV_MEMORY_CACHED);
    if (a->uncached)
    {
        static int logn;
        if (logn < 8)
        {
            nv_printf(0, "[dma] uncached sysmem: phys=0x%llx pages=%u ct=%u -> UC\n",
                      (unsigned long long)base, page_count, cache_type);
            logn++;
        }
        gpuos_set_mem_uc(base, (NvU64)page_count * GPUOS_PAGE);
    }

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
        /* Restore WB before returning the pages to the firmware pool, so a later
         * cached reuse of the same RAM isn't silently left UC. */
        if (a->uncached)
            gpuos_set_mem_wb(a->base_phys, (NvU64)a->npages * GPUOS_PAGE);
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
