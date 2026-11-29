/* GPUOS: os_* memory services, backed by the GPUOS host hooks.
 *
 * Under UEFI Boot Services the address space is identity-mapped, so virtual ==
 * physical and os_map_kernel_space is a pass-through. This changes when GPUOS
 * installs its own page tables after ExitBootServices; only the host hooks move.
 */
#include "gpuos_host.h"
#include "os-interface.h"

NV_STATUS os_alloc_mem(void **address, NvU64 size)
{
    if (!address)
        return NV_ERR_INVALID_ARGUMENT;
    *address = gpuos_alloc((gpuos_size_t)size);
    return *address ? NV_OK : NV_ERR_NO_MEMORY;
}

void os_free_mem(void *address)
{
    gpuos_free(address);
}

/* Allocate `pageCount` 4K pages on `node` (ignored: UMA). Returns the base
 * PHYSICAL address in *pAddress. */
NV_STATUS os_alloc_pages_node(NvS32 node, NvU32 pageCount, NvU32 flags, NvU64 *pAddress)
{
    void *va;
    (void)node;
    (void)flags;
    if (!pAddress)
        return NV_ERR_INVALID_ARGUMENT;
    va = gpuos_alloc_pages((gpuos_size_t)pageCount);
    if (!va)
        return NV_ERR_NO_MEMORY;
    *pAddress = gpuos_virt_to_phys(va);
    return NV_OK;
}

void os_free_pages_phys(NvU64 address, NvU32 pageCount)
{
    gpuos_free_pages(gpuos_phys_to_virt(address), (gpuos_size_t)pageCount);
}

/* Page refcount hooks — no page cache yet; treat as success no-ops. */
NV_STATUS os_get_page(NvU64 address)
{
    (void)address;
    return NV_OK;
}
NV_STATUS os_put_page(NvU64 address)
{
    (void)address;
    return NV_OK;
}

/* Map a physical range into kernel VA. Identity-mapped for now. */
void *os_map_kernel_space(NvU64 start, NvU64 size, NvU32 mode)
{
    (void)size;
    (void)mode;
    return gpuos_phys_to_virt(start);
}

void os_unmap_kernel_space(void *addr, NvU64 size)
{
    (void)addr;
    (void)size; /* nothing to tear down under identity mapping */
}
