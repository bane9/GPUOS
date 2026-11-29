/* GPUOS CPU page-table helper.
 *
 * OVMF identity-maps only low physical memory (roughly up to max RAM / 4 GiB),
 * so the GPU's high 64-bit BARs (the FB aperture lives at ~56 TiB) are NOT in
 * the boot-time page tables — CPU accesses to VRAM-via-BAR1 go nowhere. This
 * adds identity, uncached (UC) 1 GiB-page mappings for those BAR ranges to the
 * live UEFI page tables so the engine can touch GPU memory through BAR1.
 */
#include <stdint.h>

extern void *gpuos_alloc_pages(unsigned long npages); /* 4 KiB pages, identity-mapped */

#define PTE_P 0x001ULL   /* present */
#define PTE_RW 0x002ULL  /* writable */
#define PTE_PWT 0x008ULL /* write-through */
#define PTE_PCD 0x010ULL /* cache disable -> UC */
#define PTE_PS 0x080ULL  /* page size (1 GiB at PDPT level) */
#define PTE_ADDR 0x000FFFFFFFFFF000ULL
#define GIB 0x40000000ULL

static uint64_t read_cr3(void)
{
    uint64_t v;
    __asm__ __volatile__("mov %%cr3, %0" : "=r"(v));
    return v;
}
static void reload_cr3(void)
{
    uint64_t v = read_cr3();
    __asm__ __volatile__("mov %0, %%cr3" ::"r"(v) : "memory");
}
static uint64_t read_cr0(void)
{
    uint64_t v;
    __asm__ __volatile__("mov %%cr0, %0" : "=r"(v));
    return v;
}
static void write_cr0(uint64_t v)
{
    __asm__ __volatile__("mov %0, %%cr0" ::"r"(v) : "memory");
}
#define CR0_WP (1ULL << 16)

static uint64_t *alloc_zeroed_pt(void)
{
    uint64_t *p = (uint64_t *)gpuos_alloc_pages(1);
    unsigned i;
    if (!p)
        return 0;
    for (i = 0; i < 512; i++)
        p[i] = 0;
    return p;
}

/* Identity-map [phys, phys+size) as UC using 1 GiB pages in the live page
 * tables. Returns 0 on success, -1 on allocation failure. */
int gpuos_map_mmio_uc(uint64_t phys, uint64_t size)
{
    uint64_t *pml4 = (uint64_t *)(read_cr3() & PTE_ADDR);
    uint64_t end = phys + size;
    uint64_t a = phys & ~(GIB - 1); /* 1 GiB align down */
    uint64_t cr0 = read_cr0();

    /* OVMF marks its page-table pages read-only; allow supervisor writes. */
    write_cr0(cr0 & ~CR0_WP);

    for (; a < end; a += GIB)
    {
        uint64_t i4 = (a >> 39) & 0x1FF;
        uint64_t i3 = (a >> 30) & 0x1FF;
        uint64_t *pdpt;

        if (!(pml4[i4] & PTE_P))
        {
            uint64_t *np = alloc_zeroed_pt();
            if (!np)
            {
                write_cr0(cr0);
                return -1;
            }
            pml4[i4] = ((uint64_t)np & PTE_ADDR) | PTE_P | PTE_RW;
            pdpt = np;
        }
        else
        {
            pdpt = (uint64_t *)(pml4[i4] & PTE_ADDR);
        }

        /* 1 GiB UC identity page (overrides any existing OVMF mapping for the
         * same BAR range, which was cached/incoherent for MMIO). */
        pdpt[i3] = (a & PTE_ADDR) | PTE_P | PTE_RW | PTE_PS | PTE_PCD | PTE_PWT;
    }

    write_cr0(cr0);
    reload_cr3();
    return 0;
}
