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

#define PTE_P 0x001ULL       /* present */
#define PTE_RW 0x002ULL      /* writable */
#define PTE_PWT 0x008ULL     /* write-through */
#define PTE_PCD 0x010ULL     /* cache disable -> UC */
#define PTE_PS 0x080ULL      /* page size (1 GiB at PDPT level) */
#define PTE_PAT_LG 0x1000ULL /* PAT bit for large (1GiB/2MiB) pages */
#define PTE_ADDR 0x000FFFFFFFFFF000ULL
#define GIB 0x40000000ULL
#define IA32_PAT 0x277

static uint64_t rdmsr(unsigned m)
{
    unsigned lo, hi;
    __asm__ __volatile__("rdmsr" : "=a"(lo), "=d"(hi) : "c"(m));
    return ((uint64_t)hi << 32) | lo;
}
static void wrmsr(unsigned m, uint64_t v)
{
    __asm__ __volatile__("wrmsr" ::"c"(m), "a"((unsigned)v), "d"((unsigned)(v >> 32)));
}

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

/* Program IA32_PAT entry 1 (selected by PWT=1,PCD=0,PAT=0) to Write-Combining.
 * Default PA1 is WT and unused by OVMF, so repurposing it is safe. Call once
 * before mapping any WC range. Done with caches disabled per Intel SDM. */
void gpuos_pat_init_wc(void)
{
    uint64_t pat, cr0 = read_cr0();
    __asm__ __volatile__("cli");
    __asm__ __volatile__("wbinvd" ::: "memory");
    write_cr0(cr0 | (1ULL << 30)); /* CR0.CD = 1 (no-fill) */
    __asm__ __volatile__("wbinvd" ::: "memory");
    reload_cr3(); /* flush TLB */
    pat = rdmsr(IA32_PAT);
    pat = (pat & ~(0xFFULL << 8)) | (0x01ULL << 8); /* PA1 = WC (0x01) */
    wrmsr(IA32_PAT, pat);
    __asm__ __volatile__("wbinvd" ::: "memory");
    reload_cr3();
    write_cr0(cr0); /* restore (CD=0) */
    __asm__ __volatile__("sti");
}

/* Identity-map [phys, phys+size) with 1 GiB pages. `wc` selects Write-Combining
 * (PA1, needs gpuos_pat_init_wc first) vs Uncacheable. Returns 0 / -1. */
static int map_range(uint64_t phys, uint64_t size, int wc)
{
    uint64_t *pml4 = (uint64_t *)(read_cr3() & PTE_ADDR);
    uint64_t end = phys + size;
    uint64_t a = phys & ~(GIB - 1); /* 1 GiB align down */
    uint64_t cr0 = read_cr0();
    /* WC = PAT index 1 (PWT=1, PCD=0, PAT=0); UC = PCD|PWT (index 3). */
    uint64_t memtype = wc ? PTE_PWT : (PTE_PCD | PTE_PWT);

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

        pdpt[i3] = (a & PTE_ADDR) | PTE_P | PTE_RW | PTE_PS | memtype;
    }

    write_cr0(cr0);
    reload_cr3();
    return 0;
}

int gpuos_map_mmio_uc(uint64_t phys, uint64_t size)
{
    return map_range(phys, size, 0);
}
int gpuos_map_mmio_wc(uint64_t phys, uint64_t size)
{
    return map_range(phys, size, 1);
}

#define TWO_MB 0x200000ULL
#define FOUR_K 0x1000ULL

/* Change the CPU cache attribute of an identity-mapped RAM range to UC (uc=1) or
 * back to WB (uc=0), splitting any covering 1GiB/2MiB pages down to 4KiB so only
 * the requested pages change. Needed because the RM maps NV_MEMORY_UNCACHED
 * sysmem non-coherently on the GPU (no-snoop DMA); without a matching UC CPU
 * mapping the CPU reads stale cached data after a GPU write (the CE self-test). */
static int set_cache_range(uint64_t phys, uint64_t size, int uc)
{
    uint64_t *pml4 = (uint64_t *)(read_cr3() & PTE_ADDR);
    uint64_t cr0 = read_cr0();
    uint64_t a = phys & ~(FOUR_K - 1);
    uint64_t end = (phys + size + FOUR_K - 1) & ~(FOUR_K - 1);
    int rc = 0;

    write_cr0(cr0 & ~CR0_WP); /* OVMF marks page-table pages read-only */
    for (; a < end; a += FOUR_K)
    {
        uint64_t i4 = (a >> 39) & 0x1FF, i3 = (a >> 30) & 0x1FF, i2 = (a >> 21) & 0x1FF,
                 i1 = (a >> 12) & 0x1FF;
        uint64_t *pdpt, *pd, *pt;

        if (!(pml4[i4] & PTE_P))
        {
            rc = -1;
            break;
        }
        pdpt = (uint64_t *)(pml4[i4] & PTE_ADDR);
        if (!(pdpt[i3] & PTE_P))
        {
            rc = -1;
            break;
        }
        if (pdpt[i3] & PTE_PS) /* split 1GiB -> 512x2MiB */
        {
            uint64_t base = pdpt[i3] & PTE_ADDR & ~(GIB - 1);
            uint64_t *np = alloc_zeroed_pt();
            if (!np)
            {
                rc = -1;
                break;
            }
            for (int j = 0; j < 512; j++)
                np[j] = (base + (uint64_t)j * TWO_MB) | PTE_P | PTE_RW | PTE_PS;
            pdpt[i3] = ((uint64_t)np & PTE_ADDR) | PTE_P | PTE_RW;
        }
        pd = (uint64_t *)(pdpt[i3] & PTE_ADDR);
        if (!(pd[i2] & PTE_P))
        {
            rc = -1;
            break;
        }
        if (pd[i2] & PTE_PS) /* split 2MiB -> 512x4KiB */
        {
            uint64_t base = pd[i2] & PTE_ADDR & ~(TWO_MB - 1);
            uint64_t *np = alloc_zeroed_pt();
            if (!np)
            {
                rc = -1;
                break;
            }
            for (int j = 0; j < 512; j++)
                np[j] = (base + (uint64_t)j * FOUR_K) | PTE_P | PTE_RW;
            pd[i2] = ((uint64_t)np & PTE_ADDR) | PTE_P | PTE_RW;
        }
        pt = (uint64_t *)(pd[i2] & PTE_ADDR);
        {
            uint64_t e = pt[i1] & ~(PTE_PCD | PTE_PWT);
            if (uc)
                e |= (PTE_PCD | PTE_PWT); /* PAT index 3 = UC (PAT bit clear) */
            pt[i1] = e;
        }
    }
    write_cr0(cr0);
    __asm__ __volatile__("wbinvd" ::: "memory"); /* drop stale WB lines for these pages */
    reload_cr3();                                /* flush TLB */
    return rc;
}

int gpuos_set_mem_uc(uint64_t phys, uint64_t size)
{
    return set_cache_range(phys, size, 1);
}
int gpuos_set_mem_wb(uint64_t phys, uint64_t size)
{
    return set_cache_range(phys, size, 0);
}
