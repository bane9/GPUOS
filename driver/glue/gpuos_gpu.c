/* GPUOS: direct GPU MMIO probe.
 *
 * Proves the passed-through GPU is reachable over MMIO by reading NV_PMC_BOOT_0
 * (BAR0 offset 0) — the chip-identification register the RM reads first during
 * rm_init_adapter. A sane (non-0 / non-0xFFFFFFFF) value means our PCI + BAR
 * mapping path works against real hardware; it's the foundation device init
 * builds on.
 */
#include "os-interface.h"

extern int nv_printf(unsigned int level, const char *fmt, ...);

#define NV_PMC_BOOT_0 0x00000000

int gpuos_gpu_mmio_probe(unsigned char bus, unsigned char slot, unsigned char func)
{
    NvU16 vendor = 0, device = 0, cmd = 0;
    NvU32 bar0lo = 0;
    NvU64 bar0;
    volatile NvU32 *regs;
    NvU32 boot0;

    void *h = os_pci_init_handle(0, bus, slot, func, &vendor, &device);
    if (!h || vendor != 0x10de)
    {
        nv_printf(0, "[gpuos] no NVIDIA GPU at %02x:%02x.%x\n", bus, slot, func);
        return -1;
    }
    nv_printf(0, "[gpuos] GPU %04x:%04x at %02x:%02x.%x\n", vendor, device, bus, slot, func);

    /* Enable memory-space decode + bus-master. */
    os_pci_read_word(h, 0x04, &cmd);
    os_pci_write_word(h, 0x04, (NvU16)(cmd | 0x6));

    /* BAR0 = register aperture. Handle 32- or 64-bit BAR. */
    os_pci_read_dword(h, 0x10, &bar0lo);
    bar0 = (NvU64)(bar0lo & ~0xFu);
    if (((bar0lo >> 1) & 0x3) == 0x2)
    { /* 64-bit BAR */
        NvU32 hi = 0;
        os_pci_read_dword(h, 0x14, &hi);
        bar0 |= ((NvU64)hi) << 32;
    }
    nv_printf(0, "[gpuos] BAR0 (regs) @ 0x%llx\n", (unsigned long long)bar0);
    if (bar0 == 0)
    {
        nv_printf(0, "[gpuos] BAR0 unassigned!\n");
        return -1;
    }

    /* Map 16 MiB register aperture (identity under Boot Services) and read it. */
    regs = (volatile NvU32 *)os_map_kernel_space(bar0, 0x1000000, 0);
    boot0 = regs[NV_PMC_BOOT_0 / 4];
    nv_printf(0, "[gpuos] NV_PMC_BOOT_0 = 0x%08x\n", boot0);

    if (boot0 == 0xFFFFFFFF || boot0 == 0)
    {
        nv_printf(0, "[gpuos] MMIO read failed (decode off / unmapped)\n");
        return -1;
    }

    /* Rough decode: architecture / implementation / revision. */
    nv_printf(0, "[gpuos] GPU alive: arch=0x%02x impl=0x%x majrev=0x%x minrev=0x%x\n",
              (boot0 >> 24) & 0x1f, (boot0 >> 20) & 0xf, (boot0 >> 4) & 0xf, boot0 & 0xf);
    return 0;
}
