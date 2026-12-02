/* GPUOS: GPU device bring-up — build nv_state_t and call into the RM.
 *
 * Mirrors the essential parts of kernel-open/nvidia/nv-pci.c probe + nv.c
 * nv_start_device, minus Linux glue (power/MSI/IRQ/kthreads): fill PCI info and
 * BAR apertures, then rm_init_private_state() -> rm_init_adapter(). The RM maps
 * the BARs and reads NV_PMC_BOOT_0 itself (osinit.c).
 *
 * On Ada this reaches the GSP-RM firmware load (nv_get_firmware) — currently a
 * stub, so rm_init_adapter is expected to fail there; the logs/traces map what
 * to implement next (GSP firmware + boot).
 */
#include "gpuos_host.h"
#include "nv.h"
#include "os/os.h"

extern NvBool rm_init_private_state(nvidia_stack_t *, nv_state_t *);
extern NvBool rm_init_adapter(nvidia_stack_t *, nv_state_t *);
extern int nv_printf(unsigned int level, const char *fmt, ...);
extern int gpuos_map_mmio_uc(NvU64 phys, NvU64 size);
extern int gpuos_map_mmio_wc(NvU64 phys, NvU64 size);
extern void gpuos_pat_init_wc(void);

/* --- ECAM / MMCONFIG access for extended PCIe config space (offset >= 0x100) -
 * Legacy 0xCF8/0xCFC only reaches the first 256 bytes, so the Resizable BAR
 * capability (ext cap 0x15) is unreachable that way. The MMCONFIG window base
 * comes from the q35 host bridge PCIEXBAR (dev 0:0.0, cfg 0x60). */
static NvU64 g_mmcfg;

static void ecam_init(void)
{
    NvU16 v = 0, d = 0;
    NvU32 lo = 0, hi = 0;
    void *hb = os_pci_init_handle(0, 0, 0, 0, &v, &d);
    if (!hb)
        return;
    os_pci_read_dword(hb, 0x60, &lo); /* PCIEXBAR lo */
    os_pci_read_dword(hb, 0x64, &hi); /* PCIEXBAR hi */
    if (!(lo & 0x1))                  /* PCIEXBAREN */
    {
        nv_printf(0, "[gpuos] ecam: PCIEXBAR disabled (0x%x)\n", lo);
        return;
    }
    g_mmcfg = (((NvU64)hi << 32) | (lo & 0xF0000000u)); /* 256MB-aligned base */
    gpuos_map_mmio_uc(g_mmcfg, 0x10000000);             /* map 256MB UC */
    nv_printf(0, "[gpuos] ecam: MMCONFIG base=0x%llx (PCIEXBAR lo=0x%x)\n",
              (unsigned long long)g_mmcfg, lo);
}

static volatile NvU32 *ecam(NvU8 bus, NvU8 dev, NvU8 fn, NvU32 reg)
{
    return (volatile NvU32 *)(NvUPtr)(g_mmcfg + ((NvU64)bus << 20) + ((NvU64)dev << 15) +
                                      ((NvU64)fn << 12) + (reg & 0xFFF));
}

/* Faithful nv_resize_pcie_bars() (kernel-open/nvidia/nv-pci.c): with memory
 * decode disabled, RELEASE (clear) BAR1 + BAR3 address registers, write the
 * REBAR size for BAR1, then REASSIGN (rewrite) the BAR addresses, and re-enable
 * decode. The release/reassign *around* the REBAR write is the part the kernel
 * PCI core does that our old commit-only path skipped; it re-latches the GPU's
 * internal BAR1 aperture decoder. */
static void ecam_resize_bars_dance(NvU8 bus, NvU8 dev, NvU8 fn, NvU32 size_log2)
{
    void *lh;
    NvU16 v = 0, dd = 0, cmd = 0;
    NvU32 b1lo = 0, b1hi = 0, b3lo = 0, b3hi = 0, off = 0x100, guard = 0;
    if (!g_mmcfg)
        return;
    lh = os_pci_init_handle(0, bus, dev, fn, &v, &dd);

    /* 1. disable memory decode (required before resizing) */
    os_pci_read_word(lh, 0x04, &cmd);
    os_pci_write_word(lh, 0x04, (NvU16)(cmd & ~0x2));

    /* 2. save BAR1 (0x14/0x18, 64-bit) + BAR3 (0x1C/0x20, 64-bit) */
    os_pci_read_dword(lh, 0x14, &b1lo);
    os_pci_read_dword(lh, 0x18, &b1hi);
    os_pci_read_dword(lh, 0x1C, &b3lo);
    os_pci_read_dword(lh, 0x20, &b3hi);

    /* 3. RELEASE: clear BAR1 + BAR3 address registers (pci_release_resource) */
    os_pci_write_dword(lh, 0x14, 0);
    os_pci_write_dword(lh, 0x18, 0);
    os_pci_write_dword(lh, 0x1C, 0);
    os_pci_write_dword(lh, 0x20, 0);

    /* 4. resize BAR1 via the REBAR control BAR_SIZE field (pci_resize_resource) */
    while (off && off < 0x1000 && guard++ < 64)
    {
        NvU32 hdr = ecam(bus, dev, fn, off)[0];
        if ((hdr & 0xffff) == 0x0015)
        {
            for (int i = 0; i < 6; i++)
            {
                volatile NvU32 *ctlp = ecam(bus, dev, fn, off + 8 + i * 8);
                NvU32 ctl = ctlp[0];
                if ((ctl & 0x7) == 1 /* BAR1 */)
                {
                    NvU32 nc = (ctl & ~0x00003F00u) | ((size_log2 - 20) << 8);
                    ctlp[0] = nc;
                    __asm__ __volatile__("mfence" ::: "memory");
                    break;
                }
            }
            break;
        }
        off = hdr >> 20;
    }

    /* 5. REASSIGN: rewrite the BAR addresses (pci_assign_unassigned_bus_resources) */
    os_pci_write_dword(lh, 0x14, b1lo);
    os_pci_write_dword(lh, 0x18, b1hi);
    os_pci_write_dword(lh, 0x1C, b3lo);
    os_pci_write_dword(lh, 0x20, b3hi);

    /* 6. re-enable memory decode */
    os_pci_write_word(lh, 0x04, cmd);
}

/* Read a BAR at PCI config offset cfgoff: return base address + size. Caller
 * must have memory-decode disabled (we write the all-ones size probe). */
static void read_bar(void *h, NvU32 cfgoff, NvU64 *addr, NvU64 *size)
{
    NvU32 lo = 0, hi = 0, plo = 0, phi = 0;
    int is64;

    os_pci_read_dword(h, cfgoff, &lo);
    is64 = (((lo >> 1) & 0x3) == 0x2);

    os_pci_write_dword(h, cfgoff, 0xFFFFFFFF);
    os_pci_read_dword(h, cfgoff, &plo);
    os_pci_write_dword(h, cfgoff, lo); /* restore */

    if (is64)
    {
        os_pci_read_dword(h, cfgoff + 4, &hi);
        os_pci_write_dword(h, cfgoff + 4, 0xFFFFFFFF);
        os_pci_read_dword(h, cfgoff + 4, &phi);
        os_pci_write_dword(h, cfgoff + 4, hi); /* restore */
        *addr = ((NvU64)hi << 32) | (lo & ~0xFu);
        {
            NvU64 m = ((NvU64)phi << 32) | (plo & ~0xFu);
            *size = ~m + 1;
        }
    }
    else
    {
        NvU32 m = plo & 0xFFFFFFF0u;
        *addr = (NvU64)(lo & ~0xFu);
        *size = (NvU64)((~m) + 1);
    }
}

int gpuos_gpu_init_adapter(nvidia_stack_t *sp, unsigned char bus, unsigned char slot,
                           unsigned char func)
{
    NvU16 vendor = 0, device = 0, cmd = 0;
    NvU32 subsys = 0;
    nv_state_t *nv;
    unsigned int i;

    void *h = os_pci_init_handle(0, bus, slot, func, &vendor, &device);
    if (!h || vendor != 0x10de)
    {
        nv_printf(0, "[gpuos] init_adapter: no NVIDIA GPU at %02x:%02x.%x\n", bus, slot, func);
        return -1;
    }

    /* Resizable BAR state via ECAM (the 16GB FB BAR decode is gated here). */
    /* nv_resize_pcie_bars(): with mem-decode off, release BAR1+BAR3, resize BAR1
     * to 16GB (2^34), reassign. Needed on firmware that leaves BAR1 at its small
     * default; a no-op where it is already 16GB (e.g. vfio/BIOS ReBAR). */
    ecam_init();
    ecam_resize_bars_dance(bus, slot, func, 34);

    nv = gpuos_alloc(sizeof(*nv));
    if (!nv)
    {
        nv_printf(0, "[gpuos] init_adapter: nv_state_t alloc failed\n");
        return -1;
    }
    for (i = 0; i < sizeof(*nv); i++)
        ((char *)nv)[i] = 0;

    /* PCI identity. */
    nv->pci_info.domain = 0;
    nv->pci_info.bus = bus;
    nv->pci_info.slot = slot;
    nv->pci_info.function = func;
    nv->pci_info.vendor_id = vendor;
    nv->pci_info.device_id = device;
    os_pci_read_dword(h, 0x2C, &subsys);
    nv->subsystem_vendor = (NvU16)(subsys & 0xFFFF);
    nv->subsystem_id = (NvU16)(subsys >> 16);

    /* Probe BARs with memory decode disabled, then enable mem + bus-master. */
    os_pci_read_word(h, 0x04, &cmd);
    os_pci_write_word(h, 0x04, (NvU16)(cmd & ~0x2));
    read_bar(h, 0x10, &nv->bars[NV_GPU_BAR_INDEX_REGS].cpu_address,
             &nv->bars[NV_GPU_BAR_INDEX_REGS].size);
    read_bar(h, 0x14, &nv->bars[NV_GPU_BAR_INDEX_FB].cpu_address,
             &nv->bars[NV_GPU_BAR_INDEX_FB].size);
    read_bar(h, 0x1C, &nv->bars[NV_GPU_BAR_INDEX_IMEM].cpu_address,
             &nv->bars[NV_GPU_BAR_INDEX_IMEM].size);
    nv->bars[NV_GPU_BAR_INDEX_REGS].offset = 0x10;
    nv->bars[NV_GPU_BAR_INDEX_FB].offset = 0x14;
    nv->bars[NV_GPU_BAR_INDEX_IMEM].offset = 0x1C;
    nv->regs = &nv->bars[NV_GPU_BAR_INDEX_REGS];
    nv->fb = &nv->bars[NV_GPU_BAR_INDEX_FB];
    os_pci_write_word(h, 0x04, (NvU16)(cmd | 0x6));

    /* Publish the FB (BAR1) base + size so the GL backend can turn a console-FB
     * CPU/BAR1 address into an FB-relative VRAM offset and map the scanout into a
     * GPU VA (GPU-side present, no CPU blit). */
    {
        extern void gpuos_gpu_set_fb_bar1(unsigned long long base, unsigned long long size);
        gpuos_gpu_set_fb_bar1(nv->bars[NV_GPU_BAR_INDEX_FB].cpu_address,
                              nv->bars[NV_GPU_BAR_INDEX_FB].size);
    }

    /* OVMF only identity-maps low memory, so the high 64-bit BARs (FB aperture at
     * ~56 TiB, IMEM) are unmapped — add identity mappings so the CPU can reach
     * VRAM. FB (BAR1) is mapped Write-Combining: it carries the QMD ring, push
     * buffers and weight uploads, and WC coalesces those CPU->VRAM writes (UC
     * makes every dword a separate slow PCIe transaction — ~10x on decode). IMEM
     * (BAR2, RM instance memory) stays UC for strict ordering. */
    {
        gpuos_pat_init_wc();
        if (nv->bars[NV_GPU_BAR_INDEX_FB].cpu_address)
            gpuos_map_mmio_wc(nv->bars[NV_GPU_BAR_INDEX_FB].cpu_address,
                              nv->bars[NV_GPU_BAR_INDEX_FB].size);
        if (nv->bars[NV_GPU_BAR_INDEX_IMEM].cpu_address)
            gpuos_map_mmio_uc(nv->bars[NV_GPU_BAR_INDEX_IMEM].cpu_address,
                              nv->bars[NV_GPU_BAR_INDEX_IMEM].size);
    }

    /* Saved config space (NVRM_PCICFG_NUM_DWORDS dwords). */
    for (i = 0; i < NVRM_PCICFG_NUM_DWORDS; i++)
        os_pci_read_dword(h, i * 4, &nv->pci_cfg_space[i]);

    nv->handle = h;
    nv->dma_mask = 0xFFFFFFFFFFFFFFFFULL;

    /* Open RM is a GSP firmware client. */
    nv->request_firmware = NV_TRUE;
    nv->request_fw_client_rm = NV_TRUE;
    nv->allow_fallback_to_monolithic_rm = NV_FALSE;

    nv_printf(0, "[gpuos] init_adapter: %04x:%04x subsys %04x:%04x\n", vendor, device,
              nv->subsystem_vendor, nv->subsystem_id);
    nv_printf(0, "[gpuos]   REGS @ 0x%llx size %lluMB\n", (unsigned long long)nv->regs->cpu_address,
              (unsigned long long)(nv->regs->size >> 20));
    nv_printf(0, "[gpuos]   FB   @ 0x%llx size %lluMB\n", (unsigned long long)nv->fb->cpu_address,
              (unsigned long long)(nv->fb->size >> 20));
    nv_printf(0, "[gpuos]   IMEM @ 0x%llx size %lluMB\n",
              (unsigned long long)nv->bars[NV_GPU_BAR_INDEX_IMEM].cpu_address,
              (unsigned long long)(nv->bars[NV_GPU_BAR_INDEX_IMEM].size >> 20));

    /* From here the RM takes over the GPU (incl. BAR1). Stop all UEFI ConOut /
     * VGA output: the GOP framebuffer is in BAR1 and writes to it would fault. */
    {
        extern int gpuos_conout_off;
        extern void gpuos_gfx_enable(int);
        nv_printf(0, "[gpuos] console: ConOut/VGA OFF from here (serial + RAM log only)\n");
        gpuos_conout_off = 1;
        gpuos_gfx_enable(0); /* GOP FB is in BAR1; pause blits until RM re-maps it */
    }

    if (!rm_init_private_state(sp, nv))
    {
        nv_printf(0, "[gpuos] rm_init_private_state() FAILED\n");
        return -1;
    }
    nv_printf(0, "[gpuos] rm_init_private_state() ok\n");

    /* Register for POLLED interrupt servicing (cooperative, single-threaded).
     * We do not use async MSI: with it on, interrupts mid-GSP-boot destabilize
     * init (no-op RM locks + firmware non-reentrancy). Instead os_delay* polls
     * rm_isr in thread context, which also detects the sanity-test interrupt. */
    {
        extern void gpuos_gpu_poll_register(nvidia_stack_t *, nv_state_t *);
        gpuos_gpu_poll_register(sp, nv);
    }

    /* Faithfully mirror nv_start_device() (kernel-open/nvidia/nv.c): take a
     * COARSE dynamic-power ref so the GPU is held fully powered through adapter
     * init, exactly as the real driver does before rm_init_adapter(). */
    {
        extern NV_STATUS rm_ref_dynamic_power(nvidia_stack_t *, nv_state_t *,
                                              nv_dynamic_power_mode_t);
        (void)rm_ref_dynamic_power(sp, nv, NV_DYNAMIC_PM_COARSE);
    }

    nv_printf(0, "[gpuos] calling rm_init_adapter()...\n");

    if (!rm_init_adapter(sp, nv))
    {
        nv_printf(0, "[gpuos] rm_init_adapter() FAILED\n");
        return -1;
    }

    nv_printf(0, "[gpuos] *** rm_init_adapter() SUCCEEDED ***\n");

    /* Mirror the remainder of nv_start_device() after rm_init_adapter():
     * cache the UUID, mark the device initialized, push the dynamic-power
     * notifier state to GSP, then drop to FINE (no-op when mode==NEVER, so the
     * GPU stays fully powered). These finalize the OS<->GSP handshake. */
    {
        extern const NvU8 *rm_get_gpu_uuid_raw(nvidia_stack_t *, nv_state_t *);
        extern void rm_request_dnotifier_state(nvidia_stack_t *, nv_state_t *);
        extern void rm_unref_dynamic_power(nvidia_stack_t *, nv_state_t *, nv_dynamic_power_mode_t);
        (void)rm_get_gpu_uuid_raw(sp, nv);
        nv->flags |= NV_FLAG_INITIALIZED;
        rm_request_dnotifier_state(sp, nv);
        rm_unref_dynamic_power(sp, nv, NV_DYNAMIC_PM_FINE);
    }

    /* Expose sp + nv to the RM escape glue so the LLM engine's HAL can issue
     * rm_ioctl()s directly (no syscall). */
    /* Re-point the graphics console at the RM-preserved console framebuffer. The
     * GOP FB lives in BAR1; now that RM owns the GPU, map that physical range into
     * our page tables (WC) and resume on-screen rendering (dual-FB switch). */
    {
        extern int gpuos_gfx_get_fb(unsigned long long *, unsigned *, unsigned *, unsigned *,
                                    unsigned *, unsigned long long *);
        extern void gpuos_gfx_set_fb(volatile void *, unsigned, unsigned, unsigned);
        extern void gpuos_gfx_enable(int);
        unsigned long long phys = 0, size = 0;
        unsigned w = 0, h = 0, depth = 0, pitch = 0;
        if (gpuos_gfx_get_fb(&phys, &w, &h, &depth, &pitch, &size) && phys)
        {
            gpuos_map_mmio_wc(phys, size ? size : (NvU64)pitch * h);
            gpuos_gfx_enable(1);
            gpuos_gfx_set_fb((volatile void *)(NvUPtr)phys, w, h, pitch / 4);
            nv_printf(0, "[gpuos] gfx: console FB re-pointed to 0x%llx (post-GSP, WC)\n", phys);
        }
    }

    {
        extern void gpuos_rm_register_gpu(nvidia_stack_t *, nv_state_t *);
        extern int gpuos_rm_selftest(void);
        extern int gpuos_run_llm(void);
        /* Quake image links gpuos_quake.o (make APP=quake), which defines this;
         * the default LLM image does not, so the weak ref is NULL and the LLM
         * runs. The GPU console framebuffer + input HAL are up either way. */
        extern int gpuos_run_quake(void) __attribute__((weak));
        gpuos_rm_register_gpu(sp, nv);
        gpuos_rm_selftest();
        /* Run real GPU compute through the backend-agnostic engine (channel +
         * QMD + doorbell + RM-managed memory), or Quake 2 on the framebuffer. */
        if (gpuos_run_quake)
            gpuos_run_quake();
        else
            gpuos_run_llm();
    }
    return 0;
}
