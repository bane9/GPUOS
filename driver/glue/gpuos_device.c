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

    nv_printf(0, "[gpuos] calling rm_init_adapter()...\n");

    if (!rm_init_adapter(sp, nv))
    {
        nv_printf(0, "[gpuos] rm_init_adapter() FAILED\n");
        return -1;
    }

    nv_printf(0, "[gpuos] *** rm_init_adapter() SUCCEEDED ***\n");

    /* Expose sp + nv to the RM escape glue so the LLM engine's HAL can issue
     * rm_ioctl()s directly (no syscall). */
    {
        extern void gpuos_rm_register_gpu(nvidia_stack_t *, nv_state_t *);
        extern int gpuos_rm_selftest(void);
        extern int gpuos_engine_selftest(void);
        gpuos_rm_register_gpu(sp, nv);
        gpuos_rm_selftest();
        /* Run real GPU compute through the backend-agnostic engine (channel +
         * QMD + doorbell + RM-managed memory). Blocks at the CPU-mapping step
         * until gpuos_rm_map is wired (Phase 2b); fails gracefully until then. */
        gpuos_engine_selftest();
    }
    return 0;
}
