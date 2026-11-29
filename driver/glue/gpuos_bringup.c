/* GPUOS driver bring-up (dry-run).
 *
 * Drives the NVIDIA RM's global one-time init (rm_init_rm) using our os_* layer,
 * with no GPU attached. Purpose: prove the os_* runtime carries the RM through
 * real initialization, surface the RM's own log output (now that nv_printf
 * works), and let [gpuos][stub] traces reveal the next thing to implement.
 *
 * This is compiled in the driver build, so it sees the real NVIDIA headers and
 * is built with the same ABI as the core.
 */
#include "gpuos_host.h"
#include "nv.h"
#include "os/os.h"

extern NvBool rm_init_rm(nvidia_stack_t *);
extern void rm_shutdown_rm(nvidia_stack_t *);

/* Called from GPUOS main after the PCI scan. Returns 0 on success. */
int gpuos_driver_bringup(void)
{
    nvidia_stack_t *sp;
    NvBool ok;
    NvU32 i;

    /* Raw marker as the very first instruction, bypassing nv_printf. */
    gpuos_console_puts("[gpuos] bringup: ENTERED\n");
    nv_printf(0, "[gpuos] bringup: enter (sizeof nvidia_stack_t=%d)\n", (int)sizeof(*sp));
    sp = gpuos_alloc(sizeof(*sp));
    nv_printf(0, "[gpuos] bringup: gpuos_alloc returned %p\n", sp);
    if (!sp)
    {
        nv_printf(0, "[gpuos] bringup: failed to allocate nvidia_stack_t\n");
        return -1;
    }
    for (i = 0; i < sizeof(*sp); i++)
        ((char *)sp)[i] = 0;
    sp->size = sizeof(sp->stack);
    sp->top = sp->stack + sp->size;
    nv_printf(0, "[gpuos] bringup: stack ready, size=%d top=%p\n", (int)sp->size, sp->top);

    nv_printf(0, "[gpuos] bringup: calling rm_init_rm() ...\n");
    ok = rm_init_rm(sp);
    nv_printf(0, "[gpuos] bringup: rm_init_rm() returned %d\n", (int)ok);

    if (ok)
    {
        extern int gpuos_gpu_init_adapter(nvidia_stack_t *, unsigned char, unsigned char,
                                          unsigned char);
        extern void *os_pci_init_handle(NvU32, NvU8, NvU8, NvU8, NvU16 *, NvU16 *);
        unsigned char gb = 0, gs = 2, gf = 0;
        int found = 0;
        for (int b = 0; b <= 4 && !found; b++)
            for (int s = 0; s < 32 && !found; s++)
            {
                NvU16 ven = 0, dev = 0;
                void *hh = os_pci_init_handle(0, (NvU8)b, (NvU8)s, 0, &ven, &dev);
                if (hh && ven == 0x10de)
                {
                    gb = (unsigned char)b;
                    gs = (unsigned char)s;
                    gf = 0;
                    found = 1;
                }
            }
        nv_printf(0, "[gpuos] bringup: --- GPU adapter init at %02x:%02x.%x (found=%d) ---\n", gb,
                  gs, gf, found);
        gpuos_gpu_init_adapter(sp, gb, gs, gf);
        /* Leave the GPU initialized and the RM up — an OS keeps the device
         * ready for work (CUDA next). We deliberately do NOT rm_shutdown_rm()
         * here: proper teardown needs rm_disable_adapter/rm_shutdown_adapter
         * first, and tearing down right after init just walks freed state. */
    }

    /* Note: sp and the RM stay live; do not free sp (the RM may reference it). */
    return ok ? 0 : -1;
}
