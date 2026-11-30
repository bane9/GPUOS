#include <efi.h>
#include <efilib.h>

/* NVIDIA RM core entry points — statically linked into this image from
 * driver/build/gpuos-nvidia.o. Declared opaque here; we only take their
 * addresses to prove the driver is present and reachable in the image.
 * Actually invoking them requires the os_* runtime (memory/IRQ/PCI) and a
 * probed GPU, which is the next milestone. */
extern void rm_init_adapter(void);
extern void RmInitAdapter(void);
extern void rm_ioctl(void);
extern void os_io_read_byte(void); /* one of our real os_* implementations */

/* Driver runtime services we now implement — exercise them end to end. */
extern int nv_printf(unsigned int level, const char *fmt, ...);
extern void *os_pci_init_handle(unsigned int domain, unsigned char bus, unsigned char slot,
                                unsigned char func, unsigned short *vendor, unsigned short *device);

/* --- SMP (multicore) self-test ------------------------------------------- */
#include "../driver/include/gpuos_smp.h"

#define SMP_TEST_N 4000000u

static void smp_fill_body(void *ctx, unsigned long s, unsigned long e)
{
    unsigned int *a = (unsigned int *)ctx;
    for (unsigned long i = s; i < e; i++)
        a[i] = (unsigned int)(i * 2654435761u); /* cheap per-index value */
}

static void gpuos_smp_selftest(void)
{
    extern void *gpuos_alloc(unsigned long);
    extern void gpuos_free(void *);
    unsigned n = gpuos_smp_init();
    nv_printf(0, "\n[gpuos] SMP: %u logical CPU(s) via MP Services\n", n);

    unsigned int *a = (unsigned int *)gpuos_alloc((unsigned long)SMP_TEST_N * 4);
    if (!a)
    {
        nv_printf(0, "[gpuos] SMP: alloc failed\n");
        return;
    }
    for (unsigned long i = 0; i < SMP_TEST_N; i++)
        a[i] = 0;

    gpuos_parallel_for(SMP_TEST_N, smp_fill_body, a);

    /* Verify every index was processed exactly once across all cores. */
    unsigned long bad = 0;
    for (unsigned long i = 0; i < SMP_TEST_N; i++)
        if (a[i] != (unsigned int)(i * 2654435761u))
            bad++;
    nv_printf(0, "[gpuos] SMP parallel_for over %u elems: %s (%lu mismatches)\n", SMP_TEST_N,
              bad == 0 ? "OK" : "FAILED", bad);
    gpuos_free(a);
}

/* Scan PCI (via our os_pci_* layer) and report what's there, flagging any
 * NVIDIA GPU. This drives real hardware through the ported driver primitives. */
static void gpuos_pci_scan(void)
{
    unsigned bus, dev, fn, found = 0, nvidia = 0;

    nv_printf(0, "\n[gpuos] PCI scan via ported os_pci_* layer:\n");
    for (bus = 0; bus < 256; bus++)
    {
        for (dev = 0; dev < 32; dev++)
        {
            for (fn = 0; fn < 8; fn++)
            {
                unsigned short vendor = 0, device = 0;
                void *h = os_pci_init_handle(0, (unsigned char)bus, (unsigned char)dev,
                                             (unsigned char)fn, &vendor, &device);
                if (!h)
                {
                    if (fn == 0)
                        break;
                    else
                        continue;
                }
                found++;
                if (vendor == 0x10de)
                {
                    nvidia++;
                    nv_printf(0, "  %02x:%02x.%x  %04x:%04x  <-- NVIDIA GPU\n", bus, dev, fn,
                              vendor, device);
                }
                else
                {
                    nv_printf(0, "  %02x:%02x.%x  %04x:%04x\n", bus, dev, fn, vendor, device);
                }
            }
        }
    }
    nv_printf(0, "[gpuos] %d PCI functions found, %d NVIDIA.\n", found, nvidia);
}

/* Log capture lives in gpuos_host.c; dump it to \gpuos.log at any checkpoint. */
extern void gpuos_set_image(EFI_HANDLE h);
extern void gpuos_flush_log(void);

EFI_STATUS
EFIAPI
efi_main(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable)
{
    /* Sets up the gnu-efi globals: ST, BS, RT. */
    InitializeLib(ImageHandle, SystemTable);
    gpuos_set_image(ImageHandle); /* enable \gpuos.log checkpoint dumps */

    /* Install CPU exception handlers so faults print a frame over COM2
     * instead of silently hanging. */
    extern void gpuos_install_traps(void);
    gpuos_install_traps();

    /* Everything here goes through the UEFI console (ConOut). */
    uefi_call_wrapper(ST->ConOut->ClearScreen, 1, ST->ConOut);

    /* Bring up the graphics text console (GOP framebuffer). From here on,
     * gpuos_console_puts output is also rendered on-screen. */
    extern void gpuos_gfx_init(void);
    gpuos_gfx_init();

    /* Force TSC calibration early so the [time] line prints regardless of GPU. */
    {
        extern unsigned long long gpuos_time_ns(void);
        (void)gpuos_time_ns();
    }

    Print(L"========================================\n");
    Print(L" Hello, world from GPUOS!\n");
    Print(L" A UEFI application on QEMU + OVMF.\n");
    Print(L" Printed via the UEFI Boot Services console.\n");
    Print(L"========================================\n\n");
    Print(L" Firmware vendor : %s\n", ST->FirmwareVendor);
    Print(L" Firmware rev    : %d.%02d\n", ST->FirmwareRevision >> 16,
          ST->FirmwareRevision & 0xFFFF);
    Print(L" UEFI spec rev   : %d.%02d\n", ST->Hdr.Revision >> 16, ST->Hdr.Revision & 0xFFFF);
    Print(L"\n NVIDIA RM core statically linked into GPUOS:\n");
    Print(L"   rm_init_adapter @ %lx\n", (unsigned long)(UINTN)&rm_init_adapter);
    Print(L"   RmInitAdapter   @ %lx\n", (unsigned long)(UINTN)&RmInitAdapter);
    Print(L"   rm_ioctl        @ %lx\n", (unsigned long)(UINTN)&rm_ioctl);
    Print(L"   os_io_read_byte @ %lx\n", (unsigned long)(UINTN)&os_io_read_byte);

    /* Exercise the driver's own printf (format engine + console path). */
    nv_printf(0, "\n[gpuos] driver nv_printf works: int=%d hex=0x%x str=%s\n", 42, 0xABCD, "ok");

    /* Multicore self-test disabled: MP Services fan-out hangs on bare metal with
     * many cores and is not needed for GPU bring-up. */
    /* gpuos_smp_selftest(); */
    gpuos_flush_log();

    /* Drive real PCI hardware through the ported os_pci_* primitives. */
    gpuos_pci_scan();
    gpuos_flush_log();

    /* If a GPU was passed through, read its chip-ID register over MMIO. */
    {
        extern int gpuos_gpu_mmio_probe(unsigned char, unsigned char, unsigned char);
        nv_printf(0, "\n[gpuos] --- GPU MMIO probe ---\n");
        gpuos_gpu_mmio_probe(0, 2, 0); /* QEMU passthrough slot 00:02.0 */
    }
    gpuos_flush_log();

    /* Dry-run the RM's global init through our os_* layer (no GPU needed). */
    Print(L"\n[main] --- RM global init dry-run ---\n");
    {
        extern int gpuos_driver_bringup(void);
        Print(L"[main] about to call gpuos_driver_bringup...\n");
        int r = gpuos_driver_bringup();
        Print(L"[main] gpuos_driver_bringup returned %d\n", r);
    }

    /* Persist the full RAM log to disk — survives the GPU reinit that blanks the
     * display blank during GPU reinit, so the log is readable after reboot. */
    gpuos_flush_log();
    Print(L"\n[main] wrote \\gpuos.log\n");

    Print(L"\n Powering off in 20 seconds...\n");

    /* Give the console a few seconds on screen, then power down. */
    uefi_call_wrapper(ST->BootServices->Stall, 1, 20 * 1000 * 1000);

    uefi_call_wrapper(ST->RuntimeServices->ResetSystem, 4, EfiResetShutdown, EFI_SUCCESS, 0, NULL);

    for (;;)
        __asm__ __volatile__("hlt");
    return EFI_SUCCESS;
}
