/* GPUOS host services: the backend the NVIDIA driver layer calls through
 * driver/include/gpuos_host.h. Implemented on UEFI Boot Services for now
 * (identity-mapped address space, pre-ExitBootServices). When GPUOS gains its
 * own heap/paging, only this file changes.
 */
#include "../driver/include/gpuos_host.h"
#include <efi.h>
#include <efilib.h>

static inline UINT64 rdtsc(void)
{
    UINT32 lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((UINT64)hi << 32) | lo;
}

/* --- raw COM2 UART (0x2F8) for clean, complete bring-up logs -------------- */
/* OVMF owns COM1 for its own console; we use COM2 so our log is uncorrupted
 * and fully capturable (qemu -serial null -serial file:log). */
#define COM2 0x2F8
static inline void outb_(UINT16 p, UINT8 v)
{
    __asm__ __volatile__("outb %0,%1" ::"a"(v), "Nd"(p));
}
static inline UINT8 inb_(UINT16 p)
{
    UINT8 v;
    __asm__ __volatile__("inb %1,%0" : "=a"(v) : "Nd"(p));
    return v;
}

static void com2_putc(char c)
{
    if (c == '\n')
        com2_putc('\r');
    while ((inb_(COM2 + 5) & 0x20) == 0)
    {
    }
    outb_(COM2, (UINT8)c);
}

/* --- console ------------------------------------------------------------- */
/* Strong override of the weak default in the driver's stub_support.c.
 * Writes ASCII to ConOut (screen) and raw to COM2 (log), '\n' -> '\r\n'. */
void gpuos_console_puts(const char *s)
{
    CHAR16 buf[256];
    UINTN n = 0;
    const char *p;
    if (!s)
        return;
    for (p = s; *p; p++)
        com2_putc(*p); /* clean serial log (always safe: raw port I/O) */
    /* UEFI firmware (ConOut) is NOT reentrant. If we're in interrupt context,
     * a main-thread ConOut call may be in progress; calling it again would
     * deadlock. COM2 above already captured the text, so stop here. */
    if (gpuos_in_isr())
        return;
    for (; *s; s++)
    {
        if (*s == '\n')
            buf[n++] = L'\r';
        buf[n++] = (CHAR16)(unsigned char)*s;
        if (n >= (sizeof(buf) / sizeof(buf[0])) - 2)
        {
            buf[n] = 0;
            uefi_call_wrapper(ST->ConOut->OutputString, 2, ST->ConOut, buf);
            n = 0;
        }
    }
    buf[n] = 0;
    uefi_call_wrapper(ST->ConOut->OutputString, 2, ST->ConOut, buf);
}

/* --- memory -------------------------------------------------------------- */
void *gpuos_alloc(gpuos_size_t size)
{
    void *p = NULL;
    EFI_STATUS s = uefi_call_wrapper(BS->AllocatePool, 3, EfiBootServicesData, (UINTN)size, &p);
    return EFI_ERROR(s) ? NULL : p;
}

void gpuos_free(void *ptr)
{
    if (ptr)
        uefi_call_wrapper(BS->FreePool, 1, ptr);
}

void *gpuos_alloc_pages(gpuos_size_t npages)
{
    EFI_PHYSICAL_ADDRESS phys = 0;
    EFI_STATUS s = uefi_call_wrapper(BS->AllocatePages, 4, AllocateAnyPages, EfiBootServicesData,
                                     (UINTN)npages, &phys);
    return EFI_ERROR(s) ? NULL : (void *)(UINTN)phys; /* identity-mapped */
}

void gpuos_free_pages(void *ptr, gpuos_size_t npages)
{
    if (ptr)
        uefi_call_wrapper(BS->FreePages, 2, (EFI_PHYSICAL_ADDRESS)(UINTN)ptr, (UINTN)npages);
}

gpuos_u64 gpuos_virt_to_phys(void *va)
{
    return (gpuos_u64)(UINTN)va;
}
void *gpuos_phys_to_virt(gpuos_u64 pa)
{
    return (void *)(UINTN)pa;
}

/* --- time ---------------------------------------------------------------- */
/* TSC-based monotonic clock, calibrated once against BS->Stall. */
static UINT64 tsc_hz = 0;
static UINT64 tsc_base = 0;

static void calibrate_tsc(void)
{
    UINT64 t0, t1;
    t0 = rdtsc();
    uefi_call_wrapper(BS->Stall, 1, 50000); /* 50 ms */
    t1 = rdtsc();
    tsc_hz = (t1 - t0) * 20; /* ticks per second */
    tsc_base = t1;
    if (tsc_hz == 0)
        tsc_hz = 1000000000ULL; /* avoid div-by-zero */
}

gpuos_u64 gpuos_time_ns(void)
{
    UINT64 now;
    if (tsc_hz == 0)
        calibrate_tsc();
    now = rdtsc();
    /* ns = (now - base) * 1e9 / hz ; split to limit overflow */
    return ((now - tsc_base) / tsc_hz) * 1000000000ULL +
           (((now - tsc_base) % tsc_hz) * 1000000000ULL) / tsc_hz;
}

void gpuos_stall_us(gpuos_u64 us)
{
    /* In interrupt context UEFI Stall (firmware) is unsafe — busy-wait on the
     * TSC instead. */
    if (gpuos_in_isr())
    {
        if (tsc_hz == 0)
            calibrate_tsc();
        UINT64 target = rdtsc() + (us * tsc_hz) / 1000000ULL;
        while (rdtsc() < target)
            __asm__ __volatile__("pause");
        return;
    }
    /* UEFI Stall takes microseconds; chunk very long waits. */
    while (us > 1000000ULL)
    {
        uefi_call_wrapper(BS->Stall, 1, 1000000);
        us -= 1000000ULL;
    }
    if (us)
        uefi_call_wrapper(BS->Stall, 1, (UINTN)us);
}
