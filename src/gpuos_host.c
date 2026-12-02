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

/* --- legacy VGA text-mode console (0xB8000) ------------------------------- *
 * Independent of the NVIDIA GPU / UEFI GOP: once we take over the GPU the GOP
 * console dies, and on bare metal serial may be unwired. Writing the legacy VGA
 * text buffer gives on-screen logs as long as a VGA-compatible path is in text
 * mode. 80x25, 2 bytes/cell (char + attr), white-on-black, scrolls. */
#define VGA_TEXT_BUF 0xB8000
static int vga_row = 0, vga_col = 0;
static void vga_putc(char c)
{
    volatile unsigned short *vga = (volatile unsigned short *)(UINTN)VGA_TEXT_BUF;
    if (c == '\r')
    {
        vga_col = 0;
        return;
    }
    if (c == '\n')
    {
        vga_col = 0;
        vga_row++;
    }
    else
    {
        vga[vga_row * 80 + vga_col] = (unsigned short)((0x0F << 8) | (unsigned char)c);
        if (++vga_col >= 80)
        {
            vga_col = 0;
            vga_row++;
        }
    }
    if (vga_row >= 25)
    {
        int i;
        for (i = 0; i < 24 * 80; i++)
            vga[i] = vga[i + 80];
        for (i = 24 * 80; i < 25 * 80; i++)
            vga[i] = (unsigned short)((0x0F << 8) | ' ');
        vga_row = 24;
    }
}

/* --- RAM log ring buffer -------------------------------------------------- *
 * Captures all console output so it can be dumped to disk after bring-up, even
 * though the GPU reinit (GSP boot) kills the VGA/GOP display mid-boot. Ring: on
 * overflow the oldest bytes are overwritten, so the tail is always retained. */
#define LOGBUF_SIZE (1024 * 1024)
static char g_logbuf[LOGBUF_SIZE];
static UINTN g_logpos = 0;
static int g_logwrap = 0;
static void logbuf_append(const char *s)
{
    for (; *s; s++)
    {
        g_logbuf[g_logpos++] = *s;
        if (g_logpos >= LOGBUF_SIZE)
        {
            g_logpos = 0;
            g_logwrap = 1;
        }
    }
}
/* Write the captured RAM log to \gpuos.log on the boot ESP. Callable at any
 * checkpoint so a hang anywhere still leaves a readable log. Safe to call from
 * the main thread only (uses Boot Services); skipped in ISR / before the image
 * handle is set. */
static EFI_HANDLE g_img_handle;
static int g_flushing;
void gpuos_set_image(EFI_HANDLE h)
{
    g_img_handle = h;
}
void gpuos_flush_log(void)
{
    EFI_LOADED_IMAGE *li = NULL;
    EFI_FILE_HANDLE root = NULL, f = NULL;
    UINTN sz;
    if (!g_img_handle || g_flushing || gpuos_in_isr())
        return;
    g_flushing = 1;
    if (!EFI_ERROR(uefi_call_wrapper(BS->HandleProtocol, 3, g_img_handle, &LoadedImageProtocol,
                                     (void **)&li)) &&
        li)
    {
        root = LibOpenRoot(li->DeviceHandle);
    }
    if (root)
    {
        if (!EFI_ERROR(uefi_call_wrapper(root->Open, 5, root, &f, L"gpuos.log",
                                         EFI_FILE_MODE_READ | EFI_FILE_MODE_WRITE, 0)))
            uefi_call_wrapper(f->Delete, 1, f);
        f = NULL;
        if (!EFI_ERROR(uefi_call_wrapper(
                root->Open, 5, root, &f, L"gpuos.log",
                EFI_FILE_MODE_CREATE | EFI_FILE_MODE_WRITE | EFI_FILE_MODE_READ, 0)) &&
            f)
        {
            if (g_logwrap)
            {
                sz = LOGBUF_SIZE - g_logpos;
                uefi_call_wrapper(f->Write, 3, f, &sz, g_logbuf + g_logpos);
                sz = g_logpos;
                uefi_call_wrapper(f->Write, 3, f, &sz, g_logbuf);
            }
            else
            {
                sz = g_logpos;
                uefi_call_wrapper(f->Write, 3, f, &sz, g_logbuf);
            }
            uefi_call_wrapper(f->Flush, 1, f);
            uefi_call_wrapper(f->Close, 1, f);
        }
        uefi_call_wrapper(root->Close, 1, root);
    }
    g_flushing = 0;
}

/* Cold-reboot the machine (EFI runtime ResetSystem). Used by the benchmark to return
 * control automatically when a bare-metal run finishes, instead of hanging on a blank
 * screen. If the USB was one-time-selected (boot menu), the reboot returns to the
 * default OS. */
void gpuos_reboot(void)
{
    uefi_call_wrapper(ST->RuntimeServices->ResetSystem, 4, EfiResetCold, EFI_SUCCESS, 0, NULL);
}

/* Read a whole file from the boot volume (the ESP this image was loaded from)
 * into a Boot Services buffer. `name` is ASCII (converted to CHAR16). Returns 0
 * on success with *out_buf/*out_size set; caller owns the buffer. Reads in 16MB
 * chunks so multi-GB models (the GGUF) load fine. */
int gpuos_read_file(const char *name, void **out_buf, UINT64 *out_size)
{
    EFI_LOADED_IMAGE *li = NULL;
    EFI_FILE_HANDLE root = NULL, f = NULL;
    EFI_FILE_INFO *info;
    CHAR16 wname[260];
    UINT64 fsize, off = 0;
    UINTN pages;
    EFI_PHYSICAL_ADDRESS phys = 0;
    void *buf;
    int i;

    *out_buf = NULL;
    *out_size = 0;
    if (!g_img_handle)
        return -1;
    for (i = 0; name[i] && i < 259; i++)
        wname[i] = (CHAR16)(unsigned char)name[i];
    wname[i] = 0;

    if (EFI_ERROR(uefi_call_wrapper(BS->HandleProtocol, 3, g_img_handle, &LoadedImageProtocol,
                                    (void **)&li)) ||
        !li)
        return -1;
    root = LibOpenRoot(li->DeviceHandle);
    if (!root)
        return -1;
    if (EFI_ERROR(uefi_call_wrapper(root->Open, 5, root, &f, wname, EFI_FILE_MODE_READ, 0)) || !f)
    {
        uefi_call_wrapper(root->Close, 1, root);
        return -1;
    }
    info = LibFileInfo(f);
    if (!info)
    {
        uefi_call_wrapper(f->Close, 1, f);
        uefi_call_wrapper(root->Close, 1, root);
        return -1;
    }
    fsize = info->FileSize;
    FreePool(info);

    pages = (UINTN)((fsize + 0xFFF) / 0x1000);
    if (EFI_ERROR(uefi_call_wrapper(BS->AllocatePages, 4, AllocateAnyPages, EfiBootServicesData,
                                    pages, &phys)))
    {
        uefi_call_wrapper(f->Close, 1, f);
        uefi_call_wrapper(root->Close, 1, root);
        return -1;
    }
    buf = (void *)(UINTN)phys;
    while (off < fsize)
    {
        UINTN chunk =
            (UINTN)((fsize - off) > (16 * 1024 * 1024) ? (16 * 1024 * 1024) : (fsize - off));
        if (EFI_ERROR(uefi_call_wrapper(f->Read, 3, f, &chunk, (UINT8 *)buf + off)) || chunk == 0)
            break;
        off += chunk;
    }
    uefi_call_wrapper(f->Close, 1, f);
    uefi_call_wrapper(root->Close, 1, root);
    if (off < fsize)
    {
        uefi_call_wrapper(BS->FreePages, 2, phys, pages);
        return -1;
    }
    *out_buf = buf;
    *out_size = fsize;
    return 0;
}

/* Return the captured log as up to two chronological segments. */
void gpuos_log_get(const char **p1, UINTN *n1, const char **p2, UINTN *n2)
{
    if (g_logwrap)
    {
        *p1 = g_logbuf + g_logpos;
        *n1 = LOGBUF_SIZE - g_logpos;
        *p2 = g_logbuf;
        *n2 = g_logpos;
    }
    else
    {
        *p1 = g_logbuf;
        *n1 = g_logpos;
        *p2 = (const char *)0;
        *n2 = 0;
    }
}

/* --- console ------------------------------------------------------------- */
/* Strong override of the weak default in the driver's stub_support.c.
 * Writes ASCII to ConOut (screen) and raw to COM2 (log), '\n' -> '\r\n'. */
/* Set once the RM owns the GPU: the UEFI GOP framebuffer lives in BAR1, and after
 * the RM rebinds BAR1 to its own page tables every ConOut/VGA write to it takes a
 * BAR1 MMU fault (suspected to leave the aperture returning 0xbad0acNN). */
int gpuos_conout_off;

void gpuos_console_puts(const char *s)
{
    CHAR16 buf[256];
    UINTN n = 0;
    const char *p;
    if (!s)
        return;
    logbuf_append(s); /* capture for post-bringup disk dump */
    extern int gpuos_gfx_available(void);
    int gfx = gpuos_gfx_available();
    for (p = s; *p; p++)
    {
        com2_putc(*p); /* clean serial log (always safe: raw port I/O) */
        if (!gfx && !gpuos_conout_off)
            vga_putc(*p); /* legacy VGA text buffer (only if no graphics console) */
    }
    /* Graphics console owns the display when present: renders to a RAM back buffer
     * and blits to the active framebuffer (the dGPU GOP pre-GSP, the RM-preserved
     * console FB after). It drives the same framebuffer ConOut would, so when gfx
     * is up we skip ConOut entirely (avoids double-rendering). The back buffer
     * accumulates across the GSP transition; blits resume once the FB is re-mapped. */
    if (gfx)
    {
        extern void gpuos_gfx_puts(const char *);
        extern void gpuos_gfx_flush(void);
        gpuos_gfx_puts(s);
        gpuos_gfx_flush();
        return;
    }
    if (gpuos_conout_off)
        return;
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

/* Serial-only output (COM2) — no VGA, no ConOut. High-volume stub traces use
 * this so the 25-line VGA screen stays readable while the serial log stays
 * complete. */
void gpuos_serial_puts(const char *s)
{
    if (!s)
        return;
    logbuf_append(s); /* also capture to the RAM log -> \gpuos.log, so the stub-hit
                       * list is available for post-boot analysis (not shown on VGA/ConOut
                       * to avoid spamming the screen). */
    for (; *s; s++)
        com2_putc(*s);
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
    tsc_hz = (t1 - t0) * 20; /* ticks per second (50ms * 20 = 1s) */
    tsc_base = t1;
    if (tsc_hz == 0)
        tsc_hz = 1000000000ULL; /* avoid div-by-zero */
    extern int nv_printf(unsigned int, const char *, ...);
    nv_printf(0, "[time] TSC calibrated: %llu Hz (%llu MHz) via BS->Stall(50ms)\n",
              (unsigned long long)tsc_hz, (unsigned long long)(tsc_hz / 1000000));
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

/* --- CPU frequency: effective-clock readout + boost (AMD Zen CPPC/CPB) --------
 * MPERF (0xE7) ticks at the P0/nominal reference rate (== TSC rate on AMD); APERF
 * (0xE8) ticks at the real core clock. effective MHz = nominal_MHz * dAPERF/dMPERF.
 * These run on whatever core calls them -> call from the BSP (glrast/RM core). */
static inline UINT64 rdmsr(UINT32 m)
{
    UINT32 lo, hi;
    __asm__ __volatile__("rdmsr" : "=a"(lo), "=d"(hi) : "c"(m));
    return ((UINT64)hi << 32) | lo;
}
static inline void wrmsr(UINT32 m, UINT64 v)
{
    __asm__ __volatile__("wrmsr" ::"c"(m), "a"((UINT32)v), "d"((UINT32)(v >> 32)));
}
/* Running under a hypervisor? CPUID.1:ECX[31]. CPPC/HWCR writes and APERF/MPERF
 * reads can #GP in a guest, and frequency is host-governed there anyway, so the
 * MSR paths below are bare-metal only. */
static int under_hypervisor(void)
{
    UINT32 a, b, c, d;
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1), "c"(0));
    return (c >> 31) & 1;
}
static UINT64 g_aperf0, g_mperf0;
void gpuos_freq_mark(void)
{
    if (under_hypervisor())
        return;
    g_aperf0 = rdmsr(0xE8);
    g_mperf0 = rdmsr(0xE7);
}
unsigned gpuos_freq_mhz(void)
{
    if (under_hypervisor())
        return 0; /* host-governed; not measurable from the guest */
    UINT64 da = rdmsr(0xE8) - g_aperf0, dm = rdmsr(0xE7) - g_mperf0;
    if (dm == 0)
        return 0;
    if (tsc_hz == 0)
        calibrate_tsc();
    return (unsigned)((tsc_hz / 1000000ULL) * da / dm);
}
/* Request maximum sustained performance (boost) on the current core: clear CpbDis
 * (HWCR[25]) to allow CPB, enable CPPC, and pin the CPPC request to the highest
 * reported performance level. AMD PPR MSRs. */
void gpuos_cpu_boost(void)
{
    extern int nv_printf(unsigned int, const char *, ...);
    if (under_hypervisor())
    {
        nv_printf(0, "[boost] under hypervisor: CPU freq is host-governed, skipping\n");
        return;
    }
    UINT64 hwcr = rdmsr(0xC0010015);
    if (hwcr & (1ULL << 25))
    {
        hwcr &= ~(1ULL << 25); /* CpbDis=0 -> Core Performance Boost enabled */
        wrmsr(0xC0010015, hwcr);
    }
    wrmsr(0xC00102B1, 1);            /* MSR_AMD_CPPC_ENABLE = 1 */
    UINT64 cap1 = rdmsr(0xC00102B0); /* MSR_AMD_CPPC_CAP1 */
    UINT32 highest = (UINT32)((cap1 >> 24) & 0xFF);
    UINT32 nominal = (UINT32)((cap1 >> 16) & 0xFF);
    if (!highest)
        highest = 0xFF;
    if (!nominal)
        nominal = highest;
    /* CPPC_REQ: [7:0]MaxPerf [15:8]MinPerf [23:16]DesiredPerf [31:24]EPP(0=perf) */
    UINT64 req = (UINT64)highest | ((UINT64)nominal << 8) | ((UINT64)highest << 16);
    wrmsr(0xC00102B3, req); /* MSR_AMD_CPPC_REQ */
    nv_printf(0, "[boost] CPB on; CPPC highest=%u nominal=%u req=0x%llx\n", highest, nominal,
              (unsigned long long)req);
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
