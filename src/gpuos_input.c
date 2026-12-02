/* GPUOS interactive input: a line reader over the UEFI Simple Text Input
 * protocol (ConIn), echoed to the console (serial + graphics framebuffer).
 * Exposed to the shared engine via hal_readline() in nvhal_gpuos.c. */
#include <efi.h>
#include <efilib.h>
#include <efipoint.h>

extern void gpuos_console_puts(const char *);

#define KEY_CR 0x000D
#define KEY_BS 0x0008

int gpuos_conin_readline(char *buf, int max)
{
    EFI_INPUT_KEY key;
    UINTN idx;
    int n = 0;
    if (!buf || max <= 1)
        return -1;
    /* No usable input console (e.g. headless firmware): report EOF rather than
     * dereferencing a NULL ConIn. */
    if (!ST || !ST->ConIn || !ST->ConIn->WaitForKey)
    {
        buf[0] = 0;
        return -1;
    }
    for (;;)
    {
        /* Block until a key is available, then drain it. */
        if (EFI_ERROR(uefi_call_wrapper(BS->WaitForEvent, 3, 1, &ST->ConIn->WaitForKey, &idx)))
        {
            buf[0] = 0;
            return -1; /* cannot wait on input; bail instead of spinning/faulting */
        }
        if (EFI_ERROR(uefi_call_wrapper(ST->ConIn->ReadKeyStroke, 2, ST->ConIn, &key)))
            continue;
        CHAR16 u = key.UnicodeChar;
        if (u == KEY_CR)
        {
            gpuos_console_puts("\n");
            break;
        }
        if (u == KEY_BS)
        {
            if (n > 0)
            {
                n--;
                gpuos_console_puts("\b");
            }
            continue;
        }
        if (u >= 0x20 && u < 0x7f && n < max - 1)
        {
            buf[n++] = (char)u;
            char e[2] = {(char)u, 0};
            gpuos_console_puts(e);
        }
    }
    buf[n] = 0;
    return n;
}

/* ---- game input: raw key events + mouse, for the Quake port ---------------- *
 * UEFI Simple Text Input gives key PRESSES only (no release), so each press is
 * delivered as a momentary down+up pair (no stuck keys; tap-to-step movement).
 * unicode = EFI UnicodeChar (ASCII), scan = EFI ScanCode (SCAN_*); the port maps
 * these to Quake keycodes. Returns 1 if an event was dequeued, else 0. */
#define KQ 64
typedef struct
{
    int uni, scan, down;
} keyev_t;
static keyev_t g_kq[KQ];
static unsigned g_kqr, g_kqw;

static void kq_push(int uni, int scan, int down)
{
    unsigned n = (g_kqw + 1) % KQ;
    if (n == g_kqr)
        return; /* full */
    g_kq[g_kqw].uni = uni;
    g_kq[g_kqw].scan = scan;
    g_kq[g_kqw].down = down;
    g_kqw = n;
}

int gpuos_poll_key(int *unicode, int *scan, int *down)
{
    EFI_INPUT_KEY key;
    /* refill from the firmware when the queue is empty */
    if (g_kqr == g_kqw && ST && ST->ConIn)
    {
        if (!EFI_ERROR(uefi_call_wrapper(ST->ConIn->ReadKeyStroke, 2, ST->ConIn, &key)))
        {
            kq_push(key.UnicodeChar, key.ScanCode, 1); /* press */
            kq_push(key.UnicodeChar, key.ScanCode, 0); /* synthetic release */
        }
    }
    if (g_kqr == g_kqw)
        return 0;
    *unicode = g_kq[g_kqr].uni;
    *scan = g_kq[g_kqr].scan;
    *down = g_kq[g_kqr].down;
    g_kqr = (g_kqr + 1) % KQ;
    return 1;
}

/* ---- raw i8042 keyboard + PS/2 mouse (we OWN the controller) --------------- *
 * ConIn gives presses only; worse, OVMF's PS/2 drivers also drain port 0x60 and
 * steal scancodes mid-sequence (lost key-up under multi-key -> stuck keys), and
 * SimplePointer never updates (OVMF doesn't poll USB during our tight loop). So
 * we DISCONNECT OVMF's keyboard (ConIn) + mouse (SimplePointer) drivers, mask
 * IRQ1/IRQ12, enable the aux device, and poll the i8042 ourselves: set-1 make/
 * break scancodes (true up/down) + 3-byte PS/2 mouse packets. One pump drains
 * 0x60 and dispatches to the key ring and the mouse accumulator so nothing races.
 * Works under QEMU i8042 and, on real HW, via BIOS USB-legacy emulation. */
static inline unsigned char i_in(unsigned short p)
{
    unsigned char v;
    __asm__ volatile("inb %1,%0" : "=a"(v) : "Nd"(p));
    return v;
}
static inline void i_out(unsigned short p, unsigned char v)
{
    __asm__ volatile("outb %0,%1" ::"a"(v), "Nd"(p));
}
static void i_waitin(void) /* input buffer empty (safe to write) */
{
    for (int i = 0; i < 200000; i++)
        if (!(i_in(0x64) & 0x02))
            return;
}
static void i_waitout(void) /* output buffer full (data to read) */
{
    for (int i = 0; i < 200000; i++)
        if (i_in(0x64) & 0x01)
            return;
}

#define SCQ 128
static int scq[SCQ];
static unsigned char scqd[SCQ];
static unsigned scqr, scqw;
static int ms_dx, ms_dy, ms_btn;
static unsigned char ms_pkt[3];
static int ms_idx;
static int i8042_ready;

/* Input mode, decided once: 1 = raw i8042 PS/2 (QEMU; up/down + aux mouse),
 * 0 = UEFI ConIn + SimplePointer (bare-metal USB, where there's no PS/2 device
 * and the real firmware DOES poll USB during our loop). -1 = not yet decided. */
static int g_mode = -1;

/* SimplePointer (UEFI-mode mouse). */
#define MAX_PTR 8
static EFI_SIMPLE_POINTER_PROTOCOL *g_sps[MAX_PTR];
static UINTN g_nsp;

static void connect_all(void)
{
    EFI_HANDLE *all = NULL;
    UINTN n = 0, i;
    if (!EFI_ERROR(
            uefi_call_wrapper(BS->LocateHandleBuffer, 5, AllHandles, NULL, NULL, &n, &all)) &&
        all)
    {
        for (i = 0; i < n; i++)
            uefi_call_wrapper(BS->ConnectController, 4, all[i], NULL, NULL, TRUE);
        FreePool(all);
    }
}

static void disconnect_input_drivers(void)
{
    static EFI_GUID g_in = {
        0x387477c1, 0x69c7, 0x11d2, {0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b}};
    static EFI_GUID g_inex = {
        0xdd9e7534, 0x7762, 0x4698, {0x8c, 0x14, 0xf5, 0x85, 0x17, 0xa6, 0x25, 0xaa}};
    static EFI_GUID g_ptr = EFI_SIMPLE_POINTER_PROTOCOL_GUID;
    EFI_GUID *guids[3] = {&g_inex, &g_in, &g_ptr};
    for (int gi = 0; gi < 3; gi++)
    {
        EFI_HANDLE *hs = NULL;
        UINTN nh = 0, i;
        if (!EFI_ERROR(uefi_call_wrapper(BS->LocateHandleBuffer, 5, ByProtocol, guids[gi], NULL,
                                         &nh, &hs)) &&
            hs)
        {
            for (i = 0; i < nh; i++)
                uefi_call_wrapper(BS->DisconnectController, 3, hs[i], NULL, NULL);
            FreePool(hs);
        }
    }
}

/* Is there a real PS/2 keyboard on the i8042? Send ECHO (0xEE); a keyboard
 * replies 0xEE. No reply => no PS/2 (bare-metal USB). Run while we own the
 * controller (drivers disconnected) so nothing races the reply. */
static int ps2_keyboard_present(void)
{
    int i;
    for (i = 0; i < 32 && (i_in(0x64) & 0x01); i++)
        (void)i_in(0x60); /* flush */
    i_waitin();
    i_out(0x60, 0xEE);
    for (i = 0; i < 400000; i++)
        if (i_in(0x64) & 0x01)
        {
            unsigned char r = i_in(0x60);
            if (r == 0xEE || r == 0xFA)
                return 1;
            if (r == 0xFE)
                break; /* resend/no device */
        }
    return 0;
}

static void sp_init(void)
{
    EFI_GUID g = EFI_SIMPLE_POINTER_PROTOCOL_GUID;
    EFI_HANDLE *hs = NULL;
    UINTN nh = 0, i;
    if (!EFI_ERROR(uefi_call_wrapper(BS->LocateHandleBuffer, 5, ByProtocol, &g, NULL, &nh, &hs)) &&
        hs)
    {
        for (i = 0; i < nh && g_nsp < MAX_PTR; i++)
        {
            EFI_SIMPLE_POINTER_PROTOCOL *p = NULL;
            if (!EFI_ERROR(uefi_call_wrapper(BS->HandleProtocol, 3, hs[i], &g, (void **)&p)) && p)
            {
                uefi_call_wrapper(p->Reset, 2, p, FALSE);
                g_sps[g_nsp++] = p;
            }
        }
        FreePool(hs);
    }
}

static void input_init(void)
{
    /* Mode priority: USB HID (true up/down, works on real HW + KVM USB passthrough)
     * -> i8042 PS/2 (QEMU default) -> UEFI ConIn + SimplePointer (fallback). The HID
     * class drivers are disconnected first so EFI_USB_IO is free to claim; IRQ1/12
     * masked in case we take the i8042. */
    extern int gpuos_usb_hid_init(void);
    disconnect_input_drivers();
    i_out(0x21, (unsigned char)(i_in(0x21) | 0x02)); /* mask IRQ1 */
    i_out(0xA1, (unsigned char)(i_in(0xA1) | 0x10)); /* mask IRQ12 */

    if (gpuos_usb_hid_init())
    {
        g_mode = 2;
        gpuos_console_puts("[input] USB HID (direct boot reports)\n");
        return;
    }
    if (ps2_keyboard_present())
    {
        g_mode = 1;
        /* enable aux (mouse): clocks on (bits 4,5=0), IRQs off since we poll (0,1=0) */
        i_waitin();
        i_out(0x64, 0xA8);
        i_waitin();
        i_out(0x64, 0x20);
        i_waitout();
        unsigned char cb = i_in(0x60);
        cb &= (unsigned char)~0x33;
        i_waitin();
        i_out(0x64, 0x60);
        i_waitin();
        i_out(0x60, cb);
        i_waitin();
        i_out(0x64, 0xD4);
        i_waitin();
        i_out(0x60, 0xF4);
        i_waitout();
        (void)i_in(0x60);
        i8042_ready = 1;
        gpuos_console_puts("[input] PS/2 i8042 (direct kbd+mouse)\n");
        return;
    }
    g_mode = 0;
    i_out(0x21, (unsigned char)(i_in(0x21) & ~0x02)); /* unmask IRQ1 */
    i_out(0xA1, (unsigned char)(i_in(0xA1) & ~0x10)); /* unmask IRQ12 */
    connect_all();                                    /* rebind USB HID class drivers */
    sp_init();
    gpuos_console_puts("[input] UEFI ConIn + SimplePointer (fallback)\n");
}

/* Input mode: 1 = i8042 PS/2 (QEMU), 2 = USB HID (bare metal), 0 = UEFI ConIn +
 * SimplePointer (fallback). */
int gpuos_input_mode(void)
{
    if (g_mode < 0)
        input_init();
    return g_mode;
}

/* Drain 0x60: keyboard bytes -> key ring (with E0 folded into bit 8), AUX bytes
 * -> 3-byte mouse packet -> accumulated dx/dy/buttons. */
static void i8042_pump(void)
{
    static int e0;
    unsigned char s;
    int guard = 0;
    while (((s = i_in(0x64)) & 0x01) && guard++ < 512)
    {
        unsigned char b = i_in(0x60);
        if (s & 0x20) /* AUX: PS/2 mouse */
        {
            if (ms_idx == 0 && !(b & 0x08))
                continue; /* resync: first packet byte always has bit3 set */
            ms_pkt[ms_idx++] = b;
            if (ms_idx >= 3)
            {
                ms_idx = 0;
                int fl = ms_pkt[0];
                int dx = (int)ms_pkt[1] - ((fl & 0x10) ? 256 : 0);
                int dy = (int)ms_pkt[2] - ((fl & 0x20) ? 256 : 0);
                ms_dx += dx;
                ms_dy -= dy; /* PS/2 Y is up-positive; Quake pitch wants down-positive */
                ms_btn = (fl & 1 ? 1 : 0) | (fl & 2 ? 2 : 0);
            }
            continue;
        }
        if (b == 0xE0)
        {
            e0 = 1;
            continue;
        }
        if (b == 0xE1)
            continue; /* pause/break */
        unsigned n = (scqw + 1) % SCQ;
        if (n != scqr)
        {
            scq[scqw] = (b & 0x7F) | (e0 ? 0x100 : 0);
            scqd[scqw] = !(b & 0x80);
            scqw = n;
        }
        e0 = 0;
    }
}

int gpuos_poll_scancode(int *scan, int *down)
{
    if (g_mode < 0)
        input_init();
    if (g_mode != 1) /* UEFI mode: no i8042 (reading it would spin on open-bus 0xFF) */
        return 0;
    i8042_pump();
    if (scqr == scqw)
        return 0;
    *scan = scq[scqr];
    *down = scqd[scqr];
    scqr = (scqr + 1) % SCQ;
    return 1;
}

void gpuos_poll_mouse(int *dx, int *dy, int *buttons)
{
    *dx = *dy = *buttons = 0;
    if (g_mode < 0)
        input_init();
    if (g_mode == 1) /* i8042 PS/2 mouse */
    {
        i8042_pump();
        *dx = ms_dx;
        *dy = ms_dy;
        *buttons = ms_btn;
        ms_dx = ms_dy = 0; /* consume motion; buttons are current state */
        return;
    }
    if (g_mode == 2) /* USB HID mouse */
    {
        extern void gpuos_usb_mouse(int *, int *, int *);
        gpuos_usb_mouse(dx, dy, buttons);
        return;
    }
    /* UEFI mode: SimplePointer (bare-metal USB; real firmware updates it). */
    for (UINTN i = 0; i < g_nsp; i++)
    {
        EFI_SIMPLE_POINTER_STATE st;
        if (EFI_ERROR(uefi_call_wrapper(g_sps[i]->GetState, 2, g_sps[i], &st)))
            continue;
        INT64 rx =
            (g_sps[i]->Mode && g_sps[i]->Mode->ResolutionX) ? g_sps[i]->Mode->ResolutionX : 1;
        INT64 ry =
            (g_sps[i]->Mode && g_sps[i]->Mode->ResolutionY) ? g_sps[i]->Mode->ResolutionY : 1;
        INT64 mx = (INT64)st.RelativeMovementX * 160 / rx;
        INT64 my = (INT64)st.RelativeMovementY * 160 / ry;
        *dx += (int)(mx > 400 ? 400 : mx < -400 ? -400 : mx);
        *dy += (int)(my > 400 ? 400 : my < -400 ? -400 : my);
        if (st.LeftButton)
            *buttons |= 1;
        if (st.RightButton)
            *buttons |= 2;
    }
}
