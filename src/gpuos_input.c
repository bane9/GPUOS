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

#define MAX_PTR 8
static EFI_SIMPLE_POINTER_PROTOCOL *g_sps[MAX_PTR];
static UINTN g_nsp;

static void mouse_init(void)
{
    EFI_GUID g = EFI_SIMPLE_POINTER_PROTOCOL_GUID;
    EFI_HANDLE *hs = NULL;
    UINTN nh = 0, i;

    /* OVMF does not always auto-connect USB HID drivers. Force-connect every
     * controller so the USB mouse driver binds and publishes SimplePointer. */
    {
        EFI_HANDLE *all = NULL;
        UINTN nall = 0;
        if (!EFI_ERROR(uefi_call_wrapper(BS->LocateHandleBuffer, 5, AllHandles, NULL, NULL, &nall,
                                         &all)) &&
            all)
        {
            for (i = 0; i < nall; i++)
                uefi_call_wrapper(BS->ConnectController, 4, all[i], NULL, NULL, TRUE);
            FreePool(all);
        }
    }

    /* Collect every SimplePointer handle (the real mouse may not be the first). */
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

    gpuos_console_puts("[quake2] SimplePointer handles: ");
    {
        char d[2] = {(char)('0' + (g_nsp > 9 ? 9 : (int)g_nsp)), 0};
        gpuos_console_puts(d);
    }
    gpuos_console_puts(g_nsp ? " (mouse found)\n" : " (NO mouse protocol)\n");
}

void gpuos_poll_mouse(int *dx, int *dy, int *buttons)
{
    static int tried;
    *dx = *dy = *buttons = 0;
    if (!tried)
    {
        tried = 1;
        mouse_init();
    }
    for (UINTN i = 0; i < g_nsp; i++)
    {
        EFI_SIMPLE_POINTER_STATE st;
        if (EFI_ERROR(uefi_call_wrapper(g_sps[i]->GetState, 2, g_sps[i], &st)))
            continue; /* EFI_NOT_READY: no movement since last poll */
        INT64 rx =
            (g_sps[i]->Mode && g_sps[i]->Mode->ResolutionX) ? g_sps[i]->Mode->ResolutionX : 1;
        INT64 ry =
            (g_sps[i]->Mode && g_sps[i]->Mode->ResolutionY) ? g_sps[i]->Mode->ResolutionY : 1;
        INT64 mx = (INT64)st.RelativeMovementX * 160 / rx;
        INT64 my = (INT64)st.RelativeMovementY * 160 / ry;
        if (mx > 400)
            mx = 400;
        else if (mx < -400)
            mx = -400;
        if (my > 400)
            my = 400;
        else if (my < -400)
            my = -400;
        *dx += (int)mx;
        *dy += (int)my;
        if (st.LeftButton)
            *buttons |= 1;
        if (st.RightButton)
            *buttons |= 2;
    }
}
