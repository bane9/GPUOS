/* GPUOS USB HID (boot protocol) keyboard + mouse, via the firmware's EFI_USB_IO.
 *
 * We don't write an XHCI driver: we ride the UEFI USB host-controller stack. After
 * the OVMF/firmware HID class drivers are disconnected (gpuos_input.c), EFI_USB_IO
 * is still published on each USB interface handle. We claim the HID keyboard/mouse
 * interfaces, switch them to BOOT protocol, and register async interrupt transfers;
 * the firmware's USB polling (which also drives SimplePointer, so it runs during our
 * loop on real hardware) delivers 8-byte keyboard / 3-byte mouse reports to our
 * callbacks. The keyboard report lists ALL currently-pressed keys -> true up/down
 * for simultaneous keys (unlike cooked ConIn). gnu-efi has no USB_IO header, so the
 * protocol is declared here (pointer order matches the UEFI spec).
 */
#include <efi.h>
#include <efilib.h>

typedef struct
{
    UINT8 RequestType, Request;
    UINT16 Value, Index, Length;
} USB_DEV_REQ;
typedef struct
{
    UINT8 Length, DescriptorType, InterfaceNumber, AlternateSetting, NumEndpoints, InterfaceClass,
        InterfaceSubClass, InterfaceProtocol, Interface;
} USB_IFACE_DESC;
typedef struct
{
    UINT8 Length, DescriptorType, EndpointAddress, Attributes;
    UINT16 MaxPacketSize;
    UINT8 Interval;
} USB_EP_DESC;

typedef struct _USB_IO USB_IO;
/* The firmware invokes async-transfer callbacks with the Microsoft x64 ABI. In this
 * build EFIAPI expands to nothing (GNU_EFI_USE_MS_ABI is off), so gnu-efi's wrapper
 * only fixes up calls INTO the firmware; a callback the firmware calls back into us
 * must carry ms_abi explicitly or its args arrive in the wrong registers. */
#define MSABI __attribute__((ms_abi))
typedef EFI_STATUS(MSABI *USB_ASYNC_CB)(void *Data, UINTN DataLength, void *Context, UINT32 Status);
struct _USB_IO
{
    EFI_STATUS(EFIAPI *CtrlXfer)
    (USB_IO *, USB_DEV_REQ *, UINTN Dir, UINT32 Timeout, void *Data, UINTN DataLen, UINT32 *Status);
    void *BulkXfer;
    EFI_STATUS(EFIAPI *AsyncIntXfer)
    (USB_IO *, UINT8 Endpoint, BOOLEAN IsNew, UINTN Interval, UINTN DataLen, USB_ASYNC_CB cb,
     void *ctx);
    void *SyncIntXfer;
    void *IsoXfer;
    void *AsyncIsoXfer;
    void *GetDevDesc;
    void *GetCfgDesc;
    EFI_STATUS(EFIAPI *GetIfaceDesc)(USB_IO *, USB_IFACE_DESC *);
    EFI_STATUS(EFIAPI *GetEpDesc)(USB_IO *, UINT8 Index, USB_EP_DESC *);
    void *GetStrDesc;
    void *GetLangs;
    void *PortReset;
};

#define USB_DIR_NODATA 2 /* EfiUsbNoData */

extern void gpuos_console_puts(const char *);

/* ---- keyboard: latest 8-byte boot report (modifiers + up to 6 keycodes) ----- */
static volatile unsigned char g_kbd[8];
static int g_kbd_ok;
/* ---- mouse: accumulated relative motion + current buttons ------------------- */
static volatile int g_umdx, g_umdy, g_umbtn;
static int g_mouse_ok;

static EFI_STATUS MSABI kbd_cb(void *Data, UINTN Len, void *Ctx, UINT32 Status)
{
    (void)Ctx;
    if (Status != 0 || !Data || Len == 0)
        return 0; /* NAK / error: keep the last report */
    UINTN n = Len < 8 ? Len : 8;
    for (UINTN i = 0; i < n; i++)
        g_kbd[i] = ((unsigned char *)Data)[i];
    for (UINTN i = n; i < 8; i++)
        g_kbd[i] = 0;
    return 0;
}
static EFI_STATUS MSABI mouse_cb(void *Data, UINTN Len, void *Ctx, UINT32 Status)
{
    (void)Ctx;
    if (Status != 0 || !Data || Len < 3)
        return 0;
    unsigned char *r = Data;
    g_umbtn = r[0] & 0x07;            /* bit0 L, bit1 R, bit2 M */
    g_umdx += (int)(signed char)r[1]; /* boot mouse: [buttons][dx][dy][wheel] */
    g_umdy += (int)(signed char)r[2]; /* HID mouse Y is already down-positive */
    return 0;
}

/* Claim one HID boot keyboard/mouse interface: BOOT protocol + SET_IDLE(0) + async
 * interrupt IN. (Wireless-receiver vendor/HID++ interfaces are ignored: the paired
 * device's keystrokes/motion also arrive on these boot interfaces.) */
static int setup_iface(USB_IO *io, USB_IFACE_DESC *id)
{
    UINT32 st;
    USB_DEV_REQ req;
    req.Index = id->InterfaceNumber;
    req.Length = 0;
    req.RequestType = 0x21;
    req.Request = 0x0B; /* SET_PROTOCOL = boot (0) */
    req.Value = 0;
    uefi_call_wrapper(io->CtrlXfer, 7, io, &req, USB_DIR_NODATA, 1000, NULL, 0, &st);
    req.Request = 0x0A; /* SET_IDLE = 0 (report on change) */
    req.Value = 0;
    uefi_call_wrapper(io->CtrlXfer, 7, io, &req, USB_DIR_NODATA, 1000, NULL, 0, &st);

    /* find the interrupt IN endpoint */
    for (int e = 0; e < id->NumEndpoints; e++)
    {
        USB_EP_DESC ep;
        if (EFI_ERROR(uefi_call_wrapper(io->GetEpDesc, 3, io, (UINT8)e, &ep)))
            continue;
        if ((ep.Attributes & 0x03) != 0x03 || !(ep.EndpointAddress & 0x80))
            continue; /* want interrupt IN */
        UINTN mps = ep.MaxPacketSize ? ep.MaxPacketSize : 8;
        UINTN interval = ep.Interval ? ep.Interval : 8;
        USB_ASYNC_CB cb = (id->InterfaceProtocol == 1) ? kbd_cb : mouse_cb;
        EFI_STATUS s = uefi_call_wrapper(io->AsyncIntXfer, 7, io, ep.EndpointAddress, TRUE,
                                         interval, mps, cb, NULL);
        return !EFI_ERROR(s);
    }
    return 0;
}

/* Find + claim every HID boot keyboard/mouse. Returns 1 if any were set up. */
int gpuos_usb_hid_init(void)
{
    EFI_GUID usbio = {0x2B2F68D6, 0x0CD2, 0x44cf, {0x8E, 0x8B, 0xBB, 0xA2, 0x0B, 0x1B, 0x5B, 0x75}};
    EFI_HANDLE *hs = NULL;
    UINTN nh = 0, i;
    if (EFI_ERROR(
            uefi_call_wrapper(BS->LocateHandleBuffer, 5, ByProtocol, &usbio, NULL, &nh, &hs)) ||
        !hs)
        return 0;
    for (i = 0; i < nh; i++)
    {
        USB_IO *io = NULL;
        if (EFI_ERROR(uefi_call_wrapper(BS->HandleProtocol, 3, hs[i], &usbio, (void **)&io)) || !io)
            continue;
        USB_IFACE_DESC id;
        if (EFI_ERROR(uefi_call_wrapper(io->GetIfaceDesc, 2, io, &id)))
            continue;
        if (id.InterfaceClass != 3 || id.InterfaceSubClass != 1) /* HID boot subclass */
            continue;
        if (id.InterfaceProtocol == 1 && setup_iface(io, &id)) /* boot keyboard */
            g_kbd_ok = 1;
        else if (id.InterfaceProtocol == 2 && setup_iface(io, &id)) /* boot mouse */
            g_mouse_ok = 1;
    }
    FreePool(hs);
    gpuos_console_puts(g_kbd_ok ? "[usb] HID keyboard claimed\n" : "[usb] no HID keyboard\n");
    gpuos_console_puts(g_mouse_ok ? "[usb] HID mouse claimed\n" : "[usb] no HID mouse\n");
    return g_kbd_ok || g_mouse_ok;
}

int gpuos_usb_kbd_ok(void)
{
    return g_kbd_ok;
}

/* Copy the current 8-byte boot keyboard report; the caller diffs vs its previous
 * to derive key up/down. Returns 1 if a USB keyboard is active. */
int gpuos_usb_kbd_report(unsigned char out[8])
{
    if (!g_kbd_ok)
        return 0;
    for (int i = 0; i < 8; i++)
        out[i] = g_kbd[i];
    return 1;
}

void gpuos_usb_mouse(int *dx, int *dy, int *buttons)
{
    *dx = g_umdx;
    *dy = g_umdy;
    *buttons = g_umbtn;
    g_umdx = g_umdy = 0;
}
