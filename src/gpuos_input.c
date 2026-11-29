/* GPUOS interactive input: a line reader over the UEFI Simple Text Input
 * protocol (ConIn), echoed to the console (serial + graphics framebuffer).
 * Exposed to the shared engine via hal_readline() in nvhal_gpuos.c. */
#include <efi.h>
#include <efilib.h>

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
