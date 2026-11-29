#include <efi.h>
#include <efilib.h>

EFI_STATUS
EFIAPI
efi_main(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable)
{
    /* Sets up the gnu-efi globals: ST, BS, RT. */
    InitializeLib(ImageHandle, SystemTable);

    /* Everything here goes through the UEFI console (ConOut). */
    uefi_call_wrapper(ST->ConOut->ClearScreen, 1, ST->ConOut);

    Print(L"========================================\n");
    Print(L" Hello, world from GPUOS!\n");
    Print(L" A UEFI application on QEMU + OVMF.\n");
    Print(L" Printed via the UEFI Boot Services console.\n");
    Print(L"========================================\n\n");
    Print(L" Firmware vendor : %s\n", ST->FirmwareVendor);
    Print(L" Firmware rev    : %d.%02d\n", ST->FirmwareRevision >> 16,
          ST->FirmwareRevision & 0xFFFF);
    Print(L" UEFI spec rev   : %d.%02d\n", ST->Hdr.Revision >> 16, ST->Hdr.Revision & 0xFFFF);
    Print(L"\n Powering off in 10 seconds...\n");

    /* Give the console a few seconds on screen, then power down. */
    uefi_call_wrapper(ST->BootServices->Stall, 1, 10 * 1000 * 1000);

    uefi_call_wrapper(ST->RuntimeServices->ResetSystem, 4, EfiResetShutdown, EFI_SUCCESS, 0, NULL);

    for (;;)
        __asm__ __volatile__("hlt");
    return EFI_SUCCESS;
}
