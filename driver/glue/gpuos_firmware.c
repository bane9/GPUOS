/* GPUOS: nv_get_firmware / nv_put_firmware — supply GSP-RM firmware.
 *
 * Returns the embedded ga10x GSP image (used by Ada) for GSP requests; other
 * firmware types (GSP_LOG, etc.) are optional and return NULL. The blob is
 * embedded by src/gpuos_firmware.S and resolved at the final EFI link.
 */
#include "nv-firmware.h"
#include "nv.h"
#include "os/os.h"

extern int nv_printf(unsigned int level, const char *fmt, ...);

/* Embedded firmware blob (src/gpuos_firmware.S). */
extern const unsigned char gpuos_gsp_ga10x_start[];
extern const unsigned char gpuos_gsp_ga10x_end[];
extern const unsigned char gpuos_ucodes_ga10x_start[];
extern const unsigned char gpuos_ucodes_ga10x_end[];

const void *nv_get_firmware(nv_state_t *nv, nv_firmware_type_t fw_type,
                            nv_firmware_chip_family_t fw_chip_family, const void **fw_buf,
                            NvU32 *fw_size)
{
    (void)nv;
    (void)fw_chip_family;

    if (fw_type == NV_FIRMWARE_TYPE_GSP)
    {
        NvU32 size = (NvU32)(gpuos_gsp_ga10x_end - gpuos_gsp_ga10x_start);
        *fw_buf = gpuos_gsp_ga10x_start;
        *fw_size = size;
        nv_printf(0, "[gpuos] nv_get_firmware: GSP image %u bytes\n", size);
        /* Return a non-NULL handle (the blob itself); freed via nv_put_firmware. */
        return gpuos_gsp_ga10x_start;
    }

    if (fw_type == NV_FIRMWARE_TYPE_UCODES)
    {
        NvU32 size = (NvU32)(gpuos_ucodes_ga10x_end - gpuos_ucodes_ga10x_start);
        *fw_buf = gpuos_ucodes_ga10x_start;
        *fw_size = size;
        nv_printf(0, "[gpuos] nv_get_firmware: UCODES image %u bytes\n", size);
        return gpuos_ucodes_ga10x_start;
    }

    /* Optional firmware we don't supply yet (e.g. GSP_LOG). */
    nv_printf(0, "[gpuos] nv_get_firmware: type %d not provided\n", (int)fw_type);
    *fw_buf = (void *)0;
    *fw_size = 0;
    return (void *)0;
}

void nv_put_firmware(const void *fw_handle)
{
    (void)fw_handle; /* embedded blob; nothing to free */
}
