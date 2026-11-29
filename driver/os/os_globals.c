/* GPUOS: the exported global variables the RM core reads from the OS layer.
 * These are real values (not stubs): page geometry + capability flags. */
#include <nvtypes.h>

/* 4 KiB base pages on x86_64. */
NvU64 os_page_size = 4096;
NvU64 os_max_page_size = 4096;
NvU64 os_page_mask = ~((NvU64)4096 - 1);
NvU8 os_page_shift = 12;

/* Confidential Compute / attestation / IMEX are not supported in GPUOS (yet). */
NvBool os_cc_enabled = NV_FALSE;
NvBool os_cc_sev_snp_enabled = NV_FALSE;
NvBool os_cc_sme_enabled = NV_FALSE;
NvBool os_cc_snp_vtom_enabled = NV_FALSE;
NvBool os_cc_tdx_enabled = NV_FALSE;
NvBool os_tdisp_enabled = NV_FALSE;
NvBool os_dma_buf_enabled = NV_FALSE;
NvBool os_imex_channel_is_supported = NV_FALSE;
