/* RM object model on top of the HAL: client -> device -> subdevice, plus the
 * generic rm_alloc / rm_control primitives everything else is built from.
 * Backend-agnostic (uses only nvhal.h). */
#ifndef GPUOS_NVRM_H
#define GPUOS_NVRM_H

#include "nv_sdk.h" /* class IDs + real RM/UVM structs (single source of truth) */
#include "nvhal.h"
#include <stdint.h>

/* NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION_V2 comes from ctrl0000system.h
 * (pulled in via nv_sdk.h). */

typedef struct
{
    nvhal_dev *ctl;  /* /dev/nvidiactl   */
    nvhal_dev *gpu;  /* /dev/nvidia<idx> */
    nvhal_dev *uvm;  /* /dev/nvidia-uvm  */
    nvhal_dev *uvm2; /* 2nd uvm fd for UVM_MM_INITIALIZE */
    int gpu_index;
    uint32_t gpu_id;          /* from CARD_INFO */
    uint32_t device_instance; /* from GPU_GET_ID_INFO_V2 */
    uint32_t client;          /* hClient (root)   */
    uint32_t device;          /* NV01_DEVICE_0    */
    uint32_t subdevice;       /* NV20_SUBDEVICE_0 */
    uint32_t virtmem;         /* NV01_MEMORY_VIRTUAL */
    uint32_t vaspace;         /* FERMI_VASPACE_A  */
    unsigned char gpu_uuid[16];
    uint64_t va_next; /* GPU VA bump allocator cursor */
    int last_status;  /* RM status of the last failing step (debug) */
    char driver_version[256];
    char branch[256];
} nvrm_t;

/* Allocate a GPU virtual address range (bump). */
uint64_t nvrm_alloc_va(nvrm_t *rm, uint64_t size, uint64_t align);

/* Open a client, device and subdevice for GPU `gpu_index`. 0 on success. */
int nvrm_open(nvrm_t *rm, int gpu_index);
void nvrm_close(nvrm_t *rm);

/* Generic primitives. rm_alloc returns the new object handle (0 on failure);
 * *status (optional) gets the RM NV_STATUS. rm_control returns the RM status. */
uint32_t nvrm_alloc(nvrm_t *rm, uint32_t parent, uint32_t cls, void *params, uint32_t params_size,
                    int *status);
int nvrm_control(nvrm_t *rm, uint32_t object, uint32_t cmd, void *params, uint32_t params_size);
int nvrm_free(nvrm_t *rm, uint32_t parent, uint32_t object);

#endif /* GPUOS_NVRM_H */
