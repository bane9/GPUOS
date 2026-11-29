/* Aggregates the real NVIDIA open-kernel SDK + UVM headers so the engine uses
 * the exact struct layouts / class ids / control commands — no transcription,
 * identical on host and GPUOS (both have these include paths). */
#ifndef GPUOS_NV_SDK_H
#define GPUOS_NV_SDK_H

#include <nvos.h>                      /* NVOS21/32/33/46/54, NV_MEMORY_ALLOCATION_PARAMS,
                              NV_VASPACE_ALLOCATION_PARAMETERS, ... */
#include "alloc/alloc_channel.h"       /* NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS, NVOS04_FLAGS_* */
#include "class/cl0070.h"              /* NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS */
#include "class/cl0080.h"              /* NV0080_ALLOC_PARAMETERS, NV_DEVICE_ALLOCATION_VAMODE_* */
#include "class/cl2080_notification.h" /* NV2080_ENGINE_TYPE_GRAPHICS */
#include "class/clc361.h" /* TURING_USERMODE_A doorbell (NVC361_NOTIFY_CHANNEL_PENDING) */
#include "class/clc56f.h" /* AMPERE_CHANNEL_GPFIFO_A methods + Nvc56fControl (USERD) + GP_ENTRY */
#include "class/clc6c0.h" /* ADA_COMPUTE_A (NVC6C0) compute methods */
#include "ctrl/ctrl2080/ctrl2080clk.h"  /* NV2080_CTRL_CMD_CLK_PMUMON_* (actual clock readback) */
#include "ctrl/ctrl2080/ctrl2080gpu.h"  /* NV2080_CTRL_CMD_GPU_GET_GID_INFO + params */
#include "ctrl/ctrl2080/ctrl2080gr.h"   /* NV2080_CTRL_CMD_GR_GET_INFO (topology) */
#include "ctrl/ctrl2080/ctrl2080perf.h" /* NV2080_CTRL_CMD_PERF_BOOST (sticky max-clock request) */
#include "ctrl/ctrla06c.h"              /* KEPLER_CHANNEL_GROUP_A: GPFIFO_SCHEDULE + params */
#include "ctrl/ctrlc36f.h"              /* GET_WORK_SUBMIT_TOKEN + params */
#include "nv-unix-nvos-params-wrappers.h" /* nv_ioctl_nvos{02,33}_parameters_with_fd */
#include "uvm_ioctl.h"                    /* UVM_* commands + *_PARAMS */
#include "uvm_linux_ioctl.h"              /* UVM_INITIALIZE + UVM_INITIALIZE_PARAMS */
#include <nvtypes.h>

/* GPU-specific class IDs (from the sdk class headers). The basic NV01_ classes come from
 * nvos.h; these GPU-family ones we define (guarded) to avoid pulling the whole
 * class/ tree. */
#ifndef FERMI_VASPACE_A
#define FERMI_VASPACE_A 0x000090f1u
#endif
#ifndef FERMI_CONTEXT_SHARE_A
#define FERMI_CONTEXT_SHARE_A 0x00009067u
#endif
#ifndef KEPLER_CHANNEL_GROUP_A
#define KEPLER_CHANNEL_GROUP_A 0x0000a06cu
#endif
#ifndef TURING_USERMODE_A
#define TURING_USERMODE_A 0x0000c461u
#endif
#ifndef AMPERE_CHANNEL_GPFIFO_A
#define AMPERE_CHANNEL_GPFIFO_A 0x0000c56fu
#endif
#ifndef AMPERE_COMPUTE_B
#define AMPERE_COMPUTE_B 0x0000c7c0u
#endif
#ifndef ADA_COMPUTE_A
#define ADA_COMPUTE_A 0x0000c9c0u
#endif
#ifndef NV1_MEMORY_USER
#define NV1_MEMORY_USER 0x00000040u
#endif
#ifndef NV1_MEMORY_SYSTEM
#define NV1_MEMORY_SYSTEM 0x0000003eu
#endif
#ifndef NV01_MEMORY_VIRTUAL
#define NV01_MEMORY_VIRTUAL 0x00000070u
#endif
#ifndef NV01_DEVICE_0
#define NV01_DEVICE_0 0x00000080u
#endif
#ifndef NV20_SUBDEVICE_0
#define NV20_SUBDEVICE_0 0x00002080u
#endif

#endif /* GPUOS_NV_SDK_H */
