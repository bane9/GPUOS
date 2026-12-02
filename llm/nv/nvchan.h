/* GPU compute channel: TSG (channel group) + context share + GPFIFO channel +
 * compute object, UVM-registered and scheduled, with a doorbell-driven submit
 * path. Backend-agnostic (uses nvrm/nvmem/nvhal + the real SDK structs).
 *
 * Bring-up order mirrors the proven direct-ioctl path:
 *   usermode(TURING_USERMODE_A) -> map MMIO doorbell
 *   channel group(KEPLER_CHANNEL_GROUP_A, engine=GRAPHICS)
 *   context share(FERMI_CONTEXT_SHARE_A, hVASpace=vaspace)
 *   GPFIFO channel(AMPERE_CHANNEL_GPFIFO_A) with ring + USERD in one buffer
 *   compute object(ADA_COMPUTE_A)
 *   UVM_REGISTER_CHANNEL
 *   GPFIFO_SCHEDULE(bEnable=1)
 *   work-submit token
 */
#ifndef GPUOS_NVCHAN_H
#define GPUOS_NVCHAN_H

#include "nv_sdk.h"
#include "nvmem.h"
#include "nvrm.h"
#include <stdint.h>

typedef struct
{
    nvrm_t *rm;

    uint32_t channel_group; /* KEPLER_CHANNEL_GROUP_A */
    uint32_t ctxshare;      /* FERMI_CONTEXT_SHARE_A  */
    uint32_t gpfifo;        /* AMPERE_CHANNEL_GPFIFO_A */
    uint32_t compute;       /* ADA_COMPUTE_A          */
    uint32_t usermode;      /* TURING_USERMODE_A      */

    nvbuf_t area;     /* holds GPFIFO ring + USERD (CPU-mapped VRAM) */
    nvbuf_t notifier; /* error notifier (CPU-mapped) */

    volatile uint64_t *ring;       /* GPFIFO entries, CPU ptr */
    volatile Nvc56fControl *userd; /* USERD control block, CPU ptr */
    volatile uint32_t *doorbell;   /* usermode MMIO + NVC361_NOTIFY_CHANNEL_PENDING */
    nvhal_dev *usermode_dev;       /* device fd backing the usermode MMIO mapping */
    void *usermode_mmio;           /* base of the mapped usermode window (for munmap) */

    uint64_t ring_gpu_va; /* GPU VA of the GPFIFO ring */
    uint32_t entries;     /* number of GPFIFO entries */
    uint32_t work_token;  /* value written to the doorbell to kick the channel */
    uint32_t put;         /* next free ring index */
} nvchan_t;

/* Build and schedule the channel. 0 on success; <0 step code, rm->last_status set. */
int nvchan_open(nvrm_t *rm, nvchan_t *ch);
/* As nvchan_open, but allocate `gr_class` as the channel's graphics-engine object
 * (stored in ch->compute) BEFORE the group is scheduled — objects can't be added
 * once the channel is running. Pass ADA_COMPUTE_A for compute, ADA_A (0xC997) for
 * 3D, or 0 for none. nvchan_open uses ADA_COMPUTE_A. */
int nvchan_open_cls(nvrm_t *rm, nvchan_t *ch, uint32_t gr_class);
void nvchan_close(nvchan_t *ch);

/* Queue one pushbuffer (GPU VA, length in dwords) and ring the doorbell. */
void nvchan_submit(nvchan_t *ch, uint64_t pb_gpu_va, uint32_t dwords);

#endif /* GPUOS_NVCHAN_H */
