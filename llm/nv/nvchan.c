/* GPU compute channel. See nvchan.h. */
#include "nvchan.h"
#include <string.h>

/* Layout inside the channel `area` buffer. */
#define CHAN_AREA_SIZE 0x10000u /* 64 KiB */
#define RING_OFFSET 0x0u
#define GPFIFO_ENTRIES 0x400u  /* 1024 entries * 8B = 0x2000 */
#define USERD_OFFSET 0x2000u   /* 0x200-aligned, past the ring */
#define USERMODE_SIZE 0x10000u /* NVC361 MMIO window */

/* Map an RM memory/MMIO object into CPU space (RM_MAP_MEMORY + HAL mmap).
 * Opens a dedicated device fd (the driver keys the mapping on nvos33.fd);
 * the fd is returned in *out_dev so the caller can keep/close it. */
static void *map_cpu(nvrm_t *rm, uint32_t hDevice, uint32_t hMemory, uint64_t len,
                     nvhal_dev **out_dev)
{
    nvhal_dev *md = nvhal_open(NVHAL_GPU, rm->gpu_index);
    if (!md)
        return 0;
    nv_ioctl_nvos33_parameters_with_fd m;
    memset(&m, 0, sizeof m);
    m.fd = nvhal_fd(md);
    m.params.hClient = rm->client;
    m.params.hDevice = hDevice;
    m.params.hMemory = hMemory;
    m.params.length = len;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_MAP_MEMORY, &m, sizeof m) != 0)
    {
        nvhal_close(md);
        return 0;
    }
    if (m.params.status != 0)
    {
        rm->last_status = m.params.status;
        nvhal_close(md);
        return 0;
    }
    void *p = nvhal_mmap(md, 0, len, 3 /* RW */);
    if (!p)
    {
        nvhal_close(md);
        return 0;
    }
    *out_dev = md;
    return p;
}

int nvchan_open(nvrm_t *rm, nvchan_t *ch)
{
    int st;
    memset(ch, 0, sizeof *ch);
    ch->rm = rm;
    ch->entries = GPFIFO_ENTRIES;

    /* Usermode object + doorbell MMIO. */
    ch->usermode = nvrm_alloc(rm, rm->subdevice, TURING_USERMODE_A, 0, 0, &st);
    if (!ch->usermode)
    {
        rm->last_status = st;
        return -1;
    }
    {
        volatile uint8_t *mmio =
            map_cpu(rm, rm->subdevice, ch->usermode, USERMODE_SIZE, &ch->usermode_dev);
        if (!mmio)
            return -2;
        ch->usermode_mmio = (void *)mmio;
        ch->doorbell = (volatile uint32_t *)(mmio + NVC361_NOTIFY_CHANNEL_PENDING);
    }

    /* GPFIFO ring + USERD live in one CPU-mapped VRAM buffer. */
    if (nvmem_alloc(rm, CHAN_AREA_SIZE, 1 /* cpu */, &ch->area) != 0)
        return -3;
    memset((void *)ch->area.cpu, 0, CHAN_AREA_SIZE);
    ch->ring = (volatile uint64_t *)((uint8_t *)ch->area.cpu + RING_OFFSET);
    ch->userd = (volatile Nvc56fControl *)((uint8_t *)ch->area.cpu + USERD_OFFSET);
    ch->ring_gpu_va = ch->area.gpu_va + RING_OFFSET;

    /* Error notifier. */
    if (nvmem_alloc(rm, 0x1000, 1, &ch->notifier) != 0)
        return -4;
    memset((void *)ch->notifier.cpu, 0, 0x1000);

    /* Channel group (TSG) on the graphics engine. */
    {
        NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS gp;
        memset(&gp, 0, sizeof gp);
        gp.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
        ch->channel_group = nvrm_alloc(rm, rm->device, KEPLER_CHANNEL_GROUP_A, &gp, sizeof gp, &st);
        if (!ch->channel_group)
        {
            rm->last_status = st;
            return -5;
        }
    }

    /* Context share bound to our externally-owned vaspace. */
    {
        NV_CTXSHARE_ALLOCATION_PARAMETERS cs;
        memset(&cs, 0, sizeof cs);
        cs.hVASpace = rm->vaspace;
        cs.flags = NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;
        ch->ctxshare =
            nvrm_alloc(rm, ch->channel_group, FERMI_CONTEXT_SHARE_A, &cs, sizeof cs, &st);
        if (!ch->ctxshare)
        {
            rm->last_status = st;
            return -6;
        }
    }

    /* GPFIFO channel: ring from `area`, USERD at USERD_OFFSET in the same handle. */
    {
        NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS p;
        memset(&p, 0, sizeof p);
        p.hObjectError = ch->notifier.mem_handle;
        p.hObjectBuffer = 0;
        p.gpFifoOffset = ch->ring_gpu_va;
        p.gpFifoEntries = ch->entries;
        p.hContextShare = ch->ctxshare;
        p.hUserdMemory[0] = ch->area.mem_handle;
        p.userdOffset[0] = USERD_OFFSET;
        p.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
        ch->gpfifo = nvrm_alloc(rm, ch->channel_group, AMPERE_CHANNEL_GPFIFO_A, &p, sizeof p, &st);
        if (!ch->gpfifo)
        {
            rm->last_status = st;
            return -7;
        }
    }

    /* Compute object on the channel. */
    ch->compute = nvrm_alloc(rm, ch->gpfifo, ADA_COMPUTE_A, 0, 0, &st);
    if (!ch->compute)
    {
        rm->last_status = st;
        return -8;
    }

    /* Register the channel with UVM. base/length is a *fresh, free* VA window
     * into which UVM places the channel's own resources (instance block, etc.);
     * it must not overlap our data mappings, so take a new window from the bump
     * allocator rather than reusing the ring's VA. */
    {
        uint64_t chan_va = nvrm_alloc_va(rm, 0x4000000, 0x200000); /* 64 MiB, 2 MiB-aligned */
        UVM_REGISTER_CHANNEL_PARAMS rc;
        memset(&rc, 0, sizeof rc);
        for (int i = 0; i < 16; i++)
            rc.gpuUuid.uuid[i] = rm->gpu_uuid[i];
        rc.rmCtrlFd = nvhal_fd(rm->ctl);
        rc.hClient = rm->client;
        rc.hChannel = ch->gpfifo;
        rc.base = chan_va;
        rc.length = 0x4000000;
        if (nvhal_ioctl(rm->uvm, UVM_REGISTER_CHANNEL, &rc, sizeof rc) != 0 || rc.rmStatus != 0)
        {
            rm->last_status = rc.rmStatus;
            return -9;
        }
    }

    /* Schedule the group. */
    {
        NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS sch;
        memset(&sch, 0, sizeof sch);
        sch.bEnable = 1;
        st = nvrm_control(rm, ch->channel_group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &sch, sizeof sch);
        if (st != 0)
        {
            rm->last_status = st;
            return -10;
        }
    }

    /* Work-submit token written to the doorbell to kick the channel. */
    {
        NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS tk;
        memset(&tk, 0, sizeof tk);
        st = nvrm_control(rm, ch->gpfifo, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tk,
                          sizeof tk);
        if (st != 0)
        {
            rm->last_status = st;
            return -11;
        }
        ch->work_token = tk.workSubmitToken;
    }

    return 0;
}

void nvchan_submit(nvchan_t *ch, uint64_t pb_gpu_va, uint32_t dwords)
{
    /* GPFIFO entry (clc56f): GET at bits 2..39, LEVEL at 41, LENGTH(dwords) at 42. */
    uint64_t entry = (pb_gpu_va & 0xFFFFFFFFFCULL) | ((uint64_t)dwords << 42) | (1ULL << 41);

    uint32_t p = ch->put;
    ch->ring[p % ch->entries] = entry;
    __sync_synchronize();
    uint32_t np = (p + 1) % ch->entries;
    ch->userd->GPPut = np;
    __sync_synchronize();
    *ch->doorbell = ch->work_token;
    ch->put = np;
}

void nvchan_close(nvchan_t *ch)
{
    nvrm_t *rm = ch->rm;
    if (!rm)
        return;
    if (ch->compute)
        nvrm_free(rm, ch->gpfifo, ch->compute);
    if (ch->gpfifo)
        nvrm_free(rm, ch->channel_group, ch->gpfifo);
    if (ch->ctxshare)
        nvrm_free(rm, ch->channel_group, ch->ctxshare);
    if (ch->channel_group)
        nvrm_free(rm, rm->device, ch->channel_group);
    if (ch->usermode)
        nvrm_free(rm, rm->subdevice, ch->usermode);
    if (ch->usermode_mmio)
        nvhal_munmap(ch->usermode_mmio, USERMODE_SIZE);
    if (ch->usermode_dev)
        nvhal_close(ch->usermode_dev);
    nvmem_free(rm, &ch->notifier);
    nvmem_free(rm, &ch->area);
    memset(ch, 0, sizeof *ch);
}
