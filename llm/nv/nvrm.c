/* RM object model. See nvrm.h. */
#include "nvrm.h"
#include <string.h>

/* RM escape parameter structs (sdk/nvidia/inc/nvos.h), 32 bytes each. */
typedef struct
{
    uint32_t hRoot, hObjectParent, hObjectNew, hClass;
    uint64_t pAllocParms;
    uint32_t paramsSize, status;
} nvos21_t;

typedef struct
{
    uint32_t hClient, hObject, cmd, flags;
    uint64_t params;
    uint32_t paramsSize, status;
} nvos54_t;

typedef struct
{ /* NVOS00_PARAMETERS (RM_FREE) */
    uint32_t hRoot, hObjectParent, hObjectOld, status;
} nvos00_t;

/* Alloc params. */
typedef struct
{
    uint32_t deviceId, hClientShare, hTargetClient, hTargetDevice, flags;
    uint64_t vaSpaceSize, vaStartInternal, vaLimitInternal;
    uint32_t vaMode;
} nv0080_params_t;

typedef struct
{
    uint32_t subDeviceId;
} nv2080_params_t;

typedef struct
{
    char driverVersionBuffer[256];
    char versionBuffer[256];
    char driverBranch[256];
    char titleBuffer[256];
    uint32_t changelistNumber, officialChangelistNumber;
} build_version_v2_params_t;

uint32_t nvrm_alloc(nvrm_t *rm, uint32_t parent, uint32_t cls, void *params, uint32_t params_size,
                    int *status)
{
    nvos21_t p;
    memset(&p, 0, sizeof p);
    p.hRoot = rm->client;
    p.hObjectParent = parent;
    p.hObjectNew = 0; /* RM assigns and returns it */
    p.hClass = cls;
    p.pAllocParms = (uint64_t)(uintptr_t)params;
    p.paramsSize = params_size;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_ALLOC, &p, sizeof p) != 0)
    {
        if (status)
            *status = -1;
        return 0;
    }
    if (status)
        *status = (int)p.status;
    return p.status == 0 ? p.hObjectNew : 0;
}

int nvrm_control(nvrm_t *rm, uint32_t object, uint32_t cmd, void *params, uint32_t params_size)
{
    nvos54_t p;
    memset(&p, 0, sizeof p);
    p.hClient = rm->client;
    p.hObject = object;
    p.cmd = cmd;
    p.params = (uint64_t)(uintptr_t)params;
    p.paramsSize = params_size;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_CONTROL, &p, sizeof p) != 0)
        return -1;
    return (int)p.status;
}

int nvrm_free(nvrm_t *rm, uint32_t parent, uint32_t object)
{
    nvos00_t p;
    memset(&p, 0, sizeof p);
    p.hRoot = rm->client;
    p.hObjectParent = parent;
    p.hObjectOld = object;
    if (nvhal_ioctl(rm->ctl, NV_ESC_RM_FREE, &p, sizeof p) != 0)
        return -1;
    return (int)p.status;
}

int nvrm_open(nvrm_t *rm, int gpu_index)
{
    int st;
    memset(rm, 0, sizeof *rm);
    rm->gpu_index = gpu_index;

    rm->ctl = nvhal_open(NVHAL_CTL, 0);
    if (!rm->ctl)
        return -1;

    /* Root client. hRoot is 0 until we have a client. */
    rm->client = 0;
    rm->client = nvrm_alloc(rm, 0, NV01_ROOT_CLIENT, 0, 0, &st);
    if (!rm->client)
        return -2;

    /* Validate via a control that reads the RM build version. */
    build_version_v2_params_t ver;
    memset(&ver, 0, sizeof ver);
    st =
        nvrm_control(rm, rm->client, NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION_V2, &ver, sizeof ver);
    if (st != 0)
        return -3;
    strncpy(rm->driver_version, ver.versionBuffer, sizeof rm->driver_version - 1);
    strncpy(rm->branch, ver.driverBranch, sizeof rm->branch - 1);

    /* Open the per-GPU device node and register it against the control client.
     * This attaches the GPU to the client and grants device-level permission;
     * without it, device alloc returns NV_ERR_INSUFFICIENT_PERMISSIONS. */
    rm->gpu = nvhal_open(NVHAL_GPU, gpu_index);
    if (!rm->gpu)
        return -4;
    {
        int ctl_fd = nvhal_fd(rm->ctl);
        if (nvhal_ioctl(rm->gpu, NV_ESC_REGISTER_FD, &ctl_fd, sizeof ctl_fd) != 0)
            return -4;
    }

    /* Device. hClientShare = client (self-share); deviceId = device instance;
     * vaMode = multiple vaspaces so we can create our own externally-owned one. */
    nv0080_params_t dp;
    memset(&dp, 0, sizeof dp);
    dp.deviceId = (uint32_t)gpu_index;
    dp.hClientShare = rm->client;
    dp.vaMode = NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES;
    rm->device = nvrm_alloc(rm, rm->client, NV01_DEVICE_0, &dp, sizeof dp, &st);
    rm->last_status = st;
    if (!rm->device)
        return -5;

    /* Subdevice. */
    nv2080_params_t sp;
    memset(&sp, 0, sizeof sp);
    sp.subDeviceId = 0;
    rm->subdevice = nvrm_alloc(rm, rm->device, NV20_SUBDEVICE_0, &sp, sizeof sp, &st);
    if (!rm->subdevice)
        return -6;

    /* RM-managed vaspace (no UVM): RM owns the page tables and populates them on
     * RM_MAP_MEMORY_DMA. Create the vaspace first, then a virtual-memory object
     * bound to it that memory gets DMA-mapped into. */
    NV_VASPACE_ALLOCATION_PARAMETERS vap;
    memset(&vap, 0, sizeof vap);
    vap.vaBase = 0x1000;
    vap.vaSize = 0x1fffffb000000ULL;
    vap.flags = NV_VASPACE_ALLOCATION_FLAGS_NONE;
    rm->vaspace = nvrm_alloc(rm, rm->device, FERMI_VASPACE_A, &vap, sizeof vap, &st);
    if (!rm->vaspace)
    {
        rm->last_status = st;
        return -8;
    }

    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS vmp;
    memset(&vmp, 0, sizeof vmp);
    vmp.limit = 0x1fffffaffffffULL; /* within the vaspace's vaSize */
    vmp.hVASpace = rm->vaspace;
    rm->virtmem = nvrm_alloc(rm, rm->device, NV01_MEMORY_VIRTUAL, &vmp, sizeof vmp, &st);
    if (!rm->virtmem)
    {
        rm->last_status = st;
        return -7;
    }

    rm->va_next = 0x1000000; /* GPU VA bump base (stays <40 bits for a long time) */
    return 0;
}

uint64_t nvrm_alloc_va(nvrm_t *rm, uint64_t size, uint64_t align)
{
    if (align == 0)
        align = 0x1000;
    rm->va_next = (rm->va_next + align - 1) & ~(align - 1);
    uint64_t va = rm->va_next;
    rm->va_next += ((size + align - 1) & ~(align - 1));
    return va;
}

void nvrm_close(nvrm_t *rm)
{
    if (rm->uvm2)
        nvhal_close(rm->uvm2);
    if (rm->uvm)
        nvhal_close(rm->uvm);
    if (rm->vaspace)
        nvrm_free(rm, rm->device, rm->vaspace);
    if (rm->virtmem)
        nvrm_free(rm, rm->device, rm->virtmem);
    if (rm->subdevice)
        nvrm_free(rm, rm->device, rm->subdevice);
    if (rm->device)
        nvrm_free(rm, rm->client, rm->device);
    if (rm->client)
        nvrm_free(rm, 0, rm->client);
    if (rm->gpu)
        nvhal_close(rm->gpu);
    if (rm->ctl)
        nvhal_close(rm->ctl);
    memset(rm, 0, sizeof *rm);
}
