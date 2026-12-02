/* GPUOS RM escape routing (Phase 2).
 *
 * Implements the nvhal_gpuos.c hooks (gpuos_rm_open/close/escape/fd/map) by
 * calling the linked RM's rm_ioctl() directly — no syscall. This is the
 * "no-OS" transport for the LLM engine's RM primitives. Also provides the
 * fd->nvfp OS lookups that RmIoctl needs for NV_ESC_REGISTER_FD / MAP_MEMORY.
 *
 * Each nvhal_dev maps to a gpuos_rmh carrying its own nv_file_private_t (as the
 * Linux frontend embeds nvfp inside nv_linux_file_private_t). Handles are given
 * small integer fd tokens; nv_get_file_private() resolves a token back to its
 * nvfp so REGISTER_FD can link a GPU fd to the control client.
 */
#include "class/cl0076.h" /* NV01_MEMORY_FRAMEBUFFER_CONSOLE */
#include "gpuos_host.h"
#include "nv-ioctl-numbers.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "nv.h"
#include "nv_escape.h"
#include "nvos.h"
#include "os/os.h"
#include "rmapi/rmapi.h"

extern NV_STATUS NV_API_CALL rm_ioctl(nvidia_stack_t *, nv_state_t *, nv_file_private_t *, NvU32,
                                      void *, NvU32);

/* Keep in sync with llm/nv/nvhal.h: NVHAL_CTL/GPU/UVM. */
enum
{
    K_CTL = 0,
    K_GPU = 1,
    K_UVM = 2
};

static nvidia_stack_t *g_sp;
static nv_state_t *g_gpu_nv;
static nv_state_t g_ctl_nv; /* control device scope (NV_FLAG_CONTROL) */
static int g_ctl_ready;

typedef struct gpuos_rmh
{
    nv_file_private_t nvfp; /* embedded, like nv_linux_file_private_t */
    nv_state_t *nv;         /* device scope for rm_ioctl */
    int kind;
    int fd; /* token for nv_get_file_private */
    /* mapping state: RM_MAP_MEMORY stores a mapping context in file_va and the
     * returned CPU (identity) address is captured for gpuos_rm_map. */
    void *file_va; /* nv_alloc_mapping_list_node_t* list head */
    NvU64 map_addr;
} gpuos_rmh;

#define GPUOS_MAXFD 512
static gpuos_rmh *g_fd[GPUOS_MAXFD];
static int g_nextfd = 3; /* skip 0/1/2 */

/* Called at the end of GPU adapter init so the glue can reach sp + the GPU nv. */
void gpuos_rm_register_gpu(nvidia_stack_t *sp, nv_state_t *nv)
{
    g_sp = sp;
    g_gpu_nv = nv;
}

static void ensure_ctl(void)
{
    unsigned i;
    if (g_ctl_ready)
        return;
    for (i = 0; i < sizeof g_ctl_nv; i++)
        ((char *)&g_ctl_nv)[i] = 0;
    g_ctl_nv.flags |= NV_FLAG_CONTROL;
    g_ctl_ready = 1;
}

void *gpuos_rm_open(int kind, int gpu_index)
{
    gpuos_rmh *h;
    unsigned i;
    (void)gpu_index;
    ensure_ctl();
    h = gpuos_alloc(sizeof *h);
    if (!h)
        return 0;
    for (i = 0; i < sizeof *h; i++)
        ((char *)h)[i] = 0;
    h->kind = kind;
    if (kind == K_CTL)
        h->nv = &g_ctl_nv;
    else if (kind == K_GPU)
        h->nv = g_gpu_nv;
    else
    {
        gpuos_free(h);
        return 0; /* UVM transport not wired yet (Phase 2c) */
    }
    if (!h->nv)
    {
        gpuos_free(h);
        return 0;
    }
    h->fd = g_nextfd++;
    if (h->fd < GPUOS_MAXFD)
        g_fd[h->fd] = h;
    return h;
}

void gpuos_rm_close(void *hv)
{
    gpuos_rmh *h = hv;
    if (!h)
        return;
    if (h->fd > 0 && h->fd < GPUOS_MAXFD)
        g_fd[h->fd] = 0;
    gpuos_free(h);
}

int gpuos_rm_escape(void *hv, int kind, unsigned nr, void *arg, unsigned argsize)
{
    gpuos_rmh *h = hv;
    NV_STATUS s;
    (void)kind;
    if (!h)
        return -1;
    s = rm_ioctl(g_sp, h->nv, &h->nvfp, (NvU32)nr, arg, (NvU32)argsize);
    if (s != NV_OK)
        return -1;

    /* RM_MAP_MEMORY returns the CPU (kernel/identity) address in the NVOS33
     * result; capture it onto the fd that will be mmap'd (nvos33.fd). */
    if (nr == NV_ESC_RM_MAP_MEMORY && arg)
    {
        nv_ioctl_nvos33_parameters_with_fd *p = arg;
        int mfd = p->fd;
        NvU64 addr = (NvU64)(NvUPtr)p->params.pLinearAddress;
        if (p->params.status == 0 && mfd > 0 && mfd < GPUOS_MAXFD && g_fd[mfd])
            g_fd[mfd]->map_addr = addr;
    }
    return 0;
}

int gpuos_rm_fd(void *hv)
{
    gpuos_rmh *h = hv;
    return h ? h->fd : -1;
}

void *gpuos_rm_map(void *hv, NvU64 offset, NvU64 size, int prot)
{
    gpuos_rmh *h = hv;
    (void)size;
    (void)prot;
    if (!h || !h->map_addr)
        return 0;
    /* identity-mapped: the kernel/CPU address RM returned is directly usable */
    return (void *)(NvUPtr)(h->map_addr + offset);
}

/* Allocate the GPU's reserved console/scanout surface (NV01_MEMORY_FRAMEBUFFER_
 * CONSOLE) into the given client/device. That class is RS_FLAGS_ALLOC_KERNEL_
 * PRIVILEGED, so the user escape path (privLevel USER_ROOT) is refused; we go
 * through the internal RMAPI (RMAPI_EXTERNAL_KERNEL: acquires the locks, runs at
 * kernel privilege). The returned handle lives in the client, so the normal
 * user-path RM_MAP_MEMORY_DMA can then map it to a GPU VA. */
int gpuos_rm_alloc_console(NvU32 hClient, NvU32 hDevice, NvU32 *phMem)
{
    RM_API *pRmApi = rmapiGetInterface(RMAPI_EXTERNAL_KERNEL);
    NvHandle h = 0;
    NV_STATUS s;
    if (!pRmApi || !pRmApi->Alloc)
        return -1;
    s = pRmApi->Alloc(pRmApi, hClient, hDevice, &h, NV01_MEMORY_FRAMEBUFFER_CONSOLE, NULL, 0);
    if (s != NV_OK)
    {
        nv_printf(0, "[gpuos] console alloc (kernel-priv) failed: 0x%x\n", s);
        return -(int)s;
    }
    *phMem = (NvU32)h;
    return 0;
}

/* ---- OS hooks RmIoctl depends on ---- */

nv_file_private_t *NV_API_CALL nv_get_file_private(NvS32 fd, void **priv)
{
    if (fd <= 0 || fd >= GPUOS_MAXFD || g_fd[fd] == 0)
    {
        if (priv)
            *priv = 0;
        return 0;
    }
    if (priv)
        *priv = g_fd[fd];
    return &g_fd[fd]->nvfp;
}

void NV_API_CALL nv_put_file_private(void *priv)
{
    (void)priv; /* no refcount in this transport */
}

nv_state_t *NV_API_CALL nv_get_state_ptr_from_nvfp(nv_file_private_t *nvfp)
{
    gpuos_rmh *h;
    if (!nvfp)
        return 0;
    h = (gpuos_rmh *)((char *)nvfp - (unsigned long)&((gpuos_rmh *)0)->nvfp);
    return h->nv;
}

/* Per-file mapping list head (RM stores/reads the user mapping context here).
 * No locking needed in the single-threaded ring-0 context. */
nv_alloc_mapping_list_node_t **NV_API_CALL nv_acquire_file_va(nv_file_private_t *nvfp,
                                                              NvBool bWrite)
{
    gpuos_rmh *h;
    (void)bWrite;
    if (!nvfp)
        return 0;
    h = (gpuos_rmh *)((char *)nvfp - (unsigned long)&((gpuos_rmh *)0)->nvfp);
    return (nv_alloc_mapping_list_node_t **)&h->file_va;
}

void NV_API_CALL nv_release_file_va(nv_file_private_t *nvfp, NvBool bWrite)
{
    (void)nvfp;
    (void)bWrite;
}

/* ---- ring-0 RM escape self-test ----
 * Exercises the escape path end-to-end without the LLM engine: open ctl, alloc
 * a root client, read the RM build version, open the GPU + REGISTER_FD, alloc a
 * device and subdevice. Mirrors the host nvrm_open() sequence (minus UVM). Uses
 * the proven 32-byte escape param layout. Returns 0 on success. */

#include "nv-ioctl-numbers.h"
#include "nv_escape.h"

/* escape param structs (sdk nvos.h layout). */
typedef struct
{
    NvU32 hRoot, hObjectParent, hObjectNew, hClass;
    NvU64 pAllocParms;
    NvU32 paramsSize, status;
} os21_t;
typedef struct
{
    NvU32 hClient, hObject, cmd, flags;
    NvU64 params;
    NvU32 paramsSize, status;
} os54_t;
typedef struct
{
    NvU32 deviceId, hClientShare, hTargetClient, hTargetDevice, flags;
    NvU64 vaSpaceSize, vaStartInternal, vaLimitInternal;
    NvU32 vaMode;
} dev_params_t;

#define GRM_NV01_ROOT_CLIENT 0x41u
#define GRM_NV01_DEVICE_0 0x80u
#define GRM_NV20_SUBDEVICE_0 0x2080u
#define GRM_BUILD_VERSION_V2 0x0000013eu

static NvU32 g_grm_last_status;
static NvU32 grm_alloc(void *ctl, NvU32 client, NvU32 parent, NvU32 cls, void *params, NvU32 psz)
{
    os21_t p;
    unsigned i;
    for (i = 0; i < sizeof p; i++)
        ((char *)&p)[i] = 0;
    p.hRoot = client;
    p.hObjectParent = parent;
    p.hClass = cls;
    p.pAllocParms = (NvU64)(NvUPtr)params;
    p.paramsSize = psz;
    if (gpuos_rm_escape(ctl, K_CTL, NV_ESC_RM_ALLOC, &p, sizeof p) != 0)
    {
        g_grm_last_status = 0xffffffff; /* escape/rm_ioctl failed */
        return 0;
    }
    g_grm_last_status = p.status;
    return p.status == 0 ? p.hObjectNew : 0;
}

int gpuos_rm_selftest(void)
{
    void *ctl, *gpu;
    NvU32 client, device, subdevice;
    unsigned i;

    nv_printf(0, "[gpuos] rm_selftest: start\n");
    ctl = gpuos_rm_open(K_CTL, 0);
    if (!ctl)
    {
        nv_printf(0, "[gpuos] rm_selftest: ctl open failed\n");
        return -1;
    }

    client = grm_alloc(ctl, 0, 0, GRM_NV01_ROOT_CLIENT, 0, 0);
    nv_printf(0, "[gpuos] rm_selftest: client = 0x%08x\n", client);
    if (!client)
        return -2;

    /* build version control */
    {
        struct
        {
            char drv[256], ver[256], branch[256], title[256];
            NvU32 cl, ocl;
        } bv;
        os54_t c;
        for (i = 0; i < sizeof bv; i++)
            ((char *)&bv)[i] = 0;
        for (i = 0; i < sizeof c; i++)
            ((char *)&c)[i] = 0;
        c.hClient = client;
        c.hObject = client;
        c.cmd = GRM_BUILD_VERSION_V2;
        c.params = (NvU64)(NvUPtr)&bv;
        c.paramsSize = sizeof bv;
        if (gpuos_rm_escape(ctl, K_CTL, NV_ESC_RM_CONTROL, &c, sizeof c) == 0 && c.status == 0)
            nv_printf(0, "[gpuos] rm_selftest: RM version \"%s\" branch \"%s\"\n", bv.ver,
                      bv.branch);
        else
            nv_printf(0, "[gpuos] rm_selftest: build-version control status=0x%x\n", c.status);
    }

    /* GPU open + REGISTER_FD(ctl) */
    gpu = gpuos_rm_open(K_GPU, 0);
    if (!gpu)
    {
        nv_printf(0, "[gpuos] rm_selftest: gpu open failed\n");
        return -3;
    }
    {
        int ctl_fd = gpuos_rm_fd(ctl);
        int rf = gpuos_rm_escape(gpu, K_GPU, NV_ESC_REGISTER_FD, &ctl_fd, sizeof ctl_fd);
        nv_printf(0, "[gpuos] rm_selftest: REGISTER_FD(ctl_fd=%d) rc=%d\n", ctl_fd, rf);
        if (rf != 0)
            return -4;
    }

    /* device + subdevice */
    {
        dev_params_t dp;
        for (i = 0; i < sizeof dp; i++)
            ((char *)&dp)[i] = 0;
        dp.hClientShare = client;
        device = grm_alloc(ctl, client, client, GRM_NV01_DEVICE_0, &dp, sizeof dp);
        nv_printf(0, "[gpuos] rm_selftest: device = 0x%08x (status 0x%x)\n", device,
                  g_grm_last_status);
        if (!device)
            return -5;
    }
    {
        NvU32 sub = 0;
        subdevice = grm_alloc(ctl, client, device, GRM_NV20_SUBDEVICE_0, &sub, sizeof sub);
        nv_printf(0, "[gpuos] rm_selftest: subdevice = 0x%08x\n", subdevice);
        if (!subdevice)
            return -6;
    }

    nv_printf(0, "[gpuos] rm_selftest: *** RM escape path works in ring 0 ***\n");
    return 0;
}
