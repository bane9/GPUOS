/* GPUOS process/privilege OS hooks. In ring-0 there is one privileged context,
 * so these grant full access — RM's client allocation and access-right checks
 * otherwise fail (os_is_administrator/os_check_access FALSE, os_get_euid error).
 */
#include "gpuos_host.h"
#include "nv.h"
#include "os/os.h"

/* os_get_current_process is provided by os/os_cpu.c */

void NV_API_CALL os_get_current_process_name(char *buf, NvU32 len)
{
    const char *n = "gpuos";
    NvU32 i = 0;
    if (!buf || len == 0)
        return;
    for (; n[i] && i < len - 1; i++)
        buf[i] = n[i];
    buf[i] = 0;
}

NvBool NV_API_CALL os_is_administrator(void)
{
    return NV_TRUE;
}

NvBool NV_API_CALL os_check_access(RsAccessRight accessRight)
{
    (void)accessRight;
    return NV_TRUE;
}

NV_STATUS NV_API_CALL os_get_euid(NvU32 *pUid)
{
    if (pUid)
        *pUid = 0; /* root */
    return NV_OK;
}

/* Opaque pid-info handle; RM only stores/compares and frees it. A fixed
 * non-NULL token is sufficient for the single ring-0 context. */
static int g_pid_info_token;
void *NV_API_CALL os_get_pid_info(void)
{
    return &g_pid_info_token;
}

void NV_API_CALL os_put_pid_info(void *pid_info)
{
    (void)pid_info;
}

/* ---- capability subsystem ----
 * On Linux these create /dev/nvidia-caps/* nodes for inter-process capability
 * checks. In our single privileged ring-0 context there is nothing to gate, so
 * return valid (non-NULL) opaque tokens and always validate. Returning NULL
 * breaks RM's "Access Sys Cap" creation (NV_ERR_NOT_SUPPORTED 0x56), which then
 * fails access-checked controls and allocations. */
static int g_cap_token;

nv_cap_t *NV_API_CALL os_nv_cap_init(const char *path)
{
    (void)path;
    return (nv_cap_t *)&g_cap_token;
}
nv_cap_t *NV_API_CALL os_nv_cap_create_dir_entry(nv_cap_t *parent, const char *name, int mode)
{
    (void)parent;
    (void)name;
    (void)mode;
    return (nv_cap_t *)&g_cap_token;
}
nv_cap_t *NV_API_CALL os_nv_cap_create_file_entry(nv_cap_t *parent, const char *name, int mode)
{
    (void)parent;
    (void)name;
    (void)mode;
    return (nv_cap_t *)&g_cap_token;
}
void NV_API_CALL os_nv_cap_destroy_entry(nv_cap_t *cap)
{
    (void)cap;
}
int NV_API_CALL os_nv_cap_validate_and_dup_fd(const nv_cap_t *cap, int fd)
{
    (void)cap;
    return fd; /* always valid */
}
void NV_API_CALL os_nv_cap_close_fd(int fd)
{
    (void)fd;
}

/* ---- user<->kernel param copies ----
 * RM flags ioctl params as PARAM_LOCATION_USER and copies them with these. In
 * ring-0 there is no user/kernel split, so a "user" pointer is a kernel pointer
 * — a plain copy. The stubs returned NV_ERR_NOT_SUPPORTED (0x56), which failed
 * every control/alloc that carries params (client alloc has none, so it worked).
 */
NV_STATUS NV_API_CALL os_memcpy_from_user(void *to, const void *from, NvU32 n)
{
    NvU8 *d = to;
    const NvU8 *s = from;
    NvU32 i;
    for (i = 0; i < n; i++)
        d[i] = s[i];
    return NV_OK;
}
NV_STATUS NV_API_CALL os_memcpy_to_user(void *to, const void *from, NvU32 n)
{
    NvU8 *d = to;
    const NvU8 *s = from;
    NvU32 i;
    for (i = 0; i < n; i++)
        d[i] = s[i];
    return NV_OK;
}

/* All GPUs are accessible in the single privileged ring-0 context (gates the
 * device-alloc permission check in device.c). */
NvBool NV_API_CALL nv_is_gpu_accessible(nv_state_t *nv)
{
    (void)nv;
    return NV_TRUE;
}
