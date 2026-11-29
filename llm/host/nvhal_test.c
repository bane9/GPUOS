/* HAL smoke test (host): open /dev/nvidiactl and query the driver version
 * through the HAL. Proves the escape-delivery boundary works end to end.
 * Build: gcc -O2 -I../nv nvhal_test.c ../nv/nvhal_host.c -o nvhal_test */
#include "nvhal.h"
#include <stdio.h>
#include <string.h>

/* nv_ioctl_rm_api_version_t from nv-ioctl.h */
typedef struct
{
    uint32_t cmd;
    uint32_t reply;
    char versionString[64];
} rm_api_version_t;
#define NV_RM_API_VERSION_CMD_QUERY '2'
#define NV_RM_API_VERSION_REPLY_RECOGNIZED 1

int main(void)
{
    printf("transport: %s\n", nvhal_is_syscall_transport() ? "syscall (host)" : "direct (gpuos)");

    nvhal_dev *ctl = nvhal_open(NVHAL_CTL, 0);
    if (!ctl)
    {
        fprintf(stderr, "open ctl failed\n");
        return 1;
    }

    rm_api_version_t v;
    memset(&v, 0, sizeof v);
    v.cmd = NV_RM_API_VERSION_CMD_QUERY;

    int r = nvhal_ioctl(ctl, NV_ESC_CHECK_VERSION_STR, &v, sizeof v);
    printf("CHECK_VERSION_STR: rc=%d reply=%u version=\"%s\"\n", r, v.reply, v.versionString);

    nvhal_close(ctl);
    return (r == 0 && v.reply == NV_RM_API_VERSION_REPLY_RECOGNIZED) ? 0 : 2;
}
