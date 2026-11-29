/* Host test: bring up an RM client/device/subdevice through the HAL. */
#include "nvrm.h"
#include <stdio.h>

int main(void)
{
    nvrm_t rm;
    int r = nvrm_open(&rm, 0);
    if (r)
    {
        fprintf(stderr, "nvrm_open failed: step=%d rm_status=0x%x\n", r, rm.last_status);
        return 1;
    }

    printf("RM up:\n");
    printf("  driver version = %s\n", rm.driver_version);
    printf("  branch         = %s\n", rm.branch);
    printf("  client    = 0x%08x\n", rm.client);
    printf("  device    = 0x%08x\n", rm.device);
    printf("  subdevice = 0x%08x\n", rm.subdevice);

    nvrm_close(&rm);
    printf("RM closed cleanly.\n");
    return 0;
}
