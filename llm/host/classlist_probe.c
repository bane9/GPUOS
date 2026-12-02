/* Probe: list the GPU's supported classes (NV0080_CTRL_CMD_GPU_GET_CLASSLIST),
 * so we know the exact 3D (xx97) and compute (xxc0) class codes to allocate. */
#include "../nv/nvrm.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NV0080_CTRL_CMD_GPU_GET_CLASSLIST 0x800201
typedef struct
{
    uint32_t numClasses;
    uint64_t classList; /* NvP64 */
} classlist_params;

int main(void)
{
    nvrm_t rm;
    if (nvrm_open(&rm, 0) != 0)
    {
        printf("nvrm_open FAILED 0x%x\n", rm.last_status);
        return 1;
    }
    classlist_params p;
    memset(&p, 0, sizeof p);
    /* first call: get count */
    int r = nvrm_control(&rm, rm.device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &p, sizeof p);
    printf("count call r=%d num=%u\n", r, p.numClasses);
    if (r != 0 || !p.numClasses)
        return 1;
    uint32_t *list = calloc(p.numClasses, 4);
    p.classList = (uint64_t)(uintptr_t)list;
    r = nvrm_control(&rm, rm.device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &p, sizeof p);
    printf("list call r=%d num=%u\n", r, p.numClasses);
    if (r != 0)
        return 1;
    printf("3D/compute-relevant classes:\n");
    for (uint32_t i = 0; i < p.numClasses; i++)
    {
        uint32_t c = list[i];
        uint32_t lo = c & 0xff;
        if (lo == 0x97 || lo == 0xc0 || lo == 0x7b || (c & 0xfff0) == 0xc360)
            printf("  0x%04x%s\n", c, lo == 0x97 ? "  (3D)" : lo == 0xc0 ? "  (COMPUTE)" : "");
    }
    return 0;
}
