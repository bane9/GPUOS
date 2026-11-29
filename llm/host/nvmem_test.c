/* Host test: allocate VRAM, CPU-map it, write/read-back verify. */
#include "nvmem.h"
#include "nvrm.h"
#include <stdio.h>

int main(void)
{
    nvrm_t rm;
    if (nvrm_open(&rm, 0))
    {
        fprintf(stderr, "nvrm_open failed\n");
        return 1;
    }

    nvbuf_t b;
    int r = nvmem_alloc(&rm, 2u << 20, /*cpu_access=*/1, &b);
    if (r)
    {
        fprintf(stderr, "nvmem_alloc failed: %d rm_status=0x%x\n", r, rm.last_status);
        return 1;
    }
    printf("alloc: handle=0x%08x size=%llu cpu=%p\n", b.mem_handle, (unsigned long long)b.size,
           b.cpu);

    /* CPU write/read-back over the VRAM mapping. */
    volatile uint32_t *p = (volatile uint32_t *)b.cpu;
    unsigned n = 4096, bad = 0;
    for (unsigned i = 0; i < n; i++)
        p[i] = i * 2654435761u;
    for (unsigned i = 0; i < n; i++)
        if (p[i] != i * 2654435761u)
            bad++;
    printf("CPU write/read-back over VRAM: %s (%u mismatches)\n", bad ? "FAIL" : "OK", bad);

    nvrm_close(&rm);
    return bad ? 2 : 0;
}
