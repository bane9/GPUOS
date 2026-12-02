/* Host test: Phase 0 — allocate the Ada 3D class and CLEAR a render target on the
 * real GPU via /dev/nvidia*, then read the target back and report the result. */
#include "../nv/nvchan.h"
#include "../nv/nvgfx.h"
#include "../nv/nvrm.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    nvrm_t rm;
    nvchan_t ch;
    nvgfx_t g;
    const uint32_t W = 256, H = 256;

    if (nvrm_open(&rm, 0) != 0)
    {
        printf("nvrm_open FAILED (status 0x%x)\n", rm.last_status);
        return 1;
    }
    printf("RM up: %s (%s)\n", rm.driver_version, rm.branch);

    int crc = nvchan_open_cls(&rm, &ch, NVGFX_3D_CLASS);
    if (crc != 0)
    {
        printf("nvchan_open FAILED rc=%d (status 0x%x) [-8=gr_obj]\n", crc, rm.last_status);
        return 1;
    }
    printf("channel up: gpfifo=0x%x\n", ch.gpfifo);

    int irc = nvgfx_init(&ch, &g, W, H);
    if (irc != 0)
    {
        printf("nvgfx_init FAILED rc=%d (status 0x%x)  [-1=3Dobj -2=pb -3=sem -4=rt]\n", irc,
               rm.last_status);
        return 1;
    }
    printf("3D object=0x%x  RT %ux%u gpu_va=0x%llx size=%llu KiB\n", g.obj, W, H,
           (unsigned long long)g.rt.gpu_va, (unsigned long long)(g.rt.size >> 10));

    /* Clear to a distinctive color: r=1, g=0.5, b=0, a=1 (orange). */
    int rc = nvgfx_clear(&g, 1.0f, 0.5f, 0.0f, 1.0f);
    printf("nvgfx_clear rc=%d  sem=%u\n", rc, *(volatile uint32_t *)g.sem.cpu);
    if (rc != 0)
    {
        printf("CLEAR did not complete (channel fault / timeout)\n");
        return 1;
    }

    /* Inspect the render target. A uniform clear fills every byte, so scan the
     * first 64 KiB (definitely within the surface for 256x256) and report the
     * dominant 32-bit value + how uniform it is. */
    const uint32_t *px = (const uint32_t *)g.rt.cpu;
    uint32_t nwords = 0x10000 / 4;
    uint32_t first = px[0], same = 0;
    for (uint32_t i = 0; i < nwords; i++)
        if (px[i] == first)
            same++;
    printf("first 8 words:");
    for (int i = 0; i < 8; i++)
        printf(" %08x", px[i]);
    printf("\n");
    printf("word[0]=0x%08x  uniform=%u/%u (%.1f%%)\n", first, same, nwords, 100.0 * same / nwords);
    printf(first != 0 && same == nwords
               ? "=== PHASE 0 OK: GPU 3D-class clear works ===\n"
               : "=== check: non-uniform or zero (see values above) ===\n");

    nvgfx_free(&g);
    nvchan_close(&ch);
    return 0;
}
