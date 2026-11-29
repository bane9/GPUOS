/* Host test: launch real compute kernels on the GPU via direct ioctls.
 * The "a kernel runs on the GPU" milestone. */
#include "nvchan.h"
#include "nvcompute.h"
#include "nvmem.h"
#include "nvrm.h"
#include <stdio.h>
#include <stdlib.h>

static uint8_t *readfile(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(n);
    if (fread(b, 1, n, f) != (size_t)n)
    {
        free(b);
        fclose(f);
        return 0;
    }
    fclose(f);
    *len = n;
    return b;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "kernels/test_fill.cubin";
    size_t clen;
    uint8_t *cubin = readfile(path, &clen);
    if (!cubin)
    {
        fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }

    nvrm_t rm;
    if (nvrm_open(&rm, 0))
    {
        fprintf(stderr, "nvrm_open failed\n");
        return 1;
    }
    nvchan_t ch;
    if (nvchan_open(&rm, &ch))
    {
        fprintf(stderr, "nvchan_open failed: rm_status=0x%x\n", rm.last_status);
        return 1;
    }
    nvcompute_t cc;
    if (nvcompute_init(&ch, &cc))
    {
        fprintf(stderr, "nvcompute_init failed: rm_status=0x%x\n", rm.last_status);
        return 1;
    }
    printf("topology: gpcs=%u tpc/gpc=%u sm/tpc=%u warps/sm=%u sm=0x%x\n", cc.gpcs, cc.tpc_per_gpc,
           cc.sm_per_tpc, cc.warps_per_sm, cc.sm_version);

    int fails = 0;

    /* --- fill42: out[0] = 42 --- */
    nvbuf_t out;
    if (nvmem_alloc(&rm, 0x1000, 1, &out))
    {
        fprintf(stderr, "out alloc failed\n");
        return 1;
    }
    volatile uint32_t *op = (volatile uint32_t *)out.cpu;
    op[0] = 0;
    uint64_t a1[1] = {out.gpu_va};
    int r = nvcompute_run(&cc, cubin, clen, "fill42", 1, 1, 1, 1, 1, 1, a1, 1);
    printf("fill42: r=%d out[0]=%u => %s\n", r, op[0], (r == 0 && op[0] == 42) ? "OK" : "FAIL");
    if (r || op[0] != 42)
        fails++;

    /* --- vadd: c[i] = a[i] + b[i], N threads --- */
    const int N = 256;
    nvbuf_t ba, bb, bc;
    if (nvmem_alloc(&rm, 0x1000, 1, &ba) || nvmem_alloc(&rm, 0x1000, 1, &bb) ||
        nvmem_alloc(&rm, 0x1000, 1, &bc))
    {
        fprintf(stderr, "vadd bufs failed\n");
        return 1;
    }
    volatile float *fa = (volatile float *)ba.cpu, *fb = (volatile float *)bb.cpu,
                   *fc = (volatile float *)bc.cpu;
    for (int i = 0; i < N; i++)
    {
        fa[i] = (float)i;
        fb[i] = (float)(2 * i);
        fc[i] = -1.0f;
    }
    uint64_t a3[3] = {ba.gpu_va, bb.gpu_va, bc.gpu_va};
    r = nvcompute_run(&cc, cubin, clen, "vadd", 1, 1, 1, N, 1, 1, a3, 3);
    int bad = 0;
    for (int i = 0; i < N; i++)
        if (fc[i] != (float)(3 * i))
            bad++;
    printf("vadd: r=%d mismatches=%d/%d => %s\n", r, bad, N, (r == 0 && bad == 0) ? "OK" : "FAIL");
    if (r || bad)
        fails++;

    nvcompute_free(&cc);
    nvchan_close(&ch);
    nvrm_close(&rm);
    free(cubin);
    return fails ? 2 : 0;
}
