/* GPUOS ring-0 engine self-test: runs real compute kernels on the GPU through
 * the backend-agnostic engine (nvrm/nvchan/nvcompute) over the direct-ioctl HAL
 * — no syscalls, no UVM. Proves the whole channel + QMD + doorbell + RM-managed
 * memory path works baremetal. Driven after the driver bring-up. */
#include "nvchan.h"
#include "nvcompute.h"
#include "nvmem.h"
#include "nvrm.h"
#include "test_cubin.h"

extern int nv_printf(unsigned int level, const char *fmt, ...);

int gpuos_engine_selftest(void)
{
    nvrm_t rm;
    nvchan_t ch;
    nvcompute_t cc;
    nvbuf_t out, a, b, c;
    int fails = 0;

    nv_printf(0, "[gpuos] engine_selftest: opening RM object model...\n");
    if (nvrm_open(&rm, 0))
    {
        nv_printf(0, "[gpuos] engine_selftest: nvrm_open FAILED (status 0x%x)\n", rm.last_status);
        return -1;
    }
    nv_printf(0, "[gpuos] engine_selftest: client=0x%x device=0x%x vaspace=0x%x\n", rm.client,
              rm.device, rm.vaspace);

    if (nvchan_open(&rm, &ch))
    {
        nv_printf(0, "[gpuos] engine_selftest: nvchan_open FAILED (status 0x%x)\n", rm.last_status);
        return -2;
    }
    nv_printf(0, "[gpuos] engine_selftest: channel up (gpfifo=0x%x compute=0x%x)\n", ch.gpfifo,
              ch.compute);

    if (nvcompute_init(&ch, &cc))
    {
        nv_printf(0, "[gpuos] engine_selftest: nvcompute_init FAILED\n");
        return -3;
    }

    /* fill42: out[0] = 42 */
    if (nvmem_alloc(&rm, 0x1000, 1, &out))
        return -4;
    *(volatile unsigned *)out.cpu = 0;
    {
        uint64_t args[1] = {out.gpu_va};
        int r = nvcompute_run(&cc, gpuos_test_cubin, gpuos_test_cubin_len, "fill42", 1, 1, 1, 1, 1,
                              1, args, 1);
        unsigned v = *(volatile unsigned *)out.cpu;
        nv_printf(0, "[gpuos] engine_selftest: fill42 r=%d out[0]=%u => %s\n", r, v,
                  (r == 0 && v == 42) ? "OK" : "FAIL");
        if (r || v != 42)
            fails++;
    }

    /* vadd: c[i] = a[i] + b[i], 256 threads */
    if (nvmem_alloc(&rm, 0x1000, 1, &a) || nvmem_alloc(&rm, 0x1000, 1, &b) ||
        nvmem_alloc(&rm, 0x1000, 1, &c))
        return -5;
    {
        volatile float *fa = (volatile float *)a.cpu, *fb = (volatile float *)b.cpu,
                       *fc = (volatile float *)c.cpu;
        for (int i = 0; i < 256; i++)
        {
            fa[i] = (float)i;
            fb[i] = (float)(2 * i);
            fc[i] = -1.0f;
        }
        uint64_t args[3] = {a.gpu_va, b.gpu_va, c.gpu_va};
        int r = nvcompute_run(&cc, gpuos_test_cubin, gpuos_test_cubin_len, "vadd", 1, 1, 1, 256, 1,
                              1, args, 3);
        int bad = 0;
        for (int i = 0; i < 256; i++)
            if (fc[i] != (float)(3 * i))
                bad++;
        nv_printf(0, "[gpuos] engine_selftest: vadd r=%d mismatches=%d/256 => %s\n", r, bad,
                  (r == 0 && bad == 0) ? "OK" : "FAIL");
        if (r || bad)
            fails++;
    }

    if (!fails)
        nv_printf(0, "[gpuos] engine_selftest: *** GPU compute works in ring 0 ***\n");
    return fails ? -6 : 0;
}
