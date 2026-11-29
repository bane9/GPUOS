/* Host test: parse a cubin and print the extracted kernel metadata. */
#include "nvelf.h"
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
    const char *kern = argc > 2 ? argv[2] : "fill42";
    size_t len;
    uint8_t *blob = readfile(path, &len);
    if (!blob)
    {
        fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }

    nvelf_t e;
    int r = nvelf_parse(blob, len, kern, &e);
    if (r)
    {
        fprintf(stderr, "parse failed: %d\n", r);
        return 1;
    }

    printf("kernel '%s':\n", kern);
    printf("  image_size   = 0x%x\n", e.image_size);
    printf("  prog_off     = 0x%x  prog_size = 0x%x\n", e.prog_off, e.prog_size);
    printf("  regs         = %u\n", e.regs);
    printf("  shmem        = 0x%x  lcmem = 0x%x\n", e.shmem, e.lcmem);
    printf("  param_base   = 0x%x\n", e.cbuf0_param_base);
    for (int i = 0; i < NVELF_MAX_CBUFS; i++)
        if (e.cbufs[i].valid)
            printf("  cbuf[%d]      off=0x%x size=0x%x\n", i, e.cbufs[i].off, e.cbufs[i].size);
    printf("  nrelocs      = %d\n", e.nrelocs);
    for (int i = 0; i < e.nrelocs; i++)
        printf("    reloc apply=0x%x sym=0x%llx w=%u sh=%u\n", e.relocs[i].apply_off,
               (unsigned long long)e.relocs[i].sym_off, e.relocs[i].width, e.relocs[i].shift);

    nvelf_free(&e);
    free(blob);
    return 0;
}
