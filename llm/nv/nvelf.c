/* CUDA cubin (ELF64) loader. See nvelf.h. Ports tinygrad's elf_loader layout
 * plus the NV-specific .nv.info attribute and reloc handling. */
#include "nvelf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --- minimal ELF64 --- */
typedef struct
{
    unsigned char e_ident[16];
    uint16_t e_type, e_machine;
    uint32_t e_version;
    uint64_t e_entry, e_phoff, e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
} Ehdr;
typedef struct
{
    uint32_t sh_name, sh_type;
    uint64_t sh_flags, sh_addr, sh_offset, sh_size;
    uint32_t sh_link, sh_info;
    uint64_t sh_addralign, sh_entsize;
} Shdr;
typedef struct
{
    uint32_t st_name;
    uint8_t st_info, st_other;
    uint16_t st_shndx;
    uint64_t st_value, st_size;
} Sym;
typedef struct
{
    uint64_t r_offset, r_info, r_addend;
} Rela;

#define SHT_PROGBITS 1u
#define SHT_SYMTAB 2u
#define SHT_RELA 4u
#define R_SYM(i) ((uint32_t)((i) >> 32))
#define R_TYPE(i) ((uint32_t)((i) & 0xffffffffu))

#define ALIGN_UP(x, a) (((x) + (a) - 1) & ~((uint64_t)(a) - 1))

static const char *sh_name(const uint8_t *blob, const Shdr *shs, int shstrndx, const Shdr *s)
{
    return (const char *)(blob + shs[shstrndx].sh_offset + s->sh_name);
}

/* Walk a .nv.info TLV stream. Format byte: 0x4 = SVAL (2-byte size + payload),
 * else the 16-bit field is the inline value. In the global .nv.info the
 * REGCOUNT/MIN_STACK entries carry the kernel's symbol index as their first
 * word, so filter by `sym_idx` (the target kernel); the per-kernel .nv.info.<k>
 * carries PARAM_CBANK with no such ambiguity. */
static void parse_nv_info(const uint8_t *p, uint32_t sz, nvelf_t *out, int per_kernel,
                          uint32_t sym_idx)
{
    uint32_t o = 0;
    while (o + 4 <= sz)
    {
        uint8_t fmt = p[o];
        uint16_t field = (uint16_t)(p[o + 2] | (p[o + 3] << 8));
        uint8_t attr = p[o + 1];
        const uint8_t *data = p + o + 4;
        uint32_t adv = 4;
        if (fmt == 0x4)
            adv += field; /* SVAL: `field` bytes of payload follow */

        if (fmt == 0x4 && o + 4 + field <= sz && field >= 8)
        {
            uint32_t f0 = (uint32_t)(data[0] | (data[1] << 8) | (data[2] << 16) | (data[3] << 24));
            uint32_t v1 = (uint32_t)(data[4] | (data[5] << 8) | (data[6] << 16) | (data[7] << 24));
            if (!per_kernel && attr == 0x2f && f0 == sym_idx) /* EIATTR_REGCOUNT */
                out->regs = v1;
            else if (!per_kernel && attr == 0x12 && f0 == sym_idx) /* EIATTR_MIN_STACK_SIZE */
                out->lcmem = v1 + 0x240;
        }
        if (fmt == 0x4 && o + 4 + field <= sz && per_kernel && attr == 0xa && field >= 6)
            out->cbuf0_param_base = (uint32_t)(data[4] | (data[5] << 8)); /* EIATTR_PARAM_CBANK */
        o += adv;
    }
}

int nvelf_parse(const uint8_t *blob, size_t len, const char *kernel, nvelf_t *out)
{
    memset(out, 0, sizeof *out);
    if (len < sizeof(Ehdr) || memcmp(blob,
                                     "\x7f"
                                     "ELF",
                                     4) != 0)
        return -1;
    if (blob[4] != 2 /* ELFCLASS64 */)
        return -1;

    Ehdr eh;
    memcpy(&eh, blob, sizeof eh);
    const Shdr *shs = (const Shdr *)(blob + eh.e_shoff);
    int n = eh.e_shnum;

    /* Pass 1: size the image from fixed-addr PROGBITS, then append the rest.
     * We copy the section headers so we can rewrite sh_addr to image offsets. */
    Shdr *sh = malloc((size_t)n * sizeof(Shdr));
    if (!sh)
        return -2;
    memcpy(sh, shs, (size_t)n * sizeof(Shdr));

    uint64_t img_sz = 0;
    for (int i = 0; i < n; i++)
        if (sh[i].sh_type == SHT_PROGBITS && sh[i].sh_addr != 0)
            if (sh[i].sh_addr + sh[i].sh_size > img_sz)
                img_sz = sh[i].sh_addr + sh[i].sh_size;

    /* Grow generously; we append below. First reserve, then build. */
    uint64_t cap = img_sz;
    for (int i = 0; i < n; i++)
        if (sh[i].sh_type == SHT_PROGBITS && sh[i].sh_addr == 0)
            cap =
                ALIGN_UP(cap, sh[i].sh_addralign < 128 ? 128 : sh[i].sh_addralign) + sh[i].sh_size;
    uint8_t *image = calloc(1, cap ? cap : 1);
    if (!image)
    {
        free(sh);
        return -2;
    }

    uint64_t end = img_sz;
    for (int i = 0; i < n; i++)
    {
        if (sh[i].sh_type != SHT_PROGBITS)
            continue;
        if (sh[i].sh_addr != 0)
        {
            memcpy(image + sh[i].sh_addr, blob + sh[i].sh_offset, sh[i].sh_size);
        }
        else
        {
            uint64_t align = sh[i].sh_addralign < 128 ? 128 : sh[i].sh_addralign;
            end = ALIGN_UP(end, align);
            memcpy(image + end, blob + sh[i].sh_offset, sh[i].sh_size);
            sh[i].sh_addr = end; /* rewrite to image offset */
            end += sh[i].sh_size;
        }
    }
    out->image = image;
    out->image_size = (uint32_t)cap;

    /* Locate the symbol table + the target kernel's symbol index (the global
     * .nv.info keys REGCOUNT/MIN_STACK by this index). */
    const Sym *symtab = 0;
    const char *strtab = 0;
    int nsym = 0;
    for (int i = 0; i < n; i++)
        if (shs[i].sh_type == SHT_SYMTAB)
        {
            symtab = (const Sym *)(blob + shs[i].sh_offset);
            strtab = (const char *)(blob + shs[shs[i].sh_link].sh_offset);
            nsym = (int)(shs[i].sh_size / sizeof(Sym));
        }
    uint32_t ksym = 0xffffffffu;
    for (int i = 0; i < nsym && symtab; i++)
        if (strcmp(strtab + symtab[i].st_name, kernel) == 0)
        {
            ksym = (uint32_t)i;
            break;
        }

    /* Pass 2: identify per-kernel sections + metadata. */
    char dot_text[160], dot_info_k[160];
    snprintf(dot_text, sizeof dot_text, ".text.%s", kernel);
    snprintf(dot_info_k, sizeof dot_info_k, ".nv.info.%s", kernel);

    for (int i = 0; i < n; i++)
    {
        const char *nm = sh_name(blob, shs, eh.e_shstrndx, &shs[i]);
        if (strcmp(nm, dot_text) == 0)
        {
            out->prog_off = (uint32_t)sh[i].sh_addr;
            out->prog_size = (uint32_t)sh[i].sh_size;
        }
        else if (strncmp(nm, ".nv.constant", 12) == 0)
        {
            /* .nv.constant<N>.<kernel> -> cbufs[N], only for this kernel */
            const char *p = nm + 12;
            int idx = 0;
            while (*p >= '0' && *p <= '9')
                idx = idx * 10 + (*p++ - '0');
            if (*p == '.' && strcmp(p + 1, kernel) == 0 && idx < NVELF_MAX_CBUFS)
            {
                out->cbufs[idx].off = (uint32_t)sh[i].sh_addr;
                out->cbufs[idx].size = (uint32_t)sh[i].sh_size;
                out->cbufs[idx].valid = 1;
            }
        }
        else if (strncmp(nm, ".nv.shared.", 11) == 0 && strcmp(nm + 11, kernel) == 0)
        {
            out->shmem = (uint32_t)ALIGN_UP(0x400 + shs[i].sh_size, 128);
        }
        else if (strcmp(nm, ".nv.info") == 0)
        {
            parse_nv_info(blob + shs[i].sh_offset, (uint32_t)shs[i].sh_size, out, 0, ksym);
        }
        else if (strcmp(nm, dot_info_k) == 0)
        {
            parse_nv_info(blob + shs[i].sh_offset, (uint32_t)shs[i].sh_size, out, 1, ksym);
        }
    }
    if (out->lcmem == 0)
        out->lcmem = 0x240;

    /* Pass 3: CUDA relocs (self-referential; resolved at load against the GPU addr). */
    for (int i = 0; i < n && symtab; i++)
    {
        if (shs[i].sh_type != SHT_RELA)
            continue;
        const char *tnm = sh_name(blob, shs, eh.e_shstrndx, &shs[i]) + 5; /* skip ".rela" */
        uint64_t target_off = 0;
        int found = 0;
        for (int j = 0; j < n; j++)
            if (strcmp(sh_name(blob, shs, eh.e_shstrndx, &shs[j]), tnm) == 0)
            {
                target_off = sh[j].sh_addr;
                found = 1;
                break;
            }
        if (!found)
            continue;
        const Rela *rels = (const Rela *)(blob + shs[i].sh_offset);
        int cnt = (int)(shs[i].sh_size / sizeof(Rela));
        for (int r = 0; r < cnt && out->nrelocs < NVELF_MAX_RELOCS; r++)
        {
            uint32_t typ = R_TYPE(rels[r].r_info);
            const Sym *s = &symtab[R_SYM(rels[r].r_info)];
            uint64_t sym_off = sh[s->st_shndx].sh_addr + s->st_value;
            nvelf_reloc *rc = &out->relocs[out->nrelocs];
            if (typ == 2)
            {
                rc->apply_off = (uint32_t)(target_off + rels[r].r_offset);
                rc->sym_off = sym_off;
                rc->width = 8;
                rc->shift = 0;
                out->nrelocs++;
            }
            else if (typ == 0x38)
            {
                rc->apply_off = (uint32_t)(target_off + rels[r].r_offset + 4);
                rc->sym_off = sym_off;
                rc->width = 4;
                rc->shift = 0;
                out->nrelocs++;
            }
            else if (typ == 0x39)
            {
                rc->apply_off = (uint32_t)(target_off + rels[r].r_offset + 4);
                rc->sym_off = sym_off;
                rc->width = 4;
                rc->shift = 32;
                out->nrelocs++;
            }
        }
    }

    free(sh);
    return out->prog_size ? 0 : -3;
}

void nvelf_free(nvelf_t *e)
{
    if (e->image)
        free(e->image);
    e->image = 0;
}
