/* Host test: load Llama-3.2-1B and greedily generate tokens on the GPU via
 * direct ioctls. Prints token ids (detokenization comes with the tokenizer). */
#include "forward.h"
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void *amalloc(unsigned long n)
{
    return malloc(n);
}

int main(int argc, char **argv)
{
    const char *gpath =
        argc > 1 ? argv[1]
                 : "/tmp/claude-1000/-home-bane-Projects/ae3ae601-9630-459c-b862-6d8725fd1cc0/"
                   "scratchpad/weights/Llama-3.2-1B-Instruct-F16.gguf";
    const char *cpath = argc > 2 ? argv[2] : "kernels/llama.cubin";
    int start_tok = argc > 3 ? atoi(argv[3]) : 128000; /* <|begin_of_text|> */
    int ngen = argc > 4 ? atoi(argv[4]) : 16;

    /* mmap the weights */
    int fd = open(gpath, O_RDONLY);
    if (fd < 0)
    {
        fprintf(stderr, "open %s failed\n", gpath);
        return 1;
    }
    struct stat st;
    fstat(fd, &st);
    void *img = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (img == MAP_FAILED)
    {
        fprintf(stderr, "mmap failed\n");
        return 1;
    }

    gguf_ctx_t g;
    if (gguf_parse(&g, img, st.st_size, amalloc))
    {
        fprintf(stderr, "gguf_parse failed\n");
        return 1;
    }
    printf("gguf: %llu tensors, %llu kv\n", (unsigned long long)g.n_tensors,
           (unsigned long long)g.n_kv);

    /* read the cubin */
    FILE *cf = fopen(cpath, "rb");
    if (!cf)
    {
        fprintf(stderr, "open cubin failed\n");
        return 1;
    }
    fseek(cf, 0, SEEK_END);
    long clen = ftell(cf);
    fseek(cf, 0, SEEK_SET);
    uint8_t *cubin = malloc(clen);
    if (fread(cubin, 1, clen, cf) != (size_t)clen)
        return 1;
    fclose(cf);

    nvrm_t rm;
    nvchan_t ch;
    nvcompute_t cc;
    if (nvrm_open(&rm, 0))
    {
        fprintf(stderr, "nvrm_open failed\n");
        return 1;
    }
    if (nvchan_open(&rm, &ch))
    {
        fprintf(stderr, "nvchan_open failed 0x%x\n", rm.last_status);
        return 1;
    }
    if (nvcompute_init(&ch, &cc))
    {
        fprintf(stderr, "nvcompute_init failed\n");
        return 1;
    }

    llama_t m;
    printf("loading weights into VRAM...\n");
    if (llama_load(&m, &rm, &cc, &g, cubin, clen))
    {
        fprintf(stderr, "llama_load failed\n");
        return 1;
    }
    printf("config: dim=%u layers=%u heads=%u kv=%u hd=%u ffn=%u vocab=%u eps=%g theta=%g\n",
           m.cfg.dim, m.cfg.n_layers, m.cfg.n_heads, m.cfg.n_kv, m.cfg.head_dim, m.cfg.ffn,
           m.cfg.vocab, m.cfg.eps, m.cfg.rope_theta);

    printf("generating from token %d:\n", start_tok);
    int tok = start_tok;
    struct timespec t0, t1;
    printf("%d ", tok);
    fflush(stdout);
    for (int pos = 0; pos < ngen; pos++)
    {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        int next = llama_decode(&m, tok, pos);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        if (next < 0)
        {
            fprintf(stderr, "\ndecode failed at pos %d\n", pos);
            return 1;
        }
        printf("-> %d (%.1fms) ", next, ms);
        fflush(stdout);
        tok = next;
    }
    printf("\n");

    llama_free(&m);
    nvchan_close(&ch);
    nvrm_close(&rm);
    return 0;
}
