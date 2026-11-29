/* Llama-3.2-1B chat on the GPU via direct driver ioctls — the full host-side
 * engine: tokenize a prompt, run the GPU forward pass with a KV cache, greedily
 * decode, and print the detokenized reply. */
#include "forward.h"
#include "gguf.h"
#include "tokenizer.h"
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
static uint8_t *readfile(const char *p, size_t *l)
{
    FILE *f = fopen(p, "rb");
    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(n);
    if (fread(b, 1, n, f) != (size_t)n)
    {
        free(b);
        return 0;
    }
    fclose(f);
    *l = n;
    return b;
}

/* append helper */
static int push(int *ids, int n, int cap, int v)
{
    if (n < cap)
        ids[n] = v;
    return n + 1;
}

int main(int argc, char **argv)
{
    const char *gpath = "/tmp/claude-1000/-home-bane-Projects/ae3ae601-9630-459c-b862-6d8725fd1cc0/"
                        "scratchpad/weights/Llama-3.2-1B-Instruct-F16.gguf";
    const char *cpath = "kernels/llama.cubin";
    const char *prompt = "What is the capital of France?";
    int max_new = 128;
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "-m") && i + 1 < argc)
            gpath = argv[++i];
        else if (!strcmp(argv[i], "-k") && i + 1 < argc)
            cpath = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc)
            max_new = atoi(argv[++i]);
        else
            prompt = argv[i];
    }

    int fd = open(gpath, O_RDONLY);
    if (fd < 0)
    {
        fprintf(stderr, "open %s\n", gpath);
        return 1;
    }
    struct stat st;
    fstat(fd, &st);
    void *img = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    gguf_ctx_t g;
    if (gguf_parse(&g, img, st.st_size, amalloc))
    {
        fprintf(stderr, "gguf parse failed\n");
        return 1;
    }
    tokenizer_t *tk = tok_create(&g);
    if (!tk)
    {
        fprintf(stderr, "tokenizer failed\n");
        return 1;
    }
    size_t clen;
    uint8_t *cubin = readfile(cpath, &clen);
    if (!cubin)
    {
        fprintf(stderr, "read cubin failed\n");
        return 1;
    }

    nvrm_t rm;
    nvchan_t ch;
    nvcompute_t cc;
    if (nvrm_open(&rm, 0) || nvchan_open(&rm, &ch) || nvcompute_init(&ch, &cc))
    {
        fprintf(stderr, "GPU init failed\n");
        return 1;
    }
    llama_t m;
    fprintf(stderr, "loading Llama-3.2-1B into VRAM...\n");
    if (llama_load(&m, &rm, &cc, &g, cubin, clen))
    {
        fprintf(stderr, "llama_load failed\n");
        return 1;
    }

    /* build the chat prompt: BOS + user turn + assistant header */
    int SH = tok_special(tk, "<|start_header_id|>"), EH = tok_special(tk, "<|end_header_id|>");
    int EOT = tok_special(tk, "<|eot_id|>"), BOS = tok_special(tk, "<|begin_of_text|>");
    int cap = 4096, *ids = malloc(cap * sizeof(int)), n = 0, tmp[1024];
    n = push(ids, n, cap, BOS);
    n = push(ids, n, cap, SH);
    {
        int c = tok_encode(tk, "user", tmp, 1024);
        for (int i = 0; i < c; i++)
            n = push(ids, n, cap, tmp[i]);
    }
    n = push(ids, n, cap, EH);
    {
        int c = tok_encode(tk, "\n\n", tmp, 1024);
        for (int i = 0; i < c; i++)
            n = push(ids, n, cap, tmp[i]);
    }
    {
        int c = tok_encode(tk, prompt, tmp, 1024);
        for (int i = 0; i < c; i++)
            n = push(ids, n, cap, tmp[i]);
    }
    n = push(ids, n, cap, EOT);
    n = push(ids, n, cap, SH);
    {
        int c = tok_encode(tk, "assistant", tmp, 1024);
        for (int i = 0; i < c; i++)
            n = push(ids, n, cap, tmp[i]);
    }
    n = push(ids, n, cap, EH);
    {
        int c = tok_encode(tk, "\n\n", tmp, 1024);
        for (int i = 0; i < c; i++)
            n = push(ids, n, cap, tmp[i]);
    }

    printf("prompt: %s\n\n--- response ---\n", prompt);
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    /* prefill */
    int pos = 0, next = -1;
    for (int i = 0; i < n; i++)
    {
        next = llama_decode(&m, ids[i], pos++);
        if (next < 0)
        {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
    }

    /* generate */
    int gen = 0;
    struct timespec tg0;
    clock_gettime(CLOCK_MONOTONIC, &tg0); /* gen-only clock (comparable to GPUOS) */
    while (gen < max_new && next != EOT && next != tok_special(tk, "<|end_of_text|>"))
    {
        int l;
        const char *s = tok_decode(tk, next, &l);
        fwrite(s, 1, l, stdout);
        fflush(stdout);
        next = llama_decode(&m, next, pos++);
        if (next < 0)
            break;
        gen++;
    }
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double gsec = (t1.tv_sec - tg0.tv_sec) + (t1.tv_nsec - tg0.tv_nsec) / 1e9;
    printf("\n\n--- %d prompt + %d generated tokens in %.1fs (%.1f tok/s total); "
           "gen-only %.0f tok/s ---\n",
           n, gen, sec, (n + gen) / sec, (gsec > 0 && gen) ? gen / gsec : 0);

    llama_free(&m);
    nvchan_close(&ch);
    nvrm_close(&rm);
    return 0;
}
